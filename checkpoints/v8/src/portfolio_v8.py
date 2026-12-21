"""Matched monthly funding budgets and systematic credit risk simulation."""

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from src.loss_v7 import (
    CASH_PATH,
    CACHE,
    SCORES,
    ROOT,
    KEYS,
    severity,
    targets,
    split,
    verify,
)
from src.profit_v5 import economics
from src.serving import max_f1_threshold

BUDGET = 0.5
RHO = 0.15
PENALTIES = {"V8_light": 0.05, "V8": 0.10, "V8_heavy": 0.20}


def conditional(p, z, rho):
    """One-factor Gaussian conditional probability. Negative shocks are adverse."""
    if not 0 <= rho < 1:
        raise ValueError("Invalid latent correlation")
    return ndtr(
        (ndtri(np.clip(p, 1e-9, 1 - 1e-9)) - np.sqrt(rho) * z) / np.sqrt(1 - rho)
    )


def tail_premium(p, severity_rate):
    # Integrate the conditional PD over the bottom 5% of the common factor.
    grid = np.linspace(0.00001, 0.99999, 10001)
    shocks = ndtri((np.arange(256) + 0.5) * 0.05 / 256)
    tail = conditional(grid[:, None], shocks, RHO).mean(axis=1)
    return severity_rate * (np.interp(p, grid, tail) - p)


def allocate(score, amount, budget):
    """Greedy whole-loan allocation by descending objective per dollar."""
    if (
        budget < 0
        or not np.isfinite(score).all()
        or not np.isfinite(amount).all()
        or (amount <= 0).any()
    ):
        raise ValueError("Invalid offers")
    order = np.argsort(-score, kind="stable")
    chosen = np.zeros(len(amount), dtype=bool)
    for i in order:
        if amount[i] <= budget:
            chosen[i] = True
            budget -= amount[i]
        if budget == 0:
            break
    return chosen


def margin(prior, test, col, with_loss=False):
    def features(d):
        p = d[col]
        parts = [np.ones(len(d)), p, p**2, d.int_rate]
        if with_loss:
            parts.append(d.el_rate)
        return np.column_stack(parts)

    w = np.sqrt(prior.funded_amnt.to_numpy())
    y = economics(prior)["profit"].to_numpy() / prior.funded_amnt.to_numpy()
    coef = np.linalg.lstsq(features(prior) * w[:, None], y * w, rcond=None)[0]
    return features(test) @ coef


def rankings(prior, offers):
    scores = {"V4": -offers.V4.to_numpy()}
    for v, col in [
        ("V1", "V1"),
        ("V2", "V2"),
        ("V3", "V3"),
        ("V5", "V4"),
        ("V6", "V6"),
        ("V7", "V4"),
    ]:
        scores[v] = margin(prior, offers, col, v == "V7")
    premium = tail_premium(offers.V4.to_numpy(), offers.severity.to_numpy())
    for key, penalty in PENALTIES.items():
        scores[key] = scores["V7"] - penalty * premium
    return scores


def prepare_fold(data, cash, book, term, year):
    train, cal, test = split(data, term, year)
    charged = train & data.term.eq(term) & data.loan_status.str.endswith("Charged Off")
    idx = data.index[cal & data.term.eq(term)].append(data.index[test])
    offers = data.loc[idx]
    a = book.reset_index(drop=True).copy()
    cols = KEYS + ["funded_amnt"]
    pd.testing.assert_frame_equal(
        a[cols], offers[cols].reset_index(drop=True), check_dtype=False
    )
    if not np.array_equal(a.test, test.loc[idx]):
        raise ValueError("Fold mismatch")
    _, ead, rec = severity(data.loc[charged], cash.loc[charged], offers)
    a["severity"] = ead * (1 - rec)
    a["el_rate"] = a.V4 * a.severity
    prior = a[~a.test]
    t = a[a.test].reset_index(drop=True)
    score = rankings(
        prior, t[["V1", "V2", "V3", "V4", "V6", "severity", "int_rate", "el_rate"]]
    )
    amounts = t.funded_amnt.to_numpy()
    parts = []
    for month, ix in t.groupby("issue_d").indices.items():
        for fraction in (0.30, BUDGET, 0.70):
            limit = fraction * amounts[ix].sum()
            for v, s in score.items():
                selected = ix[allocate(s[ix], amounts[ix], limit)]
                parts.append((v, month, limit, selected, fraction))
    # Freeze choices before computing any held-out cash flows.
    money = economics(t)
    bal, rec = targets(t)
    t["loss"] = (bal - rec) * t.event
    t["weight"] = t.severity * t.funded_amnt
    t["pd"] = t.V4
    for v in ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]:
        mask = (
            score[v] > 0
            if v != "V4"
            else t.V4 < max_f1_threshold(prior.event, prior.V4)
        )
        t[v + "_old"] = mask
    rows = []
    for v, month, limit, selected, fraction in parts:
        sub = t.iloc[selected]
        rows.append(
            dict(
                version=v,
                fraction=fraction,
                term=term,
                month=month.date(),
                budget=limit,
                lent=sub.funded_amnt.sum(),
                n=len(sub),
                defaults=sub.event.sum(),
                loss=sub.loss.sum(),
                el=(sub.weight * sub.pd).sum(),
                **{name: values.iloc[selected].sum() for name, values in money.items()},
            )
        )
    for v in score:
        t[v + "_selected"] = False
    for v, _, _, ix, fraction in parts:
        if fraction != BUDGET:
            continue
        t.loc[ix, v + "_selected"] = True
    t["profit"] = money["profit"]
    return t, rows


def simulate(df, versions, rho, draws=20000):
    # Large-pool approximation: integrate idiosyncratic defaults conditional on the factor.
    # Bin only for matrix multiplication. Use loss-weighted probabilities within each bin.
    rng = np.random.default_rng(42)
    shocks = rng.standard_normal(draws)
    bucket = np.minimum((df.pd.to_numpy() * 1000).astype(int), 999)
    exposure = np.column_stack(
        [
            np.bincount(bucket, weights=df.weight * df[v + "_selected"], minlength=1000)
            for v in versions
        ]
    )
    w = np.bincount(bucket, weights=df.weight, minlength=1000)
    pd_sum = np.bincount(bucket, weights=df.weight * df.pd, minlength=1000)
    p = pd_sum[w > 0] / w[w > 0]
    losses = np.vstack(
        [
            conditional(p[None, :], z[:, None], rho) @ exposure[w > 0]
            for z in np.array_split(shocks, 20)
        ]
    )
    return pd.DataFrame(
        dict(
            version=versions,
            rho=rho,
            mean_loss=losses.mean(axis=0),
            var95=np.quantile(losses, 0.95, axis=0),
            cvar95=np.sort(losses, axis=0)[-int(draws * 0.05) :].mean(axis=0),
        )
    )


def run():
    for i in range(1, 8):
        verify(ROOT / "checkpoints" / f"v{i}")
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    ).reset_index(drop=True)
    cash = pd.read_parquet(CASH_PATH)
    pd.testing.assert_frame_equal(
        data[KEYS + ["funded_amnt"]], cash[KEYS + ["funded_amnt"]], check_dtype=False
    )
    book = pd.read_parquet(SCORES)
    frames = []
    rows = []
    for (term, year), group in book.groupby(["term", "year"]):
        if (term, year) == (36, 2012):
            continue
        t, stats = prepare_fold(data, cash, group, term, year)
        frames.append(t)
        rows.extend(stats)
    loans = pd.concat(frames, ignore_index=True)
    prior = pd.read_csv(
        ROOT / "checkpoints/v7/artifacts/loss_v7_summary.csv"
    ).set_index("version")
    for v in prior.index:
        if not np.isclose(
            loans.loc[loans[v + "_old"], "profit"].sum(),
            prior.loc[v, "profit"],
            atol=0.01,
            rtol=0,
        ):
            raise ValueError(f"Failed checkpoint replay: {v}")
    monthly = pd.DataFrame(rows)
    if (monthly.lent > monthly.budget).any():
        raise ValueError("Budget exceeded")
    limits = (
        monthly.drop(columns=["month", "term"])
        .groupby(["fraction", "version"], as_index=False)
        .sum()
    )
    limits["margin"] = limits.profit / limits.lent
    monthly = monthly[monthly.fraction == BUDGET].drop(columns="fraction")
    total = (
        monthly.drop(columns=["month", "term"]).groupby("version", as_index=False).sum()
    )
    risk = pd.concat(
        [simulate(loans, total.version.tolist(), rho) for rho in (0.05, RHO, 0.30)],
        ignore_index=True,
    )
    total = total.merge(risk[risk.rho == RHO], on="version")
    total = total.assign(
        margin=total.profit / total.lent,
        chargeoff=total.defaults / total.n,
        approval=total.n / len(loans),
        loss_rate=total.loss / total.lent,
        risk_adjusted=total.profit - 0.10 * (total.cvar95 - total.el),
    )
    for name, table in [
        ("budgets", limits),
        ("summary", total),
        ("monthly", monthly),
        ("risk", risk),
    ]:
        table.to_csv(ROOT / f"artifacts/portfolio_v8_{name}.csv", index=False)
    print(
        total[
            [
                "version",
                "lent",
                "profit",
                "loss",
                "chargeoff",
                "var95",
                "cvar95",
                "risk_adjusted",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
