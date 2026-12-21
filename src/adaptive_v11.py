"""Compare frozen V1–V10 against an adaptive calibration policy."""

import numpy as np
import pandas as pd
from src.calibration_v11 import candidates, select
from src.validation_v10 import (
    ART,
    FROZEN,
    LATEST,
    EXTENDED,
    extension,
    blend,
    paired,
    psi,
)
from src.loss_v7 import ROOT, CACHE, CASH_PATH, SCORES, verify
from src.maturity import metrics
from src import macro_v9 as macro

V10 = ROOT / "checkpoints/v10/artifacts"


def report_metrics(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=y - p)).sum() / len(p)
    return dict(**metrics(y, p), ece=ece)


def run():
    for i in range(1, 11):
        verify(ROOT / "checkpoints" / f"v{i}")
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    ).reset_index(drop=True)
    cash = pd.read_parquet(CASH_PATH)
    cols = macro.KEYS + ["funded_amnt"]
    pd.testing.assert_frame_equal(data[cols], cash[cols], check_dtype=False)
    book = pd.read_parquet(SCORES)
    extended = pd.read_parquet(EXTENDED)
    panel = pd.read_csv(
        FROZEN / "macro_v9_inputs.csv", parse_dates=["issue_d"], index_col="issue_d"
    )
    extra = pd.read_csv(V10 / "validation_v10_funds.csv", index_col=0, parse_dates=True)
    panel = pd.concat([panel, extra.rename(columns={"FEDFUNDS": "funds"})])
    old = pd.read_csv(V10 / "validation_v10_monthly.csv", parse_dates=["issue_d"])
    diag = []
    monthly = []
    alternatives = []
    reliability = []
    for (term, year), group in book.groupby(["term", "year"]):
        if (term, year) == (36, 2012):
            continue
        q = None
        if (term, year) in LATEST:
            group = extended[(extended.term == term) & (extended.year == year)]
            q = extension(data, term, year)
        group = group.reset_index(drop=True)
        prior = group[~group.test]
        method, cv = select(prior, term, year)
        print(term, year, method, flush=True)
        pred = candidates(prior, group.V4)
        updated = group.assign(V4=pred[method])
        # Use the same V10 policy and refit the margin on recalibrated prior scores.
        _, stats, _ = macro.evaluate(
            data, cash, updated, term, year, panel, extra_test=q, challenger=blend
        )
        policy = pd.concat(stats, ignore_index=True)
        monthly.append(policy[policy.version == "V10"].assign(version="V11"))
        for alt in ("rolling", "drift"):
            alt_stats = policy
            if alt != method:
                _, other, _ = macro.evaluate(
                    data,
                    cash,
                    group.assign(V4=pred[alt]),
                    term,
                    year,
                    panel,
                    extra_test=q,
                    challenger=blend,
                )
                alt_stats = pd.concat(other, ignore_index=True)
            alternatives.append(
                alt_stats[
                    (alt_stats.version == "V10") & (alt_stats.scenario == "base")
                ].assign(method=alt)
            )
        for period in ("benchmark", "extension"):
            orig = group.test & (group.issue_d.dt.month <= 9)
            mask = orig if period == "benchmark" else group.test & ~orig
            if not mask.any():
                continue
            y = group.loc[mask, "event"].to_numpy()
            for key, values in pred.items():
                p = values[mask]
                diag.append(
                    dict(
                        term=term,
                        year=year,
                        period=period,
                        method=key,
                        chosen=key == method,
                        prior_brier=cv[key],
                        score_psi=psi(
                            values[~group.test if period == "benchmark" else orig], p
                        ),
                        **report_metrics(y, p),
                    )
                )
                if key in {"unchanged", method}:
                    for b in np.unique((10 * p).astype(int)):
                        ix = (10 * p).astype(int) == b
                        reliability.append(
                            dict(
                                term=term,
                                year=year,
                                period=period,
                                method=key,
                                chosen=key == method,
                                lower=b / 10,
                                n=ix.sum(),
                                observed=y[ix].mean(),
                                predicted=p[ix].mean(),
                            )
                        )
    new = pd.concat(monthly, ignore_index=True)
    new["scenario_profit"] = new.profit - new.credit_delta - new.funding_delta
    new["period"] = np.where(new.issue_d.dt.month > 9, "extension", "benchmark")
    d = pd.DataFrame(diag)
    control = pd.read_csv(V10 / "validation_v10_calibration.csv")
    keys = ["term", "year", "period"]
    fields = ["n", "events", "observed", "predicted", "auc", "brier", "log_loss", "ap"]
    pd.testing.assert_frame_equal(
        control[control.model == "V4"].set_index(keys)[fields].sort_index(),
        d[d.method == "unchanged"].set_index(keys)[fields].sort_index(),
        atol=1e-7,
        rtol=0,
        check_dtype=False,
    )
    reference = pd.read_csv(V10 / "validation_v10_summary.csv")
    records = []
    comparisons = []
    for period, rows in new.groupby("period"):
        baseline = old[(old.period == period) & (old.scenario == "base")]
        base = rows[rows.scenario == "base"]
        panel = pd.concat([baseline, base], ignore_index=True)
        # Integer cents prevent floating point summation from counting a tie as a win.
        panel["profit"] = np.rint(100 * panel.profit).astype("int64")
        for ref in ("V8", "V10"):
            result = paired(panel, reference=ref).rename(
                columns={"delta_vs_v8": "delta"}
            )
            result[["delta", "low", "high"]] /= 100
            comparisons.append(result.assign(period=period, reference=ref))
        chosen = d[(d.period == period) & d.chosen]
        records.append(
            dict(
                period=period,
                version="V11",
                model="adaptive",
                n=chosen.n.sum(),
                auc=chosen.auc.mean(),
                brier=chosen.brier.mean(),
                mean_abs_gap=(chosen.predicted - chosen.observed).abs().mean(),
                max_score_psi=chosen.score_psi.max(),
                lent=base.funded_amnt.sum(),
                loss=base.loss.sum(),
                chargeoff=base.event.sum() / base.n.sum(),
                **rows.groupby("scenario").scenario_profit.sum().to_dict(),
            )
        )
    results = pd.DataFrame(records)
    summary = pd.concat([reference[results.columns], results]).sort_values(
        "period", kind="stable"
    )
    for key, frame in [
        ("summary", summary),
        ("methods", d),
        ("alternatives", pd.concat(alternatives, ignore_index=True)),
        ("reliability", pd.DataFrame(reliability)),
        ("monthly", new),
        ("paired", pd.concat(comparisons)),
    ]:
        frame.to_csv(ART / f"adaptive_v11_{key}.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    run()
