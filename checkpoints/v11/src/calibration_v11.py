"""Select term-level recalibration by rolling prior-year Brier score."""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

EPS = 1e-6


def candidates(history, scores):
    """Only historical labels are accepted. New scores need no dates or targets."""
    p = np.clip(history.V4.to_numpy(), EPS, 1 - EPS)
    y = history.event.to_numpy(dtype=float)
    q = np.clip(np.asarray(scores, dtype=float), EPS, 1 - EPS)
    if (
        not len(p)
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
        or set(y) != {0.0, 1.0}
    ):
        raise ValueError("Require finite scores and both historical outcomes")
    month = history.issue_d.dt.month.to_numpy()
    x = logit(p)
    new = logit(q)
    recent = month > month.max() - 3

    def offset(mask, precision):
        # Posterior mode with normal prior on log-odds intercept.
        return brentq(
            lambda a: (expit(x[mask] + a) - y[mask]).sum() + precision * a, -30, 30
        )

    shift = offset(recent, 16.0)
    z = (y[recent] - p[recent]).sum() / np.sqrt((p[recent] * (1 - p[recent])).sum())

    def monotone(beta):
        def design(v):
            a = [np.log(v), -np.log1p(-v)] if beta else [logit(v)]
            return np.column_stack([*a, np.ones(len(v))])

        X = design(p)
        init = np.r_[np.ones(X.shape[1] - 1), 0.0]

        def objective(b):
            pred = X @ b
            return (np.logaddexp(0, pred) - y * pred).sum() + 0.5 * (
                (b - init) ** 2
            ).sum(), X.T @ (expit(pred) - y) + b - init

        fit = minimize(
            objective,
            init,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * (len(init) - 1) + [(None, None)],
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        return expit(design(q) @ fit.x)

    out = dict(
        unchanged=q,
        term_logit=monotone(False),
        beta=monotone(True),
        isotonic=IsotonicRegression(out_of_bounds="clip").fit(p, y).predict(q),
        rolling=expit(new + offset(recent, 0.01)),
        bayes=expit(new + offset(np.ones(len(p), dtype=bool), 16.0)),
        drift=expit(new + shift) if abs(z) > 1.96 else q,
    )
    return {name: np.clip(values, EPS, 1 - EPS) for name, values in out.items()}


def select(history, term, year):
    if (
        not history.term.eq(term).all()
        or not history.issue_d.dt.year.eq(year - 1).all()
        or history.test.any()
        or history.issue_d.dt.month.nunique() != 12
    ):
        raise ValueError("Need a single prior year and term without test outcomes")
    month = history.issue_d.dt.month
    errors = {}
    for start in (4, 7, 10):
        valid = history[month.between(start, start + 2)]
        pred = candidates(history[month < start], valid.V4)
        for k, p in pred.items():
            errors.setdefault(k, []).append(
                float(np.mean((valid.event.to_numpy() - p) ** 2))
            )
    scores = {k: float(np.mean(v)) for k, v in errors.items()}
    return min(scores, key=scores.get), scores
