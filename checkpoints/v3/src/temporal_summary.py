"""Summarize matched V3 folds. Run python -m src.temporal_summary."""

import json

import numpy as np
import pandas as pd

from src.vintage_benchmark import ROOT


def interval(folds, method):
    """Paired month bootstrap. Match calendar months across terms within year."""
    rng = np.random.default_rng(42)
    draws = {
        y: rng.integers(0, 9, size=(10000, 9))
        for y in sorted({f["year"] for f in folds})
    }
    deltas = []
    for fold in folds:
        rows = fold["monthly"]
        if [r["month"] for r in rows] != list(range(1, 10)):
            raise ValueError("Expected January through September")
        ix = draws[fold["year"]]
        n = np.array([r["n"] for r in rows])[ix]
        diff = np.array([r["brier"][method] - r["brier"]["shallow"] for r in rows])[ix]
        deltas.append(np.average(diff, weights=n, axis=1))
    return np.quantile(np.mean(deltas, axis=0), [0.025, 0.975])


def run():
    folds = json.loads((ROOT / "artifacts/temporal_v3.json").read_text())["matched"]
    table = pd.DataFrame(
        [
            dict(
                method=k,
                gap=abs(v["observed"] - v["predicted"]),
                **{j: v[j] for j in ["auc", "ap", "brier", "log_loss"]},
            )
            for f in folds
            for k, v in f["scores"].items()
        ]
    )
    summary = table.groupby("method").mean()
    summary["delta_brier_vs_shallow"] = summary.brier - summary.loc["shallow", "brier"]
    for method in ["decay", "recalibrate", "combined"]:
        summary.loc[method, ["lower", "upper"]] = interval(folds, method)
    print(summary.to_string())
    summary.to_csv(ROOT / "artifacts/temporal_v3_summary.csv")


if __name__ == "__main__":
    run()
