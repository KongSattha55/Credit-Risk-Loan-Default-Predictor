"""Compare V4 with frozen earlier results, pairing months within issue years."""

import json
import numpy as np
import pandas as pd

from src.vintage_benchmark import ROOT


def run():
    folds = json.loads((ROOT / "artifacts/ensemble_v4.json").read_text())["matched"]
    rng = np.random.default_rng(42)
    draws = {
        year: rng.integers(0, 9, (10000, 9))
        for year in sorted({f["year"] for f in folds})
    }
    table = []
    for key in folds[0]["scores"]:
        scores = pd.DataFrame([f["scores"][key] for f in folds])
        row = dict(
            method=key,
            **scores[["auc", "ap", "brier", "log_loss"]].mean().to_dict(),
            loan_weighted_brier=np.average(scores.brier, weights=scores.n),
            gap=(scores.observed - scores.predicted).abs().mean(),
        )
        if key in folds[0]["monthly"][0]["brier"]:
            deltas = []
            for fold in folds:
                months = fold["monthly"]
                ix = draws[fold["year"]]
                weights = np.array([m["n"] for m in months])[ix]
                diff = np.array(
                    [m["brier"][key] - m["brier"]["combined"] for m in months]
                )[ix]
                deltas.append(np.average(diff, axis=1, weights=weights))
            row["low_vs_v3"], row["high_vs_v3"] = np.quantile(
                np.mean(deltas, axis=0), [0.025, 0.975]
            )
        table.append(row)
    summary = pd.DataFrame(table)
    print(summary.to_string(index=False))
    summary.to_csv(ROOT / "artifacts/ensemble_v4_summary.csv", index=False)


if __name__ == "__main__":
    run()
