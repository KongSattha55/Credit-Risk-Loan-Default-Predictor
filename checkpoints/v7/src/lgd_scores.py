"""Recover V6 probabilities for paired loan-level expected loss evaluation."""

import json
import numpy as np
import pandas as pd
from src.survival_v6 import (
    CACHE,
    KEYS,
    LOCAL,
    ROOT,
    V1,
    dates,
    evaluate,
    metrics,
    timing,
    verify,
)

SCORES = CACHE.parent / "v7_scores.parquet"


def run():
    for i in range(1, 7):
        verify(ROOT / "checkpoints" / f"v{i}")
    book = pd.read_parquet(LOCAL)
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    ).reset_index(drop=True)
    d = dates()
    d = d[d.issue_d.dt.year < 2016].reset_index(drop=True)
    pd.testing.assert_frame_equal(data[KEYS], d[KEYS], check_dtype=False)
    events = timing(d)
    cols = json.loads((V1 / "models/serving_bundle.json").read_text())[
        "feature_columns"
    ]

    def history(name):
        r = json.loads((ROOT / "checkpoints" / name).read_text())
        return r["matched"] + [r["earlier_check"]]

    v6 = history("v6/artifacts/survival_v6.json")
    v4 = history("v4/artifacts/ensemble_v4.json")
    for f, g in zip(v6, v4, strict=True):
        term, year = f["term"], f["year"]
        mask = (book.term == term) & (book.year == year)
        book.loc[mask, "V6"] = evaluate(
            data, events, book, cols, term, year, return_scores=True
        )
        test = book[mask & book.test]
        for col, k in zip(
            ["V1", "V2", "V3", "V4", "V6"], ["v1", "blend", "combined", "stack", None]
        ):
            expected = g["scores"][k] if k else f["scores"]
            for key, val in metrics(test.event, test[col].to_numpy()).items():
                if not np.isclose(val, expected[key], atol=1e-7, rtol=0):
                    raise ValueError(f"Score mismatch {term} {year} {col} {key}")
    book.to_parquet(SCORES, index=False)


if __name__ == "__main__":
    run()
