import numpy as np
import pandas as pd
import pytest

from src.vintage_benchmark import calibration_inputs, split, verify


def test_windows_exclude_unresolved_and_immature():
    df = pd.DataFrame(
        {
            "issue_d": pd.to_datetime(
                [
                    "2012-01-01",
                    "2014-01-01",
                    "2014-01-01",
                    "2015-09-01",
                    "2015-10-01",
                    "2015-08-01",
                ]
            ),
            "term": [60, 36, 60, 36, 36, 36],
            "loan_status": ["Fully Paid"] * 5 + ["Current"],
        }
    )
    assert [list(df.index[m]) for m in split(df, 36, 2015)] == [[0], [1], [3]]


def test_beta_endpoints():
    x = calibration_inputs(np.array([0.0, 0.5, 1.0]), True)
    assert x.shape == (3, 2)
    assert np.isfinite(x).all()


def test_checkpoint_detects_changes(tmp_path):
    (tmp_path / "SHA256SUMS").write_text("wrong  sample\n")
    (tmp_path / "sample").write_text("changed")
    with pytest.raises(ValueError, match="Checkpoint changed"):
        verify(tmp_path)
