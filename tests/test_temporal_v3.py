import numpy as np
import pandas as pd
import pytest

from src.temporal_v3 import calibrate, decay


@pytest.mark.parametrize("months", [6, 12])
def test_half_life_and_scale(months):
    last = pd.Timestamp("2014-02-01")
    dates = pd.Series([last, last - pd.DateOffset(months=months), last])
    weights = decay(dates, months)
    assert weights.mean() == pytest.approx(1)
    assert weights[0] == weights[2] == 2 * weights[1]


def test_undated_loans_rejected():
    with pytest.raises(ValueError):
        decay(pd.Series([pd.NaT]), 6)


def test_recent_outcomes_change_probability():
    scores = np.full(4, 0.25)
    y = np.array([0, 0, 1, 1])
    dates = pd.Series(pd.to_datetime(["2010-01-01"] * 2 + ["2010-07-01"] * 2))
    p = calibrate(scores, scores, y, decay(dates, 6))
    assert np.allclose(p, 2 / 3, atol=0.001)
    assert np.allclose(calibrate(scores, scores, y), 0.5)
