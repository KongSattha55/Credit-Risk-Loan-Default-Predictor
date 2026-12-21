import numpy as np
import pandas as pd

from src.macro_data import align
from src.macro_v9 import VERSIONS, allocate_months, shock, sensitivity


def test_lagged_inputs_exclude_recent_data():
    dates = pd.date_range("2005-01-01", "2014-01-01", freq="MS")
    d = pd.DataFrame(
        dict(
            UNRATE=5.0,
            CPIAUCSL=150.0,
            FEDFUNDS=2.0,
            GDPC1=np.where(dates.month % 3 == 1, 100.0, np.nan),
        ),
        index=dates,
    )
    d.loc["2013-12-01", "UNRATE"] = 8
    d.loc["2013-10-01", "GDPC1"] = 120
    d.loc["2013-11-01", "CPIAUCSL"] = 165
    row = align(d).iloc[-1]
    np.testing.assert_allclose(
        [row.unemployment, row.growth, row.inflation], [5, 0, 10]
    )


def test_shift_preserves_baseline_and_bounds():
    p = np.array([0.05, 0.3])
    coeff = np.array([[0.03, 0.04, -0.01], [0.01, 0.01, -0.02]])
    base = shock(p, p, [0, 0, 0], coeff)
    stress = shock(p, p, [3, 1, -4], coeff)
    for a, b in zip(base, stress):
        np.testing.assert_allclose(a, p)
        assert np.all((p < b) & (b < 1))


def test_each_month_keeps_own_budget():
    t = pd.DataFrame(dict(issue_d=[1, 1, 2, 2], funded_amnt=[10, 10, 20, 20]))
    scores = {v: np.array([5, 4, 1, 2]) for v in VERSIONS}
    for mask in allocate_months(t, scores).values():
        assert mask.tolist() == [True, False, False, True]


def test_sensitivity_ignores_later_panel():
    months = pd.date_range("2010-01-01", periods=7, freq="MS")
    d = pd.DataFrame(dict(issue_d=months[:6], term=36, grade="A"))
    panel = pd.DataFrame(
        dict(unemployment=range(7), inflation=2, growth=1), index=months
    )
    y = np.array([0, 1, 0, 0, 1, 1])
    c, n = sensitivity(d, y, np.ones(6), panel)
    panel.iloc[-1] = 100
    assert n == 6
    np.testing.assert_allclose(c, sensitivity(d, y, np.ones(6), panel)[0])
