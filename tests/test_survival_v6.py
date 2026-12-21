import numpy as np
import pandas as pd
import pytest
from src.survival_v6 import advance, person_period, timing
from src.survival_summary import life_table


def test_partial_intervals_and_terminal_exit():
    e = pd.DataFrame(dict(cause=[0, 0, 1, 2, 2], age=[5, 6, 7, 35, 36]))
    risk = person_period(e, pd.Series([36] * 5))
    assert 0 not in risk.index
    assert risk.loc[[1], "label"].tolist() == [0]
    assert risk.loc[[2], "label"].tolist() == [0, 1]
    assert risk.loc[3, "start"].max() == 30
    assert risk.loc[4, "start"].max() == 35


def test_competing_mass():
    p = np.array([[0.6, 0.1, 0.3]])
    remaining, inc = advance(np.ones(1), p)
    np.testing.assert_allclose(remaining, [0.6])
    tail, more = advance(remaining, p, tail=True)
    np.testing.assert_allclose(tail, 0, atol=1e-10)
    np.testing.assert_allclose(inc + more, [[0.25, 0.75]])


def test_censored_life_table():
    e = pd.DataFrame(dict(age=[1, 1, 2, 3], cause=[1, 0, 2, 1]))
    result = life_table(e)
    assert result.at_risk.tolist() == [4, 4, 2, 1]
    assert result.paid.iloc[-1] == pytest.approx(0.375)
    np.testing.assert_allclose(result.survival + result.paid + result.cessation, 1)


def test_payment_dates_are_proxies():
    d = pd.DataFrame(
        dict(
            issue_d=pd.to_datetime(["2010-12-01"] * 4),
            last_pymnt_d=pd.to_datetime(["2011-01-01"] * 3 + [None]),
            loan_status=["Fully Paid", "Charged Off", "Current", "Charged Off"],
            total_rec_prncp=[100, 20, 15, 0],
        )
    )
    e = timing(d)
    assert e.age.tolist() == [1, 2, 1, 1]
    assert e.cause.tolist() == [2, 1, 0, 1]
    d.loc[3, "total_rec_prncp"] = 1
    with pytest.raises(ValueError):
        timing(d)
