import pandas as pd
import pytest

from src.maturity import FINAL, masks, mature


def test_terminal_status_only():
    assert len(FINAL) == 4
    assert FINAL["Charged Off"] == 1
    assert FINAL["Fully Paid"] == 0
    assert not set(FINAL).intersection({"Default", "Late (31-120 days)", "Current"})


@pytest.mark.parametrize("term,year", [(36, 2015), (60, 2013)])
def test_maturity_boundary_and_splits(term, year):
    rows = pd.DataFrame({
        "issue_d": pd.to_datetime([f"{y}-{m}-01" for y, m in [
            (year-2, 1), (year-1, 1), (year, 9), (year, 10), (year, 8),
            (year-2, 1), (year-1, 1)]]),
        "term": [term]*5 + [96-term, term],
        "loan_status": ["Fully Paid", "Charged Off", "Charged Off", "Fully Paid",
                        "Current", "Fully Paid", "Late (31-120 days)"],
    })
    assert mature(rows).tolist()[:5] == [True, True, True, False, True]
    train, cal, test = masks(rows, term, "mature")
    assert [list(rows.index[m]) for m in (train, cal, test)] == [[0], [1], [2]]
    for strategy in ("legacy", "strict", "pooled_mature"):
        a, b, c = masks(rows, term, strategy)
        assert c.equals(test)
        assert not (a & b | a & c | b & c).any()
        assert bool(b.iloc[-1]) == (strategy == "legacy")


def test_reject_unknown_term():
    with pytest.raises(ValueError):
        mature(pd.DataFrame({"term": [48], "issue_d": [pd.Timestamp("2010-01-01")]}))
