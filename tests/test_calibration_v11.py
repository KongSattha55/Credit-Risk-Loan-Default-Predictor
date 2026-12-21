import numpy as np
import pandas as pd
import pytest
from src.calibration_v11 import candidates, select


def history():
    return pd.DataFrame(
        dict(
            issue_d=pd.date_range("2012-01-01", periods=12, freq="MS").repeat(10),
            term=36,
            test=False,
            V4=0.1,
            event=np.tile([1] + [0] * 9, 12),
        )
    )


def test_methods_preserve_order_and_endpoints():
    x = history()
    x["V4"] = np.linspace(0.05, 0.55, len(x))
    for p in candidates(x, np.linspace(0, 1, 51)).values():
        assert np.all(np.diff(p) >= -1e-12)
        assert np.all((p > 0) & (p < 1))


def test_drift_trigger_and_shrinkage():
    d = history()
    assert candidates(d, [0.1])["drift"][0] == pytest.approx(0.1)
    d.loc[d.issue_d.dt.month > 9, "event"] = 1
    result = candidates(d, [0.1])
    assert 0.1 < result["drift"][0] < result["rolling"][0]


@pytest.mark.parametrize(
    "col,value", [("test", True), ("issue_d", pd.Timestamp("2013-02-01")), ("term", 60)]
)
def test_reject_wrong_history(col, value):
    d = history()
    d.loc[0, col] = value
    with pytest.raises(ValueError):
        select(d, 36, 2013)


def test_selection_is_order_invariant():
    d = history()
    name, results = select(d, 36, 2013)
    assert len(results) == 7
    assert results[name] == min(results.values())
    assert select(d.sample(frac=1, random_state=1), 36, 2013)[1] == pytest.approx(
        results
    )
