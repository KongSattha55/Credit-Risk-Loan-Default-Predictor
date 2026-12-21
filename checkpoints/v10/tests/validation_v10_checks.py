import numpy as np
import pandas as pd
import pytest

from src.validation_scores import extension
from src.validation_v10 import blend, paired, psi


def test_extension_limits():
    d = pd.DataFrame(
        dict(
            issue_d=pd.to_datetime(
                ["2015-09-01", "2015-10-01", "2015-11-01", "2015-12-01"]
            ),
            term=[36, 36, 60, 36],
            loan_status=["Fully Paid", "Charged Off", "Fully Paid", "Current"],
        )
    )
    assert extension(d, 36, 2015).tolist() == [False, True, False, False]
    with pytest.raises(ValueError):
        extension(d, 36, 2014)


def test_psi_handles_discrete_and_missing():
    ref = np.array([1.0, 1.0, 1.0, np.nan])
    assert psi(ref, ref) == 0
    assert psi(ref, np.array([2.0, 2.0, 2.0, np.nan])) > 0
    assert psi(ref, np.ones(4)) > 0


def test_month_pairing_and_exact_flip():
    df = pd.DataFrame(
        dict(
            issue_d=pd.to_datetime(["2013-01-01"] * 4 + ["2013-02-01"] * 2),
            version=["V8", "V10"] * 3,
            profit=[5, 7, 1, 0, 4, 5],
        )
    )
    out = paired(df, draws=100).set_index("version")
    assert out.loc["V10", "months_won"] == 2
    assert out.loc["V10", "delta_vs_v8"] == 2
    assert out.loc["V10", "p_signflip"] == 0.5
    assert out.loc["V10", "p_holm"] == 0.5
    assert out.loc["V8", "low"] == out.loc["V8", "high"] == 0


def test_fixed_challenger():
    np.testing.assert_allclose(
        blend(np.array([0.3, 0.4]), np.array([0.5, 0.2])), [0.4, 0.3]
    )
