import numpy as np
import pandas as pd
import pytest
from src.loss_v7 import FEATURES, targets, summarize


def test_recovery_is_net_and_bounded():
    d = pd.DataFrame(
        dict(
            funded_amnt=[100] * 4,
            total_rec_prncp=[40, 90, 100, 10],
            recoveries=[20, 15, 0, 1],
            collection_recovery_fee=[3, 1, 0, 2],
        )
    )
    b, r = targets(d)
    assert b.tolist() == [60, 10, 0, 90]
    assert r.tolist() == [17, 10, 0, 0]
    assert ((b - r) >= 0).all()


@pytest.mark.parametrize("amount", [np.nan, 0, -1])
def test_invalid_exposure_rejected(amount):
    d = pd.DataFrame(
        dict(
            funded_amnt=[amount],
            total_rec_prncp=[40],
            recoveries=[20],
            collection_recovery_fee=[3],
        )
    )
    with pytest.raises(ValueError):
        targets(d)


def test_origination_only():
    assert set(FEATURES).isdisjoint(
        {
            "recoveries",
            "total_rec_prncp",
            "issue_d",
            "last_pymnt_d",
            "loan_status",
            "collection_recovery_fee",
            "event",
            "total_rec_int",
            "out_prncp",
        }
    )


def test_loss_gap_reconciles():
    d = pd.DataFrame(
        [
            dict(
                n=2,
                events=1,
                expected=40,
                actual=60,
                predicted_on_defaults=65,
                sse=50,
                abs_error=10,
                conditional_sse=25,
            )
        ]
    )
    r = summarize(d).iloc[0]
    assert r.severity_gap == 5
    assert r.probability_gap == -25
    assert r.bias == r.probability_gap + r.severity_gap
    assert r.rmse == r.mae == r.severity_rmse == 5
