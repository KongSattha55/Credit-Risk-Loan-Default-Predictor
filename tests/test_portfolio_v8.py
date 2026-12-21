import numpy as np
import pandas as pd
import pytest
from src.portfolio_v8 import allocate, conditional, simulate, tail_premium


def test_whole_loans_skip_oversized_and_preserve_ties():
    amounts = np.array([80, 50, 50, 20])
    chosen = allocate(np.array([4.0, 3.0, 3.0, 1.0]), amounts, 70)
    assert chosen.tolist() == [False, True, False, True]
    assert amounts[chosen].sum() == 70


def test_reject_bad_inputs():
    with pytest.raises(ValueError):
        allocate(np.array([0.4]), np.array([-1]), 50)
    with pytest.raises(ValueError):
        conditional(0.2, -1, 1.0)


def test_factor_direction_and_independence():
    p = np.array([0.1, 0.3, 0.5])
    np.testing.assert_allclose(conditional(p, -3, 0), p)
    assert np.all(conditional(p, -2, 0.15) > conditional(p, 2, 0.15))
    assert np.all(tail_premium(p, np.full(3, 0.5)) > 0)


def test_loss_tail_and_reproducibility():
    df = pd.DataFrame(
        dict(
            pd=[0.1, 0.5],
            weight=[100.0, 50.0],
            a_selected=[True, True],
            b_selected=[False, False],
        )
    )
    independent = simulate(df, ["a", "b"], 0, 1000)
    np.testing.assert_allclose(independent.cvar95, [35.0, 0.0])
    risk = simulate(df, ["a", "b"], 0.15, 1000)
    pd.testing.assert_frame_equal(risk, simulate(df, ["a", "b"], 0.15, 1000))
    assert risk.cvar95[0] > risk.var95[0] > risk.mean_loss[0]
    assert risk.cvar95[1] == 0
