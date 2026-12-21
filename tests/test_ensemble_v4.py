import numpy as np
from src.ensemble_v4 import ensembles


def test_ensemble_holdout_and_averaging():
    a = np.linspace(0.05, 0.95, 20)
    raw = dict(combined=a, catboost=a**2, linear=np.sqrt(a))
    labels = (a > 0.5).astype(int)

    def score(n):
        return ensembles(
            raw, {k: v[:n] for k, v in raw.items()}, labels, np.ones(len(a))
        )

    p, coef = score(5)
    q, other = score(12)
    assert coef == other
    assert set(coef) == set(raw)
    np.testing.assert_allclose(p["tree_blend"], (p["combined"] + p["catboost"]) / 2)
    np.testing.assert_allclose(p["mean3"], np.mean([p[k] for k in raw], axis=0))
    for k, v in p.items():
        assert np.all((v >= 0) & (v <= 1))
        np.testing.assert_allclose(v, q[k][:5])


def test_stack_uses_temporal_weights():
    raw = {k: np.full(4, 0.3) for k in ("combined", "catboost", "linear")}
    p, _ = ensembles(raw, raw, [0, 0, 1, 1], np.array([1, 1, 2, 2]))
    np.testing.assert_allclose(p["stack"], 2 / 3, atol=0.001)
