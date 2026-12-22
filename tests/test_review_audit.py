import json

import pandas as pd
import pytest

from src.review_audit import groups, later
from src.serving import PROJECT_ROOT, load_bundle


def test_paid_referral_uses_only_repaid_denominator():
    frame = pd.DataFrame(
        dict(
            group=["a", "a", "a", "b"],
            default=[0, 0, 1, 1],
            refer=[False, True, True, True],
            score=[0.1, 0.2, 0.3, 0.4],
        )
    )
    a, b = groups(frame, "group")
    assert a["referral"] == pytest.approx(2 / 3)
    assert a["paid_referral"] == 0.5
    assert b["paid_referral"] is None


def test_later_cohorts_are_term_specific():
    dates = pd.Series(
        pd.to_datetime(["2015-09-01", "2015-10-01", "2013-12-01", "2015-10-01"])
    )
    assert later(dates, pd.Series([36, 36, 60, 60])).tolist() == [
        False,
        True,
        True,
        False,
    ]


def test_published_review_is_paired_and_matches_served_model():
    audit = json.loads((PROJECT_ROOT / "artifacts/review_audit.json").read_text())
    bundle = load_bundle()
    assert audit["model_sha256"] == bundle["model_sha256"]
    assert audit["thresholds"] == bundle["thresholds"]
    for dimension in ("income", "state", "term"):

        def counts(model):
            return [
                (row["group"], row["loans"], row["paid"])
                for row in audit["referrals"][model][dimension]
            ]

        assert counts("served") == counts("without_state")
