"""
Inference-time feature engineering — single source of truth.

Previously this logic was duplicated in api/main.py and app/main.py. Any drift
between them (and src/feature_engineering.py) silently produced different
scores for the same input. This module is the canonical row-level transform.

Both the FastAPI service and the Streamlit app import `apply_feature_engineering`.
"""

from __future__ import annotations

import numpy as np

from src.business_risk import assign_risk_band
from src.leakage import ALWAYS_DROP, LEAKAGE_COLS, TARGET

# Log1p columns must stay in sync with src/feature_engineering.LOG_TRANSFORM_COLS.
_LOG_COLS = (
    "annual_inc", "revol_bal", "tot_coll_amt", "delinq_amnt",
    "total_rev_hi_lim", "tot_hi_cred_lim", "total_bal_ex_mort",
    "total_bc_limit", "total_il_high_credit_limit",
)


def _safe_div(a: float, b: float, fill: float = 0.0) -> float:
    """Element-wise division safe against division-by-zero, NaN, inf."""
    try:
        result = a / b
    except ZeroDivisionError:
        return fill
    if result != result or abs(result) == float("inf"):
        return fill
    return result


def _is_missing(value) -> bool:
    return value is None or value != value


def fill_and_cap(raw: dict, maps: dict) -> dict:
    """Fill absent, None or NaN numbers with training medians, then cap outliers."""
    r = {k: v for k, v in raw.items() if not _is_missing(v)}
    for col, median in maps.get("medians", {}).items():
        r.setdefault(col, median)
    for col, cap in maps.get("caps", {}).items():
        if col in r:
            r[col] = min(max(r[col], 0.0), cap)
    return r


def apply_feature_engineering(raw: dict, maps: dict) -> dict:
    """
    Replicate src/feature_engineering.py transforms on a single-row input dict.
    Returns a new dict with engineered features.

    maps: contents of mlruns/artifacts/encoding_maps.json, including the
    training medians and caps used by fill_and_cap.
    Missing keys (e.g. emp_title_log_freq after pruning) are tolerated; the
    corresponding feature is skipped and the model input dict will simply not
    contain it — callers align to `feature_columns` from model metadata.
    """
    r = fill_and_cap(raw, maps)

    # ── Ordinal encodings ─────────────────────────────────────────────────
    r["grade_enc"]               = float(maps["grade"].get(r.get("grade", ""), 4))
    r["sub_grade_enc"]           = float(maps["sub_grade"].get(r.get("sub_grade", ""), 18))
    r["verification_status_enc"] = float(maps["verification_status"].get(r.get("verification_status", ""), 0))
    r["home_ownership_enc"]      = float(maps["home_ownership"].get(r.get("home_ownership", ""), 0))

    # ── Binary flags ──────────────────────────────────────────────────────
    r["term_60"]                 = float(r.get("term", 36) == 60)
    r["initial_list_status_enc"] = float(r.get("initial_list_status", "w") == "w")
    r["application_type_joint"]  = float(r.get("application_type", "Individual") == "Joint App")
    r["disbursement_direct"]     = float(r.get("disbursement_method", "Cash") == "DirectPay")

    # ── Target encodings ──────────────────────────────────────────────────
    if "purpose_rate_enc" in maps:
        r["purpose_rate_enc"] = float(
            maps["purpose_rate_enc"].get(r.get("purpose", ""), maps.get("purpose_rate_enc_fallback", 0.2))
        )
    if "state_default_rate" in maps:
        r["state_default_rate"] = float(
            maps["state_default_rate"].get(r.get("addr_state", ""), maps.get("state_default_rate_fallback", 0.2))
        )
    if "emp_title_log_freq" in maps:
        r["emp_title_log_freq"] = float(
            maps["emp_title_log_freq"].get(r.get("emp_title", ""),
                                            maps.get("emp_title_log_freq_fallback", 0.0))
        )

    # ── Log1p transforms ──────────────────────────────────────────────────
    for col in _LOG_COLS:
        r[f"{col}_log"] = float(np.log1p(max(r.get(col, 0.0), 0.0)))

    # ── Ratio / interaction features ──────────────────────────────────────
    r["loan_to_income"]        = _safe_div(r.get("loan_amnt", 0),      r.get("annual_inc", 1))
    r["installment_to_income"] = _safe_div(r.get("installment", 0),    r.get("annual_inc", 12) / 12)
    r["credit_util_total"]     = _safe_div(r.get("revol_bal", 0),      r.get("tot_hi_cred_lim", 0) + 1)
    bc_used = max(r.get("total_bc_limit", 0) - r.get("bc_open_to_buy", 0), 0)
    r["bc_util_ratio"]         = _safe_div(bc_used,                     r.get("total_bc_limit", 0) + 1)
    r["int_rate_x_term"]       = float(r.get("int_rate", 0) * r.get("term", 36))
    r["fico_dti_score"]        = _safe_div(r.get("fico_range_low", 0), r.get("dti", 0) + 1)
    derogs = r.get("pub_rec", 0) + r.get("collections_12_mths_ex_med", 0)
    r["derog_ratio"]           = _safe_div(derogs,                      r.get("total_acc", 0) + 1)
    r["inq_per_acc"]           = _safe_div(r.get("inq_last_6mths", 0), r.get("open_acc", 0) + 1)
    r["revolving_debt_share"]  = _safe_div(r.get("revol_bal", 0),      r.get("total_bal_ex_mort", 0) + 1)

    return r


def risk_label(prob: float) -> str:
    """Return the canonical business risk band for a single probability."""
    return assign_risk_band(prob)


# Raw inputs behind each engineered feature. Anything not listed is a raw input
# itself, or the log of one.
_FEATURE_INPUTS = {
    "grade_enc": ("grade",),
    "sub_grade_enc": ("sub_grade",),
    "verification_status_enc": ("verification_status",),
    "home_ownership_enc": ("home_ownership",),
    "term_60": ("term",),
    "initial_list_status_enc": ("initial_list_status",),
    "application_type_joint": ("application_type",),
    "disbursement_direct": ("disbursement_method",),
    "purpose_rate_enc": ("purpose",),
    "state_default_rate": ("addr_state",),
    "emp_title_log_freq": ("emp_title",),
    "loan_to_income": ("loan_amnt", "annual_inc"),
    "installment_to_income": ("installment", "annual_inc"),
    "credit_util_total": ("revol_bal", "tot_hi_cred_lim"),
    "bc_util_ratio": ("total_bc_limit", "bc_open_to_buy"),
    "int_rate_x_term": ("int_rate", "term"),
    "fico_dti_score": ("fico_range_low", "dti"),
    "derog_ratio": ("pub_rec", "collections_12_mths_ex_med", "total_acc"),
    "inq_per_acc": ("inq_last_6mths", "open_acc"),
    "revolving_debt_share": ("revol_bal", "total_bal_ex_mort"),
    **{f"{col}_log": (col,) for col in _LOG_COLS},
}


def feature_inputs(feature: str) -> tuple[str, ...]:
    """Raw inputs that a model feature is computed from."""
    return _FEATURE_INPUTS.get(feature, (feature,))


def imputed_fields(raw: dict, features) -> list[str]:
    """Raw inputs this model uses that were missing, so a median or default was used."""
    used = {name for feature in features for name in feature_inputs(feature)}
    return sorted(name for name in used if _is_missing(raw.get(name)))


def filled_features(missing, features) -> set[str]:
    """Model features computed wholly or partly from the missing inputs."""
    missing = set(missing)
    return {f for f in features if missing.intersection(feature_inputs(f))}


PARTIAL_WARNING = (
    "Training medians or default categories were used for missing inputs, and "
    "reasons based on them are left out. The risk tier and referral "
    "can change with complete information. Review the missing fields before use."
)
