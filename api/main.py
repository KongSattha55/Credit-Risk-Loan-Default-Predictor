"""
FastAPI inference service for the LendingClub Loan Default Predictor.

Loads the calibrated sigmoid LightGBM model for production probability output.
Applies feature engineering transforms at inference time using
encoding maps from models/serving_bundle.json, which also supplies the
threshold and metrics of that same model.

Run:
    uvicorn api.main:app --reload
    # Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))  # allow `from src.xxx import`

from src.explain_utils import score_reasons
from src.inference_fe import (
    PARTIAL_WARNING, apply_feature_engineering, filled_features, imputed_fields, risk_label,
)
from src.serving import MODEL_PATH, cutoff_for, load_bundle, load_served_model, served_booster


# ══════════════════════════════════════════════════════════════════════════
# Model / metadata loading (cached — loaded once at startup)
# ══════════════════════════════════════════════════════════════════════════

@lru_cache(maxsize=1)
def load_model():
    return load_served_model()


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    """Features, threshold, metrics and run ID of the served model."""
    return load_bundle()


def load_encoding_maps() -> dict:
    return load_metadata()["encoding_maps"]


# ══════════════════════════════════════════════════════════════════════════
# Request / Response schemas
# ══════════════════════════════════════════════════════════════════════════

# The categories the model was trained on. Anything else is rejected with a 422
# instead of being silently scored with a fallback value.
HomeOwnership = Literal["MORTGAGE", "RENT", "OWN", "OTHER", "NONE", "ANY"]
VerificationStatus = Literal["Not Verified", "Source Verified", "Verified"]
Purpose = Literal[
    "debt_consolidation", "credit_card", "home_improvement", "other",
    "major_purchase", "small_business", "medical", "car", "moving",
    "vacation", "house", "wedding", "renewable_energy", "educational",
]
State = Literal[
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI", "IA",
    "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS",
    "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
]


class LoanApplication(BaseModel):
    """Raw loan application fields available at origination time."""

    model_config = ConfigDict(allow_inf_nan=False)

    # Core loan terms
    loan_amnt:   float = Field(..., gt=0,        description="Requested loan amount ($)")
    term:        Literal[36, 60] = Field(...,      description="Loan term in months (36 or 60)")
    int_rate:    float = Field(..., gt=0,         description="Interest rate (%)")
    installment: float = Field(..., gt=0,         description="Monthly payment ($)")

    # Borrower grade / sub-grade (strings — encoded internally)
    grade:     Literal["A", "B", "C", "D", "E", "F", "G"] = Field(..., description="LendingClub grade (A–G)")
    sub_grade: str = Field(..., pattern=r"^[A-G][1-5]$", description="LendingClub sub-grade (A1–G5)")

    # Borrower profile
    emp_length:          float | None = Field(None,  ge=0, le=10, description="Employment length (years)")
    home_ownership:      HomeOwnership = Field(...,       description="RENT / OWN / MORTGAGE / OTHER / NONE / ANY")
    annual_inc:          float = Field(...,  gt=0,        description="Annual income ($)")
    verification_status: VerificationStatus = Field(...,              description="Income verification status")
    purpose:             Purpose = Field(...,              description="Loan purpose (e.g. debt_consolidation)")
    addr_state:          State = Field(...,              description="Borrower state (2-letter code)")
    emp_title:           str   = Field("",                description="Job title (optional)")

    # Credit metrics
    dti:              float = Field(...,  ge=0,          description="Debt-to-income ratio (%)")
    fico_range_low:   float = Field(...,  ge=300, le=850, description="FICO score (low end of range)")
    delinq_2yrs:      float | None = Field(None, ge=0)
    inq_last_6mths:   float | None = Field(None, ge=0)
    open_acc:         float | None = Field(None, ge=0)
    pub_rec:          float | None = Field(None, ge=0)
    revol_bal:        float | None = Field(None, ge=0)
    revol_util:       float | None = Field(None, ge=0, le=100)
    total_acc:        float | None = Field(None, ge=0)

    # Loan metadata
    initial_list_status: Literal["w", "f"] = Field("w",         description="w or f")
    application_type:    Literal["Individual", "Joint App"] = Field("Individual",  description="Individual or Joint App")
    disbursement_method: Literal["Cash", "DirectPay"] = Field("Cash",        description="Cash or DirectPay")
    cr_history_months:   float | None = Field(None, ge=0)

    # Optional bureau fields — left out means unknown, filled with the training median
    collections_12_mths_ex_med: float | None = Field(None, ge=0)
    acc_now_delinq:              float | None = Field(None, ge=0)
    tot_coll_amt:                float | None = Field(None, ge=0)
    tot_cur_bal:                 float | None = Field(None, ge=0)
    open_acc_6m:                 float | None = Field(None, ge=0)
    open_act_il:                 float | None = Field(None, ge=0)
    open_il_12m:                 float | None = Field(None, ge=0)
    open_il_24m:                 float | None = Field(None, ge=0)
    mths_since_rcnt_il:          float | None = Field(None, ge=0)
    total_bal_il:                float | None = Field(None, ge=0)
    il_util:                     float | None = Field(None, ge=0)
    open_rv_12m:                 float | None = Field(None, ge=0)
    open_rv_24m:                 float | None = Field(None, ge=0)
    max_bal_bc:                  float | None = Field(None, ge=0)
    all_util:                    float | None = Field(None, ge=0)
    total_rev_hi_lim:            float | None = Field(None, ge=0)
    inq_fi:                      float | None = Field(None, ge=0)
    total_cu_tl:                 float | None = Field(None, ge=0)
    inq_last_12m:                float | None = Field(None, ge=0)
    acc_open_past_24mths:        float | None = Field(None, ge=0)
    avg_cur_bal:                 float | None = Field(None, ge=0)
    bc_open_to_buy:              float | None = Field(None, ge=0)
    bc_util:                     float | None = Field(None, ge=0)
    chargeoff_within_12_mths:    float | None = Field(None, ge=0)
    delinq_amnt:                 float | None = Field(None, ge=0)
    mo_sin_old_il_acct:          float | None = Field(None, ge=0)
    mo_sin_old_rev_tl_op:        float | None = Field(None, ge=0)
    mo_sin_rcnt_rev_tl_op:       float | None = Field(None, ge=0)
    mo_sin_rcnt_tl:              float | None = Field(None, ge=0)
    mort_acc:                    float | None = Field(None, ge=0)
    mths_since_recent_bc:        float | None = Field(None, ge=0)
    mths_since_recent_inq:       float | None = Field(None, ge=0)
    num_accts_ever_120_pd:       float | None = Field(None, ge=0)
    num_actv_bc_tl:              float | None = Field(None, ge=0)
    num_actv_rev_tl:             float | None = Field(None, ge=0)
    num_bc_sats:                 float | None = Field(None, ge=0)
    num_bc_tl:                   float | None = Field(None, ge=0)
    num_il_tl:                   float | None = Field(None, ge=0)
    num_op_rev_tl:               float | None = Field(None, ge=0)
    num_rev_accts:               float | None = Field(None, ge=0)
    num_rev_tl_bal_gt_0:         float | None = Field(None, ge=0)
    num_sats:                    float | None = Field(None, ge=0)
    num_tl_120dpd_2m:            float | None = Field(None, ge=0)
    num_tl_30dpd:                float | None = Field(None, ge=0)
    num_tl_90g_dpd_24m:          float | None = Field(None, ge=0)
    num_tl_op_past_12m:          float | None = Field(None, ge=0)
    pct_tl_nvr_dlq:              float | None = Field(None, ge=0, le=100)
    percent_bc_gt_75:            float | None = Field(None, ge=0, le=100)
    pub_rec_bankruptcies:        float | None = Field(None, ge=0)
    tax_liens:                   float | None = Field(None, ge=0)
    tot_hi_cred_lim:             float | None = Field(None, ge=0)
    total_bal_ex_mort:           float | None = Field(None, ge=0)
    total_bc_limit:              float | None = Field(None, ge=0)
    total_il_high_credit_limit:  float | None = Field(None, ge=0)

    @model_validator(mode="after")
    def sub_grade_belongs_to_grade(self):
        if self.sub_grade[0] != self.grade:
            raise ValueError(f"sub_grade {self.sub_grade} does not belong to grade {self.grade}")
        return self


class ScoreReason(BaseModel):
    feature: str
    label: str
    direction: Literal["higher", "lower"]
    contribution: float = Field(description="Signed TreeSHAP value on the raw LightGBM score scale")


class PredictionResponse(BaseModel):
    reasons: list[ScoreReason] = Field(description=(
        "Largest effects on the score relative to the model baseline, from supplied inputs only. "
        "Referred loans list risk-raising reasons only."))
    imputed_fields: list[str] = Field(description="Missing inputs filled with a training median or default category")
    warning: str | None
    default_probability: float = Field(..., description="Predicted probability of default (0–1)")
    prediction:          int   = Field(..., description="1 = at or above the cutoff (refer), 0 = within it")
    threshold:           float = Field(..., description="Cutoff for this loan's term")
    risk_label:          str   = Field(..., description="Low / Medium / High / Very High")
    model_version:       str   = Field(..., description="MLflow run ID of the serving model")


def _build_model_input(application: LoanApplication, feature_columns: list[str]) -> pd.DataFrame:
    """Convert a raw LoanApplication into a model-ready single-row DataFrame."""
    maps    = load_encoding_maps()
    raw_row = application.model_dump()
    eng_row = apply_feature_engineering(raw_row, maps)

    # Build DataFrame with exactly the columns the model expects
    df = pd.DataFrame([{col: eng_row[col] for col in feature_columns}])
    return df.astype("float32")


# ══════════════════════════════════════════════════════════════════════════
# App
# ══════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Loan Default Predictor",
    description="Predicts the probability that a LendingClub loan will default.",
    version="3.0.0",
)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request, exc: RequestValidationError) -> JSONResponse:
    """Standard 422 body without the rejected value: NaN cannot be written as JSON."""
    errors = [{k: v for k, v in error.items() if k != "input"} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


@app.get("/health")
def health():
    """Health check — verifies model and encoding maps are loaded."""
    try:
        meta = load_metadata()
        load_model()           # raises if missing or unreadable
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "status":       "ok",
        "model_type":   meta.get("model_type"),
        "probability_model": meta.get("probability_model"),
        "test_roc_auc": meta.get("test_roc_auc"),
        "n_features":   len(meta.get("feature_columns", [])),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication):
    """
    Predict default probability for a loan application.

    Supply the raw loan application fields (grade as 'A'–'G', etc.).
    Feature engineering (encoding, log transforms, ratios) is applied
    internally before the model scores the application.
    """
    try:
        model    = load_model()
        meta     = load_metadata()
    except RuntimeError as exc:
        # Missing model / metadata / encoding maps — operator-visible, safe to surface.
        raise HTTPException(status_code=503, detail=str(exc))

    features = meta["feature_columns"]
    thresh   = cutoff_for(meta, application.term)

    try:
        df   = _build_model_input(application, features)
        prob = float(model.predict_proba(df)[0, 1])
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid input: {exc}")

    pred = int(prob >= thresh)
    missing = imputed_fields(application.model_dump(exclude_unset=True), features)
    return PredictionResponse(
        reasons=next(score_reasons(served_booster(model), df, [pred], [filled_features(missing, features)])),
        imputed_fields=missing,
        warning=PARTIAL_WARNING if missing else None,
        default_probability=round(prob, 6),
        prediction=pred,
        threshold=thresh,
        risk_label=risk_label(prob),
        model_version=meta["mlflow_run_id"],
    )


@app.get("/model-info")
def model_info():
    """Return model metadata and performance metrics."""
    try:
        meta = load_metadata()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "model_type":    meta.get("model_type"),
        "probability_model": meta.get("probability_model"),
        "model_path":    str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "mlflow_run_id": meta.get("mlflow_run_id"),
        "thresholds":    meta.get("thresholds"),
        "threshold_strategy": meta.get("threshold_strategy"),
        "n_features":    len(meta.get("feature_columns", [])),
        "metrics": {
            "val_roc_auc":        meta.get("val_roc_auc"),
            "val_avg_precision":  meta.get("val_avg_precision"),
            "test_roc_auc":       meta.get("test_roc_auc"),
            "test_avg_precision": meta.get("test_avg_precision"),
            "test_f1":            meta.get("test_f1"),
            "test_precision":     meta.get("test_precision"),
            "test_recall":        meta.get("test_recall"),
            "test_brier":         meta.get("test_brier"),
        },
    }
