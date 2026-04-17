"""
predictor.py — Inference pipeline (upgraded).

Changes vs previous version:
  - Multi-window sequences (30/60/120) fed into embedder
  - Fused vector normalised with fused_scaler before LightGBM
  - Risk score from dedicated LightGBM classifier (spec §6)
  - Wick reconstruction (spec §4):
      High = max(Open, Close) + upper_wick_adj
      Low  = min(Open, Close) - lower_wick_adj
      where wick adjustments are derived from the predicted ATR
  - log-range inverse: range = exp(pred_log_range) - epsilon
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_loader import load_ohlcv
from src.feature_engineering import (
    FEATURE_COLS,
    TARGET_COLS,
    build_features,
    calendar_features_for_date,
)
from src.market_calendar import is_market_open
from src.sequence_builder import MAX_SEQ, build_inference_sequence
from src.trainer import load_artifacts
from src.utils import get_logger

log = get_logger(__name__)

CALENDAR_COLS = ["day_of_week", "week_of_year", "month", "day_of_year"]

# Risk label thresholds (spec §6)
_RISK_THRESHOLDS = [
    (0.25, "LOW"),
    (0.55, "MODERATE"),
    (0.80, "HIGH"),
    (1.01, "EXTREME"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def predict(ticker: str, target_date: date) -> dict[str, Any]:
    """
    Unified prediction. Returns one of three shapes:
      market_closed → {"market_closed": True, "reason": ..., "date": ...}
      future        → {"market_closed": False, "mode": "future", OHLC, risk, ...}
      backtest      → future + actual OHLC + error metrics
    """
    is_open, reason = is_market_open(target_date)
    if not is_open:
        return {"market_closed": True, "reason": reason, "date": target_date}

    mode = "future" if target_date >= date.today() else "backtest"

    artifacts    = load_artifacts(ticker)
    embedder     = artifacts["embedder"]
    lgbm_models  = artifacts["lgbm_models"]
    risk_model   = artifacts["risk_model"]
    feat_scaler  = artifacts["feat_scaler"]
    fused_scaler = artifacts["fused_scaler"]
    tgt_scalers  = artifacts["tgt_scalers"]

    df_raw    = load_ohlcv(ticker, use_cache=True)
    df        = build_features(df_raw)
    future_ts = pd.Timestamp(target_date)

    df_past = df[df.index < future_ts]
    if len(df_past) < MAX_SEQ:
        raise ValueError(
            f"Need ≥{MAX_SEQ} rows before {target_date}, have {len(df_past)}."
        )

    # ── Multi-window sequences ────────────────────────────────────────────────
    X_seq, X_flat = build_inference_sequence(df_past.iloc[-MAX_SEQ:], feat_scaler)

    # Override calendar features with target date's values
    cal         = calendar_features_for_date(future_ts)
    cal_indices = [FEATURE_COLS.index(c) for c in CALENDAR_COLS]
    X_flat_adj  = X_flat.copy()
    for name, idx in zip(CALENDAR_COLS, cal_indices):
        X_flat_adj[0, idx] = float(cal[name])

    # ── Deep embedding ─────────────────────────────────────────────────────────
    embedding = embedder.predict(X_seq, verbose=0)     # (1, emb_dim)
    X_fused_raw  = np.hstack([embedding, X_flat_adj])  # (1, emb_dim + n_feat)
    X_fused_norm = fused_scaler.transform(X_fused_raw) # normalised (spec §2)

    # ── Predict OHLC components ───────────────────────────────────────────────
    pred_scaled = {t: float(m.predict(X_fused_norm)[0]) for t, m in lgbm_models.items()}

    open_pred     = _inv(tgt_scalers, "target_open",      pred_scaled["target_open"])
    log_range_raw = _inv(tgt_scalers, "target_log_range", pred_scaled["target_log_range"])
    range_pred    = max(float(np.exp(log_range_raw)) - 1e-6, 0.0)
    closepos_pred = float(np.clip(
        _inv(tgt_scalers, "target_closepos", pred_scaled["target_closepos"]), 0.0, 1.0
    ))

    # ── Wick-aware OHLC reconstruction (spec §4) ──────────────────────────────
    open_pred, high_pred, low_pred, close_pred = _reconstruct_ohlc(
        open_pred, range_pred, closepos_pred, df_past
    )

    prev_close = float(df_past["Close"].iloc[-1])
    pct_change = (close_pred - prev_close) / prev_close * 100.0

    # ── Risk score from dedicated LightGBM classifier (spec §6) ───────────────
    risk_score, risk_label = _score_risk(risk_model, X_fused_norm, df_past)

    result: dict[str, Any] = {
        "market_closed": False,
        "mode"         : mode,
        "date"         : target_date,
        "Open"         : round(open_pred,  2),
        "High"         : round(high_pred,  2),
        "Low"          : round(low_pred,   2),
        "Close"        : round(close_pred, 2),
        "prev_close"   : round(prev_close, 2),
        "pct_change"   : round(pct_change, 4),
        "range"        : round(range_pred, 2),
        "risk_score"   : round(risk_score, 3),
        "risk_label"   : risk_label,
    }

    if mode == "backtest":
        result = _attach_actuals(result, df_raw, future_ts)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Wick-aware OHLC reconstruction  (spec §4)
# ─────────────────────────────────────────────────────────────────────────────

def _reconstruct_ohlc(
    open_pred: float,
    range_pred: float,
    closepos_pred: float,
    df_past: pd.DataFrame,
) -> tuple[float, float, float, float]:
    """
    Spec §4:
      Close = Low + Range × close_position
      High  = max(Open, Close) + upper_wick_adj
      Low   = min(Open, Close) - lower_wick_adj

    Wick adjustments are estimated from the most recent ATR:
      upper_wick_adj = avg_upper_shadow_ratio × range_pred
      lower_wick_adj = avg_lower_shadow_ratio × range_pred

    This produces realistic candles instead of symmetric ones.
    """
    # Compute historical wick ratios from last 20 days
    hist  = df_past.iloc[-20:]
    rng_h = (hist["High"] - hist["Low"]).replace(0, np.nan)
    body_hi = hist[["Open", "Close"]].max(axis=1)
    body_lo = hist[["Open", "Close"]].min(axis=1)
    upper_ratios = ((hist["High"] - body_hi) / rng_h).clip(0, 0.5)
    lower_ratios = ((body_lo - hist["Low"])  / rng_h).clip(0, 0.5)

    upper_wick_adj = float(upper_ratios.median()) * range_pred
    lower_wick_adj = float(lower_ratios.median()) * range_pred

    # Base reconstruction
    low_base   = open_pred - range_pred / 2.0
    high_base  = open_pred + range_pred / 2.0
    close_pred = low_base + range_pred * closepos_pred

    # Apply wick adjustments (spec §4)
    body_top = max(open_pred, close_pred)
    body_bot = min(open_pred, close_pred)
    high_pred = body_top + upper_wick_adj
    low_pred  = body_bot - lower_wick_adj

    # Hard constraints (spec §4): High ≥ Open,Close  /  Low ≤ Open,Close
    high_pred = max(high_pred, open_pred, close_pred)
    low_pred  = min(low_pred,  open_pred, close_pred)

    return open_pred, high_pred, low_pred, close_pred


# ─────────────────────────────────────────────────────────────────────────────
# Risk scoring  (spec §6)
# ─────────────────────────────────────────────────────────────────────────────

def _score_risk(
    risk_model, X_fused_norm: np.ndarray, df_past: pd.DataFrame
) -> tuple[float, str]:
    """
    Use the dedicated LightGBM risk classifier to output a probability score.
    Falls back to the feature-based heuristic if the model is missing.
    """
    if risk_model is not None:
        try:
            if hasattr(risk_model, "predict_proba"):
                score = float(risk_model.predict_proba(X_fused_norm)[0, 1])
            else:
                score = float(np.clip(risk_model.predict(X_fused_norm)[0], 0.0, 1.0))
        except Exception as exc:
            log.warning("Risk model predict failed (%s), using heuristic.", exc)
            score = _heuristic_risk(df_past)
    else:
        score = _heuristic_risk(df_past)

    label = next(lbl for thresh, lbl in _RISK_THRESHOLDS if score < thresh)
    return score, label


def _heuristic_risk(df_past: pd.DataFrame) -> float:
    """Fallback heuristic risk score from last row features."""
    last       = df_past.iloc[-1]
    expansion  = float(last.get("range_expansion_ratio", 1.0))
    vol_spike  = float(last.get("volume_spike",          1.0))
    z          = abs(float(last.get("range_z_score_10",  0.0)))
    score = 0.45 * min((expansion - 1.0) / 2.0, 1.0) + \
            0.25 * min((vol_spike  - 1.0) / 3.0, 1.0) + \
            0.30 * min(z / 3.0, 1.0)
    return float(np.clip(score, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# Backtest helper
# ─────────────────────────────────────────────────────────────────────────────

def _attach_actuals(result: dict, df_raw: pd.DataFrame, ts: pd.Timestamp) -> dict:
    rows = df_raw[df_raw.index == ts]
    if rows.empty:
        result.update({
            "actual_Open": None, "actual_High": None,
            "actual_Low": None,  "actual_Close": None,
            "mae": None, "rmse": None, "data_available": False,
        })
        return result

    r  = rows.iloc[0]
    aO, aH, aL, aC = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
    predicted = [result["Open"], result["High"], result["Low"], result["Close"]]
    actuals   = [aO, aH, aL, aC]
    result.update({
        "actual_Open"  : round(aO, 2),
        "actual_High"  : round(aH, 2),
        "actual_Low"   : round(aL, 2),
        "actual_Close" : round(aC, 2),
        "mae"          : round(mean_absolute_error(actuals, predicted), 4),
        "rmse": round(np.sqrt(mean_squared_error(actuals, predicted)), 4),
        "err_open"     : round(abs(result["Open"]  - aO), 2),
        "err_high"     : round(abs(result["High"]  - aH), 2),
        "err_low"      : round(abs(result["Low"]   - aL), 2),
        "err_close"    : round(abs(result["Close"] - aC), 2),
        "data_available": True,
    })
    return result


def _inv(tgt_scalers: dict, key: str, value: float) -> float:
    return float(tgt_scalers[key].inverse_transform([[value]])[0, 0])
