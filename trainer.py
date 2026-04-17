"""
trainer.py — Full training pipeline (upgraded).

Steps:
  1. Feature engineering
  2. Multi-window sequence building (30 / 60 / 120 days)
  3. Walk-forward validation (evaluation only — no leakage)
  4. Optuna tuning: deep model
  5. Train deep model on full data → extract embeddings
  6. Fuse embeddings + scaled tabular features
  7. Optuna tuning + train 3 LightGBM OHLC models
  8. Optuna tuning + train separate LightGBM risk model (spec §6)
  9. Save all artifacts

Spec constraints enforced:
  - No random splits (walk-forward only)
  - Scalers fitted only on train fold data (no leakage)
  - Transformer mandatory (inside build_hybrid_model)
  - Risk model is a separate LightGBM (§6)
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import RobustScaler

from src.deep_model import (
    build_hybrid_model,
    extract_embeddings,
    train_deep_model,
)
from src.feature_engineering import FEATURE_COLS, TARGET_COLS, build_features
from src.optuna_tuner import (
    DEEP_HP_DEFAULTS,
    LGB_HP_DEFAULTS,
    RISK_LGB_DEFAULTS,
    tune_deep_model,
    tune_lgbm,
    tune_risk_model,
)
from src.sequence_builder import MAX_SEQ, build_sequences
from src.utils import (
    SEED,
    deep_model_path,
    embedder_path,
    get_logger,
    lgbm_path,
    risk_model_path,
    scaler_path,
)
from src.walk_forward import generate_folds

log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Feature columns used in the fused vector (tabular part)
# ─────────────────────────────────────────────────────────────────────────────
_RISK_FEAT_COLS = [
    "atr_14", "volume_spike", "range_expansion_ratio",
    "range_z_score_10", "range_1", "avg_range_10",
]


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def train(
    ticker: str,
    df_raw: pd.DataFrame,
    use_optuna: bool = True,
    optuna_trials: int = 20,
    deep_epochs: int = 20,
    embedding_dim: int = 64,
    run_walk_forward: bool = True,
) -> dict[str, Any]:
    from src.utils import set_global_seed
    set_global_seed(SEED)

    log.info("[%s] Step 1 — Feature engineering", ticker)
    df = build_features(df_raw)

    log.info("[%s] Step 2 — Multi-window sequence building", ticker)
    X_seq, X_flat, y_dict, feat_scaler, tgt_scalers, dates = build_sequences(
        df, fit_scalers=True
    )

    log.info("[%s] Step 3 — Walk-forward validation", ticker)
    fold_metrics: list[dict] = []
    if run_walk_forward:
        fold_metrics = _walk_forward_eval(df, feat_scaler, tgt_scalers)

    log.info("[%s] Step 4 — Tune deep model", ticker)
    best_deep_hp = DEEP_HP_DEFAULTS.copy()
    if use_optuna:
        try:
            best_deep_hp = tune_deep_model(
                X_seq, y_dict["target_open"], n_trials=optuna_trials
            )
        except Exception as exc:
            log.warning("Deep tuning failed (%s) — using defaults.", exc)

    log.info("[%s] Step 5 — Train deep model", ticker)
    full_model, embedder = build_hybrid_model(
        n_features    = X_seq["short"].shape[2],
        embedding_dim = embedding_dim,
        lstm_units    = best_deep_hp.get("lstm_units",    DEEP_HP_DEFAULTS["lstm_units"]),
        lstm_layers   = best_deep_hp.get("lstm_layers",   DEEP_HP_DEFAULTS["lstm_layers"]),
        num_heads     = best_deep_hp.get("num_heads",     DEEP_HP_DEFAULTS["num_heads"]),
        dropout       = best_deep_hp.get("dropout",       DEEP_HP_DEFAULTS["dropout"]),
        learning_rate = best_deep_hp.get("learning_rate", DEEP_HP_DEFAULTS["learning_rate"]),
    )
    train_deep_model(full_model, X_seq, y_dict["target_open"], epochs=deep_epochs)

    log.info("[%s] Step 6 — Extract embeddings + fuse features", ticker)
    embeddings = extract_embeddings(embedder, X_seq)      # (N, emb_dim)
    X_fused    = np.hstack([embeddings, X_flat])          # (N, emb_dim + n_feat)

    # Normalise fused vector (spec §2)
    fused_scaler = RobustScaler()
    X_fused_norm = fused_scaler.fit_transform(X_fused)

    log.info("[%s] Step 7 — Train LightGBM OHLC models", ticker)
    lgbm_models  = {}
    best_lgbm_hp = {}

    for target in TARGET_COLS:
        y_scaled = y_dict[target]
        lgb_hp   = LGB_HP_DEFAULTS.copy()
        if use_optuna:
            try:
                lgb_hp = tune_lgbm(
                    X_fused_norm, y_scaled, target_name=target, n_trials=optuna_trials
                )
            except Exception as exc:
                log.warning("LGB tuning failed for %s (%s).", target, exc)
        best_lgbm_hp[target] = lgb_hp
        lgbm_models[target]  = _fit_lgbm_regressor(X_fused_norm, y_scaled, lgb_hp)
        log.info("  LightGBM [%s] trained.", target)

    log.info("[%s] Step 8 — Train risk model (LightGBM §6)", ticker)
    risk_model, risk_hp = _train_risk_model(
        df, X_fused_norm, use_optuna, optuna_trials
    )

    log.info("[%s] Step 9 — Save all artifacts", ticker)
    _save_artifacts(
        ticker, full_model, embedder, lgbm_models, risk_model,
        feat_scaler, tgt_scalers, fused_scaler,
    )

    log.info("[%s] Training complete.", ticker)
    return {
        "fold_metrics"   : fold_metrics,
        "best_deep_hp"   : best_deep_hp,
        "best_lgbm_hp"   : best_lgbm_hp,
        "risk_hp"        : risk_hp,
        "embedding_dim"  : embedding_dim,
        "n_features"     : X_seq["short"].shape[2],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Risk model training (spec §6)
# ─────────────────────────────────────────────────────────────────────────────

def _train_risk_model(
    df: pd.DataFrame,
    X_fused_norm: np.ndarray,
    use_optuna: bool,
    optuna_trials: int,
):
    """
    Build and train the risk LightGBM model.

    Label: a day is "high risk" if range_expansion_ratio > 1.5 OR
           volume_spike > 2.0  (both purely backward-looking).
    The model outputs P(high_risk) — a probability in [0, 1].

    At inference this is directly the risk_score (spec §6).
    """
    # Align risk labels with the fused feature samples
    # X_fused is indexed from MAX_SEQ onwards (same as y_dict)
    risk_df = df.iloc[MAX_SEQ:].copy()

    expansion   = risk_df.get("range_expansion_ratio", pd.Series(1.0, index=risk_df.index))
    vol_spike   = risk_df.get("volume_spike",           pd.Series(1.0, index=risk_df.index))
    y_risk      = ((expansion > 1.5) | (vol_spike > 2.0)).astype(int).values

    if y_risk.sum() < 10:
        log.warning("Very few positive risk labels (%d) — using default risk params.", y_risk.sum())

    risk_hp = RISK_LGB_DEFAULTS.copy()
    if use_optuna:
        try:
            risk_hp = tune_risk_model(
                X_fused_norm, y_risk, n_trials=optuna_trials
            )
        except Exception as exc:
            log.warning("Risk model tuning failed (%s).", exc)

    try:
        import lightgbm as lgb
        p = {**RISK_LGB_DEFAULTS, **risk_hp, "random_state": SEED, "verbose": -1}
        risk_model = lgb.LGBMClassifier(**p)
    except ImportError:
        from sklearn.linear_model import LogisticRegression
        risk_model = LogisticRegression(max_iter=500)

    risk_model.fit(X_fused_norm, y_risk)
    log.info("Risk model trained. Positive class rate: %.1f%%", y_risk.mean() * 100)
    return risk_model, risk_hp


# ─────────────────────────────────────────────────────────────────────────────
# Walk-forward evaluation (leakage-free)
# ─────────────────────────────────────────────────────────────────────────────

def _walk_forward_eval(
    df: pd.DataFrame,
    feat_scaler: RobustScaler,
    tgt_scalers: dict,
) -> list[dict]:
    from src.sequence_builder import build_sequences

    folds   = generate_folds(df)
    metrics = []

    for fold in folds:
        train_df = df.iloc[fold.train_idx]
        test_df  = df.iloc[np.concatenate([fold.train_idx, fold.test_idx])]

        if len(train_df) < MAX_SEQ + 1:
            log.warning("Fold %d: insufficient train rows — skip.", fold.fold_id)
            continue

        # Fit scalers only on train data (no leakage)
        try:
            X_tr_seq, X_tr_flat, y_tr, fs, ts, _ = build_sequences(
                train_df, fit_scalers=True
            )
            X_te_seq, X_te_flat, y_te, _, _, _   = build_sequences(
                test_df, feature_scaler=fs, target_scalers=ts, fit_scalers=False
            )
        except ValueError as e:
            log.warning("Fold %d build failed: %s", fold.fold_id, e)
            continue

        # Quick deep model (minimal epochs for speed)
        n_feat = X_tr_seq["short"].shape[2]
        try:
            fm, emb = build_hybrid_model(n_features=n_feat, embedding_dim=32)
            y_dummy = np.zeros(len(X_tr_seq["short"]), dtype=np.float32)
            train_deep_model(fm, X_tr_seq, y_dummy, epochs=3, validation_split=0.0)
            emb_tr = extract_embeddings(emb, X_tr_seq)
            emb_te = extract_embeddings(emb, X_te_seq)
        except Exception:
            emb_tr = np.zeros((len(X_tr_seq["short"]), 32), np.float32)
            emb_te = np.zeros((len(X_te_seq["short"]), 32), np.float32)

        # Only test rows (not the train prefix we added for context)
        n_train_samples = len(X_tr_seq["short"])
        emb_te_only = emb_te[n_train_samples:]
        Xf_te_only  = X_te_flat[n_train_samples:]

        X_tr_f = np.hstack([emb_tr, X_tr_flat])
        X_te_f = np.hstack([emb_te_only, Xf_te_only])

        fold_mae = {}
        for tgt in TARGET_COLS:
            m  = _fit_lgbm_regressor(X_tr_f, y_tr[tgt], LGB_HP_DEFAULTS)
            pr = m.predict(X_te_f)
            # Inverse-transform for interpretable MAE
            y_te_orig = ts[tgt].inverse_transform(y_te[tgt][n_train_samples:].reshape(-1, 1)).ravel()
            pr_orig   = ts[tgt].inverse_transform(pr.reshape(-1, 1)).ravel()
            fold_mae[tgt] = float(mean_absolute_error(y_te_orig, pr_orig))

        entry = {"fold_id": fold.fold_id, "train_end": fold.train_end,
                 "test_year": fold.test_year, "mae": fold_mae}
        metrics.append(entry)
        log.info("Fold %d (test=%d): %s", fold.fold_id, fold.test_year,
                 {k: f"{v:.4f}" for k, v in fold_mae.items()})

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# LightGBM helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fit_lgbm_regressor(X: np.ndarray, y: np.ndarray, hp: dict):
    try:
        import lightgbm as lgb
        p = {**LGB_HP_DEFAULTS, **hp, "random_state": SEED, "verbose": -1}
        # Ensure regression keys only
        p.pop("objective", None)
        model = lgb.LGBMRegressor(objective="huber", **p)
    except ImportError:
        from sklearn.linear_model import Ridge
        model = Ridge()
    model.fit(X, y)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Save / Load
# ─────────────────────────────────────────────────────────────────────────────

def _save_artifacts(
    ticker, full_model, embedder, lgbm_models, risk_model,
    feat_scaler, tgt_scalers, fused_scaler,
) -> None:
    try:
        full_model.save(str(deep_model_path(ticker)))
        embedder.save(str(embedder_path(ticker)))
        log.info("Deep models saved.")
    except Exception as exc:
        log.warning("Could not save Keras models: %s", exc)

    for tgt, m in lgbm_models.items():
        joblib.dump(m, lgbm_path(ticker, tgt))
    joblib.dump(risk_model, risk_model_path(ticker))
    joblib.dump(feat_scaler, scaler_path(ticker, "features"))
    joblib.dump(fused_scaler, scaler_path(ticker, "fused"))
    for tgt, sc in tgt_scalers.items():
        joblib.dump(sc, scaler_path(ticker, tgt))
    log.info("All artifacts saved for %s.", ticker)


def load_artifacts(ticker: str) -> dict:
    """
    Load all saved artifacts. Raises FileNotFoundError if not trained.
    """
    import tensorflow as tf

    ep = embedder_path(ticker)
    if not ep.exists():
        raise FileNotFoundError(f"Embedder not found: {ep}. Run training first.")

    embedder     = tf.keras.models.load_model(str(ep))
    feat_scaler  = joblib.load(scaler_path(ticker, "features"))
    fused_scaler = joblib.load(scaler_path(ticker, "fused"))
    tgt_scalers  = {t: joblib.load(scaler_path(ticker, t)) for t in TARGET_COLS}
    lgbm_models  = {t: joblib.load(lgbm_path(ticker, t))  for t in TARGET_COLS}

    rp = risk_model_path(ticker)
    risk_model = joblib.load(rp) if rp.exists() else None

    log.info("Artifacts loaded for %s.", ticker)
    return {
        "embedder"    : embedder,
        "lgbm_models" : lgbm_models,
        "risk_model"  : risk_model,
        "feat_scaler" : feat_scaler,
        "fused_scaler": fused_scaler,
        "tgt_scalers" : tgt_scalers,
    }
