"""
utils.py — Shared utilities: logging, seeds, constants, path helpers.

UPGRADED: Multi-window sequence lengths (30 / 60 / 120 days),
          risk model path helper, wicks model path helper.
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Project layout
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
MODELS_DIR   = PROJECT_ROOT / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
SEED        : int = 42
FETCH_YEARS : int = 15

# Multi-window sequence lengths (short / mid / long term)
SEQ_SHORT : int = 30
SEQ_MID   : int = 60
SEQ_LONG  : int = 120
SEQUENCE_LEN = SEQ_SHORT     # kept for legacy callers (inference uses longest)

# Minimum rows needed before any sample can be built
MIN_HISTORY : int = SEQ_LONG + 1

WALK_FORWARD_FOLDS = [
    {"train_end": 2018, "test_year": 2019},
    {"train_end": 2019, "test_year": 2020},
    {"train_end": 2020, "test_year": 2021},
]

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h   = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        h.setFormatter(fmt)
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────
def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Path helpers
# ─────────────────────────────────────────────────────────────────────────────
def _safe(ticker: str) -> str:
    return ticker.replace(".", "_").replace("^", "").replace("/", "_")

def model_path(ticker: str, suffix: str) -> Path:
    return MODELS_DIR / f"{_safe(ticker)}_{suffix}"

def scaler_path(ticker: str, name: str) -> Path:
    return model_path(ticker, f"scaler_{name}.joblib")

def lgbm_path(ticker: str, target: str) -> Path:
    return model_path(ticker, f"lgbm_{target}.joblib")

def risk_model_path(ticker: str) -> Path:
    return model_path(ticker, "lgbm_risk.joblib")

def deep_model_path(ticker: str) -> Path:
    return model_path(ticker, "deep_model.keras")

def embedder_path(ticker: str) -> Path:
    return model_path(ticker, "embedder.keras")
