"""Metrics against human labels for continuous LLM-as-judge scores.

True Expected Calibration Error (ECE) is defined for probabilistic
classifiers. For continuous 0–10 scores we report rank correlation
and absolute / squared error, which is what practitioners actually
inspect when calibrating judges.
"""

from typing import List, Optional
import numpy as np
from scipy import stats


def spearman_corr(preds: List[float], humans: List[float]) -> Optional[float]:
    if len(preds) < 3:
        return None
    rho, _ = stats.spearmanr(preds, humans)
    return float(rho) if not np.isnan(rho) else None


def pearson_corr(preds: List[float], humans: List[float]) -> Optional[float]:
    if len(preds) < 3:
        return None
    r, _ = stats.pearsonr(preds, humans)
    return float(r) if not np.isnan(r) else None


def mean_abs_error(preds: List[float], humans: List[float]) -> Optional[float]:
    if not preds:
        return None
    return float(np.mean(np.abs(np.asarray(preds) - np.asarray(humans))))


def mean_squared_error(preds: List[float], humans: List[float]) -> Optional[float]:
    if not preds:
        return None
    return float(np.mean((np.asarray(preds) - np.asarray(humans)) ** 2))


def full_calibration_report(preds: List[float], humans: List[float]) -> dict:
    return {
        "n_samples": len(preds),
        "spearman": spearman_corr(preds, humans),
        "pearson": pearson_corr(preds, humans),
        "mae": mean_abs_error(preds, humans),
        "mse": mean_squared_error(preds, humans),
        "note": (
            "Spearman/Pearson measure rank & linear agreement with human scores. "
            "MAE/MSE are on the original 0–10 scale."
        ),
    }
