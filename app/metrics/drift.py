"""Drift detection between score distributions of two batches."""

from typing import List
import numpy as np
from scipy.stats import entropy


MIN_SAMPLES = 5


def population_stability_index(
    expected: List[float],
    actual: List[float],
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """
    Classic PSI with bins that cover the union of both distributions
    so large shifts are not silently dropped.

    Rule of thumb:
      < 0.1   → no significant change
      0.1–0.25 → moderate
      > 0.25  → significant drift
    """
    if len(expected) < 5 or len(actual) < 5:
        return 0.0

    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)

    lo = min(e.min(), a.min()) - 1e-6
    hi = max(e.max(), a.max()) + 1e-6
    bins = np.linspace(lo, hi, n_bins + 1)

    e_hist, _ = np.histogram(e, bins=bins)
    a_hist, _ = np.histogram(a, bins=bins)

    e_pct = e_hist / (e_hist.sum() + eps) + eps
    a_pct = a_hist / (a_hist.sum() + eps) + eps

    psi = float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))
    return psi


def kl_divergence(
    expected: List[float],
    actual: List[float],
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    if len(expected) < 5 or len(actual) < 5:
        return 0.0
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)

    lo = min(e.min(), a.min()) - 1e-6
    hi = max(e.max(), a.max()) + 1e-6
    bins = np.linspace(lo, hi, n_bins + 1)

    e_hist, _ = np.histogram(e, bins=bins, density=True)
    a_hist, _ = np.histogram(a, bins=bins, density=True)
    e_hist = e_hist + eps
    a_hist = a_hist + eps
    e_hist /= e_hist.sum()
    a_hist /= a_hist.sum()
    return float(entropy(a_hist, e_hist))


def mean_shift(expected: List[float], actual: List[float]) -> float:
    if not expected or not actual:
        return 0.0
    return float(np.mean(actual) - np.mean(expected))


def detect_drift(
    reference_scores: List[float],
    current_scores: List[float],
    psi_threshold: float = 0.2,
    kl_threshold: float = 0.1,
) -> dict:
    if len(reference_scores) < MIN_SAMPLES or len(current_scores) < MIN_SAMPLES:
        return {
            "psi": 0.0,
            "kl_divergence": 0.0,
            "mean_score_shift": 0.0,
            "significant_drift": False,
            "insufficient_data": True,
            "n_samples": len(current_scores),
            "recommendation": (
                f"Insufficient data: need at least {MIN_SAMPLES} scores in both batches "
                f"(reference={len(reference_scores)}, current={len(current_scores)})."
            ),
        }
    psi = population_stability_index(reference_scores, current_scores)
    kl = kl_divergence(reference_scores, current_scores)
    shift = mean_shift(reference_scores, current_scores)
    significant = (psi > psi_threshold) or (kl > kl_threshold)

    if significant:
        rec = (
            "Significant score distribution drift detected. "
            "Consider re-calibrating judges or reviewing recent prompt/model changes."
        )
    else:
        rec = "No significant drift. Automated scores remain consistent with reference."

    return {
        "psi": round(psi, 4),
        "kl_divergence": round(kl, 4),
        "mean_score_shift": round(shift, 4),
        "significant_drift": significant,
        "insufficient_data": False,
        "n_samples": len(current_scores),
        "recommendation": rec,
    }
