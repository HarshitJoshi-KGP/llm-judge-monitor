"""Drift detection between score distributions of two batches."""

from typing import List, Optional, Tuple
import numpy as np
from scipy.stats import entropy, wilcoxon


MIN_SAMPLES = 5
PERMUTATIONS = 500
ALPHA = 0.05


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


def permutation_p_value(expected: List[float], actual: List[float], seed: int = 0) -> float:
    """How often a PSI this large appears when the batch labels are shuffled.

    PSI alone is not enough: with 15 to 50 scores spread over 10 bins, two batches from the
    same judge almost always exceed the usual 0.2 threshold.
    """
    rng = np.random.default_rng(seed)
    observed = population_stability_index(expected, actual)
    pooled, n = np.concatenate([expected, actual]), len(expected)
    hits = 0
    for _ in range(PERMUTATIONS):
        rng.shuffle(pooled)
        hits += population_stability_index(pooled[:n], pooled[n:]) >= observed
    return (hits + 1) / (PERMUTATIONS + 1)


def detect_drift(
    reference_scores: List[float],
    current_scores: List[float],
    psi_threshold: float = 0.2,
    kl_threshold: float = 0.1,
    pairs: Optional[List[Tuple[float, float]]] = None,
) -> dict:
    """Drift needs a large difference AND one that is unlikely to be luck.

    pairs: (reference, current) scores of answers that appear in both batches. When every answer
    does, they are compared one by one (Wilcoxon), which is far more sensitive than shuffling.
    """
    if len(reference_scores) < MIN_SAMPLES or len(current_scores) < MIN_SAMPLES:
        return {
            "psi": 0.0,
            "kl_divergence": 0.0,
            "mean_score_shift": 0.0,
            "p_value": 1.0,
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
    if pairs and len(pairs) == len(reference_scores) == len(current_scores):
        changed = any(abs(r - c) > 1e-9 for r, c in pairs)
        p_value = float(wilcoxon(*zip(*pairs)).pvalue) if changed else 1.0
    else:
        p_value = permutation_p_value(reference_scores, current_scores)
    large = (psi > psi_threshold) or (kl > kl_threshold)
    significant = large and p_value < ALPHA

    if significant:
        rec = (
            "Significant score distribution drift detected. "
            "Consider re-calibrating judges or reviewing recent prompt/model changes."
        )
    elif large:
        rec = "The scores differ, but batches this small often do by chance. Collect more before acting."
    else:
        rec = "No significant drift. Automated scores remain consistent with reference."

    return {
        "psi": round(psi, 4),
        "kl_divergence": round(kl, 4),
        "mean_score_shift": round(shift, 4),
        "p_value": round(p_value, 4),
        "significant_drift": significant,
        "insufficient_data": False,
        "n_samples": len(current_scores),
        "recommendation": rec,
    }
