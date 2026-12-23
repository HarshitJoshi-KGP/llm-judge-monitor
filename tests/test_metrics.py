import pytest
from app.metrics.calibration import spearman_corr, full_calibration_report
from app.metrics.drift import population_stability_index, detect_drift


def test_spearman_perfect():
    preds = [1, 2, 3, 4, 5]
    humans = [1, 2, 3, 4, 5]
    assert spearman_corr(preds, humans) == pytest.approx(1.0)


def test_spearman_inverse():
    preds = [1, 2, 3, 4, 5]
    humans = [5, 4, 3, 2, 1]
    assert spearman_corr(preds, humans) == pytest.approx(-1.0)


def test_calibration_report():
    preds = [7.0, 8.0, 6.5, 9.0, 5.0, 7.5]
    humans = [7.2, 7.8, 6.0, 9.1, 4.5, 7.0]
    report = full_calibration_report(preds, humans)
    assert report["n_samples"] == 6
    assert report["spearman"] is not None
    assert "mae" in report
    assert "mse" in report


def test_psi_identical():
    scores = [5.0, 6.0, 7.0, 8.0, 6.5, 7.2, 5.5]
    psi = population_stability_index(scores, scores)
    assert psi < 0.05


def test_psi_detects_shift():
    ref = [5.0, 6.0, 7.0, 8.0, 6.5, 7.2, 5.5, 6.8]
    cur = [s + 2.0 for s in ref]
    psi = population_stability_index(ref, cur)
    assert psi > 0.1


def test_detect_drift():
    ref = [5.0, 6.0, 7.0, 8.0, 6.5, 7.2, 5.5, 6.8]
    cur = [s + 1.5 for s in ref]
    report = detect_drift(ref, cur, psi_threshold=0.1)
    assert "psi" in report
    assert "significant_drift" in report
    assert report["n_samples"] == len(cur)


def test_small_batches_from_the_same_judge_rarely_raise_an_alarm():
    """Regression: PSI alone raised a false alarm on over 90% of batches this small."""
    import numpy as np
    rng = np.random.default_rng(0)
    alarms = [detect_drift(rng.normal(7, 1.5, 30).tolist(), rng.normal(7, 1.5, 30).tolist())["significant_drift"]
              for _ in range(100)]
    assert sum(alarms) <= 12


def test_a_real_shift_is_still_found():
    import numpy as np
    rng = np.random.default_rng(0)
    assert detect_drift(rng.normal(7, 1, 50).tolist(), rng.normal(5, 1, 50).tolist())["significant_drift"]
