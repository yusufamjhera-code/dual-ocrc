"""Evaluation metrics, calibration diagnostics, and statistical tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score

from .conformal import TriageDecision


def count_gap_violations(prediction_sets: np.ndarray) -> int:
    """Count prediction sets that are non-contiguous (contain internal gaps)."""
    violations = 0
    for row in np.asarray(prediction_sets, dtype=bool):
        idx = np.flatnonzero(row)
        if idx.size > 1 and (idx[-1] - idx[0] + 1) != idx.size:
            violations += 1
    return violations


def fragmentation_rate(prediction_sets: np.ndarray) -> float:
    """Return mean number of contiguous intervals per prediction set (1.0 = no gaps)."""
    sets = np.asarray(prediction_sets, dtype=bool)
    runs_total = 0
    for row in sets:
        prev = False
        runs = 0
        for on in row:
            if on and not prev:
                runs += 1
            prev = bool(on)
        runs_total += runs
    return runs_total / max(sets.shape[0], 1)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-1 Expected Calibration Error (ECE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo == 0.0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask]) - np.mean(conf[mask])))
    return float(ece)


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Quadratic Weighted Kappa (standard DR severity grading metric)."""
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def evaluate_prediction_sets(
    prediction_sets: np.ndarray,
    true_labels: np.ndarray,
    triage_decisions: np.ndarray | None = None,
    *,
    referable_threshold: int = 2,
    num_classes: int | None = None,
) -> dict[str, float | dict[int, float]]:
    """Compute clinical safety, coverage, efficiency, fragmentation, and triage metrics."""
    sets = np.asarray(prediction_sets, dtype=bool)
    y = np.asarray(true_labels, dtype=int)
    n, k = sets.shape
    if num_classes is not None:
        k = num_classes

    covered = sets[np.arange(n), y]
    marginal_coverage = float(np.mean(covered))
    avg_set_size = float(np.mean(sets.sum(axis=1)))
    gap_violation_rate = count_gap_violations(sets) / max(n, 1)
    mean_intervals = fragmentation_rate(sets)

    per_class_cov: dict[int, float] = {}
    for c in range(k):
        idx = y == c
        if np.any(idx):
            per_class_cov[c] = float(np.mean(covered[idx]))
    worst_class_coverage = min(per_class_cov.values()) if per_class_cov else 0.0
    macro_coverage = float(np.mean(list(per_class_cov.values()))) if per_class_cov else 0.0

    ref_idx = y >= referable_threshold
    if np.any(ref_idx):
        missed_ref = 0
        for i in np.flatnonzero(ref_idx):
            labels = np.flatnonzero(sets[i])
            if labels.size == 0 or int(labels[-1]) < referable_threshold:
                missed_ref += 1
        referable_fnr = missed_ref / float(np.sum(ref_idx))
    else:
        referable_fnr = 0.0

    out: dict[str, float | dict[int, float]] = {
        "marginal_coverage": marginal_coverage,
        "macro_coverage": macro_coverage,
        "worst_class_coverage": worst_class_coverage,
        "per_class_coverage": per_class_cov,
        "avg_set_size": avg_set_size,
        "gap_violation_rate": gap_violation_rate,
        "mean_intervals": mean_intervals,
        "referable_fnr": referable_fnr,
    }

    if triage_decisions is not None:
        d = np.asarray(triage_decisions)
        defer_rate = float(np.mean(d == TriageDecision.DEFER_OPHTHALMOLOGIST.value))
        auto_clear_mask = d == TriageDecision.AUTO_CLEAR.value
        auto_clear_missed_ref = (
            float(np.mean(y[auto_clear_mask] >= referable_threshold))
            if np.any(auto_clear_mask)
            else 0.0
        )
        out["defer_rate"] = defer_rate
        out["workload_reduction"] = 1.0 - defer_rate
        out["auto_clear_missed_ref_rate"] = auto_clear_missed_ref

    return out


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, low, high) percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    n = arr.shape[0]
    for b in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        means[b] = float(np.mean(sample))
    alpha = (1.0 - confidence) / 2.0
    return (
        float(np.mean(arr)),
        float(np.quantile(means, alpha)),
        float(np.quantile(means, 1.0 - alpha)),
    )


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value between paired split metrics."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if np.allclose(x, y):
        return 1.0
    _, p_value = wilcoxon(x, y)
    return float(p_value)
