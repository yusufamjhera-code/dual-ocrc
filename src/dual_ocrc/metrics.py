"""Evaluation metrics and statistical significance helpers for DUAL-OCRC."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

from .conformal import TriageDecision


def count_gap_violations(prediction_sets: np.ndarray) -> int:
    """Count prediction sets that are non-contiguous (contain internal gaps)."""
    violations = 0
    for row in np.asarray(prediction_sets, dtype=bool):
        idx = np.flatnonzero(row)
        if idx.size > 1 and (idx[-1] - idx[0] + 1) != idx.size:
            violations += 1
    return violations


def evaluate_prediction_sets(
    prediction_sets: np.ndarray,
    true_labels: np.ndarray,
    triage_decisions: np.ndarray | None = None,
    *,
    referable_threshold: int = 2,
    num_classes: int | None = None,
) -> dict[str, float | dict[int, float]]:
    """Compute clinical safety, coverage, efficiency, and triage metrics."""
    sets = np.asarray(prediction_sets, dtype=bool)
    y = np.asarray(true_labels, dtype=int)
    n, k = sets.shape
    if num_classes is not None:
        k = num_classes

    covered = sets[np.arange(n), y]
    marginal_coverage = float(np.mean(covered))
    avg_set_size = float(np.mean(sets.sum(axis=1)))
    gap_violation_rate = count_gap_violations(sets) / max(n, 1)

    per_class_cov: dict[int, float] = {}
    for c in range(k):
        idx = y == c
        if np.any(idx):
            per_class_cov[c] = float(np.mean(covered[idx]))
    worst_class_coverage = min(per_class_cov.values()) if per_class_cov else 0.0

    # Referable DR false-negative rate: true y >= threshold, yet max(set) < threshold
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
        "worst_class_coverage": worst_class_coverage,
        "per_class_coverage": per_class_cov,
        "avg_set_size": avg_set_size,
        "gap_violation_rate": gap_violation_rate,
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
