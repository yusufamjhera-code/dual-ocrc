"""Conformal prediction baselines and DUAL-OCRC ordinal risk-controlled triage."""

from __future__ import annotations

from enum import Enum

import numpy as np

from .shifts import effective_sample_size


class TriageDecision(str, Enum):
    """Three-tier clinical screening action."""

    AUTO_CLEAR = "AUTO_CLEAR"
    AUTO_REFER = "AUTO_REFER"
    DEFER_OPHTHALMOLOGIST = "DEFER_OPHTHALMOLOGIST"


def _normalize_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, None)
    return p / p.sum(axis=1, keepdims=True)


def weighted_quantile(
    scores: np.ndarray,
    weights: np.ndarray | None,
    alpha: float,
    *,
    test_weight: float = 1.0,
) -> float:
    """Compute the finite-sample conservative weighted (1 - alpha) quantile.

    Follows Tibshirani, Barber, Candès, and Ramdas (2019) by placing `test_weight` mass at +infinity.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return float("inf")
    if weights is None:
        w = np.ones_like(s, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    if s.shape != w.shape:
        raise ValueError("scores and weights must have identical shapes")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    w_sorted = w[order]
    total_mass = float(np.sum(w_sorted)) + float(test_weight)
    cdf = np.cumsum(w_sorted) / total_mass
    target = 1.0 - float(alpha)
    idx = np.searchsorted(cdf, target, side="left")
    if idx >= s_sorted.size:
        return float("inf")
    return float(s_sorted[idx])


def compute_lac_scores(probs: np.ndarray) -> np.ndarray:
    """Least Ambiguous Set-Valued Classifier (LAC) nonconformity scores: 1 - p(y|x)."""
    return 1.0 - _normalize_probs(probs)


def compute_aps_scores(probs: np.ndarray) -> np.ndarray:
    """Deterministic Adaptive Prediction Sets (APS) cumulative mass scores."""
    p = _normalize_probs(probs)
    n, k = p.shape
    scores = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        order = np.argsort(-p[i], kind="mergesort")
        cum = np.cumsum(p[i, order])
        scores[i, order] = cum
    return scores


def compute_ordinal_scores(
    probs: np.ndarray,
    *,
    referable_threshold: int = 2,
    upward_risk_bias: float = 1.0,
) -> np.ndarray:
    """Compute nested contiguous ordinal nonconformity scores for every (sample, class).

    Starting from the predicted mode m = argmax_y p(y|x), expands left or right by
    picking the adjacent boundary class with the higher risk-weighted probability.
    When `upward_risk_bias > 1.0`, borderline probability mass at referable grades
    (c >= referable_threshold and c > m) is prioritized earlier, protecting against
    under-grading sight-threatening disease while preserving strict interval nesting.
    """
    p = _normalize_probs(probs)
    n, k = p.shape
    scores = np.empty((n, k), dtype=np.float64)

    for i in range(n):
        row = p[i]
        left = int(np.argmax(row))
        right = left
        mode = left
        cum_mass = float(row[mode])
        scores[i, mode] = cum_mass

        while left > 0 or right < k - 1:
            if left == 0:
                chosen = right + 1
                right += 1
            elif right == k - 1:
                chosen = left - 1
                left -= 1
            else:
                left_prio = float(row[left - 1])
                right_prio = float(row[right + 1])
                if (right + 1) >= referable_threshold and (right + 1) > mode:
                    right_prio *= upward_risk_bias
                if right_prio >= left_prio:
                    chosen = right + 1
                    right += 1
                else:
                    chosen = left - 1
                    left -= 1
            cum_mass += float(row[chosen])
            scores[i, chosen] = cum_mass

    return scores


def _enforce_contiguous(mask_row: np.ndarray, fallback_class: int) -> np.ndarray:
    """Take convex hull [min, max] of a boolean class mask so zero-gap contiguity holds."""
    indices = np.flatnonzero(mask_row)
    out = np.zeros_like(mask_row, dtype=bool)
    if indices.size == 0:
        out[fallback_class] = True
    else:
        out[indices[0] : indices[-1] + 1] = True
    return out


class SplitConformal:
    """Baseline Split Conformal Predictor (LAC, APS, Ordinal, optional Mondrian/weights)."""

    def __init__(
        self,
        *,
        score_type: str = "lac",
        alpha: float = 0.10,
        mondrian: bool = False,
        referable_threshold: int = 2,
    ) -> None:
        if score_type not in {"lac", "aps", "ordinal"}:
            raise ValueError(f"Unsupported score_type: {score_type}")
        self.score_type = score_type
        self.alpha = float(alpha)
        self.mondrian = bool(mondrian)
        self.referable_threshold = int(referable_threshold)
        self.q_global_: float | None = None
        self.q_per_class_: np.ndarray | None = None

    def _scores(self, probs: np.ndarray) -> np.ndarray:
        if self.score_type == "lac":
            return compute_lac_scores(probs)
        if self.score_type == "aps":
            return compute_aps_scores(probs)
        return compute_ordinal_scores(
            probs, referable_threshold=self.referable_threshold, upward_risk_bias=1.0
        )

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> "SplitConformal":
        probs = _normalize_probs(cal_probs)
        labels = np.asarray(cal_labels, dtype=int)
        k = probs.shape[1]
        all_scores = self._scores(probs)
        true_scores = all_scores[np.arange(probs.shape[0]), labels]

        self.q_global_ = weighted_quantile(true_scores, sample_weights, self.alpha)
        q_cls = np.full(k, self.q_global_, dtype=np.float64)
        if self.mondrian:
            for c in range(k):
                idx = labels == c
                if np.any(idx):
                    w_c = None if sample_weights is None else np.asarray(sample_weights)[idx]
                    q_cls[c] = weighted_quantile(true_scores[idx], w_c, self.alpha)
        self.q_per_class_ = q_cls
        return self

    def predict_sets(self, test_probs: np.ndarray) -> np.ndarray:
        if self.q_per_class_ is None:
            raise RuntimeError("Call fit() before predict_sets().")
        probs = _normalize_probs(test_probs)
        all_scores = self._scores(probs)
        if self.mondrian:
            masks = all_scores <= self.q_per_class_[None, :]
        else:
            masks = all_scores <= self.q_global_

        modes = np.argmax(probs, axis=1)
        for i in range(probs.shape[0]):
            if not np.any(masks[i]):
                masks[i, modes[i]] = True
            elif self.score_type == "ordinal":
                masks[i] = _enforce_contiguous(masks[i], int(modes[i]))
        return masks


class DualOCRC:
    """Unsupervised Dual-Shift Ordinal Mondrian Conformal Risk Control.

    Combines:
      1. Contiguous ordinal nonconformity scores with upward referable-DR priority.
      2. Importance-weighted Mondrian quantiles using clipped covariate-shift weights.
      3. Asymmetric per-class miscoverage budgets alpha_y (tighter for Grades 3-4).
      4. Effective-sample-size shrinkage toward the weighted pooled quantile to
         stabilize rare-class calibration variance.
    """

    def __init__(
        self,
        *,
        alpha_per_class: list[float] | np.ndarray = (0.12, 0.12, 0.08, 0.05, 0.05),
        referable_threshold: int = 2,
        upward_risk_bias: float = 1.35,
        shrinkage_lambda: float = 20.0,
    ) -> None:
        self.alpha_per_class = np.asarray(alpha_per_class, dtype=np.float64)
        self.referable_threshold = int(referable_threshold)
        self.upward_risk_bias = float(upward_risk_bias)
        self.shrinkage_lambda = float(shrinkage_lambda)
        self.q_pooled_: np.ndarray | None = None
        self.q_per_class_: np.ndarray | None = None
        self.class_ess_: np.ndarray | None = None

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> "DualOCRC":
        probs = _normalize_probs(cal_probs)
        labels = np.asarray(cal_labels, dtype=int)
        n, k = probs.shape
        if self.alpha_per_class.shape[0] != k:
            raise ValueError(
                f"Expected {k} class alpha budgets, got {self.alpha_per_class.shape[0]}"
            )

        w = (
            np.ones(n, dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        all_scores = compute_ordinal_scores(
            probs,
            referable_threshold=self.referable_threshold,
            upward_risk_bias=self.upward_risk_bias,
        )
        true_scores = all_scores[np.arange(n), labels]

        q_pooled = np.empty(k, dtype=np.float64)
        q_final = np.empty(k, dtype=np.float64)
        class_ess = np.zeros(k, dtype=np.float64)

        for c in range(k):
            alpha_c = float(self.alpha_per_class[c])
            qp = weighted_quantile(true_scores, w, alpha_c)
            q_pooled[c] = qp
            idx = labels == c
            if not np.any(idx):
                q_final[c] = qp
                continue

            w_c = w[idx]
            ess_c = effective_sample_size(w_c)
            class_ess[c] = ess_c
            qc = weighted_quantile(true_scores[idx], w_c, alpha_c)
            if not np.isfinite(qc):
                q_final[c] = 1.0  # Bound cumulative probability score at 1.0
            else:
                lam = self.shrinkage_lambda
                q_final[c] = (ess_c * qc + lam * qp) / (ess_c + lam)

        self.q_pooled_ = q_pooled
        self.q_per_class_ = q_final
        self.class_ess_ = class_ess
        return self

    def predict_sets(self, test_probs: np.ndarray) -> np.ndarray:
        if self.q_per_class_ is None:
            raise RuntimeError("Call fit() before predict_sets().")
        probs = _normalize_probs(test_probs)
        all_scores = compute_ordinal_scores(
            probs,
            referable_threshold=self.referable_threshold,
            upward_risk_bias=self.upward_risk_bias,
        )
        raw_masks = all_scores <= self.q_per_class_[None, :]
        modes = np.argmax(probs, axis=1)
        out = np.zeros_like(raw_masks, dtype=bool)
        for i in range(probs.shape[0]):
            out[i] = _enforce_contiguous(raw_masks[i], int(modes[i]))
        return out


def route_clinical_triage(
    prediction_sets: np.ndarray,
    quality_scores: np.ndarray | None = None,
    *,
    referable_threshold: int = 2,
    min_gradability_score: float = 0.50,
) -> np.ndarray:
    """Route each scan to AUTO_CLEAR, AUTO_REFER, or DEFER_OPHTHALMOLOGIST.

    Any scan failing the image-quality gate is ALWAYS deferred to human review
    (never auto-cleared). Gradable scans are auto-cleared only if the entire
    calibrated interval lies strictly below `referable_threshold`, and auto-referred
    only if the entire interval lies at or above `referable_threshold`.
    """
    sets = np.asarray(prediction_sets, dtype=bool)
    n = sets.shape[0]
    decisions = np.empty(n, dtype=object)

    for i in range(n):
        if quality_scores is not None and float(quality_scores[i]) < min_gradability_score:
            decisions[i] = TriageDecision.DEFER_OPHTHALMOLOGIST.value
            continue
        labels = np.flatnonzero(sets[i])
        if labels.size == 0:
            decisions[i] = TriageDecision.DEFER_OPHTHALMOLOGIST.value
        elif int(labels[-1]) < referable_threshold:
            decisions[i] = TriageDecision.AUTO_CLEAR.value
        elif int(labels[0]) >= referable_threshold:
            decisions[i] = TriageDecision.AUTO_REFER.value
        else:
            decisions[i] = TriageDecision.DEFER_OPHTHALMOLOGIST.value
    return decisions
