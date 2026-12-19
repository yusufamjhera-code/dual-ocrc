"""Conformal prediction baselines, SOTA comparators, and DUAL-OCRC."""

from __future__ import annotations

from enum import Enum

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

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
    w = np.ones_like(s, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if s.shape != w.shape:
        raise ValueError("scores and weights must have identical shapes")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    w_sorted = w[order]
    total_mass = float(np.sum(w_sorted)) + float(test_weight)
    cdf = np.cumsum(w_sorted) / total_mass
    idx = np.searchsorted(cdf, 1.0 - float(alpha), side="left")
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
        scores[i, order] = np.cumsum(p[i, order])
    return scores


def compute_ordinal_scores(
    probs: np.ndarray,
    *,
    referable_threshold: int = 2,
    upward_risk_bias: float = 1.0,
) -> np.ndarray:
    """Compute nested contiguous ordinal nonconformity scores for every (sample, class)."""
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


def _enumerate_m_interval_masks(k: int, max_intervals: int) -> list[np.ndarray]:
    """Enumerate all non-empty class subsets with at most `max_intervals` contiguous runs."""
    masks: list[np.ndarray] = []
    for bitmask in range(1, 1 << k):
        runs = 0
        prev = False
        row = np.zeros(k, dtype=bool)
        for c in range(k):
            on = bool((bitmask >> c) & 1)
            row[c] = on
            if on and not prev:
                runs += 1
            prev = on
        if runs <= max_intervals:
            masks.append(row)
    return masks


def compute_lmo_cps_scores(probs: np.ndarray, *, max_intervals: int = 2) -> np.ndarray:
    """Nested LMO-CPS scores with hard per-sample budget M contiguous intervals.

    Follows Zhang, Wang, Shi, and Yan (2026a): for each class c, the score is the
    minimum probability mass t in [0, 1] such that the shortest subset of at most M
    contiguous intervals achieving mass >= t includes class c. Exact for small K (e.g. K=5).
    """
    p = _normalize_probs(probs)
    n, k = p.shape
    candidates = _enumerate_m_interval_masks(k, max_intervals=max_intervals)
    cand_mat = np.asarray(candidates, dtype=np.float64)  # (C, K)
    cand_len = cand_mat.sum(axis=1)  # (C,)

    # Sort candidates by shortest length first (tie-break: higher mass later per row)
    scores = np.ones((n, k), dtype=np.float64)
    for i in range(n):
        masses = cand_mat @ p[i]
        # For each class c, find the minimum mass over valid subsets containing c that
        # cannot be strictly beaten by a shorter subset of equal/greater mass.
        best_mass_for_len: dict[int, float] = {}
        for j in range(len(candidates)):
            ln = int(cand_len[j])
            if ln not in best_mass_for_len or masses[j] > best_mass_for_len[ln]:
                best_mass_for_len[ln] = float(masses[j])

        # For each mass threshold equal to candidate masses, shortest subset achieving it is optimal
        order = np.lexsort((-masses, cand_len))
        # Build Pareto frontier of (length, max_mass)
        frontier: list[tuple[int, float, np.ndarray]] = []
        best_m = -1.0
        for j in order:
            m_val = float(masses[j])
            if m_val > best_m + 1e-12:
                frontier.append((int(cand_len[j]), m_val, candidates[j]))
                best_m = m_val

        # Smallest frontier mass at which class c appears in the optimal region
        for c in range(k):
            for _, m_val, mask in frontier:
                if mask[c]:
                    scores[i, c] = m_val
                    break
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


class SoftmaxBaseline:
    """Non-conformal baseline: cumulative softmax probability threshold (no guarantee)."""

    def __init__(self, *, alpha: float = 0.10, temperature_scale: bool = False) -> None:
        self.alpha = float(alpha)
        self.temperature_scale = bool(temperature_scale)
        self.temperature_: float = 1.0

    def _to_probs(self, values: np.ndarray, is_logits: bool = False) -> np.ndarray:
        if is_logits:
            return _normalize_probs(softmax(np.asarray(values, dtype=np.float64) / self.temperature_, axis=1))
        p = _normalize_probs(values)
        if abs(self.temperature_ - 1.0) > 1e-9:
            logp = np.log(np.clip(p, 1e-12, 1.0)) / self.temperature_
            return _normalize_probs(softmax(logp, axis=1))
        return p

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
        *,
        cal_logits: np.ndarray | None = None,
    ) -> "SoftmaxBaseline":
        del sample_weights
        if self.temperature_scale:
            base = cal_logits if cal_logits is not None else np.log(np.clip(_normalize_probs(cal_probs), 1e-12, 1.0))
            labels = np.asarray(cal_labels, dtype=int)

            def nll(temp: float) -> float:
                p = softmax(base / temp, axis=1)
                return float(-np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0))))

            res = minimize_scalar(nll, bounds=(0.15, 8.0), method="bounded")
            self.temperature_ = float(res.x)
        return self

    def predict_sets(self, test_probs: np.ndarray, *, test_logits: np.ndarray | None = None) -> np.ndarray:
        probs = self._to_probs(test_logits if test_logits is not None else test_probs, is_logits=test_logits is not None)
        n, k = probs.shape
        out = np.zeros((n, k), dtype=bool)
        target = 1.0 - self.alpha
        for i in range(n):
            order = np.argsort(-probs[i], kind="mergesort")
            cum = 0.0
            for c in order:
                out[i, c] = True
                cum += float(probs[i, c])
                if cum >= target:
                    break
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
        masks = all_scores <= self.q_per_class_[None, :] if self.mondrian else all_scores <= self.q_global_

        modes = np.argmax(probs, axis=1)
        for i in range(probs.shape[0]):
            if not np.any(masks[i]):
                masks[i, modes[i]] = True
            elif self.score_type == "ordinal":
                masks[i] = _enforce_contiguous(masks[i], int(modes[i]))
        return masks


class LMOCPS:
    """Length-Minimizing Ordinal CP with controlled fragmentation (M intervals).

    Baseline implementation inspired by Zhang, Wang, Shi, and Yan (2026a).
    Assumes exchangeability unless explicit sample_weights are supplied.
    """

    def __init__(self, *, alpha: float = 0.10, max_intervals: int = 2) -> None:
        self.alpha = float(alpha)
        self.max_intervals = int(max_intervals)
        self.q_: float | None = None

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> "LMOCPS":
        probs = _normalize_probs(cal_probs)
        labels = np.asarray(cal_labels, dtype=int)
        all_scores = compute_lmo_cps_scores(probs, max_intervals=self.max_intervals)
        true_scores = all_scores[np.arange(probs.shape[0]), labels]
        self.q_ = weighted_quantile(true_scores, sample_weights, self.alpha)
        return self

    def predict_sets(self, test_probs: np.ndarray) -> np.ndarray:
        if self.q_ is None:
            raise RuntimeError("Call fit() before predict_sets().")
        probs = _normalize_probs(test_probs)
        all_scores = compute_lmo_cps_scores(probs, max_intervals=self.max_intervals)
        masks = all_scores <= self.q_
        modes = np.argmax(probs, axis=1)
        for i in range(probs.shape[0]):
            if not np.any(masks[i]):
                masks[i, modes[i]] = True
            # Fill shortest gaps if needed to guarantee <= max_intervals contiguous runs
            masks[i] = _fill_shortest_gaps(masks[i], self.max_intervals)
        return masks


def _fill_shortest_gaps(mask: np.ndarray, max_intervals: int) -> np.ndarray:
    """Fill the shortest gaps in a boolean vector until contiguous runs <= max_intervals."""
    out = mask.copy()
    while True:
        idx = np.flatnonzero(out)
        if idx.size <= 1:
            return out
        gaps: list[tuple[int, int, int]] = []
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a > 1:
                gaps.append((int(b - a - 1), int(a + 1), int(b)))
        num_runs = len(gaps) + 1
        if num_runs <= max_intervals:
            return out
        gaps.sort(key=lambda t: t[0])
        _, start, end = gaps[0]
        out[start:end] = True


class MacroMondrianCRC:
    """Macro-reweighted Conformal Risk Control baseline (unweighted by covariate shift).

    Inspired by Combes, Coeurjolly, and Dervillé (2026): calibrates a single threshold
    lambda over APS sets so the macro-averaged class miscoverage risk is <= alpha.
    """

    def __init__(self, *, alpha: float = 0.10, grid_size: int = 200) -> None:
        self.alpha = float(alpha)
        self.grid_size = int(grid_size)
        self.lambda_hat_: float | None = None

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> "MacroMondrianCRC":
        del sample_weights
        probs = _normalize_probs(cal_probs)
        labels = np.asarray(cal_labels, dtype=int)
        k = probs.shape[1]
        scores = compute_aps_scores(probs)
        true_s = scores[np.arange(len(labels)), labels]

        # Reweight each sample inversely by its class frequency (macro risk)
        present_classes = [c for c in range(k) if np.any(labels == c)]
        n_groups = max(len(present_classes), 1)
        chosen = 1.0
        for lam in np.linspace(0.0, 1.0, self.grid_size + 1):
            group_risks = []
            for c in present_classes:
                idx = labels == c
                misses = np.sum(true_s[idx] > lam)
                n_c = int(np.sum(idx))
                group_risks.append((float(misses) + 1.0) / float(n_c + 1))
            if float(np.mean(group_risks)) <= self.alpha:
                chosen = float(lam)
                break
        if n_groups == 0:
            chosen = 1.0
        self.lambda_hat_ = chosen
        return self

    def predict_sets(self, test_probs: np.ndarray) -> np.ndarray:
        if self.lambda_hat_ is None:
            raise RuntimeError("Call fit() before predict_sets().")
        probs = _normalize_probs(test_probs)
        masks = compute_aps_scores(probs) <= self.lambda_hat_
        modes = np.argmax(probs, axis=1)
        for i in range(probs.shape[0]):
            if not np.any(masks[i]):
                masks[i, modes[i]] = True
        return masks


class DualOCRC:
    """Unsupervised Dual-Shift Ordinal Mondrian Conformal Risk Control."""

    def __init__(
        self,
        *,
        alpha_per_class: list[float] | np.ndarray = (0.12, 0.12, 0.08, 0.05, 0.05),
        referable_threshold: int = 2,
        upward_risk_bias: float = 1.35,
        shrinkage_lambda: float = 20.0,
        use_ordinal: bool = True,
        use_mondrian: bool = True,
        use_shrinkage: bool = True,
    ) -> None:
        self.alpha_per_class = np.asarray(alpha_per_class, dtype=np.float64)
        self.referable_threshold = int(referable_threshold)
        self.upward_risk_bias = float(upward_risk_bias)
        self.shrinkage_lambda = float(shrinkage_lambda)
        self.use_ordinal = bool(use_ordinal)
        self.use_mondrian = bool(use_mondrian)
        self.use_shrinkage = bool(use_shrinkage)
        self.q_pooled_: np.ndarray | None = None
        self.q_per_class_: np.ndarray | None = None
        self.class_ess_: np.ndarray | None = None

    def _scores(self, probs: np.ndarray) -> np.ndarray:
        if self.use_ordinal:
            return compute_ordinal_scores(
                probs,
                referable_threshold=self.referable_threshold,
                upward_risk_bias=self.upward_risk_bias,
            )
        return compute_lac_scores(probs)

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
                f"Expected {k} class alpha values, got {self.alpha_per_class.shape[0]}"
            )

        w = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
        all_scores = self._scores(probs)
        true_scores = all_scores[np.arange(n), labels]

        q_pooled = np.empty(k, dtype=np.float64)
        q_final = np.empty(k, dtype=np.float64)
        class_ess = np.zeros(k, dtype=np.float64)

        for c in range(k):
            alpha_c = float(self.alpha_per_class[c])
            qp = weighted_quantile(true_scores, w, alpha_c)
            q_pooled[c] = qp
            if not self.use_mondrian:
                q_final[c] = min(qp, 1.0)
                continue

            idx = labels == c
            if not np.any(idx):
                q_final[c] = min(qp, 1.0)
                continue

            w_c = w[idx]
            ess_c = effective_sample_size(w_c)
            class_ess[c] = ess_c
            qc = weighted_quantile(true_scores[idx], w_c, alpha_c)
            if not np.isfinite(qc):
                q_final[c] = 1.0
            elif self.use_shrinkage and np.isfinite(qp):
                lam = self.shrinkage_lambda
                q_final[c] = (ess_c * qc + lam * qp) / (ess_c + lam)
            else:
                q_final[c] = qc

        self.q_pooled_ = q_pooled
        self.q_per_class_ = q_final
        self.class_ess_ = class_ess
        return self

    def predict_sets(self, test_probs: np.ndarray) -> np.ndarray:
        if self.q_per_class_ is None:
            raise RuntimeError("Call fit() before predict_sets().")
        probs = _normalize_probs(test_probs)
        all_scores = self._scores(probs)
        raw_masks = all_scores <= self.q_per_class_[None, :]
        modes = np.argmax(probs, axis=1)
        out = np.zeros_like(raw_masks, dtype=bool)
        for i in range(probs.shape[0]):
            if self.use_ordinal:
                out[i] = _enforce_contiguous(raw_masks[i], int(modes[i]))
            else:
                out[i] = raw_masks[i]
                if not np.any(out[i]):
                    out[i, modes[i]] = True
        return out


def route_clinical_triage(
    prediction_sets: np.ndarray,
    quality_scores: np.ndarray | None = None,
    *,
    referable_threshold: int = 2,
    min_gradability_score: float = 0.50,
) -> np.ndarray:
    """Route each scan to AUTO_CLEAR, AUTO_REFER, or DEFER_OPHTHALMOLOGIST."""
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
