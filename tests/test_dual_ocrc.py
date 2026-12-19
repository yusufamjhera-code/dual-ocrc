"""Unit tests for DUAL-OCRC mathematical and clinical-routing invariants."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dual_ocrc import (  # noqa: E402
    DualOCRC,
    SplitConformal,
    TriageDecision,
    compute_ordinal_scores,
    effective_sample_size,
    estimate_covariate_weights,
    estimate_target_priors_em,
    evaluate_prediction_sets,
    route_clinical_triage,
    weighted_quantile,
)
from dual_ocrc.metrics import count_gap_violations  # noqa: E402


class TestDualOCRC(unittest.TestCase):
    def test_weighted_quantile_uniform_and_overflow(self) -> None:
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        q = weighted_quantile(scores, None, alpha=0.20, test_weight=1.0)
        self.assertAlmostEqual(q, 0.5)
        # Very small alpha with finite calibration mass returns +inf for validity
        q_inf = weighted_quantile(scores, None, alpha=0.05, test_weight=1.0)
        self.assertTrue(np.isinf(q_inf))

    def test_ordinal_scores_are_nested_and_bounded(self) -> None:
        probs = np.array([
            [0.50, 0.05, 0.05, 0.05, 0.35],  # bimodal extreme distribution
            [0.05, 0.20, 0.50, 0.20, 0.05],
        ])
        s = compute_ordinal_scores(probs, referable_threshold=2, upward_risk_bias=1.35)
        self.assertTrue(np.all(s >= 0.0) and np.all(s <= 1.0 + 1e-9))
        # Mode always has minimum score equal to its own probability
        self.assertAlmostEqual(s[0, 0], probs[0, 0], places=6)
        self.assertAlmostEqual(s[1, 2], probs[1, 2], places=6)

    def test_dual_ocrc_guarantees_contiguous_intervals(self) -> None:
        rng = np.random.default_rng(7)
        cal_probs = rng.dirichlet(np.ones(5), size=300)
        cal_y = rng.integers(0, 5, size=300)
        # Strongly bimodal test probs that break unordered CP contiguity
        test_probs = np.array([
            [0.46, 0.01, 0.01, 0.02, 0.50],
            [0.48, 0.02, 0.00, 0.02, 0.48],
        ])
        model = DualOCRC()
        model.fit(cal_probs, cal_y)
        sets = model.predict_sets(test_probs)
        self.assertEqual(count_gap_violations(sets), 0)
        self.assertTrue(np.all(sets.sum(axis=1) >= 1))

    def test_quality_gate_always_defers_ungradable(self) -> None:
        sets = np.array([
            [True, False, False, False, False],  # would be AUTO_CLEAR if gradable
            [True, False, False, False, False],
            [False, False, True, True, False],   # AUTO_REFER
            [False, True, True, False, False],   # crosses {1,2} -> DEFER
        ])
        quality = np.array([0.20, 0.90, 0.85, 0.95])
        decisions = route_clinical_triage(sets, quality, referable_threshold=2, min_gradability_score=0.5)
        self.assertEqual(decisions[0], TriageDecision.DEFER_OPHTHALMOLOGIST.value)
        self.assertEqual(decisions[1], TriageDecision.AUTO_CLEAR.value)
        self.assertEqual(decisions[2], TriageDecision.AUTO_REFER.value)
        self.assertEqual(decisions[3], TriageDecision.DEFER_OPHTHALMOLOGIST.value)

    def test_shift_estimators_sanity(self) -> None:
        rng = np.random.default_rng(123)
        z_src = rng.normal(0.0, 1.0, size=(200, 8))
        z_tgt = rng.normal(0.5, 1.0, size=(150, 8))
        w, ess = estimate_covariate_weights(z_src, z_tgt, w_min=0.2, w_max=5.0)
        self.assertEqual(w.shape, (200,))
        self.assertTrue(np.all(w >= 0.2) and np.all(w <= 5.0))
        self.assertGreater(ess, 1.0)
        self.assertLessEqual(ess, 200.0 + 1e-6)
        self.assertAlmostEqual(effective_sample_size(np.ones(50)), 50.0)

        src_p = np.array([0.5, 0.5])
        tgt_probs = np.vstack([np.tile([0.9, 0.1], (80, 1)), np.tile([0.1, 0.9], (20, 1))])
        est = estimate_target_priors_em(tgt_probs, src_p)
        self.assertAlmostEqual(float(est.sum()), 1.0, places=6)
        self.assertGreater(est[0], 0.7)

    def test_metrics_and_split_cp_fit(self) -> None:
        rng = np.random.default_rng(0)
        probs = rng.dirichlet([3, 1, 1, 1, 1], size=100)
        y = np.argmax(probs, axis=1)
        cp = SplitConformal(score_type="aps", alpha=0.10, mondrian=True).fit(probs, y)
        sets = cp.predict_sets(probs)
        m = evaluate_prediction_sets(sets, y, referable_threshold=2, num_classes=5)
        self.assertGreaterEqual(m["marginal_coverage"], 0.85)


if __name__ == "__main__":
    unittest.main()
