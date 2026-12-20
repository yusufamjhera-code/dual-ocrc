"""Comprehensive unit and integration tests for DUAL-OCRC."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dual_ocrc import (  # noqa: E402
    DualOCRC,
    LMOCPS,
    MacroMondrianCRC,
    SoftmaxBaseline,
    SplitConformal,
    TriageDecision,
    apply_source_logit_debiasing,
    apply_synthetic_degradation,
    ben_graham_preprocess,
    bootstrap_ci,
    compute_capped_class_weights,
    compute_lmo_cps_scores,
    compute_ordinal_scores,
    count_gap_violations,
    effective_sample_size,
    estimate_covariate_weights,
    estimate_domain_auc,
    estimate_target_priors_bbse,
    estimate_target_priors_em,
    evaluate_prediction_sets,
    expected_calibration_error,
    fragmentation_rate,
    generate_all_figures,
    load_cohort_npz,
    paired_wilcoxon,
    quadratic_weighted_kappa,
    route_clinical_triage,
    run_ablation_study,
    run_batch_size_sweep,
    run_cross_clinic_benchmark,
    run_prevalence_sweep,
    run_quality_threshold_sweep,
    simulate_clinic_cohort,
    weighted_quantile,
)


class TestDualOCRC(unittest.TestCase):
    def test_weighted_quantile_uniform_and_overflow(self) -> None:
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertAlmostEqual(weighted_quantile(scores, None, alpha=0.20, test_weight=1.0), 0.5)
        self.assertTrue(np.isinf(weighted_quantile(scores, None, alpha=0.05, test_weight=1.0)))

    def test_ordinal_scores_are_nested_and_bounded(self) -> None:
        probs = np.array([
            [0.50, 0.05, 0.05, 0.05, 0.35],
            [0.05, 0.20, 0.50, 0.20, 0.05],
        ])
        s = compute_ordinal_scores(probs, referable_threshold=2, upward_risk_bias=1.35)
        self.assertTrue(np.all(s >= 0.0) and np.all(s <= 1.0 + 1e-9))
        self.assertAlmostEqual(s[0, 0], probs[0, 0], places=6)
        self.assertAlmostEqual(s[1, 2], probs[1, 2], places=6)

    def test_dual_ocrc_guarantees_contiguous_intervals(self) -> None:
        rng = np.random.default_rng(7)
        cal_probs = rng.dirichlet(np.ones(5), size=300)
        cal_y = rng.integers(0, 5, size=300)
        test_probs = np.array([
            [0.46, 0.01, 0.01, 0.02, 0.50],
            [0.48, 0.02, 0.00, 0.02, 0.48],
        ])
        model = DualOCRC().fit(cal_probs, cal_y)
        sets = model.predict_sets(test_probs)
        self.assertEqual(count_gap_violations(sets), 0)
        self.assertAlmostEqual(fragmentation_rate(sets), 1.0)
        self.assertTrue(np.all(sets.sum(axis=1) >= 1))

    def test_lmo_cps_respects_interval_budget(self) -> None:
        rng = np.random.default_rng(11)
        cal_probs = rng.dirichlet(np.ones(5), size=200)
        cal_y = rng.integers(0, 5, size=200)
        test_probs = np.array([
            [0.45, 0.01, 0.01, 0.01, 0.52],
            [0.32, 0.01, 0.34, 0.01, 0.32],  # trimodal!
        ])
        scores_m2 = compute_lmo_cps_scores(test_probs, max_intervals=2)
        self.assertTrue(np.all(scores_m2 >= 0.0) and np.all(scores_m2 <= 1.0 + 1e-9))

        m1 = LMOCPS(alpha=0.10, max_intervals=1).fit(cal_probs, cal_y)
        self.assertEqual(count_gap_violations(m1.predict_sets(test_probs)), 0)

        m2 = LMOCPS(alpha=0.10, max_intervals=2).fit(cal_probs, cal_y)
        sets_m2 = m2.predict_sets(test_probs)
        for row in sets_m2:
            prev, runs = False, 0
            for on in row:
                if on and not prev:
                    runs += 1
                prev = bool(on)
            self.assertLessEqual(runs, 2)

    def test_macro_mondrian_crc_and_softmax_baselines(self) -> None:
        rng = np.random.default_rng(21)
        logits = rng.normal(0, 2.0, size=(250, 5))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        y = np.argmax(probs, axis=1)

        sm = SoftmaxBaseline(alpha=0.10, temperature_scale=True).fit(probs, y, cal_logits=logits)
        self.assertTrue(0.15 <= sm.temperature_ <= 8.0)
        self.assertTrue(np.all(sm.predict_sets(probs, test_logits=logits).sum(axis=1) >= 1))

        mcrc = MacroMondrianCRC(alpha=0.10).fit(probs, y)
        sets = mcrc.predict_sets(probs)
        self.assertGreaterEqual(evaluate_prediction_sets(sets, y)["macro_coverage"], 0.85)

    def test_quality_gate_always_defers_ungradable(self) -> None:
        sets = np.array([
            [True, False, False, False, False],
            [True, False, False, False, False],
            [False, False, True, True, False],
            [False, True, True, False, False],
        ])
        quality = np.array([0.20, 0.90, 0.85, 0.95])
        decisions = route_clinical_triage(sets, quality, referable_threshold=2, min_gradability_score=0.5)
        self.assertEqual(decisions[0], TriageDecision.DEFER_OPHTHALMOLOGIST.value)
        self.assertEqual(decisions[1], TriageDecision.AUTO_CLEAR.value)
        self.assertEqual(decisions[2], TriageDecision.AUTO_REFER.value)
        self.assertEqual(decisions[3], TriageDecision.DEFER_OPHTHALMOLOGIST.value)

    def test_shift_estimators_em_bbse_and_domain_auc(self) -> None:
        rng = np.random.default_rng(123)
        z_src = rng.normal(0.0, 1.0, size=(200, 8))
        z_tgt = rng.normal(0.8, 1.0, size=(150, 8))
        w, ess = estimate_covariate_weights(z_src, z_tgt, w_min=0.2, w_max=5.0)
        self.assertEqual(w.shape, (200,))
        self.assertTrue(np.all(w >= 0.2) and np.all(w <= 5.0))
        self.assertAlmostEqual(effective_sample_size(np.ones(50)), 50.0)
        self.assertGreater(estimate_domain_auc(z_src, z_tgt), 0.70)

        src_p = np.array([0.5, 0.5])
        src_probs = np.vstack([np.tile([0.9, 0.1], (50, 1)), np.tile([0.1, 0.9], (50, 1))])
        src_y = np.array([0] * 50 + [1] * 50)
        tgt_probs = np.vstack([np.tile([0.9, 0.1], (80, 1)), np.tile([0.1, 0.9], (20, 1))])

        em = estimate_target_priors_em(tgt_probs, src_p)
        bbse = estimate_target_priors_bbse(src_probs, src_y, tgt_probs)
        self.assertAlmostEqual(float(em.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(bbse.sum()), 1.0, places=6)
        self.assertGreater(em[0], 0.70)
        self.assertGreater(bbse[0], 0.70)

    def test_npz_loader_validation_and_preprocessing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cohort.npz"
            np.savez_compressed(
                p,
                embeddings=np.ones((6, 4), dtype=np.float32),
                logits=np.zeros((6, 5), dtype=np.float32),
                labels=np.array([0, 1, 2, 3, 4, -1], dtype=np.int64),
                quality_scores=np.array([0.9, 0.8, 0.7, 0.9, 0.85, 0.1], dtype=np.float32),
            )
            clean = load_cohort_npz(p, keep_ungradable=False)
            full = load_cohort_npz(p, keep_ungradable=True)
            self.assertEqual(len(clean.labels), 5)
            self.assertEqual(len(full.labels), 6)

            bad = Path(tmp) / "bad.npz"
            emb = np.ones((2, 4), dtype=np.float32)
            emb[0, 0] = np.nan
            np.savez_compressed(bad, embeddings=emb, logits=np.zeros((2, 5)), labels=np.array([0, 1]))
            with self.assertRaises(ValueError):
                load_cohort_npz(bad)

        img = np.full((128, 128, 3), 120, dtype=np.uint8)
        pp = ben_graham_preprocess(img, out_size=64)
        deg = apply_synthetic_degradation(pp, blur_sigma=1.5, brightness=0.7, noise_std=5.0)
        self.assertEqual(pp.shape, (64, 64, 3))
        self.assertEqual(deg.shape, (64, 64, 3))

    def test_source_logit_debiasing(self) -> None:
        src = simulate_clinic_cohort("s", 300, np.array([0.6, 0.1, 0.15, 0.08, 0.07]), shift_vec=np.zeros(16), noise_scale=0.9, ungradable_frac=0.0, seed=3)
        tgt = simulate_clinic_cohort("t", 150, np.array([0.4, 0.15, 0.2, 0.15, 0.1]), shift_vec=np.zeros(16), noise_scale=1.0, ungradable_frac=0.0, seed=4)
        cw = compute_capped_class_weights(src.labels, num_classes=5)
        self.assertTrue(np.all(cw >= 0.5) and np.all(cw <= 8.0))
        src_d, tgt_d, t_star = apply_source_logit_debiasing(src, tgt, cw, temperature_scale=True)
        self.assertTrue(0.15 <= t_star <= 8.0)
        self.assertAlmostEqual(float(src_d.probs.sum(axis=1).mean()), 1.0, places=6)
        self.assertAlmostEqual(float(tgt_d.probs.sum(axis=1).mean()), 1.0, places=6)

    def test_metrics_and_stats_helpers(self) -> None:
        probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.2]])
        y = np.array([0, 1, 0])
        self.assertLess(expected_calibration_error(probs, y), 0.25)
        self.assertAlmostEqual(quadratic_weighted_kappa(y, np.argmax(probs, axis=1)), 1.0)
        mean, lo, hi = bootstrap_ci(np.array([0.8, 0.85, 0.9, 0.88]), n_resamples=200)
        self.assertTrue(lo <= mean <= hi)
        self.assertAlmostEqual(paired_wilcoxon(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])), 1.0)

    def test_end_to_end_benchmark_and_figures(self) -> None:
        shift = np.zeros(16)
        shift[:5] = 0.4
        src = simulate_clinic_cohort("src", 400, np.array([0.5, 0.15, 0.15, 0.1, 0.1]), shift_vec=np.zeros(16), noise_scale=0.9, ungradable_frac=0.0, seed=1)
        tgt = simulate_clinic_cohort("tgt", 250, np.array([0.35, 0.15, 0.2, 0.15, 0.15]), shift_vec=shift, noise_scale=1.1, ungradable_frac=0.1, seed=2)

        res = run_cross_clinic_benchmark(src, tgt, n_repeats=3, bootstrap_resamples=100, seed=1)
        abl = run_ablation_study(src, tgt, seed=1)
        prv = run_prevalence_sweep(src, tgt, severe_fracs=(0.05, 0.15), sample_size=150, seed=1)
        bat = run_batch_size_sweep(src, tgt, batch_sizes=(50, 100), n_repeats=2, seed=1)
        trg = run_quality_threshold_sweep(src, tgt, thresholds=(0.0, 0.5), seed=1)

        self.assertEqual(len(res["summary"]), 10)
        self.assertEqual(len(abl), 7)
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_all_figures(res["summary"], res["per_class"], abl, prv, bat, trg, tmp, label_tag="Test")
            self.assertEqual(len(paths), 12)  # 6 figures * (PNG + PDF)
            for p in paths:
                self.assertTrue(p.exists() and p.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
