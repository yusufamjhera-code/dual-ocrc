"""Full benchmark runner: baselines, ablations, stress tests, and paired statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .conformal import (
    DualOCRC,
    LMOCPS,
    MacroMondrianCRC,
    SoftmaxBaseline,
    SplitConformal,
    route_clinical_triage,
)
from .data import CohortData
from .metrics import (
    bootstrap_ci,
    evaluate_prediction_sets,
    expected_calibration_error,
    paired_wilcoxon,
    quadratic_weighted_kappa,
)
from .shifts import (
    estimate_covariate_weights,
    estimate_domain_auc,
    estimate_target_priors_bbse,
    estimate_target_priors_em,
)


def _build_methods(alpha_default: float, alpha_per_class: list[float], referable_threshold: int, upward_risk_bias: float, shrinkage_lambda: float):
    """Return ordered list of (display_name, factory_fn, uses_cov_weights, is_softmax)."""
    return [
        ("Softmax", lambda: SoftmaxBaseline(alpha=alpha_default, temperature_scale=False), False, True),
        ("Temp Scaling", lambda: SoftmaxBaseline(alpha=alpha_default, temperature_scale=True), False, True),
        ("Split CP (LAC)", lambda: SplitConformal(score_type="lac", alpha=alpha_default), False, False),
        ("Split CP (APS)", lambda: SplitConformal(score_type="aps", alpha=alpha_default), False, False),
        ("Ordinal CP (M=1)", lambda: SplitConformal(score_type="ordinal", alpha=alpha_default, referable_threshold=referable_threshold), False, False),
        ("LMO-CPS (M=2)", lambda: LMOCPS(alpha=alpha_default, max_intervals=2), False, False),
        ("Vanilla Mondrian", lambda: SplitConformal(score_type="lac", alpha=alpha_default, mondrian=True), False, False),
        ("Macro Mondrian CRC", lambda: MacroMondrianCRC(alpha=alpha_default), False, False),
        ("Weighted Ordinal CP", lambda: SplitConformal(score_type="ordinal", alpha=alpha_default, referable_threshold=referable_threshold), True, False),
        (
            "DUAL-OCRC (Ours)",
            lambda: DualOCRC(
                alpha_per_class=alpha_per_class,
                referable_threshold=referable_threshold,
                upward_risk_bias=upward_risk_bias,
                shrinkage_lambda=shrinkage_lambda,
            ),
            True,
            False,
        ),
    ]


def run_cross_clinic_benchmark(
    source: CohortData,
    target: CohortData,
    *,
    n_repeats: int = 10,
    cal_frac: float = 0.7,
    alpha_default: float = 0.10,
    alpha_per_class: list[float] | None = None,
    referable_threshold: int = 2,
    upward_risk_bias: float = 1.35,
    shrinkage_lambda: float = 20.0,
    min_gradability_score: float = 0.50,
    seed: int = 42,
    bootstrap_resamples: int = 500,
) -> dict[str, object]:
    """Run repeated paired cross-clinic calibration evaluations with statistical tests."""
    alpha_cls = alpha_per_class or [0.12, 0.12, 0.08, 0.05, 0.05]
    num_classes = source.probs.shape[1]
    rng = np.random.default_rng(seed)

    domain_auc = estimate_domain_auc(source.embeddings, target.embeddings, seed=seed)
    source_priors = np.bincount(source.labels, minlength=num_classes).astype(np.float64)
    source_priors = source_priors / max(source_priors.sum(), 1.0)
    true_tgt_priors = np.bincount(target.labels, minlength=num_classes).astype(np.float64)
    true_tgt_priors = true_tgt_priors / max(true_tgt_priors.sum(), 1.0)
    em_priors = estimate_target_priors_em(target.probs, source_priors)
    bbse_priors = estimate_target_priors_bbse(source.probs, source.labels, target.probs)

    methods = _build_methods(alpha_default, alpha_cls, referable_threshold, upward_risk_bias, shrinkage_lambda)
    records: list[dict[str, object]] = []
    per_class_acc: dict[str, list[dict[int, float]]] = {m[0]: [] for m in methods}
    ess_list: list[float] = []

    for rep in range(n_repeats):
        rep_seed = int(rng.integers(0, 1_000_000))
        sub_rng = np.random.default_rng(rep_seed)
        cal_size = max(50, int(len(source.labels) * cal_frac))
        cal_idx = sub_rng.choice(len(source.labels), size=cal_size, replace=False)
        tgt_idx = sub_rng.choice(len(target.labels), size=len(target.labels), replace=True)

        w_cov, ess = estimate_covariate_weights(
            source.embeddings[cal_idx], target.embeddings[tgt_idx], seed=rep_seed
        )
        ess_list.append(ess)

        for name, factory, use_w, is_sm in methods:
            model = factory()
            if is_sm:
                model.fit(source.probs[cal_idx], source.labels[cal_idx], cal_logits=source.logits[cal_idx])
                sets = model.predict_sets(target.probs[tgt_idx], test_logits=target.logits[tgt_idx])
            else:
                model.fit(source.probs[cal_idx], source.labels[cal_idx], sample_weights=(w_cov if use_w else None))
                sets = model.predict_sets(target.probs[tgt_idx])

            triage = route_clinical_triage(
                sets,
                target.quality_scores[tgt_idx],
                referable_threshold=referable_threshold,
                min_gradability_score=min_gradability_score,
            )
            m = evaluate_prediction_sets(
                sets,
                target.labels[tgt_idx],
                triage,
                referable_threshold=referable_threshold,
                num_classes=num_classes,
            )
            per_class_acc[name].append(m["per_class_coverage"])  # type: ignore[arg-type]
            records.append(
                {
                    "repeat": rep,
                    "method": name,
                    "marginal_coverage": m["marginal_coverage"],
                    "macro_coverage": m["macro_coverage"],
                    "worst_class_coverage": m["worst_class_coverage"],
                    "avg_set_size": m["avg_set_size"],
                    "gap_violation_rate": m["gap_violation_rate"],
                    "mean_intervals": m["mean_intervals"],
                    "referable_fnr": m["referable_fnr"],
                    "workload_reduction": m["workload_reduction"],
                    "auto_clear_missed_ref_rate": m["auto_clear_missed_ref_rate"],
                }
            )

    raw_df = pd.DataFrame(records)
    ours_worst = raw_df[raw_df["method"] == "DUAL-OCRC (Ours)"]["worst_class_coverage"].to_numpy()
    ours_fnr = raw_df[raw_df["method"] == "DUAL-OCRC (Ours)"]["referable_fnr"].to_numpy()

    summary_rows: list[dict[str, object]] = []
    for name, _, _, _ in methods:
        sub = raw_df[raw_df["method"] == name]
        mc_mean, mc_lo, mc_hi = bootstrap_ci(sub["marginal_coverage"].to_numpy(), n_resamples=bootstrap_resamples, seed=seed)
        wc_mean, wc_lo, wc_hi = bootstrap_ci(sub["worst_class_coverage"].to_numpy(), n_resamples=bootstrap_resamples, seed=seed)
        p_worst = 1.0 if name == "DUAL-OCRC (Ours)" else paired_wilcoxon(ours_worst, sub["worst_class_coverage"].to_numpy())
        p_fnr = 1.0 if name == "DUAL-OCRC (Ours)" else paired_wilcoxon(ours_fnr, sub["referable_fnr"].to_numpy())
        summary_rows.append(
            {
                "method": name,
                "marginal_coverage": mc_mean,
                "marginal_ci_lo": mc_lo,
                "marginal_ci_hi": mc_hi,
                "macro_coverage": float(sub["macro_coverage"].mean()),
                "worst_class_coverage": wc_mean,
                "worst_ci_lo": wc_lo,
                "worst_ci_hi": wc_hi,
                "avg_set_size": float(sub["avg_set_size"].mean()),
                "gap_violation_rate": float(sub["gap_violation_rate"].mean()),
                "mean_intervals": float(sub["mean_intervals"].mean()),
                "referable_fnr": float(sub["referable_fnr"].mean()),
                "workload_reduction": float(sub["workload_reduction"].mean()),
                "auto_clear_missed_ref_rate": float(sub["auto_clear_missed_ref_rate"].mean()),
                "wilcoxon_p_worst_vs_ours": p_worst,
                "wilcoxon_p_fnr_vs_ours": p_fnr,
            }
        )

    per_class_rows = []
    for name, dicts in per_class_acc.items():
        row: dict[str, object] = {"method": name}
        for c in range(num_classes):
            vals = [d[c] for d in dicts if c in d]
            row[f"grade_{c}"] = float(np.mean(vals)) if vals else float("nan")
        per_class_rows.append(row)

    target_preds = np.argmax(target.probs, axis=1)
    diagnostics = {
        "source_name": source.name,
        "target_name": target.name,
        "source_n": int(len(source.labels)),
        "target_m": int(len(target.labels)),
        "domain_auc": domain_auc,
        "mean_ess": float(np.mean(ess_list)),
        "source_ece": expected_calibration_error(source.probs, source.labels),
        "target_ece": expected_calibration_error(target.probs, target.labels),
        "source_qwk": quadratic_weighted_kappa(source.labels, np.argmax(source.probs, axis=1)),
        "target_qwk": quadratic_weighted_kappa(target.labels, target_preds),
        "source_priors": source_priors.tolist(),
        "true_target_priors": true_tgt_priors.tolist(),
        "em_estimated_priors": em_priors.tolist(),
        "bbse_estimated_priors": bbse_priors.tolist(),
        "em_l1_error": float(np.sum(np.abs(em_priors - true_tgt_priors))),
        "bbse_l1_error": float(np.sum(np.abs(bbse_priors - true_tgt_priors))),
    }

    return {
        "summary": pd.DataFrame(summary_rows),
        "raw": raw_df,
        "per_class": pd.DataFrame(per_class_rows),
        "diagnostics": diagnostics,
    }


def run_ablation_study(
    source: CohortData,
    target: CohortData,
    *,
    alpha_per_class: list[float] | None = None,
    referable_threshold: int = 2,
    upward_risk_bias: float = 1.35,
    shrinkage_lambda: float = 20.0,
    min_gradability_score: float = 0.50,
    seed: int = 42,
) -> pd.DataFrame:
    """Component-by-component ablation from base Split CP to full DUAL-OCRC."""
    alpha_cls = alpha_per_class or [0.12, 0.12, 0.08, 0.05, 0.05]
    w_cov, ess = estimate_covariate_weights(source.embeddings, target.embeddings, seed=seed)
    configs = [
        ("1. Base LAC (unweighted, no ord/mond)", dict(use_ordinal=False, use_mondrian=False, use_shrinkage=False, upward_risk_bias=1.0), False, False),
        ("2. + Ordinal Contiguous Score", dict(use_ordinal=True, use_mondrian=False, use_shrinkage=False, upward_risk_bias=1.0), False, False),
        ("3. + Upward Referable-DR Bias", dict(use_ordinal=True, use_mondrian=False, use_shrinkage=False, upward_risk_bias=upward_risk_bias), False, False),
        ("4. + Mondrian Per-Class Quantiles", dict(use_ordinal=True, use_mondrian=True, use_shrinkage=False, upward_risk_bias=upward_risk_bias), False, False),
        ("5. + ESS Rare-Class Shrinkage", dict(use_ordinal=True, use_mondrian=True, use_shrinkage=True, upward_risk_bias=upward_risk_bias), False, False),
        ("6. + Covariate Weights w(x)", dict(use_ordinal=True, use_mondrian=True, use_shrinkage=True, upward_risk_bias=upward_risk_bias), True, False),
        ("7. + Quality Gate (Full DUAL-OCRC)", dict(use_ordinal=True, use_mondrian=True, use_shrinkage=True, upward_risk_bias=upward_risk_bias), True, True),
    ]
    rows = []
    for label, kw, use_w, use_q in configs:
        model = DualOCRC(
            alpha_per_class=alpha_cls,
            referable_threshold=referable_threshold,
            shrinkage_lambda=shrinkage_lambda,
            **kw,
        ).fit(source.probs, source.labels, sample_weights=(w_cov if use_w else None))
        sets = model.predict_sets(target.probs)
        q_scores = target.quality_scores if use_q else None
        triage = route_clinical_triage(
            sets, q_scores, referable_threshold=referable_threshold, min_gradability_score=min_gradability_score
        )
        m = evaluate_prediction_sets(sets, target.labels, triage, referable_threshold=referable_threshold, num_classes=source.probs.shape[1])
        rows.append(
            {
                "step": label,
                "ess": ess if use_w else float(len(source.labels)),
                "marginal_coverage": m["marginal_coverage"],
                "worst_class_coverage": m["worst_class_coverage"],
                "avg_set_size": m["avg_set_size"],
                "gap_violation_rate": m["gap_violation_rate"],
                "referable_fnr": m["referable_fnr"],
                "workload_reduction": m["workload_reduction"],
                "auto_clear_missed_ref_rate": m["auto_clear_missed_ref_rate"],
            }
        )
    return pd.DataFrame(rows)


def run_prevalence_sweep(
    source: CohortData,
    target: CohortData,
    *,
    severe_fracs: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20),
    sample_size: int = 800,
    seed: int = 42,
) -> pd.DataFrame:
    """Stress test worst-class coverage & FNR as Grades 3-4 prevalence shifts (2% -> 20%)."""
    rng = np.random.default_rng(seed)
    idx_nonsev = np.flatnonzero(target.labels < 3)
    idx_sev = np.flatnonzero(target.labels >= 3)
    rows = []
    if idx_nonsev.size == 0 or idx_sev.size == 0:
        return pd.DataFrame(rows)

    for frac in severe_fracs:
        n_sev = max(10, int(round(sample_size * frac)))
        n_non = max(10, sample_size - n_sev)
        pick = np.concatenate([
            rng.choice(idx_nonsev, size=n_non, replace=True),
            rng.choice(idx_sev, size=n_sev, replace=True),
        ])
        w_cov, ess = estimate_covariate_weights(source.embeddings, target.embeddings[pick], seed=seed)
        for name, model, w in [
            ("Split CP (LAC)", SplitConformal(score_type="lac", alpha=0.10), None),
            ("Vanilla Mondrian", SplitConformal(score_type="lac", alpha=0.10, mondrian=True), None),
            ("DUAL-OCRC (Ours)", DualOCRC(), w_cov),
        ]:
            model.fit(source.probs, source.labels, sample_weights=w)
            sets = model.predict_sets(target.probs[pick])
            m = evaluate_prediction_sets(sets, target.labels[pick], referable_threshold=2, num_classes=source.probs.shape[1])
            rows.append(
                {
                    "severe_prevalence": frac,
                    "method": name,
                    "ess": ess if w is not None else float(len(source.labels)),
                    "marginal_coverage": m["marginal_coverage"],
                    "worst_class_coverage": m["worst_class_coverage"],
                    "referable_fnr": m["referable_fnr"],
                }
            )
    return pd.DataFrame(rows)


def run_batch_size_sweep(
    source: CohortData,
    target: CohortData,
    *,
    batch_sizes: tuple[int, ...] = (50, 100, 250, 500, 1000),
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure weight ESS and coverage stability across unlabeled target batch sizes m."""
    rng = np.random.default_rng(seed)
    rows = []
    for m_size in batch_sizes:
        ess_vals, marg_vals, worst_vals = [], [], []
        for r in range(n_repeats):
            pick = rng.choice(len(target.labels), size=m_size, replace=(m_size > len(target.labels)))
            w_cov, ess = estimate_covariate_weights(source.embeddings, target.embeddings[pick], seed=seed + r)
            model = DualOCRC().fit(source.probs, source.labels, sample_weights=w_cov)
            sets = model.predict_sets(target.probs)
            metrics = evaluate_prediction_sets(sets, target.labels, referable_threshold=2, num_classes=source.probs.shape[1])
            ess_vals.append(ess)
            marg_vals.append(metrics["marginal_coverage"])
            worst_vals.append(metrics["worst_class_coverage"])
        rows.append(
            {
                "target_batch_size": m_size,
                "ess_mean": float(np.mean(ess_vals)),
                "ess_std": float(np.std(ess_vals)),
                "marginal_coverage_mean": float(np.mean(marg_vals)),
                "worst_class_coverage_mean": float(np.mean(worst_vals)),
                "worst_class_coverage_std": float(np.std(worst_vals)),
            }
        )
    return pd.DataFrame(rows)


def run_quality_threshold_sweep(
    source: CohortData,
    target: CohortData,
    *,
    thresholds: tuple[float, ...] = (0.0, 0.25, 0.40, 0.50, 0.65, 0.80),
    seed: int = 42,
) -> pd.DataFrame:
    """Sweep image-gradability deferral threshold to build the safety-workload curve."""
    w_cov, _ = estimate_covariate_weights(source.embeddings, target.embeddings, seed=seed)
    model = DualOCRC().fit(source.probs, source.labels, sample_weights=w_cov)
    sets = model.predict_sets(target.probs)
    rows = []
    for thr in thresholds:
        triage = route_clinical_triage(sets, target.quality_scores, referable_threshold=2, min_gradability_score=thr)
        m = evaluate_prediction_sets(sets, target.labels, triage, referable_threshold=2, num_classes=source.probs.shape[1])
        rows.append(
            {
                "quality_threshold": thr,
                "defer_rate": m["defer_rate"],
                "workload_reduction": m["workload_reduction"],
                "auto_clear_missed_ref_rate": m["auto_clear_missed_ref_rate"],
            }
        )
    return pd.DataFrame(rows)
