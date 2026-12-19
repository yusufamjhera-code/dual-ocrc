"""Synthetic pipeline verification for DUAL-OCRC (NOT real clinical dataset results).

Simulates a multi-class ordinal DR grading problem (grades 0-4) with:
  1. Covariate shift (camera/lighting embedding shift inducing higher uncertainty)
  2. Label shift (higher prevalence of Severe/Proliferative DR in target clinic)
  3. Ungradable / blurry target scans routed through the quality gate

Run:
    PYTHONPATH=src python3 scripts/run_synthetic_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dual_ocrc import (  # noqa: E402
    DualOCRC,
    SplitConformal,
    estimate_covariate_weights,
    estimate_target_priors_em,
    evaluate_prediction_sets,
    route_clinical_triage,
)


def _simulate_clinic(
    n: int,
    priors: np.ndarray,
    *,
    shift_vec: np.ndarray,
    noise_scale: float,
    ungradable_frac: float,
    rng: np.random.Generator,
    dim: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic (embeddings, probs, labels, quality_scores)."""
    labels = rng.choice(len(priors), size=n, p=priors)
    centers = np.zeros((len(priors), dim), dtype=np.float64)
    for c in range(len(priors)):
        centers[c, c] = 2.0
        centers[c, c + 5] = 0.6 * c

    emb = centers[labels] + shift_vec[None, :] + rng.normal(0.0, noise_scale, size=(n, dim))
    quality = np.clip(rng.normal(0.85, 0.12, size=n), 0.0, 1.0)
    if ungradable_frac > 0:
        bad = rng.random(n) < ungradable_frac
        quality[bad] = rng.uniform(0.05, 0.42, size=int(np.sum(bad)))
        emb[bad] += rng.normal(0.0, 1.5, size=(int(np.sum(bad)), dim))

    # Distance-based logits degraded by low quality and domain shift
    dists = np.linalg.norm(emb[:, None, :] - centers[None, :, :], axis=2)
    temp = 0.75 + 0.6 * (1.0 - quality[:, None])
    probs = softmax(-dists / temp, axis=1)
    return emb, probs, labels, quality


def main() -> None:
    rng = np.random.default_rng(42)
    src_priors = np.array([0.62, 0.12, 0.15, 0.06, 0.05])
    tgt_priors = np.array([0.38, 0.14, 0.22, 0.14, 0.12])
    shift = np.zeros(16, dtype=np.float64)
    shift[:6] = 0.45

    src_emb, src_probs, src_y, _ = _simulate_clinic(
        2000, src_priors, shift_vec=np.zeros(16), noise_scale=0.95, ungradable_frac=0.0, rng=rng
    )
    tgt_emb, tgt_probs, tgt_y, tgt_q = _simulate_clinic(
        1000, tgt_priors, shift_vec=shift, noise_scale=1.25, ungradable_frac=0.12, rng=rng
    )

    weights, ess = estimate_covariate_weights(src_emb, tgt_emb, seed=42)
    est_priors = estimate_target_priors_em(tgt_probs, src_priors)

    print("=== DUAL-OCRC Synthetic Shift Verification (NOT real DR results) ===")
    print(f"Source n={len(src_y)} | Target m={len(tgt_y)} | Covariate-weight ESS={ess:.1f}/{len(src_y)}")
    print(f"True target priors:      {np.round(tgt_priors, 3)}")
    print(f"EM-estimated priors:     {np.round(est_priors, 3)}\n")

    models = [
        ("Split CP (LAC)", SplitConformal(score_type="lac", alpha=0.10), None),
        ("Split CP (APS)", SplitConformal(score_type="aps", alpha=0.10), None),
        ("Vanilla Mondrian (LAC)", SplitConformal(score_type="lac", alpha=0.10, mondrian=True), None),
        ("Weighted Split CP (Ordinal)", SplitConformal(score_type="ordinal", alpha=0.10), weights),
        (
            "DUAL-OCRC (Proposed)",
            DualOCRC(
                alpha_per_class=[0.12, 0.12, 0.08, 0.05, 0.05],
                referable_threshold=2,
                upward_risk_bias=1.35,
                shrinkage_lambda=20.0,
            ),
            weights,
        ),
    ]

    header = f"{'Method':<28} {'MargCov':>8} {'WorstCls':>9} {'SetSz':>6} {'Gap%':>6} {'RefFNR':>7} {'WkldRed':>8}"
    print(header)
    print("-" * len(header))
    for name, model, w in models:
        model.fit(src_probs, src_y, sample_weights=w)
        sets = model.predict_sets(tgt_probs)
        triage = route_clinical_triage(sets, tgt_q, referable_threshold=2, min_gradability_score=0.50)
        m = evaluate_prediction_sets(sets, tgt_y, triage, referable_threshold=2, num_classes=5)
        print(
            f"{name:<28} "
            f"{m['marginal_coverage']:>8.3f} "
            f"{m['worst_class_coverage']:>9.3f} "
            f"{m['avg_set_size']:>6.2f} "
            f"{100.0 * m['gap_violation_rate']:>5.1f}% "
            f"{m['referable_fnr']:>7.3f} "
            f"{100.0 * m['workload_reduction']:>7.1f}%"
        )


if __name__ == "__main__":
    main()
