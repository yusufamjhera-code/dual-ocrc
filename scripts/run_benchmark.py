"""Single CLI entry point for the full DUAL-OCRC benchmark, ablations, stress tests & figures.

Usage:
    # End-to-end synthetic verification (NOT real DR dataset results):
    python3 scripts/run_benchmark.py --mode synthetic --out-dir outputs/synthetic_check

    # Real exported .npz cross-clinic benchmark:
    python3 scripts/run_benchmark.py --mode real \
        --source artifacts/eyepacs_cal_convnext.npz \
        --targets artifacts/aptos_convnext.npz artifacts/idrid_convnext.npz \
                  artifacts/messidor2_convnext.npz artifacts/ddr_convnext.npz \
        --out-dir outputs/real_convnext
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dual_ocrc import (  # noqa: E402
    generate_all_figures,
    load_cohort_npz,
    run_ablation_study,
    run_batch_size_sweep,
    run_cross_clinic_benchmark,
    run_prevalence_sweep,
    run_quality_threshold_sweep,
    simulate_clinic_cohort,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full DUAL-OCRC experimental suite")
    p.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    p.add_argument("--source", type=str, default=None, help="Source calibration .npz (real mode)")
    p.add_argument("--targets", nargs="+", default=None, help="Target clinic .npz files (real mode)")
    p.add_argument("--out-dir", type=str, default="outputs/synthetic_check")
    p.add_argument("--n-repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--debias-source-csv", type=str, default=None, help="Source train manifest CSV to compute capped class weights for post-hoc logit debiasing (zero target labels)")
    p.add_argument("--source-temp-scale", action="store_true", help="Fit source-only temperature T* after debiasing")
    return p.parse_args()


def _run_pair(source, target, out_dir: Path, *, n_repeats: int, seed: int, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Running DUAL-OCRC Suite: {source.name} -> {target.name} ({tag}) ===")
    res = run_cross_clinic_benchmark(source, target, n_repeats=n_repeats, seed=seed)
    ablation_df = run_ablation_study(source, target, seed=seed)
    prev_df = run_prevalence_sweep(source, target, seed=seed)
    batch_df = run_batch_size_sweep(source, target, n_repeats=min(5, n_repeats), seed=seed)
    triage_df = run_quality_threshold_sweep(source, target, seed=seed)

    res["summary"].to_csv(out_dir / "summary.csv", index=False)
    res["raw"].to_csv(out_dir / "raw_splits.csv", index=False)
    res["per_class"].to_csv(out_dir / "per_class_coverage.csv", index=False)
    ablation_df.to_csv(out_dir / "ablation.csv", index=False)
    prev_df.to_csv(out_dir / "prevalence_sweep.csv", index=False)
    batch_df.to_csv(out_dir / "batch_size_sweep.csv", index=False)
    triage_df.to_csv(out_dir / "triage_sweep.csv", index=False)
    with open(out_dir / "diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(res["diagnostics"], f, indent=2)

    figs = generate_all_figures(
        res["summary"], res["per_class"], ablation_df, prev_df, batch_df, triage_df, out_dir / "figures", label_tag=tag
    )
    diag = res["diagnostics"]
    print(
        f"Domain AUC={diag['domain_auc']:.3f} | Mean ESS={diag['mean_ess']:.1f}/{diag['source_n']} | "
        f"EM L1 err={diag['em_l1_error']:.3f} | BBSE L1 err={diag['bbse_l1_error']:.3f}"
    )
    cols = ["method", "marginal_coverage", "worst_class_coverage", "avg_set_size", "gap_violation_rate", "referable_fnr", "workload_reduction"]
    print(res["summary"][cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Saved tables & {len(figs)} figure files -> {out_dir}")


def main() -> None:
    from dual_ocrc import apply_source_logit_debiasing, compute_capped_class_weights  # noqa: E402
    import pandas as pd  # noqa: E402

    args = parse_args()
    out_root = Path(args.out_dir)

    if args.mode == "synthetic":
        shift = np.zeros(16, dtype=np.float64)
        shift[:6] = 0.45
        src = simulate_clinic_cohort(
            "synthetic_source",
            2200,
            np.array([0.62, 0.12, 0.15, 0.06, 0.05]),
            shift_vec=np.zeros(16),
            noise_scale=0.95,
            ungradable_frac=0.0,
            seed=args.seed,
        )
        tgt = simulate_clinic_cohort(
            "synthetic_target",
            1200,
            np.array([0.38, 0.14, 0.22, 0.14, 0.12]),
            shift_vec=shift,
            noise_scale=1.25,
            ungradable_frac=0.12,
            seed=args.seed + 1,
        )
        _run_pair(src, tgt, out_root, n_repeats=args.n_repeats, seed=args.seed, tag="Synthetic Check")
    else:
        if not args.source or not args.targets:
            raise SystemExit("--mode real requires --source and --targets")
        src_base = load_cohort_npz(args.source)
        cls_w = None
        if args.debias_source_csv:
            df_src = pd.read_csv(args.debias_source_csv)
            y_src_all = df_src["label"].to_numpy(dtype=int)
            y_src_all = y_src_all[y_src_all >= 0]
            cls_w = compute_capped_class_weights(y_src_all, num_classes=src_base.probs.shape[1])
            print(f"[debias] Source class weights: {np.round(cls_w, 3)}")
        for t_path in args.targets:
            tgt_base = load_cohort_npz(t_path)
            if cls_w is not None:
                src, tgt, t_star = apply_source_logit_debiasing(
                    src_base, tgt_base, cls_w, temperature_scale=args.source_temp_scale
                )
                print(f"[debias] Applied source-only logit debiasing (T*={t_star:.3f}) for {src.name} -> {tgt.name}")
            else:
                src, tgt = src_base, tgt_base
            _run_pair(src, tgt, out_root / f"{src.name}_to_{tgt.name}", n_repeats=args.n_repeats, seed=args.seed, tag=tgt.name)


if __name__ == "__main__":
    main()
