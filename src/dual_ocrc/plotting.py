"""Publication-quality 300 DPI PDF + PNG figure generators for DUAL-OCRC."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_dual_ocrc")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DARK = "#0B1F26"
TEAL = "#0D7C7B"
TEAL_LIGHT = "#5AA8A7"
CORAL = "#D95D39"
AMBER = "#C98A12"
SLATE = "#7A9197"
GRID = "#D5E0DE"


def _style_ax(ax) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BCCAC7")
    ax.spines["bottom"].set_color("#BCCAC7")
    ax.tick_params(colors="#34464C", labelsize=8.5)


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_png = out_dir / f"{stem}.png"
    p_pdf = out_dir / f"{stem}.pdf"
    fig.savefig(p_png, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(p_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return [p_png, p_pdf]


def generate_all_figures(
    summary_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    prevalence_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    triage_df: pd.DataFrame,
    out_dir: str | Path,
    *,
    label_tag: str = "",
) -> list[Path]:
    """Render all 6 publication-quality figures to PDF + PNG."""
    out = Path(out_dir)
    saved: list[Path] = []
    suffix = f" ({label_tag})" if label_tag else ""

    # Figure 1: Main method comparison (Worst-class cov, Gap%, Referable FNR)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8), dpi=300)
    names = summary_df["method"].tolist()
    x = np.arange(len(names))
    bar_cols = [TEAL if "DUAL-OCRC" in n else (TEAL_LIGHT if "Weighted" in n else SLATE) for n in names]

    axes[0].bar(x, summary_df["worst_class_coverage"], color=bar_cols, width=0.66, zorder=3)
    axes[0].axhline(0.90, color=CORAL, linestyle="--", linewidth=1.2, label="90% Target")
    axes[0].set_title(f"Worst-Class Coverage{suffix}", fontsize=10, fontweight="bold", color=DARK)
    axes[0].set_ylim(0, 1.15)
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")

    gap_cols = [CORAL if v > 0.0 else TEAL for v in summary_df["gap_violation_rate"]]
    axes[1].bar(x, 100.0 * summary_df["gap_violation_rate"], color=gap_cols, width=0.66, zorder=3)
    axes[1].set_title("Disjoint Gap Violations (%)", fontsize=10, fontweight="bold", color=DARK)

    axes[2].bar(x, summary_df["referable_fnr"], color=bar_cols, width=0.66, zorder=3)
    axes[2].set_title("Referable-DR False-Negative Rate", fontsize=10, fontweight="bold", color=DARK)

    for ax in axes:
        _style_ax(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7.6, rotation=34, ha="right")
    plt.tight_layout(w_pad=2.2)
    saved.extend(_save_both(fig, out, "fig1_method_comparison"))

    # Figure 2: Component-by-component ablation
    fig, ax1 = plt.subplots(figsize=(8.6, 4.3), dpi=300)
    xa = np.arange(len(ablation_df))
    ax1.plot(xa, ablation_df["worst_class_coverage"], marker="o", linewidth=2.2, color=TEAL, label="Worst-Class Coverage")
    ax1.plot(xa, ablation_df["marginal_coverage"], marker="s", linewidth=2.0, linestyle="--", color=DARK, label="Marginal Coverage")
    ax1.axhline(0.90, color=CORAL, linestyle=":", linewidth=1.2, label="90% Reference")
    _style_ax(ax1)
    ax1.set_ylim(0.5, 1.02)
    ax1.set_ylabel("Empirical Coverage", fontweight="bold", color=DARK)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(ablation_df["step"], fontsize=7.8, rotation=20, ha="right")
    ax1.set_title(f"DUAL-OCRC Ablation Progression{suffix}", fontsize=11, fontweight="bold", color=DARK)
    ax1.legend(loc="lower right", frameon=False, fontsize=8.5)
    plt.tight_layout()
    saved.extend(_save_both(fig, out, "fig2_ablation"))

    # Figure 3: Label-shift prevalence sweep (Grades 3-4: 2% -> 20%)
    if not prevalence_df.empty:
        fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=300)
        palette = {"Split CP (LAC)": SLATE, "Vanilla Mondrian": AMBER, "DUAL-OCRC (Ours)": TEAL}
        for method, grp in prevalence_df.groupby("method"):
            ax.plot(100.0 * grp["severe_prevalence"], grp["worst_class_coverage"], marker="o", linewidth=2.2, color=palette.get(method, DARK), label=method)
        ax.axhline(0.90, color=CORAL, linestyle="--", linewidth=1.2, label="90% Target")
        _style_ax(ax)
        ax.set_ylim(0.60, 0.96)
        ax.set_xlabel("Target Severe/Proliferative DR Prevalence (%)", fontweight="bold", color=DARK)
        ax.set_ylabel("Worst-Class Coverage", fontweight="bold", color=DARK)
        ax.set_title(f"Robustness Under Prevalence Shift{suffix}", fontsize=11, fontweight="bold", color=DARK)
        ax.legend(frameon=False, fontsize=8.5, loc="lower center", ncol=2)
        plt.tight_layout()
        saved.extend(_save_both(fig, out, "fig3_prevalence_sweep"))

    # Figure 4: Target batch size m vs. ESS & worst-class coverage
    fig, ax1 = plt.subplots(figsize=(7.6, 4.1), dpi=300)
    ms = batch_df["target_batch_size"].to_numpy()
    ax1.errorbar(ms, batch_df["worst_class_coverage_mean"], yerr=batch_df["worst_class_coverage_std"], marker="o", capsize=3, color=TEAL, linewidth=2.0, label="Worst-Class Coverage")
    ax1.axhline(0.90, color=CORAL, linestyle="--", linewidth=1.1)
    _style_ax(ax1)
    ax1.set_xlabel("Unlabeled Target Batch Size (m)", fontweight="bold", color=DARK)
    ax1.set_ylabel("Worst-Class Coverage", fontweight="bold", color=TEAL)
    ax1.set_ylim(0.5, 1.02)
    ax2 = ax1.twinx()
    ax2.plot(ms, batch_df["ess_mean"], marker="^", linestyle=":", color=AMBER, linewidth=2.0, label="Kish ESS")
    ax2.set_ylabel("Effective Sample Size (ESS)", fontweight="bold", color=AMBER)
    ax2.spines["top"].set_visible(False)
    ax1.set_title(f"Sensitivity to Unlabeled Target Batch Size{suffix}", fontsize=11, fontweight="bold", color=DARK)
    plt.tight_layout()
    saved.extend(_save_both(fig, out, "fig4_batch_size_ess"))

    # Figure 5: Selective triage curve (Workload reduction vs. Auto-Clear error)
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=300)
    ax.plot(100.0 * triage_df["workload_reduction"], 100.0 * triage_df["auto_clear_missed_ref_rate"], marker="o", linewidth=2.2, color=CORAL)
    offsets = [(6, 6), (-36, -14), (8, -14), (-34, 8), (8, 5), (6, 6)]
    for idx_r, (_, row) in enumerate(triage_df.iterrows()):
        ox, oy = offsets[idx_r % len(offsets)]
        ax.annotate(f"τ={row['quality_threshold']:.2f}", (100.0 * row["workload_reduction"], 100.0 * row["auto_clear_missed_ref_rate"]), textcoords="offset points", xytext=(ox, oy), fontsize=7.6, color=DARK)
    _style_ax(ax)
    ax.margins(x=0.12, y=0.16)
    ax.set_xlabel("Ophthalmologist Workload Reduction (%)", fontweight="bold", color=DARK)
    ax.set_ylabel("Auto-Clear Missed Referable DR (%)", fontweight="bold", color=DARK)
    ax.set_title(f"Quality-Gated Selective Triage Trade-Off{suffix}", fontsize=11, fontweight="bold", color=DARK)
    plt.tight_layout()
    saved.extend(_save_both(fig, out, "fig5_triage_curve"))

    # Figure 6: Per-class coverage heatmap (Grades 0-4)
    grade_cols = [c for c in per_class_df.columns if c.startswith("grade_")]
    mat = per_class_df[grade_cols].to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.6, max(4.2, 0.48 * len(per_class_df))), dpi=300)
    im = ax.imshow(mat, vmin=0.55, vmax=1.0, cmap="YlGnBu", aspect="auto")
    ax.set_yticks(np.arange(len(per_class_df)))
    ax.set_yticklabels(per_class_df["method"].tolist(), fontsize=8.5, fontweight="bold", color=DARK)
    ax.set_xticks(np.arange(len(grade_cols)))
    ax.set_xticklabels([f"Grade {c.split('_')[1]}" for c in grade_cols], fontsize=9, fontweight="bold", color=DARK)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color="white" if val > 0.84 else DARK, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Empirical Coverage", fontsize=8.5)
    ax.set_title(f"Per-Grade Coverage Heatmap{suffix}", fontsize=11, fontweight="bold", color=DARK)
    plt.tight_layout()
    saved.extend(_save_both(fig, out, "fig6_per_class_coverage"))

    return saved
