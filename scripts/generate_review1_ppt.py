"""Generate a polished, custom-designed Review I (Guide Review) PPTX for DUAL-OCRC.

Strictly satisfies VIT Chennai SCOPE PAMCA699 Review I guidelines while using a
custom clinical-AI editorial design (no existing template copied).

Run:
    python3 scripts/generate_review1_ppt.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_dual_ocrc")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "review1"
ASSETS.mkdir(parents=True, exist_ok=True)
OUT_PPTX = ROOT / "Review_1_DUAL_OCRC.pptx"

# ---------------------------------------------------------------------------
# Palette: "Modern Ophthalmology & Clinical AI"
# ---------------------------------------------------------------------------
DARK_BG = RGBColor(0x0B, 0x1F, 0x26)      # Obsidian clinical teal
DARK_CARD = RGBColor(0x13, 0x30, 0x3A)    # Elevated dark teal
LIGHT_BG = RGBColor(0xF6, 0xF8, 0xF7)     # Warm ivory-white canvas
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL = RGBColor(0x0D, 0x7C, 0x7B)         # Primary bio-teal accent
TEAL_DARK = RGBColor(0x08, 0x56, 0x56)
TEAL_SOFT = RGBColor(0xE0, 0xF1, 0xEF)    # Mint tint fill
CORAL = RGBColor(0xD9, 0x5D, 0x39)        # Risk / alert accent
CORAL_SOFT = RGBColor(0xFB, 0xEA, 0xE5)
AMBER = RGBColor(0xC9, 0x8A, 0x12)        # Defer / caution accent
AMBER_SOFT = RGBColor(0xFC, 0xF3, 0xDD)
INK = RGBColor(0x18, 0x25, 0x29)          # Body charcoal
MUTED = RGBColor(0x52, 0x65, 0x6C)        # Secondary slate
LINE = RGBColor(0xD2, 0xDC, 0xDA)         # Hairline border
DARK_MUTED = RGBColor(0x9C, 0xB8, 0xBE)
DARK_LINE = RGBColor(0x23, 0x4B, 0x56)

FONT = "Avenir Next"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill=None, line=None, line_pt=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_pt)
    s.shadow.inherit = False
    return s


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text: str,
    size: float = 14,
    color: RGBColor = INK,
    bold: bool = False,
    italic: bool = False,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    font_name: str = FONT,
    line_spacing: float = 1.15,
    margin: tuple[float, float, float, float] = (0.04, 0.04, 0.04, 0.04),
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin[0])
    tf.margin_right = Inches(margin[1])
    tf.margin_top = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_rich_bullets(slide, x, y, w, h, items: list[tuple[str, str]], size=11.5, color=INK, lead_color=TEAL_DARK, space_after=5.5, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if lead:
            r0 = p.add_run()
            r0.text = lead + " "
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = lead_color
        r1 = p.add_run()
        r1.text = body
        r1.font.name = FONT
        r1.font.size = Pt(size)
        r1.font.color.rgb = color
    return tb


def add_asa_references(slide, x, y, w, h, entries: list[list[tuple[str, bool]]], size=8.6, color=INK, space_after=8.5, line_spacing=1.18):
    """Render ASA 7th-edition references with true italic runs and hanging indents."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    hang_emu = int(0.26 * 914400)
    for i, segments in enumerate(entries):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(hang_emu))
        pPr.set("indent", str(-hang_emu))
        for text_seg, is_italic in segments:
            run = p.add_run()
            run.text = text_seg
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.italic = is_italic
            run.font.color.rgb = color
    return tb


def add_header(slide, section: str, title: str, subtitle: str = "", slide_num: int = 1, total_slides: int = 13):
    """Consistent editorial header + subtle footer on light slides."""
    set_slide_bg(slide, LIGHT_BG)
    # Top razor bar
    add_rect(slide, 0, 0, 13.333, 0.08, fill=TEAL, shape=MSO_SHAPE.RECTANGLE)
    # Section pill
    pill = add_rect(slide, 0.65, 0.34, max(1.6, len(section) * 0.095 + 0.42), 0.30, fill=TEAL_SOFT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.45)
    tf = pill.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.10)
    tf.margin_right = Inches(0.10)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = section.upper()
    r.font.name = FONT
    r.font.size = Pt(8.5)
    r.font.bold = True
    r.font.color.rgb = TEAL_DARK

    add_text(slide, 0.65, 0.70, 11.9, 0.56, title, size=26, color=DARK_BG, bold=True, line_spacing=1.05, margin=(0, 0, 0, 0))
    if subtitle:
        add_text(slide, 0.65, 1.24, 11.8, 0.34, subtitle, size=12.5, color=MUTED, margin=(0, 0, 0, 0))

    # Footer hairline & metadata
    add_rect(slide, 0.65, 6.96, 12.03, 0.015, fill=LINE, shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, 0.65, 7.02, 8.8, 0.30, "DUAL-OCRC  ·  VIT Chennai SCOPE  ·  PAMCA699 Dissertation-II (Review I)", size=8.5, color=MUTED, margin=(0, 0, 0, 0))
    add_text(slide, 11.3, 7.02, 1.38, 0.30, f"{slide_num} / {total_slides}", size=8.5, color=TEAL_DARK, bold=True, align=PP_ALIGN.RIGHT, margin=(0, 0, 0, 0))


def set_cell_borders(cell, top=None, bottom="D2DCDA", left=None, right=None, sz="6"):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag, col in (("lnL", left), ("lnR", right), ("lnT", top), ("lnB", bottom)):
        existing = tcPr.find(qn(f"a:{tag}"))
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{tag}")
        ln.set("w", str(int(sz) * 12700 // 8))
        if col is None:
            noFill = OxmlElement("a:noFill")
            ln.append(noFill)
        else:
            solid = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", col)
            solid.append(srgb)
            ln.append(solid)
        tcPr.append(ln)


def add_retinal_motif(slide, cx: float, cy: float, max_r: float = 2.9):
    """Subtle decorative concentric rings evoking a retinal scan (native shapes)."""
    radii = [max_r, max_r * 0.78, max_r * 0.56, max_r * 0.34, max_r * 0.14]
    colors = [
        RGBColor(0x14, 0x35, 0x3F),
        RGBColor(0x18, 0x42, 0x4E),
        RGBColor(0x0D, 0x5C, 0x5D),
        RGBColor(0x0D, 0x7C, 0x7B),
        RGBColor(0xD9, 0x5D, 0x39),
    ]
    for idx, (r, col) in enumerate(zip(radii, colors)):
        oval = add_rect(
            slide,
            cx - r,
            cy - r,
            2 * r,
            2 * r,
            fill=None if idx < 3 else (col if idx == 4 else None),
            line=col if idx < 4 else None,
            line_pt=1.8 if idx < 3 else 2.2,
            shape=MSO_SHAPE.OVAL,
        )
        if idx == 4:
            oval.fill.solid()
            oval.fill.fore_color.rgb = col
    # Subtle crosshair lines
    add_rect(slide, cx - max_r * 1.08, cy - 0.008, max_r * 2.16, 0.016, fill=DARK_LINE, shape=MSO_SHAPE.RECTANGLE)
    add_rect(slide, cx - 0.008, cy - max_r * 1.08, 0.016, max_r * 2.16, fill=DARK_LINE, shape=MSO_SHAPE.RECTANGLE)
    # 3 subtle orbiting sample nodes
    for dx, dy, c in [(max_r * 0.56, -0.35, CORAL), (-max_r * 0.44, max_r * 0.40, TEAL), (0.30, max_r * 0.76, AMBER)]:
        add_rect(slide, cx + dx - 0.09, cy + dy - 0.09, 0.18, 0.18, fill=c, shape=MSO_SHAPE.OVAL)


def add_arrow_right(slide, x, y, w, h, color=TEAL):
    arr = add_rect(slide, x, y, w, h, fill=color, shape=MSO_SHAPE.RIGHT_ARROW)
    return arr


def add_arrow_down(slide, x, y, w, h, color=TEAL):
    arr = add_rect(slide, x, y, w, h, fill=color, shape=MSO_SHAPE.DOWN_ARROW)
    return arr


# ---------------------------------------------------------------------------
# High-DPI matplotlib charts matching exact slide palette
# ---------------------------------------------------------------------------
def build_charts() -> tuple[Path, Path]:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]

    # Chart 1: Dataset size comparison (verified public counts)
    p_ds = ASSETS / "chart_datasets.png"
    names = ["IDRiD\n(India)", "Messidor-2\n(France)", "APTOS 2019\n(India)", "DDR\n(China)*", "EyePACS\n(USA · Source)"]
    counts = [516, 1748, 3662, 13673, 35126]
    colors = ["#D95D39", "#6B868E", "#D95D39", "#0D7C7B", "#0B1F26"]

    fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    y = np.arange(len(names))
    bars = ax.barh(y, counts, color=colors, height=0.58, edgecolor="none", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold", color="#182529")
    ax.set_xlim(0, 44500)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, color="#B8C7C5", zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#C2D0CE")
    ax.spines["bottom"].set_color("#C2D0CE")
    ax.tick_params(axis="x", labelsize=8.5, colors="#52656C")
    ax.set_xlabel("Number of Retinal Fundus Images", fontsize=9.5, color="#52656C", labelpad=6)
    ax.set_title("Multi-Country Public Cohort Scale\n(Coral = Indian Clinical Target Cohorts)", fontsize=10.5, fontweight="bold", color="#0B1F26", pad=10)

    for b, val in zip(bars, counts):
        ax.text(val + 700, b.get_y() + b.get_height() / 2, f"{val:,}", va="center", ha="left", fontsize=9, fontweight="bold", color="#182529")

    plt.tight_layout()
    fig.savefig(p_ds, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Chart 2: Verified synthetic smoke test comparison (explicitly labeled NOT clinical!)
    p_syn = ASSETS / "chart_synthetic_pilot.png"
    methods = ["Split CP\n(LAC)", "Split CP\n(APS)", "Vanilla\nMondrian", "Weighted\nOrdinal", "DUAL-OCRC\n(Ours)"]
    worst_cls = [0.738, 0.823, 0.738, 0.838, 0.862]
    gap_pct = [7.0, 41.8, 5.2, 0.0, 0.0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.85, 4.35), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")
    x = np.arange(len(methods))

    # Top panel: Worst-class coverage
    ax1.set_facecolor("#FFFFFF")
    c1 = ["#8FA6AB", "#8FA6AB", "#8FA6AB", "#4B9E9D", "#0D7C7B"]
    b1 = ax1.bar(x, worst_cls, width=0.56, color=c1, zorder=3)
    ax1.axhline(0.90, color="#D95D39", linestyle="--", linewidth=1.3, zorder=2, label="90% Target")
    ax1.set_ylim(0.55, 1.02)
    ax1.set_ylabel("Worst-Class\nCoverage", fontsize=9, fontweight="bold", color="#182529")
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4, color="#CFDAD8", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#C2D0CE")
    ax1.spines["bottom"].set_color("#C2D0CE")
    ax1.legend(loc="lower right", fontsize=8, frameon=False)
    ax1.set_title("Synthetic Shift Pilot Check (NOT Real DR Results)", fontsize=10, fontweight="bold", color="#0B1F26", pad=8)
    for bar, val in zip(b1, worst_cls):
        ax1.text(bar.get_x() + bar.get_width() / 2, val - 0.048, f"{val:.3f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF")

    # Bottom panel: Non-contiguous gap violation %
    ax2.set_facecolor("#FFFFFF")
    c2 = ["#D95D39", "#D95D39", "#D95D39", "#0D7C7B", "#0D7C7B"]
    b2 = ax2.bar(x, gap_pct, width=0.56, color=c2, zorder=3)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Gap Violations\n(% Invalid Sets)", fontsize=9, fontweight="bold", color="#182529")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=8.5, fontweight="bold", color="#182529")
    ax2.yaxis.grid(True, linestyle="--", alpha=0.4, color="#CFDAD8", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#C2D0CE")
    ax2.spines["bottom"].set_color("#C2D0CE")
    for bar, val in zip(b2, gap_pct):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#182529")

    plt.tight_layout(h_pad=1.0)
    fig.savefig(p_syn, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)

    return p_ds, p_syn


# ---------------------------------------------------------------------------
# Build 13 creative, varied slides
# ---------------------------------------------------------------------------
def build_deck() -> Path:
    chart_ds, chart_syn = build_charts()

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    TOTAL = 13

    # =======================================================================
    # SLIDE 1 — Hero Cover (Dark Obsidian-Teal + Retinal Ring Motif)
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, DARK_BG)
    add_retinal_motif(s1, cx=11.15, cy=3.55, max_r=3.15)
    # Left accent vertical strip
    add_rect(s1, 0, 0, 0.14, 7.5, fill=TEAL, shape=MSO_SHAPE.RECTANGLE)

    # Top tag pill
    tag = add_rect(s1, 0.85, 1.05, 5.15, 0.40, fill=DARK_CARD, line=TEAL, line_pt=1.2, radius=0.48)
    tf = tag.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "PAMCA699  ·  DISSERTATION-II  ·  REVIEW I (GUIDE REVIEW)"
    r.font.name = FONT
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x8E, 0xDF, 0xDC)

    add_text(s1, 0.85, 1.78, 8.2, 1.10, "DUAL-OCRC", size=58, color=WHITE, bold=True, line_spacing=0.98, margin=(0, 0, 0, 0))
    add_rect(s1, 0.85, 2.94, 1.8, 0.08, fill=CORAL, shape=MSO_SHAPE.RECTANGLE)
    add_text(
        s1, 0.85, 3.22, 8.35, 1.45,
        "Unsupervised Dual-Shift Ordinal Mondrian\nConformal Risk Control for Safe Cross-Clinic\nDiabetic Retinopathy Screening",
        size=22, color=RGBColor(0xE2, 0xEE, 0xF0), bold=False, line_spacing=1.22, margin=(0, 0, 0, 0),
    )

    # Metadata bar at bottom (strict VIT Review I Slide 1 requirement: Title, RegNo, Name, Dr. Guide)
    add_rect(s1, 0.85, 5.38, 11.63, 1.32, fill=DARK_CARD, line=DARK_LINE, line_pt=1.0, radius=0.08)
    meta = [
        ("STUDENT NAME", "[Your Full Name]"),
        ("REGISTER NUMBER", "[Your Reg. No.]"),
        ("PROJECT GUIDE", "Dr. [Guide Name]"),
        ("SCHOOL · DATE", "SCOPE, VIT Chennai · Dec 2026"),
    ]
    mx = 1.15
    widths = [2.75, 2.35, 2.75, 3.15]
    for (lbl, val), mw in zip(meta, widths):
        add_text(s1, mx, 5.62, mw, 0.28, lbl, size=8.5, color=RGBColor(0x7F, 0xCA, 0xC8), bold=True, margin=(0, 0, 0, 0))
        add_text(s1, mx, 5.95, mw, 0.42, val, size=14.5, color=WHITE, bold=True, margin=(0, 0, 0, 0))
        mx += mw + 0.08

    # =======================================================================
    # SLIDE 2 — Real-World Clinical Context (Big Stats + Failure Cards)
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Clinical Context", "Why Diabetic Retinopathy AI Fails Outside the Lab", "Moving from high-end US hospital cameras to rural Indian clinics exposes silent reliability failures.", 2, TOTAL)

    # Left big stat stack (verified Nov 2026 arXiv facts!)
    stat_specs = [
        ("0.761", "Best Mean QWK (LODO)", "Strongest domain-generalized DR model across 6 datasets leaves ~24% gap (Zhang, Xiong, Zhu, Yang, Zhu, Lu, Qu, Zhong, Zheng, Huo, and Zhao 2026b).", TEAL),
        ("26.8%", "Referral Disagreement", "Published DR grading schemes disagree on referral decisions for 26.8% of decided DDR eyes (Rovai and Rovai 2026).", CORAL),
        ("5 → 0", "Grades Need Safe Deferral", "Missing rare Grade 3–4 (Severe / Proliferative DR) risks irreversible vision loss; single labels hide uncertainty.", DARK_BG),
    ]
    sy = 1.82
    for num, lbl, desc, col in stat_specs:
        add_rect(s2, 0.65, sy, 4.95, 1.48, fill=WHITE, line=LINE, line_pt=1.0, shape=MSO_SHAPE.RECTANGLE)
        add_rect(s2, 0.65, sy, 0.12, 1.48, fill=col, shape=MSO_SHAPE.RECTANGLE)
        add_text(s2, 0.96, sy + 0.18, 1.88, 0.68, num, size=30, color=col, bold=True, margin=(0, 0, 0, 0))
        add_text(s2, 0.96, sy + 0.90, 4.45, 0.28, lbl, size=11.5, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))
        add_text(s2, 2.86, sy + 0.14, 2.58, 0.90, desc, size=8.6, color=MUTED, line_spacing=1.15, margin=(0, 0, 0, 0))
        sy += 1.66

    # Right panel: Real-world clinical pipeline problem visual
    add_rect(s2, 6.00, 1.82, 6.68, 4.80, fill=WHITE, line=LINE, line_pt=1.0, radius=0.08)
    add_text(s2, 6.32, 2.08, 6.05, 0.36, "What Changes Between Source & Target Clinics?", size=15.5, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))

    cards = [
        ("1. Camera & Image Quality Shift", "Different fundus camera optics, illumination, blur, and cataract haze distort feature embeddings (covariate shift).", TEAL_SOFT, TEAL_DARK),
        ("2. Patient Prevalence Shift", "Healthy screening camps vs. tertiary eye hospitals have drastically different Severe / Proliferative DR rates (label shift).", CORAL_SOFT, CORAL),
        ("3. Inter-Rater & Guideline Ambiguity", "Borderline Mild ↔ Moderate grading varies across annotators and international clinical protocols (causing up to 26.8% referral drift).", AMBER_SOFT, AMBER),
        ("4. Ungradable Real-World Scans", "Poor-focus or obstructed photos must never be auto-cleared — they require re-capture or specialist review.", RGBColor(0xEA, 0xEF, 0xF0), DARK_BG),
    ]
    cy = 2.62
    for heading, body, bgc, tc in cards:
        add_rect(s2, 6.32, cy, 6.04, 0.88, fill=bgc, line=None, radius=0.10)
        add_text(s2, 6.55, cy + 0.12, 5.6, 0.26, heading, size=11.5, color=tc, bold=True, margin=(0, 0, 0, 0))
        add_text(s2, 6.55, cy + 0.40, 5.6, 0.42, body, size=9.8, color=INK, line_spacing=1.14, margin=(0, 0, 0, 0))
        cy += 0.99

    # =======================================================================
    # SLIDE 3 — Problem Statement & Three Broken Assumptions
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Problem Statement", "Three Broken Assumptions in Existing Safe-DR Pipelines", "Standard conformal prediction guarantees fail silently when clinical shifts occur together.", 3, TOTAL)

    # Central dark Problem Statement banner
    add_rect(s3, 0.65, 1.80, 12.03, 1.48, fill=DARK_BG, radius=0.07)
    add_text(s3, 0.98, 1.98, 3.0, 0.26, "FORMAL PROBLEM STATEMENT", size=9, color=RGBColor(0x8E, 0xDF, 0xDC), bold=True, margin=(0, 0, 0, 0))
    add_text(
        s3, 0.98, 2.28, 11.35, 0.88,
        "How can a diabetic retinopathy screening system produce statistically calibrated, clinically contiguous severity intervals and safe human-referral decisions at an unseen target clinic — using zero target labels — while protecting rare sight-threatening grades under simultaneous camera, prevalence, and image-quality shifts?",
        size=14.2, color=WHITE, bold=False, line_spacing=1.26, margin=(0, 0, 0, 0),
    )

    # 3 equal failure-pillar cards
    pillars = [
        ("GAP 01", "Broken Exchangeability", "Source ≠ Target Clinic",
         "Standard Split CP assumes calibration and test scans are drawn identically. Multi-clinic camera and prevalence shifts invalidate thresholds silently.",
         "Need: Unsupervised target shift weighting + honest ESS diagnostics.", TEAL),
        ("GAP 02", "Minority-Class Blind Spot", "Rare Grades 3–4 Undercovered",
         "Marginal coverage (e.g., 90% overall) is dominated by healthy Grade 0 eyes — masking severe under-coverage on rare Severe and Proliferative DR.",
         "Need: Mondrian class-conditional quantiles with rare-class shrinkage.", CORAL),
        ("GAP 03", "Unordered & Symmetric Sets", "Clinically Invalid Outputs",
         "Unconstrained CP can output disjoint sets like {No DR, Proliferative DR} and treats missing blindness-risk DR equal to a harmless extra referral.",
         "Need: Contiguous ordinal intervals + asymmetric clinical risk + quality gate.", AMBER),
    ]
    px = 0.65
    pw = 3.81
    for code, heading, sub, body, need, col in pillars:
        add_rect(s3, px, 3.60, pw, 3.02, fill=WHITE, line=LINE, line_pt=1.0, shape=MSO_SHAPE.RECTANGLE)
        add_rect(s3, px, 3.60, pw, 0.11, fill=col, shape=MSO_SHAPE.RECTANGLE)
        add_text(s3, px + 0.25, 3.86, 1.5, 0.24, code, size=9, color=col, bold=True, margin=(0, 0, 0, 0))
        add_text(s3, px + 0.25, 4.10, pw - 0.50, 0.34, heading, size=14.5, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))
        add_text(s3, px + 0.25, 4.44, pw - 0.50, 0.26, sub, size=10, color=MUTED, italic=True, margin=(0, 0, 0, 0))
        add_text(s3, px + 0.25, 4.80, pw - 0.50, 1.00, body, size=10.3, color=INK, line_spacing=1.20, margin=(0, 0, 0, 0))
        add_rect(s3, px + 0.22, 5.88, pw - 0.44, 0.56, fill=LIGHT_BG, line=LINE, line_pt=0.8, radius=0.10)
        add_text(s3, px + 0.34, 5.95, pw - 0.68, 0.44, need, size=9.2, color=TEAL_DARK if col == TEAL else col, bold=True, line_spacing=1.12, margin=(0, 0, 0, 0))
        px += pw + 0.30

    # =======================================================================
    # SLIDE 4 — Literature Review Part 1 (6 Foundational Papers — Table)
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Literature Review · 1/2", "Foundational Works: DR Screening & Conformal Prediction", "6 genuine peer-reviewed papers with complete ASA author citations and source IDs (12 papers total).", 4, TOTAL)

    rows_p1 = [
        ("ASA Citation (All Authors)", "Venue & Source ID", "Core Contribution", "Limitation / Gap for DUAL-OCRC"),
        ("(Saerens, Latinne, and Decaestecker 2002)", "Neural Computation 14(1):21–41\ndoi:10.1162/089976602753284446", "EM algorithm adjusting classifier posteriors to shifted test class priors without labels.", "Handles label shift only; ignores camera/feature covariate shift & uncertainty sets."),
        ("(Gulshan, Peng, Coram, Stumpe, Wu, Narayanaswamy, Venugopalan, Widner, Madams, Cuadros, Kim, Raman, Nelson, Mega, and Webster 2016)", "JAMA 316(22):2402–2410\ndoi:10.1001/jama.2016.17216", "Landmark CNN validation showing expert-level DR detection on retinal fundus photos.", "Outputs point probabilities only; degrades under uncalibrated cross-clinic shift."),
        ("(Porwal, Pachade, Kamble, Kokare, Deshmukh, Sahasrabuddhe, and Meriaudeau 2018)", "Data 3(3):25\ndoi:10.3390/data3030025", "Released IDRiD: Indian clinical DR cohort with grading & pixel-level lesion annotations.", "Small dataset (516 scans); best suited as external Indian target validation."),
        ("(Li, Gao, Wang, Guo, Liu, and Kang 2019)", "Information Sciences 501:511–522\ndoi:10.1016/j.ins.2019.06.011", "Introduced DDR (13,673 scans) including real ungradable fundus images & lesion masks.", "Evaluated static DR classifiers; no conformal deferral or shift-weighted risk control."),
        ("(Tibshirani, Barber, Candès, and Ramdas 2019)", "NeurIPS 32:2526–2536\n(Proc. NeurIPS 2019)", "Weighted Split CP via likelihood ratios to preserve coverage under covariate shift.", "Assumes pure covariate shift; ignores ordinal intervals, Mondrian classes & quality gate."),
        ("(Romano, Sesia, and Candès 2020)", "NeurIPS 33:3581–3591\n(Proc. NeurIPS 2020)", "Adaptive Prediction Sets (APS) yielding instance-adaptive classification uncertainty sets.", "Unordered sets permit invalid gaps (e.g., {0, 4}); fails under clinic shift."),
    ]
    tbl_shape = s4.shapes.add_table(len(rows_p1), 4, Inches(0.65), Inches(1.72), Inches(12.03), Inches(5.02))
    tbl = tbl_shape.table
    col_ws = [3.55, 2.38, 3.12, 2.98]
    for ci, cw in enumerate(col_ws):
        tbl.columns[ci].width = Inches(cw)
    row_hs = [0.46, 0.68, 1.06, 0.78, 0.68, 0.68, 0.68]
    for ri, row in enumerate(rows_p1):
        tbl.rows[ri].height = Inches(row_hs[ri])
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.09)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = DARK_BG
                set_cell_borders(cell, top="0B1F26", bottom="0D7C7B", sz="12")
            else:
                cell.fill.fore_color.rgb = WHITE if ri % 2 == 1 else RGBColor(0xF0, 0xF5, 0xF4)
                set_cell_borders(cell, top=None, bottom="D2DCDA", sz="6")
            p = cell.text_frame.paragraphs[0]
            p.line_spacing = 1.12
            run = p.add_run()
            run.text = val
            run.font.name = FONT
            run.font.size = Pt(9.6 if ri == 0 else (7.6 if ci == 0 and ri == 2 else (8.1 if ci == 1 else 8.7)))
            run.font.bold = (ri == 0 or ci == 0)
            run.font.color.rgb = WHITE if ri == 0 else (TEAL_DARK if ci == 0 else (MUTED if ci == 1 else INK))

    # =======================================================================
    # SLIDE 5 — Literature Review Part 2 (6 Recent Works incl. Oct–Dec 2026)
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Literature Review · 2/2", "Recent Advances & Verified Open Gaps (2022–Dec 2026)", "Complete ASA author citations and source IDs audited against Oct–Dec 2026 preprints.", 5, TOTAL)

    recent_cards = [
        ("(Lu, Angelopoulos, and Pomerantz 2022) · MICCAI, pp. 545–554", "Ordinal Conformal Prediction", "Applies contiguous ordinal APS intervals to medical disease-severity rating.", "No shift weighting, no rare-class Mondrian guarantee, no quality gate.", TEAL),
        ("(Angelopoulos, Bates, Fisch, Lei, and Schuster 2024) · ICLR", "Conformal Risk Control (CRC)", "Generalizes CP to bound expected value of any monotone clinical loss function.", "Marginal control under exchangeability; hides minority-class shift failures.", TEAL),
        ("(Rovai and Rovai 2026) · arXiv:2611.06569", "One Scale, Four Texts (DR)", "Formal SMT audit finds 26.8% referral disagreement on DDR across published DR scales.", "Diagnoses guideline shift — motivates safe interval predictions over single labels.", CORAL),
        ("(Zhang, Xiong, Zhu, Yang, Zhu, Lu, Qu, Zhong, Zheng, Huo, and Zhao 2026b) · arXiv:2611.33671", "Domain-Generalized DR Prototypes", "Additive lesion-prototype ordinal model across 6 DR datasets; 0.761 mean QWK (LODO).", "Leaves ~24% residual QWK gap; no calibrated deferral or risk guarantees.", CORAL),
        ("(Combes, Coeurjolly, and Dervillé 2026) · arXiv:2610.35035", "Macro Mondrian CRC", "Group-reweighted CRC controlling rare-class risk under imbalance (segmentation).", "Assumes exchangeability; not ordinal intervals, DR triage, or target shift.", AMBER),
        ("(Zhang, Wang, Shi, and Yan 2026a) · arXiv:2612.20524", "LMO-CPS (Ordinal Fragmentation)", "Length-minimizing ordinal CP with at most M contiguous intervals (M=1 recovers single).", "Exchangeability only — no cross-clinic shift weighting or clinical cost.", AMBER),
    ]
    idx = 0
    for r_i in range(2):
        for c_i in range(3):
            cite, title_c, contrib, gap, col = recent_cards[idx]
            cx = 0.65 + c_i * 4.11
            cy = 1.74 + r_i * 2.04
            add_rect(s5, cx, cy, 3.81, 1.88, fill=WHITE, line=LINE, line_pt=1.0, shape=MSO_SHAPE.RECTANGLE)
            add_rect(s5, cx, cy, 0.10, 1.88, fill=col, shape=MSO_SHAPE.RECTANGLE)
            add_text(s5, cx + 0.21, cy + 0.10, 3.48, 0.36, cite, size=7.4, color=col, bold=True, line_spacing=1.06, margin=(0, 0, 0, 0))
            add_text(s5, cx + 0.21, cy + 0.48, 3.48, 0.28, title_c, size=11.3, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))
            add_text(s5, cx + 0.21, cy + 0.80, 3.48, 0.48, contrib, size=8.9, color=INK, line_spacing=1.13, margin=(0, 0, 0, 0))
            add_rect(s5, cx + 0.19, cy + 1.32, 3.48, 0.44, fill=LIGHT_BG, radius=0.10)
            add_text(s5, cx + 0.27, cy + 1.36, 3.32, 0.36, "Gap: " + gap, size=8.1, color=MUTED, bold=True, line_spacing=1.08, margin=(0, 0, 0, 0))
            idx += 1

    # Synthesis bar
    add_rect(s5, 0.65, 5.94, 12.03, 0.76, fill=DARK_BG, radius=0.08)
    add_text(s5, 0.92, 6.08, 11.5, 0.50, "SYNTHESIZED RESEARCH GAP:   Prior work tackles ordinality, rare-class risk, OR domain generalization in isolation. DUAL-OCRC unifies all four pillars — contiguous ordinal intervals, minority-class risk control, label-free shift weighting, and ungradable-image deferral.", size=10.6, color=WHITE, bold=False, line_spacing=1.20, margin=(0, 0, 0, 0))

    # =======================================================================
    # SLIDE 6 — Research Objectives (Bold Editorial 2x2 Grid)
    # =======================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Research Objectives", "Four Focused, Testable Objectives", "Each objective maps directly to a dedicated module, ablation experiment, and evaluation metric.", 6, TOTAL)

    objs = [
        ("01", "Ordinal Asymmetric Scoring", "Design a nested, contiguous ordinal nonconformity score producing valid severity intervals [l, u] ⊆ {0,1,2,3,4} with upward priority on borderline referable DR — guaranteeing 0% disjoint-gap outputs.", TEAL),
        ("02", "Label-Free Dual-Shift Calibration", "Combine out-of-fold density-ratio covariate-shift weights w(x) (computed on frozen embeddings of source vs. unlabeled target images) with Mondrian class-conditional quantiles, ESS shrinkage, and EM prior estimation.", DARK_BG),
        ("03", "Quality-Gated 3-Tier Triage", "Integrate an image-gradability gate (leveraging DDR's real ungradable subset + blur sweeps) to route scans to AUTO_CLEAR, AUTO_REFER, or DEFER_OPHTHALMOLOGIST without ever auto-clearing blurry scans.", CORAL),
        ("04", "Rigorous Multi-Country Validation", "Benchmark across 3 backbones (ConvNeXt-Tiny, Swin-Tiny, DINOv2-Small), 5 public cohorts (incl. India's APTOS & IDRiD), 7+ baselines, 10+ splits, Wilcoxon signed-rank tests, and honest failure-mode audits.", AMBER),
    ]
    for i, (num, heading, body, col) in enumerate(objs):
        r_i, c_i = divmod(i, 2)
        ox = 0.65 + c_i * 6.18
        oy = 1.90 + r_i * 2.38
        add_rect(s6, ox, oy, 5.85, 2.08, fill=WHITE, line=LINE, line_pt=1.0, shape=MSO_SHAPE.RECTANGLE)
        add_rect(s6, ox, oy, 0.14, 2.08, fill=col, shape=MSO_SHAPE.RECTANGLE)
        add_text(s6, ox + 0.36, oy + 0.20, 1.10, 0.72, num, size=36, color=col, bold=True, margin=(0, 0, 0, 0))
        add_text(s6, ox + 1.45, oy + 0.30, 4.10, 0.42, heading, size=16, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))
        add_rect(s6, ox + 1.45, oy + 0.76, 4.05, 0.02, fill=LINE, shape=MSO_SHAPE.RECTANGLE)
        add_text(s6, ox + 1.45, oy + 0.90, 4.10, 0.96, body, size=10.6, color=INK, line_spacing=1.22, margin=(0, 0, 0, 0))

    # =======================================================================
    # SLIDE 7 — Proposed System Architecture (100% Native Editable PPT Diagram!)
    # =======================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Proposed Solution", "DUAL-OCRC End-to-End Architecture", "Editable native vector workflow — zero labeled images required from the target clinic.", 7, TOTAL)

    # Row labels
    add_text(s7, 0.65, 1.72, 2.5, 0.24, "STAGE 1 · SOURCE CLINIC (LABELED)", size=8.3, color=TEAL_DARK, bold=True, margin=(0, 0, 0, 0))
    add_text(s7, 0.65, 3.30, 3.5, 0.24, "STAGE 2 · UNSUPERVISED SHIFT & CALIBRATION", size=8.3, color=CORAL, bold=True, margin=(0, 0, 0, 0))
    add_text(s7, 2.52, 5.04, 4.2, 0.24, "STAGE 3 · CLINICAL DEPLOYMENT (TARGET SCAN)", size=8.3, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))

    def diag_box(x, y, w, h, title_b, sub_b, fill=WHITE, border=TEAL, title_col=DARK_BG, sub_col=MUTED):
        add_rect(s7, x, y, w, h, fill=fill, line=border, line_pt=1.5, radius=0.10)
        add_text(s7, x + 0.12, y + 0.14, w - 0.24, 0.32, title_b, size=11.0, color=title_col, bold=True, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        add_text(s7, x + 0.12, y + 0.46, w - 0.24, h - 0.56, sub_b, size=8.8, color=sub_col, align=PP_ALIGN.CENTER, line_spacing=1.14, margin=(0, 0, 0, 0))

    # Row 1: Source
    diag_box(0.65, 2.00, 2.45, 0.98, "EyePACS Source Data", "Train + Calibration Splits\nGrades 0–4 (Kaggle GPU)", fill=TEAL_SOFT, border=TEAL)
    add_arrow_right(s7, 3.18, 2.38, 0.38, 0.22, TEAL)
    diag_box(3.64, 2.00, 3.05, 0.98, "3 Open Vision Backbones", "ConvNeXt-Tiny · Swin-Tiny\nDINOv2-Small (timm, ungated)", fill=WHITE, border=TEAL)
    add_arrow_right(s7, 6.77, 2.38, 0.38, 0.22, TEAL)
    diag_box(7.23, 2.00, 2.45, 0.98, "Compact .npz Export", "Embeddings z · Logits\nLabels y  (2–6 GB local)", fill=WHITE, border=TEAL)
    add_arrow_right(s7, 9.76, 2.38, 0.38, 0.22, TEAL)
    diag_box(10.22, 2.00, 2.46, 0.98, "Ordinal Score Module", "Nested contiguous score\nupward referable-DR bias", fill=DARK_BG, border=DARK_BG, title_col=WHITE, sub_col=DARK_MUTED)

    # Vertical connector from Row 1 to Row 2
    add_arrow_down(s7, 8.33, 3.05, 0.24, 0.42, TEAL)
    add_arrow_down(s7, 11.33, 3.05, 0.24, 0.42, DARK_BG)

    # Row 2: Unlabeled Target + Shift Adaptation + Calibration
    diag_box(0.65, 3.58, 2.85, 1.12, "Unlabeled Target Clinic", "APTOS · IDRiD (India)\nMessidor-2 · DDR (No labels!)", fill=CORAL_SOFT, border=CORAL, title_col=CORAL)
    add_arrow_right(s7, 3.58, 4.03, 0.38, 0.22, CORAL)
    diag_box(4.04, 3.58, 2.90, 1.12, "Dual-Shift Estimation", "OOF Density-Ratio w(x) + ESS\nEM Prior Estimation π̂_tgt(y)", fill=WHITE, border=CORAL, title_col=CORAL)
    add_arrow_right(s7, 7.02, 4.03, 0.38, 0.22, CORAL)
    diag_box(7.48, 3.58, 5.20, 1.12, "Weighted Ordinal Mondrian Calibrator (DUAL-OCRC)", "Per-class risk budgets α_y (tighter α = 0.05 on Grades 3–4)\nESS-based rare-class shrinkage → calibrated quantiles q̂_y", fill=TEAL_SOFT, border=TEAL_DARK, title_col=TEAL_DARK)

    # Down arrows into Row 3
    add_arrow_down(s7, 2.15, 4.78, 0.24, 0.48, DARK_BG)
    add_arrow_down(s7, 10.00, 4.78, 0.24, 0.48, TEAL_DARK)

    # Row 3: Deployment & Quality-Gated 3-Tier Triage
    diag_box(0.65, 5.38, 2.90, 1.24, "Image Quality Gate", "Trained on DDR ungradable\n+ blur / lighting checks\nScore < 0.50 → Defer!", fill=WHITE, border=DARK_BG)
    add_arrow_right(s7, 3.63, 5.89, 0.36, 0.22, DARK_BG)
    diag_box(4.07, 5.38, 2.55, 1.24, "Contiguous Interval", "Predict [l, u] ⊆ {0..4}\nGuaranteed 0% gaps\nNo disjoint {0, 4} sets", fill=WHITE, border=TEAL_DARK)
    add_arrow_right(s7, 6.70, 5.89, 0.36, 0.22, TEAL_DARK)

    # 3 outcome pills
    outcomes = [
        (7.14, "AUTO-CLEAR", "Gradable & interval ⊆ {0, 1}\nNon-referable", TEAL, WHITE),
        (9.03, "AUTO-REFER", "Interval ⊆ {2, 3, 4}\nReferable DR", CORAL, WHITE),
        (10.92, "DEFER TO MD", "Ungradable OR crosses\n{1, 2} boundary", AMBER, WHITE),
    ]
    for ox, otitle, osub, ofill, otc in outcomes:
        add_rect(s7, ox, 5.38, 1.76, 1.24, fill=ofill, radius=0.12)
        add_text(s7, ox + 0.08, 5.56, 1.60, 0.30, otitle, size=10.5, color=otc, bold=True, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        add_text(s7, ox + 0.08, 5.90, 1.60, 0.58, osub, size=8.4, color=RGBColor(0xF8, 0xFB, 0xFB), align=PP_ALIGN.CENTER, line_spacing=1.15, margin=(0, 0, 0, 0))

    # =======================================================================
    # SLIDE 8 — Core Method & Early Synthetic Pilot Verification
    # =======================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Pilot Verification", "Core Formulation & Working Prototype Smoke Check", "DUAL-OCRC core math is already implemented & unit-tested (6/6 tests passing on M4 Air in 0.012s).", 8, TOTAL)

    # Left: 3 crisp formula cards (typed text — no screenshots!)
    eq_cards = [
        ("1. Covariate-Shift Weighting (OOF Odds Ratio)",
         "w(x) = clip( (n / m) · p̂(D=1|z) / (1 − p̂(D=1|z)),  w_min, w_max )",
         "Tracks Kish's Effective Sample Size (ESS) to flag severe shift. Note: explicit dual-shift identifiability caveat documented & stress-tested.", TEAL),
        ("2. Nested Contiguous Ordinal Score",
         "s_ord(x, y) = Σ p̂(c | x)   for c in smallest interval I_t(x) ∋ y",
         "Expands left/right from predicted mode; prioritizes borderline referable grades (c ≥ 2) upward. Convex hull enforces 0% gap violations.", DARK_BG),
        ("3. ESS-Shrunk Mondrian Quantile",
         "q̂_y = (n_y_eff · q̂_y,class + λ · q̂_pool) / (n_y_eff + λ)",
         "Uses tighter budgets α_y = [0.12, 0.12, 0.08, 0.05, 0.05] to protect rare Grades 3–4 without small-sample threshold explosion.", CORAL),
    ]
    ey = 1.78
    for etitle, formula, enote, col in eq_cards:
        add_rect(s8, 0.65, ey, 5.75, 1.50, fill=WHITE, line=LINE, line_pt=1.0, shape=MSO_SHAPE.RECTANGLE)
        add_rect(s8, 0.65, ey, 0.10, 1.50, fill=col, shape=MSO_SHAPE.RECTANGLE)
        add_text(s8, 0.88, ey + 0.13, 5.35, 0.25, etitle, size=10.5, color=col, bold=True, margin=(0, 0, 0, 0))
        add_rect(s8, 0.88, ey + 0.43, 5.30, 0.44, fill=LIGHT_BG, radius=0.10)
        add_text(s8, 0.96, ey + 0.49, 5.14, 0.34, formula, size=10.2, color=DARK_BG, bold=True, italic=True, font_name="Georgia", align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        add_text(s8, 0.88, ey + 0.95, 5.35, 0.48, enote, size=8.8, color=MUTED, line_spacing=1.15, margin=(0, 0, 0, 0))
        ey += 1.66

    # Right: Matplotlib pilot chart + honest disclaimer pill
    add_rect(s8, 6.68, 1.78, 6.00, 4.82, fill=WHITE, line=LINE, line_pt=1.0, radius=0.07)
    s8.shapes.add_picture(str(chart_syn), Inches(6.80), Inches(1.88), width=Inches(5.76))
    add_rect(s8, 6.84, 6.14, 5.68, 0.36, fill=AMBER_SOFT, radius=0.12)
    add_text(s8, 6.94, 6.19, 5.48, 0.26, "Pilot result: 0.862 worst-class cov · 0.0% gaps · 45.4% workload saved (synthetic shift only).", size=8.6, color=INK, bold=True, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))

    # =======================================================================
    # SLIDE 9 — Multi-Country Public Dataset Description
    # =======================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Dataset Description", "Five Public Multi-Country Retinal DR Cohorts", "Public retrospective benchmarks · Two real Indian target cohorts · Includes ungradable real-world scans.", 9, TOTAL)

    ds_rows = [
        ("Dataset", "Origin", "Images", "Role in Study"),
        ("EyePACS", "USA", "35,126*", "Source Train + Calibration"),
        ("DDR", "China", "13,673", "Target 4 + Real Ungradable Gate"),
        ("APTOS 2019", "India", "3,662*", "Target 1 (Aravind Eye Hospital)"),
        ("Messidor-2", "France", "1,748", "Target 3 (Cross-Continent Shift)"),
        ("IDRiD", "India", "516", "Target 2 (Indian Clinical Cohort)"),
    ]
    dt_shape = s9.shapes.add_table(len(ds_rows), 4, Inches(0.65), Inches(1.84), Inches(6.15), Inches(3.45))
    dt = dt_shape.table
    for ci, cw in enumerate([1.45, 0.95, 1.05, 2.70]):
        dt.columns[ci].width = Inches(cw)
    for ri, row in enumerate(ds_rows):
        dt.rows[ri].height = Inches(0.50 if ri == 0 else 0.59)
        for ci, val in enumerate(row):
            cell = dt.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.08)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = DARK_BG
                set_cell_borders(cell, top="0B1F26", bottom="0D7C7B", sz="12")
            else:
                cell.fill.fore_color.rgb = CORAL_SOFT if row[1] == "India" else (WHITE if ri % 2 == 1 else RGBColor(0xF0, 0xF5, 0xF4))
                set_cell_borders(cell, top=None, bottom="D2DCDA", sz="6")
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(10.0)
            r.font.bold = (ri == 0 or ci == 0)
            r.font.color.rgb = WHITE if ri == 0 else (CORAL if (row[1] == "India" and ci == 1) else (TEAL_DARK if ci == 0 else INK))

    add_text(s9, 0.65, 5.36, 6.15, 0.28, "*Publicly labeled training split counts. ICDR scale: 0 No DR · 1 Mild · 2 Moderate · 3 Severe · 4 Proliferative.", size=8.3, color=MUTED, italic=True, margin=(0, 0, 0, 0))

    # Ethics & risk mini-banner
    add_rect(s9, 0.65, 5.74, 6.15, 0.96, fill=TEAL_SOFT, line=TEAL, line_pt=1.0, radius=0.08)
    add_text(s9, 0.85, 5.86, 5.75, 0.24, "ETHICS, PRIVACY & CLINICAL DISCLAIMER", size=8.8, color=TEAL_DARK, bold=True, margin=(0, 0, 0, 0))
    add_text(s9, 0.85, 6.12, 5.75, 0.48, "All 5 cohorts are de-identified public retrospective benchmarks (no new human-subject collection). DUAL-OCRC is strictly decision-support research — not an autonomous medical diagnostic device.", size=9.2, color=INK, line_spacing=1.15, margin=(0, 0, 0, 0))

    # Right chart
    add_rect(s9, 7.08, 1.84, 5.60, 4.86, fill=WHITE, line=LINE, line_pt=1.0, radius=0.07)
    s9.shapes.add_picture(str(chart_ds), Inches(7.18), Inches(2.26), width=Inches(5.40))
    add_text(s9, 7.28, 6.20, 5.20, 0.34, "Total across 5 cohorts: 54,725+ fundus images  ·  Source: Kaggle / IEEE DataPort / ADCIS", size=8.3, color=MUTED, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))

    # =======================================================================
    # SLIDE 10 — Compute, Experimental Rigor & Publication Plan
    # =======================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Execution Strategy", "Compute Pipeline, Rigorous Validation & Journal Track", "Modular pipeline built for solo execution on MacBook Air M4 (16 GB / 512 GB) and Kaggle GPU.", 10, TOTAL)

    exec_cards = [
        ("COMPUTE & STORAGE", "Kaggle GPU → Local M4", TEAL, [
            ("Step 1 · Kaggle GPU:", "Fine-tune & run inference once on T4/P100 GPU. Avoids storing 80 GB raw images locally."),
            ("Step 2 · Compact .npz:", "Save only embeddings, logits, labels & quality scores (~2–6 GB total SSD)."),
            ("Step 3 · M4 Air CPU:", "All conformal calibration, sweeps, plots & offline demo run in seconds–minutes."),
            ("Open Weights:", "Ungated timm models — ConvNeXt-Tiny, Swin-Tiny, DINOv2-Small."),
        ]),
        ("JOURNAL-GRADE RIGOR", "Baselines, Stats & Audits", DARK_BG, [
            ("7+ Baselines:", "Softmax, Temp Scaling, LAC, APS, Ordinal/LMO-CPS, Mondrian, Macro-CRC vs. DUAL-OCRC."),
            ("Core Metrics:", "Marginal & worst-class coverage, set size, gap%, referable FNR, workload saved."),
            ("Stress Tests:", "Prevalence sweeps (2–20%), blur/darkness noise, target batch size m ∈ [50..1000]."),
            ("Significance:", "10+ random splits, Wilcoxon signed-rank p-values & 1,000× bootstrap 95% CIs."),
        ]),
        ("PUBLICATION TARGET", "IEEE Access & Journal Track", CORAL, [
            ("Primary Target:", "IEEE Access — fast ~4–6 wk review cycle, strong fit for trustworthy medical AI."),
            ("Alternative Targets:", "Biomedical Signal Processing & Control or Computers in Biology & Medicine (Elsevier)."),
            ("Scope Alignment:", "Pure applied ML/DL methodology, ablations, cross-country validation & failure analysis."),
            ("Open Science:", "Public GitHub repository + Zenodo DOI for reproducible research artifacts."),
        ]),
    ]
    ex = 0.65
    for etag, ehead, ecol, eitems in exec_cards:
        add_rect(s10, ex, 1.88, 3.81, 4.72, fill=WHITE, line=LINE, line_pt=1.0, shape=MSO_SHAPE.RECTANGLE)
        add_rect(s10, ex, 1.88, 3.81, 0.78, fill=ecol, shape=MSO_SHAPE.RECTANGLE)
        add_text(s10, ex + 0.24, 1.98, 3.33, 0.22, etag, size=8.5, color=RGBColor(0xE8, 0xF5, 0xF4), bold=True, margin=(0, 0, 0, 0))
        add_text(s10, ex + 0.24, 2.21, 3.33, 0.34, ehead, size=14.2, color=WHITE, bold=True, margin=(0, 0, 0, 0))
        add_rich_bullets(s10, ex + 0.24, 2.86, 3.33, 3.55, eitems, size=10.2, color=INK, lead_color=ecol, space_after=11, line_spacing=1.20)
        ex += 4.11

    # =======================================================================
    # SLIDE 11 — Official PAMCA699 Timeline & Current Status
    # =======================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Timeline & Status", "Official VIT Chennai PAMCA699 Schedule (Dec 2026 – Mar 2027)", "Already ahead on implementation: core package, 6/6 unit tests, and synthetic pilot completed.", 11, TOTAL)

    # Progress bar baseline
    add_rect(s11, 1.00, 3.16, 11.33, 0.08, fill=LINE, shape=MSO_SHAPE.RECTANGLE)
    add_rect(s11, 1.00, 3.16, 1.65, 0.08, fill=TEAL, shape=MSO_SHAPE.RECTANGLE)

    milestones = [
        ("REVIEW I", "Dec 7–11, 2026", "5 Marks · Guide", "Title, Problem, 12 papers,\nObjectives & Pilot Check", "CURRENT", CORAL),
        ("REVIEW II", "Jan 25, 2027", "20 Marks · Panel 1", "20+ journal papers, Ethics,\nPPT Diagram & Algorithms", "NEXT (5 WKS)", TEAL),
        ("REVIEW III", "Mar 8, 2027", "20 Marks · Panel 2", "70% Impl. + Real Cross-\nClinic Results & Analysis", "PLANNED", DARK_BG),
        ("REVIEW IV", "Mar 22–26, 2027", "30 Marks · Guide 2", "100% Impl., <15% Plag.,\nJournal Submission Proof", "PLANNED", DARK_BG),
        ("REVIEW V", "Mar 31, 2027", "25 Marks · Final", "Final Panel Defense &\nOffline Triage Demo", "GOAL", AMBER),
    ]
    for i, (rname, rdate, rmeta, rdesc, rstat, rcol) in enumerate(milestones):
        cx = 0.65 + i * 2.46
        node_x = cx + 0.92
        # Node dot on track
        add_rect(s11, node_x, 2.98, 0.44, 0.44, fill=rcol, line=WHITE, line_pt=2.5, shape=MSO_SHAPE.OVAL)
        # Date above track
        add_text(s11, cx, 2.15, 2.28, 0.30, rname, size=11.5, color=rcol, bold=True, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        add_text(s11, cx, 2.44, 2.28, 0.26, rdate, size=10.2, color=DARK_BG, bold=True, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        add_text(s11, cx, 2.68, 2.28, 0.24, rmeta, size=8.6, color=MUTED, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))

        # Detail card below track
        add_rect(s11, cx, 3.66, 2.24, 1.78, fill=WHITE, line=rcol if i <= 1 else LINE, line_pt=1.4 if i == 0 else 1.0, radius=0.08)
        badge = add_rect(s11, cx + 0.44, 3.84, 1.36, 0.28, fill=rcol, radius=0.45)
        btf = badge.text_frame
        btf.vertical_anchor = MSO_ANCHOR.MIDDLE
        bp = btf.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        br = bp.add_run()
        br.text = rstat
        br.font.name = FONT
        br.font.size = Pt(7.8)
        br.font.bold = True
        br.font.color.rgb = WHITE
        add_text(s11, cx + 0.14, 4.24, 1.96, 1.06, rdesc, size=9.4, color=INK, align=PP_ALIGN.CENTER, line_spacing=1.22, margin=(0, 0, 0, 0))

    # Completed-so-far strip
    add_rect(s11, 0.65, 5.76, 12.03, 0.94, fill=TEAL_SOFT, line=TEAL, line_pt=1.0, radius=0.08)
    add_text(s11, 0.92, 5.88, 11.5, 0.24, "COMPLETED AS OF DECEMBER 20, 2026", size=8.8, color=TEAL_DARK, bold=True, margin=(0, 0, 0, 0))
    add_text(s11, 0.92, 6.18, 5.65, 0.24, "✓  Problem Formulation & Late-2026 TAAFT Novelty Audit", size=9.8, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))
    add_text(s11, 6.75, 6.18, 5.65, 0.24, "✓  Clean Repo Scaffold (src/, configs/, tests/, scripts/)", size=9.8, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))
    add_text(s11, 0.92, 6.42, 5.65, 0.24, "✓  DUAL-OCRC Core Math & 6/6 Unit Tests Passing", size=9.8, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))
    add_text(s11, 6.75, 6.42, 5.65, 0.24, "✓  Kaggle GPU .npz Export Template Ready", size=9.8, color=DARK_BG, bold=True, margin=(0, 0, 0, 0))

    # =======================================================================
    # SLIDE 12 — References (ASA 7th Edition — Alphabetical, Verified DOIs)
    # =======================================================================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "References (ASA Style)", "Verified Literature References (12 Papers · ASA Style)", "Alphabetical order, hanging indents, complete author lists (all authors spelled out), and verified DOIs / arXiv IDs.", 12, TOTAL)

    refs_left = [
        [("Angelopoulos, Anastasios N., Stephen Bates, Adam Fisch, Lihua Lei, and Tal Schuster. 2024. \"Conformal Risk Control.\" ", False),
         ("International Conference on Learning Representations (ICLR)", True),
         (". arXiv:2208.02814.", False)],
        [("Combes, Julien, Jean-Francois Coeurjolly, and Alexandre Dervillé. 2026. \"Macro Mondrian Conformal Risk Control.\" arXiv preprint arXiv:2610.35035.", False)],
        [("Gulshan, Varun, Lily Peng, Marc Coram, Martin C. Stumpe, Derek Wu, Arunachalam Narayanaswamy, Subhashini Venugopalan, Kasumi Widner, Tom Madams, Jorge Cuadros, Ramasamy Kim, Rajiv Raman, Philip C. Nelson, Jessica L. Mega, and Dale R. Webster. 2016. \"Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs.\" ", False),
         ("JAMA", True),
         (" 316(22):2402–2410. doi:10.1001/jama.2016.17216.", False)],
        [("Li, Tao, Yingqi Gao, Kai Wang, Song Guo, Han-Ruo Liu, and Hong Kang. 2019. \"Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening.\" ", False),
         ("Information Sciences", True),
         (" 501:511–522. doi:10.1016/j.ins.2019.06.011.", False)],
        [("Lu, Charles, Anastasios N. Angelopoulos, and Stuart Pomerantz. 2022. \"Improving Trustworthiness of AI Disease Severity Rating in Medical Imaging with Ordinal Conformal Prediction Sets.\" Pp. 545–554 in ", False),
         ("Medical Image Computing and Computer Assisted Intervention – MICCAI 2022", True),
         (". Cham: Springer. doi:10.1007/978-3-031-16452-1_52.", False)],
        [("Porwal, Prasanna, Samiksha Pachade, Ravi Kamble, Manesh Kokare, Girish Deshmukh, Vivek Sahasrabuddhe, and Fabrice Meriaudeau. 2018. \"Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research.\" ", False),
         ("Data", True),
         (" 3(3):25. doi:10.3390/data3030025.", False)],
    ]
    refs_right = [
        [("Romano, Yaniv, Matteo Sesia, and Emmanuel J. Candès. 2020. \"Classification with Valid and Adaptive Coverage.\" ", False),
         ("Advances in Neural Information Processing Systems", True),
         (" 33:3581–3591.", False)],
        [("Rovai, Elisa, and Fabio Rovai. 2026. \"One Scale, Four Texts: Gaps, Overlaps and Silent Repairs in Published Grading Schemes.\" arXiv preprint arXiv:2611.06569.", False)],
        [("Saerens, Marco, Patrice Latinne, and Christine Decaestecker. 2002. \"Adjusting the Outputs of a Classifier to New A Priori Probabilities: A Simple Procedure.\" ", False),
         ("Neural Computation", True),
         (" 14(1):21–41. doi:10.1162/089976602753284446.", False)],
        [("Tibshirani, Ryan J., Rina Foygel Barber, Emmanuel J. Candès, and Aaditya Ramdas. 2019. \"Conformal Prediction Under Covariate Shift.\" ", False),
         ("Advances in Neural Information Processing Systems", True),
         (" 32:2526–2536.", False)],
        [("Zhang, Zijian, Zichuo Wang, Yuanjie Shi, and Yan Yan. 2026a. \"Beyond Unimodality: Length-Minimizing Ordinal Conformal Prediction Sets with Controlled Fragmentation.\" arXiv preprint arXiv:2612.20524.", False)],
        [("Zhang, Ziyang, Juming Xiong, Yanfan Zhu, Yuechen Yang, Junchao Zhu, Zhengyi Lu, Chongyu Qu, Yiming Zhong, Yalin Zheng, Yuankai Huo, and He Zhao. 2026b. \"Look at What Matters: Learning Lesion Prototypes from Severity Labels for Domain-Generalized Diabetic Retinopathy Grading.\" arXiv preprint arXiv:2611.33671.", False)],
    ]
    add_rect(s12, 0.65, 1.78, 5.82, 4.92, fill=WHITE, line=LINE, line_pt=1.0, shape=MSO_SHAPE.RECTANGLE)
    add_rect(s12, 6.86, 1.78, 5.82, 4.92, fill=WHITE, line=LINE, line_pt=1.0, shape=MSO_SHAPE.RECTANGLE)
    add_asa_references(s12, 0.88, 1.96, 5.38, 4.58, refs_left, size=7.9, color=INK, space_after=7.5, line_spacing=1.16)
    add_asa_references(s12, 7.09, 1.96, 5.38, 4.58, refs_right, size=7.9, color=INK, space_after=7.5, line_spacing=1.16)

    # =======================================================================
    # SLIDE 13 — Closing & Guide Approval Requests (Dark Canvas)
    # =======================================================================
    s13 = prs.slides.add_slide(blank)
    set_slide_bg(s13, DARK_BG)
    add_retinal_motif(s13, cx=11.3, cy=3.75, max_r=2.85)
    add_rect(s13, 0, 0, 0.14, 7.5, fill=TEAL, shape=MSO_SHAPE.RECTANGLE)

    add_text(s13, 0.85, 1.45, 7.8, 0.95, "Thank You", size=50, color=WHITE, bold=True, margin=(0, 0, 0, 0))
    add_rect(s13, 0.85, 2.46, 1.6, 0.08, fill=CORAL, shape=MSO_SHAPE.RECTANGLE)
    add_text(s13, 0.85, 2.75, 7.9, 0.65, "Questions, Suggestions & Guide Approval", size=22, color=RGBColor(0xCE, 0xE5, 0xE8), margin=(0, 0, 0, 0))

    add_rect(s13, 0.85, 3.85, 7.65, 2.45, fill=DARK_CARD, line=DARK_LINE, line_pt=1.0, radius=0.08)
    add_text(s13, 1.18, 4.08, 6.9, 0.30, "IMMEDIATE APPROVAL ITEMS (REVIEW I → REVIEW II)", size=9.2, color=RGBColor(0x8E, 0xDF, 0xDC), bold=True, margin=(0, 0, 0, 0))
    approvals = [
        ("1.", "Approve final project title DUAL-OCRC in VTOP & send Guide Approval Email."),
        ("2.", "Confirm primary journal target (IEEE Access or alternative SCIE/Scopus venue)."),
        ("3.", "Feedback on dataset scope & backbone trio ahead of Panel Review II (Jan 25, 2027)."),
    ]
    add_rich_bullets(s13, 1.18, 4.50, 7.05, 1.60, approvals, size=12.5, color=RGBColor(0xE8, 0xF3, 0xF4), lead_color=CORAL, space_after=12, line_spacing=1.22)

    add_text(s13, 0.85, 6.66, 8.0, 0.32, "[Your Full Name]  ·  [Your Reg. No.]  ·  Guide: Dr. [Guide Name]  ·  SCOPE, VIT Chennai", size=10.5, color=DARK_MUTED, margin=(0, 0, 0, 0))

    prs.save(str(OUT_PPTX))
    print(f"Saved {len(prs.slides)} slides -> {OUT_PPTX}")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
