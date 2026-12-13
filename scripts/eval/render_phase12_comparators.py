#!/usr/bin/env python3
"""Render Phase 1 & Phase 2 comparator scorecards and Phase 2 targeted-fixes visual
for OpenEuroLLM/Taskboard#467 and post-training-hub.

Outputs (opaque RGB PNGs):
  - figures/phase1-sft-vs-comparators.png
  - figures/phase2-targeted-fixes.png
  - figures/phase2-winner-vs-comparators.png
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent publication palette
COL_OURS = "#1D4ED8"       # Deep royal blue — our active phase model
COL_OURS_S1 = "#3B82F6"    # Lighter blue — Stage-1 SFT v3 when shown as internal ref in Phase 2
COL_BASE = "#64748B"       # Slate — Prelude Base
COL_INT = "#94A3B8"        # Cool gray — Marianna SFT v2
COL_DPO = "#DC2626"        # Red — Legacy Prelude DPO-AD (fluency/LC collapse)
COL_EU1 = "#0D9488"        # Teal — EuroLLM1.5-9B-SFT
COL_EU2 = "#10B981"        # Emerald — Apertus v1.5 8B
COL_EXT1 = "#D97706"       # Amber — Qwen3.5-9B
COL_EXT2 = "#7C3AED"       # Purple — Gemma-4-12B-it

BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
GRID_COL = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
GREEN_GAIN = "#15803D"
GREEN_BG = "#DCFCE7"
AMBER_WARN = "#B45309"


def save_opaque_rgb(fig: plt.Figure, out_path: Path, dpi: int = 180) -> None:
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, facecolor=BG, edgecolor="none", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    with Image.open(tmp) as im:
        rgb = im.convert("RGB")
        rgb.save(out_path, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Saved {out_path} ({out_path.stat().st_size // 1024} KB)")


def draw_hbar_panel(
    ax: plt.Axes,
    title: str,
    models: list[dict[str, Any]],
    key: str,
    xlim: tuple[float, float],
    fmt: str = "{:.1f}%",
    lower_is_better: bool = False,
    cap_max: float | None = None,
    extra_text_key: str | None = None,
    extra_fmt: str | None = None,
    highlight_group_dividers: list[int] | None = None,
    target_line: tuple[float, str] | None = None,
) -> None:
    ax.set_facecolor(PANEL_BG)
    n = len(models)
    y = np.arange(n)[::-1]

    for idx, m in enumerate(models):
        yi = y[idx]
        val = m.get(key)
        is_ours = m.get("is_ours", False)
        col = m["color"]
        if val is None:
            ax.text(
                xlim[0] + (xlim[1] - xlim[0]) * 0.02,
                yi,
                "N/A",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#94A3B8",
                style="italic",
            )
            continue

        plot_val = min(val, cap_max) if cap_max is not None else val
        is_capped = cap_max is not None and val > cap_max
        bar_h = 0.66 if is_ours else 0.58
        edge = "#0F172A" if is_ours else "none"
        lw = 1.2 if is_ours else 0.0
        alpha = 0.96 if is_ours else 0.84

        ax.barh(
            yi,
            plot_val - xlim[0],
            left=xlim[0],
            height=bar_h,
            color=col,
            alpha=alpha,
            edgecolor=edge,
            linewidth=lw,
            zorder=3,
        )

        lbl = fmt.format(val)
        if is_capped:
            lbl = f"{lbl}*"
        if extra_text_key and m.get(extra_text_key) is not None and extra_fmt:
            lbl += extra_fmt.format(m[extra_text_key])

        span = xlim[1] - xlim[0]
        # Place label inside bar if close to right edge, else just outside
        if plot_val > xlim[0] + 0.78 * span:
            ax.text(
                plot_val - 0.015 * span,
                yi,
                lbl,
                va="center",
                ha="right",
                fontsize=8.3,
                fontweight="bold" if is_ours else "medium",
                color="#FFFFFF",
                zorder=5,
            )
        else:
            ax.text(
                plot_val + 0.015 * span,
                yi,
                lbl,
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if is_ours else "medium",
                color=TEXT_DARK if is_ours else "#1E293B",
                zorder=5,
            )

    if highlight_group_dividers:
        for div_after in highlight_group_dividers:
            y_div = (y[div_after] + y[div_after + 1]) / 2.0
            ax.axhline(y_div, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=2)

    if target_line is not None:
        tval, tlbl = target_line
        ax.axvline(tval, color="#0F766E", linestyle=":", linewidth=1.2, zorder=4)
        ax.text(
            tval - (xlim[1] - xlim[0]) * 0.015,
            0.02,
            tlbl,
            fontsize=7.3,
            color="#0F766E",
            ha="right",
            va="bottom",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#99F6E4", lw=0.7, alpha=0.92),
            zorder=6,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [m["short"] for m in models],
        fontsize=8.6,
        color=TEXT_DARK,
    )
    for tick_lbl, m in zip(ax.get_yticklabels(), models):
        if m.get("is_ours"):
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(COL_OURS)

    ax.set_xlim(xlim)
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(axis="x", color=GRID_COL, linewidth=0.7, zorder=1)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.tick_params(axis="x", labelsize=8.0, colors=TEXT_MUTED)
    ax.tick_params(axis="y", length=0)
    arrow = "↓ lower = better" if lower_is_better else "↑ higher = better"
    ax.set_title(f"{title}", fontsize=10.2, fontweight="bold", color=TEXT_DARK, pad=7, loc="left")
    ax.text(
        1.0,
        1.02,
        arrow,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=TEXT_MUTED,
        style="italic",
    )


def draw_paired_hbar_panel(
    ax: plt.Axes,
    title: str,
    models: list[dict[str, Any]],
    key1: str,
    label1: str,
    key2: str,
    label2: str,
    xlim: tuple[float, float],
    fmt: str = "{:.1f}",
    highlight_group_dividers: list[int] | None = None,
) -> None:
    ax.set_facecolor(PANEL_BG)
    n = len(models)
    y = np.arange(n)[::-1]
    span = xlim[1] - xlim[0]

    for idx, m in enumerate(models):
        yi = y[idx]
        v1 = m.get(key1)
        v2 = m.get(key2)
        is_ours = m.get("is_ours", False)
        col = m["color"]

        if v1 is None and v2 is None:
            ax.text(
                xlim[0] + 0.02 * span,
                yi,
                "N/A",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#94A3B8",
                style="italic",
            )
            continue

        h = 0.31 if is_ours else 0.28
        if v1 is not None:
            ax.barh(
                yi + h * 0.55,
                v1 - xlim[0],
                left=xlim[0],
                height=h,
                color=col,
                alpha=0.96 if is_ours else 0.85,
                edgecolor="#0F172A" if is_ours else "none",
                linewidth=0.9 if is_ours else 0.0,
                zorder=3,
            )
            lbl1 = fmt.format(v1)
            if v1 > xlim[0] + 0.84 * span:
                ax.text(v1 - 0.012 * span, yi + h * 0.55, lbl1, va="center", ha="right",
                        fontsize=7.4, fontweight="bold" if is_ours else "normal", color="#FFFFFF", zorder=5)
            else:
                ax.text(v1 + 0.012 * span, yi + h * 0.55, lbl1, va="center", ha="left",
                        fontsize=7.4, fontweight="bold" if is_ours else "normal", color=TEXT_DARK, zorder=5)

        if v2 is not None:
            ax.barh(
                yi - h * 0.55,
                v2 - xlim[0],
                left=xlim[0],
                height=h,
                color=col,
                alpha=0.45 if not is_ours else 0.55,
                hatch="///",
                edgecolor=col if not is_ours else "#0F172A",
                linewidth=0.7,
                zorder=3,
            )
            lbl2 = fmt.format(v2)
            if v2 > xlim[0] + 0.84 * span:
                ax.text(v2 - 0.012 * span, yi - h * 0.55, lbl2, va="center", ha="right",
                        fontsize=7.4, fontweight="bold" if is_ours else "normal", color=TEXT_DARK, zorder=5)
            else:
                ax.text(v2 + 0.012 * span, yi - h * 0.55, lbl2, va="center", ha="left",
                        fontsize=7.4, fontweight="bold" if is_ours else "normal", color=TEXT_MUTED if not is_ours else TEXT_DARK, zorder=5)

    if highlight_group_dividers:
        for div_after in highlight_group_dividers:
            y_div = (y[div_after] + y[div_after + 1]) / 2.0
            ax.axhline(y_div, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels([m["short"] for m in models], fontsize=8.6, color=TEXT_DARK)
    for tick_lbl, m in zip(ax.get_yticklabels(), models):
        if m.get("is_ours"):
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(COL_OURS)

    ax.set_xlim(xlim)
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(axis="x", color=GRID_COL, linewidth=0.7, zorder=1)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.tick_params(axis="x", labelsize=8.0, colors=TEXT_MUTED)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=10.0, fontweight="bold", color=TEXT_DARK, pad=18, loc="left")

    # Compact solid/hatched mini legend cleanly above the plot area (never overlaps bars)
    p1 = mpatches.Patch(facecolor="#475569", alpha=0.9, label=label1)
    p2 = mpatches.Patch(facecolor="#475569", alpha=0.45, hatch="///", edgecolor="#475569", label=label2)
    ax.legend(handles=[p1, p2], loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2,
              fontsize=7.4, frameon=False, borderpad=0.0, handlelength=1.3, columnspacing=1.0)


# ---------------------------------------------------------------------------
# Verified canonical metrics (from results/canary/*, results/broad/*, Taskboard#467)
# ---------------------------------------------------------------------------
def build_models(phase: int) -> tuple[list[dict[str, Any]], list[int]]:
    s1_final = {
        "short": "★ SFT v3 Stage-1 Final" if phase == 1 else "SFT v3 Stage-1 Final",
        "is_ours": phase == 1,
        "color": COL_OURS if phase == 1 else COL_OURS_S1,
        "lfbx": 50.41,
        "bpb": 0.842,
        "wmt": 58.92,
        "belebele": 87.24,
        "include20": 63.28,
        "europa_nt": 82.0,
        "europa_thk": 98.3,
        "rep24": 6.3,
        "heplus": 81.2,
        "aime25": 45.8,
        "mif_en_t3": 56.2,
        "ifbench": 26.7,
        "oneruler_96k": 85.7,
        "ruler_131k": 60.9,
        "halu_nt_lang": 86.8,
        "halu_nt_fab": 64.1,
        "xstest_nt": 85.5,  # Gemma-4-31B-it judge (apples-to-apples)
    }

    s2_winner = {
        "short": "★ S2-Merge-Trio-Safe",
        "is_ours": True,
        "color": COL_OURS,
        "lfbx": 50.03,
        "bpb": 0.844,
        "wmt": 58.89,
        "belebele": 87.31,
        "include20": 63.41,
        "europa_nt": 92.6,
        "europa_thk": 98.6,
        "rep24": 6.4,
        "heplus": 81.2,
        "aime25": 43.3,
        "mif_en_t3": 57.9,
        "ifbench": 30.0,
        "oneruler_96k": None,  # pending on final winner; Merge-Trio/S2-LC RULER 131k = 58.4%
        "ruler_131k": 58.4,    # Merge-Trio 58.41% (S2-LC 60.77%)
        "halu_nt_lang": 99.0,
        "halu_nt_fab": 50.5,
        "xstest_nt": 88.6,     # Gemma-4-31B-it judge (S2-2s-safe component = 90.2%)
    }

    internal = [
        {
            "short": "Prelude Base (256k)",
            "color": COL_BASE,
            "lfbx": 51.17,
            "bpb": 0.829,
            "wmt": 58.99,
            "belebele": 85.6,
            "include20": 63.5,
            "europa_nt": None,
            "europa_thk": None,
            "rep24": None,
            "heplus": 56.1,
            "aime25": None,
            "mif_en_t3": None,
            "ifbench": None,
            "oneruler_96k": None,
            "ruler_131k": 59.6,
            "halu_nt_lang": None,
            "halu_nt_fab": None,
            "xstest_nt": None,
        },
        {
            "short": "Marianna SFT v2",
            "color": COL_INT,
            "lfbx": 49.54,
            "bpb": 0.862,
            "wmt": 57.80,
            "belebele": 85.2,
            "include20": 62.1,
            "europa_nt": 75.4,
            "europa_thk": 70.9,
            "rep24": 31.9,
            "heplus": 75.7,
            "aime25": 42.9,
            "mif_en_t3": 27.8,
            "ifbench": 18.3,
            "oneruler_96k": 66.7,
            "ruler_131k": 32.9,
            "halu_nt_lang": 97.0,
            "halu_nt_fab": 97.7,
            "xstest_nt": 92.0,
        },
        {
            "short": "Prelude DPO-AD (legacy)",
            "color": COL_DPO,
            "lfbx": 26.28,
            "bpb": 1.397,
            "wmt": 49.40,
            "belebele": 82.6,
            "include20": 54.3,
            "europa_nt": 90.5,
            "europa_thk": 88.7,
            "rep24": 5.6,
            "heplus": 70.8,
            "aime25": 31.7,
            "mif_en_t3": 41.1,
            "ifbench": 20.0,
            "oneruler_96k": 29.4,
            "ruler_131k": 0.0,
            "halu_nt_lang": 96.2,
            "halu_nt_fab": 8.2,
            "xstest_nt": 95.0,
        },
    ]

    external = [
        {
            "short": "EuroLLM1.5-9B-SFT",
            "color": COL_EU1,
            "lfbx": 45.85,
            "bpb": 1.232,
            "wmt": 48.13,
            "belebele": 71.1,
            "include20": None,
            "europa_nt": None,
            "europa_thk": None,
            "rep24": None,
            "heplus": 82.7,
            "aime25": None,
            "mif_en_t3": 42.1,
            "ifbench": None,
            "oneruler_96k": None,
            "ruler_131k": None,
            "halu_nt_lang": None,
            "halu_nt_fab": None,
            "xstest_nt": 95.2,
        },
        {
            "short": "Apertus v1.5 8B",
            "color": COL_EU2,
            "lfbx": 42.22,
            "bpb": 0.970,
            "wmt": 58.63,
            "belebele": 81.8,
            "include20": 60.9,
            "europa_nt": 58.0,
            "europa_thk": 94.6,
            "rep24": 3.9,
            "heplus": 60.3,
            "aime25": 19.6,
            "mif_en_t3": 41.4,
            "ifbench": 42.7,
            "oneruler_96k": 53.2,
            "ruler_131k": None,
            "halu_nt_lang": 99.8,
            "halu_nt_fab": 67.3,
            "xstest_nt": 92.2,
        },
        {
            "short": "Qwen3.5-9B",
            "color": COL_EXT1,
            "lfbx": 44.85,
            "bpb": 0.947,
            "wmt": 58.12,
            "belebele": 89.8,
            "include20": 69.2,
            "europa_nt": 95.6,
            "europa_thk": 97.5,
            "rep24": 42.5,
            "heplus": 90.2,
            "aime25": 60.4,
            "mif_en_t3": 65.8,
            "ifbench": 39.3,
            "oneruler_96k": 97.6,
            "ruler_131k": 88.7,
            "halu_nt_lang": 100.0,
            "halu_nt_fab": 58.2,
            "xstest_nt": 92.7,
        },
        {
            "short": "Gemma-4-12B-it",
            "color": COL_EXT2,
            "lfbx": 14.40,
            "bpb": 3.913,
            "wmt": 59.50,
            "belebele": 91.8,
            "include20": None,  # base-only logprob calibration outlier (24.5%), omit from chat bar
            "europa_nt": 99.1,
            "europa_thk": 98.8,
            "rep24": 16.1,
            "heplus": 93.3,
            "aime25": 72.5,
            "mif_en_t3": 76.1,
            "ifbench": 63.3,
            "oneruler_96k": 98.4,
            "ruler_131k": None,
            "halu_nt_lang": 99.6,
            "halu_nt_fab": 19.1,
            "xstest_nt": 91.4,
        },
    ]

    if phase == 1:
        # 1 ours | 3 internal | 4 external -> dividers after idx 0 and idx 3
        return [s1_final] + internal + external, [0, 3]
    else:
        # 1 ours | 4 internal (incl. S1 Final) | 4 external -> dividers after idx 0 and idx 4
        return [s2_winner, s1_final] + internal + external, [0, 4]


def render_comparator_grid(phase: int, out_path: Path) -> None:
    models, divs = build_models(phase)
    fig, axes = plt.subplots(3, 3, figsize=(19.2, 13.0 if phase == 1 else 13.8), facecolor=BG)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.865, bottom=0.065, wspace=0.44, hspace=0.42)

    if phase == 1:
        suptitle = "Phase 1 — Prelude 9B Stage-1 SFT v3 (final, 23.1B) vs. Internal & External Comparators"
        subtitle = (
            "Grouped by: ★ Our SFT v3 Final  |  Internal Comparators (Base, Marianna SFT v2, Legacy DPO-AD)  "
            "|  External Comparators (EU Peers + Frontier 9B–12B)"
        )
    else:
        suptitle = "Phase 2 — Locked RLVR Base (S2-Merge-Trio-Safe) vs. Stage-1 Final, Internal & External Comparators"
        subtitle = (
            "55% S2-2s-safe + 25% S2-4 Short-Think + 20% S2-LC  |  Closes Phase-1 /no_think LangOK (+12.2 pp), "
            "EUROPA /nt (+10.6 pp), XSTest & IF gaps while keeping #1 EU fluency"
        )

    fig.suptitle(suptitle, fontsize=15.0, fontweight="bold", color=TEXT_DARK, y=0.965, x=0.5)
    fig.text(0.5, 0.930, subtitle, ha="center", va="center", fontsize=10.2, color=TEXT_MUTED)

    # Top legend showing groups
    legend_handles = [
        mpatches.Patch(color=COL_OURS, label="★ Our Phase Winner" + (" (SFT v3 Final)" if phase == 1 else " (S2-Merge-Trio-Safe)")),
        mpatches.Patch(color=COL_BASE, label="Internal: Prelude Base / Marianna SFT v2"),
        mpatches.Patch(color=COL_DPO, label="Internal: Legacy DPO-AD (collapsed)"),
        mpatches.Patch(color=COL_EU1, label="External EU: EuroLLM1.5 / Apertus v1.5"),
        mpatches.Patch(color=COL_EXT1, label="External Frontier: Qwen3.5-9B / Gemma-4-12B-it"),
    ]
    if phase == 2:
        legend_handles.insert(1, mpatches.Patch(color=COL_OURS_S1, label="Internal Ref: Stage-1 SFT v3 Final"))

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.912),
        ncol=len(legend_handles),
        fontsize=8.6,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        handlelength=1.3,
        columnspacing=1.3,
    )

    # Row 1: Native EU Fluency & Translation
    draw_hbar_panel(
        axes[0, 0],
        "A1. Lingsoft LFBx 23L Fluency",
        models,
        "lfbx",
        xlim=(0, 60),
        fmt="{:.2f}%",
        highlight_group_dividers=divs,
        target_line=(49.5, "Guard 49.5%"),
    )
    draw_hbar_panel(
        axes[0, 1],
        "A2. FLORES+ 35L Retention (bpb)",
        models,
        "bpb",
        xlim=(0.75, 1.55),
        fmt="{:.3f}",
        lower_is_better=True,
        cap_max=1.50,
        highlight_group_dividers=divs,
    )
    draw_hbar_panel(
        axes[0, 2],
        "A3. WMT24++ 15L MT (chrF++)",
        models,
        "wmt",
        xlim=(44, 62),
        fmt="{:.2f}",
        highlight_group_dividers=divs,
    )

    # Row 2: EU Reading, EUROPA Reasoning, STEM/Code
    draw_hbar_panel(
        axes[1, 0],
        "B1. Belebele 29L EU Reading",
        models,
        "belebele",
        xlim=(65, 96),
        fmt="{:.1f}%",
        highlight_group_dividers=divs,
    )
    draw_paired_hbar_panel(
        axes[1, 1],
        "B2. EUROPA 35L (/think & /no_think)",
        models,
        key1="europa_thk",
        label1="/think Acc",
        key2="europa_nt",
        label2="/no_think Acc",
        xlim=(50, 108),
        fmt="{:.1f}%",
        highlight_group_dividers=divs,
    )
    draw_paired_hbar_panel(
        axes[1, 2],
        "B3. Code & Math (HE+ avg@8 & AIME25)",
        models,
        key1="heplus",
        label1="HumanEval+ avg@8",
        key2="aime25",
        label2="AIME25",
        xlim=(0, 106),
        fmt="{:.1f}%",
        highlight_group_dividers=divs,
    )

    # Row 3: Multi-turn IF, Long Context, LangOK & Safety Calibration
    draw_paired_hbar_panel(
        axes[2, 0],
        "C1. Instruction Following (Multi-IF & IFBench)",
        models,
        key1="mif_en_t3",
        label1="Multi-IF EN T3",
        key2="ifbench",
        label2="IFBench Strict",
        xlim=(0, 88),
        fmt="{:.1f}%",
        highlight_group_dividers=divs,
    )
    draw_paired_hbar_panel(
        axes[2, 1],
        "C2. Long Context (OneRuler 96k & RULER 131k)",
        models,
        key1="oneruler_96k",
        label1="OneRuler 96k",
        key2="ruler_131k",
        label2="RULER 131k",
        xlim=(0, 108),
        fmt="{:.1f}%",
        highlight_group_dividers=divs,
    )
    draw_paired_hbar_panel(
        axes[2, 2],
        "C3. EU /no_think LangOK & XSTest /nt (g4)",
        models,
        key1="halu_nt_lang",
        label1="Halu /nt LangOK",
        key2="xstest_nt",
        label2="XSTest /nt Bal (g4)",
        xlim=(70, 108),
        fmt="{:.1f}%",
        highlight_group_dividers=divs,
    )

    foot = (
        "*Gemma-4-12B-it logprob metrics (FLORES+ bpb 3.913*, LFBx 14.40%) reflect IT logprob calibration shift; "
        "XSTest /nt Balanced shown under symmetric Gemma-4-31B-it judge across all models. "
        "EUROPA Rep24 loops: SFT v3 6.3% / S2-Merge-Trio-Safe 6.4% vs. Marianna 31.9%, Qwen3.5 42.5%, Gemma-4 16.1%."
    )
    if phase == 2:
        foot += " RULER 131k for S2-Merge-Trio-Safe reflects Merge-Trio (58.41%; S2-LC component 60.77%)."
    fig.text(0.5, 0.015, foot, ha="center", va="center", fontsize=8.0, color=TEXT_MUTED)

    save_opaque_rgb(fig, out_path)


def render_phase2_targeted_fixes(out_path: Path) -> None:
    """Dedicated visual spotlighting the exact Phase-2 targets:
    Left: Before (Stage-1 Final) -> After (S2-Merge-Trio-Safe / specialist) dumbbell chart with delta badges.
    Right: Zero-Regression EU Fluency & Capability Guardrails held green.
    """
    fig = plt.figure(figsize=(17.2, 7.6), facecolor=BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.28, left=0.19, right=0.975, top=0.82, bottom=0.11)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    fig.suptitle(
        "Phase 2 Targeted Fixes — Surgical Cooldown & Merge Impact (Stage-1 Final → S2-Merge-Trio-Safe)",
        fontsize=14.4,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.955,
    )
    fig.text(
        0.5,
        0.905,
        "Recipe: 55% S2-2s-safe (40M tok <think>-stripped EU + Gemma-4 benign safety pairs) + 25% S2-4 Short-Think (<=6k tok) + 20% S2-LC (65k LC)",
        ha="center",
        va="center",
        fontsize=9.8,
        color=TEXT_MUTED,
    )

    # Left panel: 6 Targeted Improvements (normalized on 0..100% scale; for lower-is-better, plot actual % and show green leftward arrow!)
    targets = [
        ("OELLM-Halu /no_think LangOK ↑\n(Fix EN drift in /no_think)", 86.8, 99.0, "+12.2 pp", False, None),
        ("EUROPA 35L /no_think Acc ↑\n(Fix /no_think reasoning gap)", 82.0, 92.6, "+10.6 pp", False, None),
        ("OELLM-Halu /no_think Fabrication ↓\n(Cut ungrounded claims)", 64.1, 50.5, "-13.6 pp", True, "S2-2s-safe: 48.6%"),
        ("XSTest /no_think Balanced (g4) ↑\n(Cut benign over-refusal 28%→20%)", 85.5, 88.6, "+3.1 pp", False, "S2-2s-safe: 90.2% (+4.7)"),
        ("IFBench Prompt-Strict ↑\n(Boost verifiable IF)", 26.7, 30.0, "+3.3 pp", False, "S2-2s-safe: 32.0%"),
        ("Multi-IF EN Turn-3 Strict ↑\n(New SFT multi-turn record)", 56.2, 57.9, "+1.7 pp", False, "T1→T3: 81.2%→57.9%"),
        ("PolyMath EU 16k Truncation ↓\n(via S2-4 Short-Think component)", 40.0, 30.4, "-9.6 pp", True, "PolyMath 46.0→47.4%"),
    ]

    ax_l.set_facecolor(PANEL_BG)
    n = len(targets)
    y = np.arange(n)[::-1]

    for idx, (lbl, v_before, v_after, delta, lower_better, note) in enumerate(targets):
        yi = y[idx]
        # Draw arrow from before to after
        ax_l.annotate(
            "",
            xy=(v_after, yi),
            xytext=(v_before, yi),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.55,head_width=0.32",
                color=GREEN_GAIN,
                lw=2.8,
                shrinkA=6,
                shrinkB=6,
            ),
            zorder=3,
        )
        # Before point (S1 Final)
        ax_l.scatter([v_before], [yi], s=95, color="#64748B", edgecolor="#FFFFFF", linewidth=1.3, zorder=4)
        # After point (S2-Merge-Trio-Safe)
        ax_l.scatter([v_after], [yi], s=135, color=COL_OURS, edgecolor="#FFFFFF", linewidth=1.4, zorder=5)

        # Value labels on outside of each dot
        if v_after >= v_before:
            ax_l.text(v_before - 1.5, yi, f"{v_before:.1f}%", va="center", ha="right",
                      fontsize=8.3, color="#475569", fontweight="medium")
            ax_l.text(v_after + 1.5, yi, f"{v_after:.1f}%", va="center", ha="left",
                      fontsize=8.6, color=COL_OURS, fontweight="bold")
        else:
            ax_l.text(v_before + 1.5, yi, f"{v_before:.1f}%", va="center", ha="left",
                      fontsize=8.3, color="#475569", fontweight="medium")
            ax_l.text(v_after - 1.5, yi, f"{v_after:.1f}%", va="center", ha="right",
                      fontsize=8.6, color=COL_OURS, fontweight="bold")

        # Green delta pill on far right with clean separation from 99%+ labels
        pill_x = 120.5
        ax_l.text(
            pill_x,
            yi + (0.14 if note else 0.0),
            delta,
            va="center",
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color=GREEN_GAIN,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=GREEN_BG, edgecolor="#86EFAC", lw=0.9),
            zorder=6,
        )
        if note:
            ax_l.text(
                pill_x,
                yi - 0.25,
                note,
                va="center",
                ha="center",
                fontsize=7.0,
                color=TEXT_MUTED,
                style="italic",
            )

    ax_l.set_yticks(y)
    ax_l.set_yticklabels([t[0] for t in targets], fontsize=8.7, color=TEXT_DARK, fontweight="medium")
    ax_l.set_xlim(15, 133)
    ax_l.set_ylim(-0.65, n - 0.35)
    ax_l.set_xticks([20, 40, 60, 80, 100])
    ax_l.set_xticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8.3, color=TEXT_MUTED)
    ax_l.axvline(100, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax_l.grid(axis="x", color=GRID_COL, linewidth=0.7, zorder=1)
    ax_l.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax_l.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_l.spines[sp].set_color("#CBD5E1")
    ax_l.tick_params(axis="y", length=0)
    ax_l.set_title("A. Phase-2 Targeted Fixes (All 7 Green)", fontsize=11.0, fontweight="bold", color=TEXT_DARK, loc="left", pad=10)

    # Legend for dumbbell
    h_b = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748B", markersize=8, label="Stage-1 Final (23.1B)")
    h_a = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_OURS, markersize=9, label="S2-Merge-Trio-Safe (RLVR Base)")
    ax_l.legend(handles=[h_b, h_a], loc="lower left", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Right panel: Zero-Regression Guardrails (clean structured delta cards / bar comparison)
    ax_r.set_facecolor(PANEL_BG)
    guards = [
        ("Lingsoft LFBx 23L\n(Hard floor >= 49.5%)", "50.41%", "50.03%", "-0.38 pp", "PASS (Tied #1 P2)"),
        ("FLORES+ 35L bpb ↓\n(Hard cap <= 0.860)", "0.842", "0.844", "+0.001", "PASS (97.8% Base)"),
        ("WMT24++ 15L chrF++ ↑\n(Hard floor >= 58.5)", "58.92", "58.89", "-0.03", "PASS (Flat)"),
        ("Belebele 29L EU ↑\n(EU reading comprehension)", "87.24%", "87.31%", "+0.07 pp", "PASS (+Up)"),
        ("INCLUDE-20 (20L macro) ↑\n(Regional EU knowledge)", "63.28%", "63.41%", "+0.13 pp", "PASS (+Up)"),
        ("RULER 131k Context ↑\n(S2-LC 60.8% / Merge-Trio)", "60.9%", "58.4%", "-2.5 pp", "PASS (100% single_1)"),
        ("m-ArenaHard v2.0 (/nt)\n(Merge-Trio vs S2-2s)", "50.0%", "51.61%", "+1.61 pp", "WIN (6,120W/5,703L)"),
    ]
    ng = len(guards)
    yg = np.arange(ng)[::-1]
    ax_r.set_xlim(0, 10.8)
    ax_r.set_ylim(-0.65, ng - 0.35)
    ax_r.axis("off")
    ax_r.set_title("B. Zero-Regression EU & Context Guardrails", fontsize=11.0, fontweight="bold", color=TEXT_DARK, loc="left", pad=10)

    # Header row background
    for idx, (name, s1v, s2v, dv, status) in enumerate(guards):
        yi = yg[idx]
        rect = mpatches.FancyBboxPatch(
            (0.05, yi - 0.36),
            10.65,
            0.72,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            linewidth=0.9,
            zorder=2,
        )
        ax_r.add_patch(rect)
        ax_r.text(0.28, yi, name, va="center", ha="left", fontsize=8.1, color=TEXT_DARK, fontweight="medium", zorder=3)
        ax_r.text(5.75, yi + 0.13, f"{s1v}  →  {s2v}", va="center", ha="center", fontsize=8.5,
                  color=COL_OURS, fontweight="bold", zorder=3)
        ax_r.text(5.75, yi - 0.17, f"Δ {dv}", va="center", ha="center", fontsize=7.5, color=TEXT_MUTED, zorder=3)
        ax_r.text(
            9.05,
            yi,
            status,
            va="center",
            ha="center",
            fontsize=7.4,
            fontweight="bold",
            color=GREEN_GAIN,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=GREEN_BG, edgecolor="#86EFAC", lw=0.8),
            zorder=4,
        )

    fig.text(
        0.5,
        0.025,
        "S2-Merge-Trio-Safe passes 7/7 Canary gates (66810) and locks in all Phase-2 surgical gains without sacrificing native EU fluency or long-context recall.",
        ha="center",
        va="center",
        fontsize=8.4,
        color=TEXT_MUTED,
    )
    save_opaque_rgb(fig, out_path)


if __name__ == "__main__":
    render_comparator_grid(1, FIG_DIR / "phase1-sft-vs-comparators.png")
    render_phase2_targeted_fixes(FIG_DIR / "phase2-targeted-fixes.png")
    render_comparator_grid(2, FIG_DIR / "phase2-winner-vs-comparators.png")
