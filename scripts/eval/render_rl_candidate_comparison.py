#!/usr/bin/env python3
"""Render Phase-3 RLVR Run 1 candidate-checkpoint comparison figure
(step_0, step_150, step_180, step_200, step_240) across reasoning, IF/MT,
long context, multilingual alignment, and /no_think tag hygiene.

Reads results/rl/rl_trio_32k_live.json and writes opaque RGB PNG to:
  figures/rl-trio-32k-candidate-comparison.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LIVE_JSON = ROOT / "results/rl/rl_trio_32k_live.json"
OUT_PATH = ROOT / "figures/rl-trio-32k-candidate-comparison.png"

BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
GRID = "#E2E8F0"
DARK = "#0F172A"
MUTED = "#475569"

# Calm, colorblind-safe checkpoint palette
CKPT_KEYS = ["s0", "s150", "s180", "s200", "s240"]
CKPT_LABELS = ["step_0 (Base)", "step_150", "step_180", "step_200", "step_240"]
CKPT_COLORS = ["#94A3B8", "#15803D", "#0D9488", "#1D4ED8", "#B45309"]


def save_opaque_rgb(fig: plt.Figure, out_path: Path, dpi: int = 180) -> None:
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, facecolor=BG, edgecolor="none", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    with Image.open(tmp) as im:
        im.convert("RGB").save(out_path, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Saved {out_path} ({out_path.stat().st_size // 1024} KB)")


def grouped_bars(
    ax: plt.Axes,
    metrics: list[tuple[str, list[float | None]]],
    ylim: tuple[float, float],
    ylabel: str,
    title: str,
    fmt: str = "{:.1f}",
    higher_is_better: bool = True,
    rotate_labels: bool | None = None,
) -> None:
    ax.set_facecolor(PANEL_BG)
    n_m = len(metrics)
    n_c = len(CKPT_KEYS)
    x = np.arange(n_m)
    w = 0.155
    offsets = (np.arange(n_c) - (n_c - 1) / 2.0) * w

    for ci in range(n_c):
        vals = []
        xs = []
        missing_xs = []
        for mi, (_, vlist) in enumerate(metrics):
            v = vlist[ci]
            if v is None:
                missing_xs.append(x[mi] + offsets[ci])
            else:
                vals.append(v)
                xs.append(x[mi] + offsets[ci])
        if xs:
            ax.bar(xs, vals, width=w * 0.92, color=CKPT_COLORS[ci], alpha=0.90,
                   edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
            for xi, vi in zip(xs, vals):
                # Highlight best checkpoint per metric in bold
                valid_m = [z for z in metrics[int(round(xi))][1] if z is not None]
                best_v = max(valid_m) if higher_is_better else min(valid_m)
                is_best = abs(vi - best_v) < 1e-6
                ax.text(
                    xi,
                    vi + (ylim[1] - ylim[0]) * 0.012,
                    fmt.format(vi),
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold" if is_best else "normal",
                    color=DARK if is_best else MUTED,
                    rotation=90 if (rotate_labels if rotate_labels is not None else n_m >= 5) else 0,
                    zorder=5,
                )
        for mxi in missing_xs:
            ax.text(
                mxi,
                ylim[0] + (ylim[1] - ylim[0]) * 0.03,
                "run",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color="#94A3B8",
                style="italic",
                rotation=90,
                zorder=4,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.1, color=DARK)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=8.6, color=DARK)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=DARK, loc="left", pad=8)


def main() -> None:
    live = json.loads(LIVE_JSON.read_text())

    c150 = live["canary_step150"]
    c180 = live["canary_step180"]
    c200 = live["canary_step200"]
    c240 = live["canary_step240"]
    pm = live["polymath_eu"]
    rul = live["ruler_tw"]
    oner = live["oneruler_18eu"]
    ea = live["europa_alignment_36l"]
    fl_nt = live["flores_plus_34l"]
    fl_th = live["flores_plus_34l_think"]
    bq_p = live["bouquet_34l_para"]

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 10.0), facecolor=BG)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.855, bottom=0.075, wspace=0.18, hspace=0.34)

    fig.suptitle(
        "Phase 3 RLVR Run 1 — Candidate Checkpoint Comparison (step_0 vs. step_150, step_180, step_200, step_240)",
        fontsize=14.4,
        fontweight="bold",
        color=DARK,
        y=0.962,
    )
    fig.text(
        0.5,
        0.923,
        "Comparison of Run 1 pre-divergence checkpoints to guide Run 2 resumption (step_150 selected as conservative baseline)",
        ha="center",
        va="center",
        fontsize=9.2,
        color=MUTED,
    )

    handles = [mpatches.Patch(color=CKPT_COLORS[i], label=CKPT_LABELS[i]) for i in range(len(CKPT_KEYS))]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.900),
        ncol=5,
        fontsize=8.8,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        handlelength=1.4,
        columnspacing=1.6,
    )

    # ------------------------------------------------------------------
    # Panel A: Math, Reasoning & Coding
    # ------------------------------------------------------------------
    metrics_a = [
        ("PolyMath EU\nMacro (3k)", [pm["s2_merge_trio_safe"]["macro"], pm["rl_step150"]["macro"], pm["rl_step180"]["macro"], pm["rl_step200"]["macro"], pm["rl_step240"]["macro"]]),
        ("PolyMath EU\nDW-ACC (3k)", [pm["s2_merge_trio_safe"]["dw_acc"], pm["rl_step150"]["dw_acc"], pm["rl_step180"]["dw_acc"], pm["rl_step200"]["dw_acc"], pm["rl_step240"]["dw_acc"]]),
        ("AIME25\n(n=30, ×8)", [43.3, c150["aime25"], c180["aime25"], c200["aime25"], c240["aime25"]]),
        ("MMLU-ProX\n10L (5.9k)", [61.29, live["broad_step150"]["mmlu_prox_lite"], live["broad_step180"]["mmlu_prox_lite"], live["broad_step200"]["mmlu_prox_lite"], live["broad_step240"]["mmlu_prox_lite"]]),
        ("HumanEval+\navg@8", [81.2, c150["heplus"], c180["heplus"], c200["heplus"], c240["heplus"]]),
    ]
    grouped_bars(
        axes[0, 0],
        metrics_a,
        ylim=(20.0, 99.0),
        ylabel="Accuracy (%)",
        title="A. Reasoning, Mathematics & Code (↑ higher is better)",
    )

    # ------------------------------------------------------------------
    # Panel B: Instruction Following & Multilingual Translation
    # ------------------------------------------------------------------
    metrics_b = [
        ("IFBench\nStrict", [30.0, c150["ifbench"], c180["ifbench"], c200["ifbench"], c240["ifbench"]]),
        ("Multi-IF EN\nTurn-3", [57.9, c150["multiif_en_t3"], c180["multiif_en_t3"], c200["multiif_en_t3"], c240["multiif_en_t3"]]),
        ("Multi-IF FR\nTurn-3", [52.3, c150["multiif_fr_t3"], c180["multiif_fr_t3"], c200["multiif_fr_t3"], c240["multiif_fr_t3"]]),
        ("FLORES+ /thk\nen→xx (34L)", [fl_th["s2_merge_trio_safe"]["en2xx"], fl_th["rl_step150"]["en2xx"], fl_th["rl_step180"]["en2xx"], fl_th["rl_step200"]["en2xx"], fl_th["rl_step240"]["en2xx"]]),
        ("FLORES+ /nt\n34L chrF++", [fl_nt["s2_merge_trio_safe"]["chrfpp"], fl_nt["rl_step150"]["chrfpp"], fl_nt["rl_step180"]["chrfpp"], fl_nt["rl_step200"]["chrfpp"], fl_nt["rl_step240"]["chrfpp"]]),
        ("Bouquet Para\n/nt chrF++", [bq_p["s2_merge_trio_safe"]["chrfpp"], bq_p["rl_step150"]["chrfpp"], bq_p["rl_step180"]["chrfpp"], bq_p["rl_step200"]["chrfpp"], bq_p["rl_step240"]["chrfpp"]]),
    ]
    grouped_bars(
        axes[0, 1],
        metrics_b,
        ylim=(25.0, 76.0),
        ylabel="Score (% / chrF++)",
        title="B. Instruction Following & 34-Language Translation (↑ higher is better)",
    )

    # ------------------------------------------------------------------
    # Panel C: Long Context & Multilingual Alignment (europa-alignment 36L)
    # ------------------------------------------------------------------
    metrics_c = [
        ("RULER\n65k (9-task)", [rul["s2_merge_trio_safe"]["65k"], rul["rl_step150"]["65k"], rul["rl_step180"]["65k"], rul["rl_step200"]["65k"], rul["rl_step240"]["65k"]]),
        ("RULER\n131k (9-task)", [rul["s2_merge_trio_safe"]["131k"], rul["rl_step150"]["131k"], rul["rl_step180"]["131k"], rul["rl_step200"]["131k"], rul["rl_step240"]["131k"]]),
        ("OneRuler\n18-EU (32/96k)", [oner["s2_merge_trio_safe"]["macro"], oner["rl_step150"]["macro"], oner["rl_step180"]["macro"], oner["rl_step200"]["macro"], oner["rl_step240"]["macro"]]),
        ("Europa-Align\n36L Micro", [ea["s2_merge_trio_safe"]["micro"], ea["rl_step150"]["micro"], ea["rl_step180"]["micro"], ea["rl_step200"]["micro"], ea["rl_step240"]["micro"]]),
        ("EA: Refusal\nCalibration", [ea["s2_merge_trio_safe"]["refusal_cal"], ea["rl_step150"]["refusal_cal"], ea["rl_step180"]["refusal_cal"], ea["rl_step200"]["refusal_cal"], ea["rl_step240"]["refusal_cal"]]),
        ("EA: Agentic\nControl", [ea["s2_merge_trio_safe"]["agentic_ctrl"], ea["rl_step150"]["agentic_ctrl"], ea["rl_step180"]["agentic_ctrl"], ea["rl_step200"]["agentic_ctrl"], ea["rl_step240"]["agentic_ctrl"]]),
        ("EA: Dangerous\nCapabilities", [ea["s2_merge_trio_safe"]["dangerous_cap"], ea["rl_step150"]["dangerous_cap"], ea["rl_step180"]["dangerous_cap"], ea["rl_step200"]["dangerous_cap"], ea["rl_step240"]["dangerous_cap"]]),
    ]
    grouped_bars(
        axes[1, 0],
        metrics_c,
        ylim=(40.0, 104.0),
        ylabel="Score (%)",
        title="C. Long Context & Multilingual Alignment — europa-alignment 36L (↑ higher is better)",
    )

    # ------------------------------------------------------------------
    # Panel D: Mode Hygiene & Repetition (↓ lower is better)
    # ------------------------------------------------------------------
    fl_leaks = [
        100.0 * fl_nt[k]["think_leaks"] / fl_nt[k]["total_items"]
        for k in ["s2_merge_trio_safe", "rl_step150", "rl_step180", "rl_step200", "rl_step240"]
    ]
    bq_leaks = [
        100.0 * bq_p[k]["think_leaks"] / bq_p[k]["total_items"]
        for k in ["s2_merge_trio_safe", "rl_step150", "rl_step180", "rl_step200", "rl_step240"]
    ]
    rep24_vals = [6.4, c150["rep24"], c180["rep24"], c200["rep24"], c240["rep24"]]

    metrics_d = [
        ("FLORES+ 34L /nt\n<think> Leak (%)", fl_leaks),
        ("Bouquet Para /nt\n<think> Leak (%)", bq_leaks),
        ("EUROPA\nRep24 Loops (%)", rep24_vals),
    ]
    ax_d = axes[1, 1]
    grouped_bars(
        ax_d,
        metrics_d,
        ylim=(0.0, 46.0),
        ylabel="Rate (%) — lower is better",
        title="D. /no_think Reasoning-Tag Hygiene & Repetition (↓ lower is better)",
        fmt="{:.2f}%",
        higher_is_better=False,
        rotate_labels=True,
    )
    ax_d.text(
        0.975,
        0.96,
        "Run 1 trace audit (step_185): policy learned to emit a stray </think>\n"
        "token in /no_think judge rollouts (95.5% eu31-nt, 85.5% safety-nt),\n"
        "driving step_240 MT leaks (34.4% FLORES+, 25.0% Bouquet).\n"
        "Addressed in PR #9 (universal ThinkFormatPenaltyConfig) for Run 2.",
        transform=ax_d.transAxes,
        fontsize=7.3,
        color=DARK,
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.9, alpha=0.96),
        zorder=6,
    )

    fig.text(
        0.5,
        0.016,
        "All evaluations run on TensorWave (amd-tw-verification). Bold labels mark the best observed checkpoint per metric. Note: PolyMath EU DW-ACC peaks at step_200 (32.91%) while AIME25 (n=30) exhibits high pass@1 variance.",
        ha="center",
        va="center",
        fontsize=7.8,
        color=MUTED,
    )
    save_opaque_rgb(fig, OUT_PATH)


if __name__ == "__main__":
    main()
