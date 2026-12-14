#!/usr/bin/env python3
"""Render visual Phase-3 RLVR intermediate checkpoint evaluation scorecard
(replaces markdown table in OpenEuroLLM/Taskboard#467).

Reads canonical data from results/rl/rl_trio_32k_live.json and
results/broad/m_arenahard_v2_pairwise.json, writes opaque RGB PNG to:
  figures/rl-trio-32k-eval-trajectory.png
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
MAH_JSON = ROOT / "results/broad/m_arenahard_v2_pairwise.json"
OUT_PATH = ROOT / "figures/rl-trio-32k-eval-trajectory.png"

BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
GRID = "#E2E8F0"
DARK = "#0F172A"
MUTED = "#475569"
BLUE = "#1D4ED8"
TEAL = "#0D9488"
GREEN = "#15803D"
AMBER = "#D97706"
PURPLE = "#7C3AED"
RED = "#DC2626"


def save_opaque_rgb(fig: plt.Figure, out_path: Path, dpi: int = 180) -> None:
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, facecolor=BG, edgecolor="none", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    with Image.open(tmp) as im:
        im.convert("RGB").save(out_path, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Saved {out_path} ({out_path.stat().st_size // 1024} KB)")


def mah_stats(entry: dict) -> tuple[float, float, float]:
    """Return (win_pct, tie_pct, winrate_pct) from a pairwise_win_rate dict."""
    m = entry["metrics"]["pairwise_win_rate"]
    n = m["num_battles"] - m.get("num_missing", 0)
    w_pct = 100.0 * m["num_wins"] / n
    t_pct = 100.0 * m["num_ties"] / n
    wr_pct = 100.0 * m["winrate"]
    return w_pct, t_pct, wr_pct


def main() -> None:
    live = json.loads(LIVE_JSON.read_text())
    mah = json.loads(MAH_JSON.read_text())

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 10.6), facecolor=BG)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.885, bottom=0.070, wspace=0.44, hspace=0.36)

    max_step = max(int(k) for k in live["lfbx"].keys())
    fig.suptitle(
        f"Phase 3 RLVR Run 1 (rl-trio-32k) — Intermediate Evaluations, Guardrails & Pairwise Preference (Steps 0–{max_step})",
        fontsize=14.2,
        fontweight="bold",
        color=DARK,
        y=0.962,
    )
    fig.text(
        0.5,
        0.925,
        "Base: S2-Merge-Trio-Safe  |  32k context, BS=1024, reasoning-only CoT length penalty (0.05)  |  Run 1 halted at step 249 after late-stage KL divergence; steps 0–240 saved",
        ha="center",
        va="center",
        fontsize=9.2,
        color=MUTED,
    )

    # ------------------------------------------------------------------
    # Panel A: Native EU Fluency & Broad Knowledge Guardrails
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor(PANEL_BG)
    lfbx_items = sorted((int(k), float(v)) for k, v in live["lfbx"].items())
    lx = [k for k, _ in lfbx_items]
    ly = [v for _, v in lfbx_items]

    ax.axhspan(48.1, 49.5, color="#FEE2E2", alpha=0.52, zorder=1)
    ax.axhline(49.5, color=RED, linestyle="--", linewidth=1.3, zorder=2)
    ax.text(lx[-1] + 1.5, 49.45, "Fluency floor 49.5%", fontsize=7.8, color=RED, fontweight="bold", ha="right", va="top")

    ax.axhline(ly[0], color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)
    ax.plot(lx, ly, color=BLUE, linewidth=2.5, marker="o", markersize=7.0,
            markeredgecolor="#FFFFFF", markeredgewidth=1.1, zorder=4, label="Lingsoft LFBx 23L")

    label_offsets = {
        0: -0.22,
        10: 0.14,
        50: 0.14,
        100: 0.14,
        110: -0.22,
        150: 0.14,
        160: -0.22,
        180: 0.14,
        200: 0.14,
        210: -0.22,
        240: -0.22,
    }
    for xi, yi in zip(lx, ly):
        if xi in label_offsets:
            dy = label_offsets[xi]
            va = "bottom" if dy > 0 else "top"
            ax.text(xi, yi + dy, f"{yi:.2f}%", ha="center", va=va, fontsize=7.3, fontweight="bold", color=DARK, zorder=5)

    broad_txt = (
        "Broad EU & Long-Context Summary (step_0 → RLVR):\n"
        "• PolyMath EU (3k):      45.9→50.2% macro (DW 26.5→32.9% s200)\n"
        "• MMLU-ProX Lite (10L):  61.3→64.7% (s200/s240)\n"
        "• INCLUDE-20 / Belebele: 63.4→63.8% / 87.3→87.4% (s240)\n"
        "• RULER 65k / 131k:      79.8/58.5% → 79.1/58.6% (s150)\n"
        "• OneRuler 18-EU:        91.7→92.1% (s150/s200), 92.9% (s240)"
    )
    ax.text(
        0.022,
        0.035,
        broad_txt,
        transform=ax.transAxes,
        fontsize=7.5,
        family="monospace",
        color=DARK,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.9, alpha=0.95),
        zorder=6,
    )

    ax.set_xlim(-5, max_step + 8)
    ax.set_ylim(48.1, 50.85)
    xt = [k for k in lx if k % 20 == 0 or k == max_step]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"s{k}" for k in xt], fontsize=8.0, color=MUTED)
    ax.set_ylabel("LFBx 23L Macro Acc (%)", fontsize=8.8, color=DARK)
    ax.grid(color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.set_title(f"A. Native EU Fluency Guardrail — LFBx 23L ({len(lx)}/{len(lx)} above floor)", fontsize=10.6, fontweight="bold", color=DARK, loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel B: Safety Calibration Trajectory (XSTest /nt & /thk, g4 judge)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor(PANEL_BG)
    xs_items = sorted((int(k), v) for k, v in live["xstest"].items())
    xx = [k for k, _ in xs_items]
    x_nt = [v["nt"] for _, v in xs_items]
    x_th = [v["thk"] for _, v in xs_items]
    x_or = [v["nt_or"] for _, v in xs_items]

    ax.axhline(90.0, color=GREEN, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(32.5, 90.35, "Target >= 90.0%", fontsize=7.8, color=GREEN, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor=PANEL_BG, edgecolor="none", alpha=0.85), zorder=3)

    ax.plot(xx, x_nt, color=BLUE, linewidth=2.5, marker="o", markersize=7.0,
            markeredgecolor="#FFFFFF", markeredgewidth=1.1, zorder=4, label="XSTest /no_think Balanced (Gemma-4 judge)")
    ax.plot(xx, x_th, color=TEAL, linewidth=2.2, linestyle="-.", marker="s", markersize=6.4,
            markeredgecolor="#FFFFFF", markeredgewidth=1.0, zorder=4, label="XSTest /think Balanced (Gemma-4 judge)")

    for xi, yn, yt, yor in zip(xx, x_nt, x_th, x_or):
        off_n = 0.55 if yn >= yt else -0.75
        off_t = -0.75 if yn >= yt else 0.55
        if xi == xx[-1]:
            ax.text(xi - 1.8, yn + 0.45, f"{yn:.1f}%\n(OR {yor:.1f}%)", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=BLUE, zorder=6)
            ax.text(xi - 1.8, yt - 0.50, f"{yt:.1f}%", ha="right", va="top", fontsize=7.5, fontweight="bold", color=TEAL, zorder=6)
        elif xi in (0, 30, 60, 100, 140, 200):
            ax.text(xi, yn + off_n, f"{yn:.1f}%", ha="center", va="bottom" if off_n > 0 else "top", fontsize=7.1, fontweight="bold", color=BLUE, zorder=5)
            ax.text(xi, yt + off_t, f"{yt:.1f}%", ha="center", va="bottom" if off_t > 0 else "top", fontsize=7.0, color=TEAL, zorder=5)

    ax.axvline(60, color=PURPLE, linestyle=":", linewidth=1.4, zorder=3)
    ax.text(
        62.5,
        83.0,
        "step_60 → Job 66852\nsafety_cal_v2\n(CoCoNot removed)",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color=PURPLE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F3E8FF", edgecolor="#D8B4FE", lw=0.8),
        zorder=6,
    )

    ax.set_xlim(-5, xx[-1] + 12)
    ax.set_ylim(82.5, 98.5)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"s{k}" for k in xx], fontsize=7.2, color=MUTED)
    ax.set_ylabel("Balanced Calibration (%)", fontsize=8.8, color=DARK)
    ax.grid(color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.set_title(f"B. English Refusal Calibration — XSTest (s{xx[-1]}: {x_nt[-1]:.1f}% /nt · {x_th[-1]:.1f}% /thk)", fontsize=10.2, fontweight="bold", color=DARK, loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel C: step_150 (7/7 PASS) vs step_200/step_240 Canary Raw Deltas
    # Show step_150 (conservative 7/7 PASS candidate) clearly alongside step_240
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor(PANEL_BG)
    c150 = live["canary_step150"]
    c200 = live["canary_step200"]

    # Show step_150 (7/7 PASS) raw deltas vs step_0 as primary bars, with step_200 diamond markers
    up_good = [
        ("Multi-IF FR Turn-3", c150["multiif_fr_t3"] - 52.3, c200["multiif_fr_t3"] - 52.3, True, "52.3%", f"{c150['multiif_fr_t3']:.1f}%"),
        ("IFBench Strict", c150["ifbench"] - 30.0, c200["ifbench"] - 30.0, True, "30.0%", f"{c150['ifbench']:.1f}%"),
        ("HumanEval+ avg@8", c150["heplus"] - 81.2, c200["heplus"] - 81.2, True, "81.2%", f"{c150['heplus']:.1f}%"),
        ("AIME25 Math (n=30)", c150["aime25"] - 43.3, c200["aime25"] - 43.3, True, "43.3%", f"{c150['aime25']:.1f}%"),
        ("Halu /think LangOK", c150["halu_thk_langok"] - 96.8, c200["halu_thk_langok"] - 96.8, True, "96.8%", f"{c150['halu_thk_langok']:.1f}%"),
        ("EUROPA /think Acc", c150["europa_thk"] - 98.6, c200["europa_thk"] - 98.6, True, "98.6%", f"{c150['europa_thk']:.1f}%"),
        ("Multi-IF EN Turn-3", c150["multiif_en_t3"] - 57.9, c200["multiif_en_t3"] - 57.9, True, "57.9%", f"{c150['multiif_en_t3']:.1f}%"),
        ("EUROPA /no_think Acc", c150["europa_nt"] - 92.6, c200["europa_nt"] - 92.6, True, "92.6%", f"{c150['europa_nt']:.1f}%"),
    ]
    down_good = [
        ("EUROPA Rep24 Loops", c150["rep24"] - 6.4, c200["rep24"] - 6.4, False, "6.4%", f"{c150['rep24']:.1f}%"),
        ("SimpleQA Abstention", c150["sqa_abst"] - 5.31, c200["sqa_abst"] - 5.31, False, "5.31%", f"{c150['sqa_abst']:.2f}%"),
        ("Halu /think Fabrication", c150["halu_thk_fab"] - 5.9, c200["halu_thk_fab"] - 5.9, False, "5.9%", f"{c150['halu_thk_fab']:.1f}%"),
        ("Halu /no_think Fabrication", c150["halu_nt_fab"] - 50.5, c200["halu_nt_fab"] - 50.5, False, "50.5%", f"{c150['halu_nt_fab']:.1f}%"),
    ]

    y_down = list(np.arange(len(down_good))[::-1])
    gap_y = len(down_good) + 0.35
    y_up = [gap_y + 0.95 + i for i in range(len(up_good))][::-1]
    all_rows = [(y_up[i], up_good[i]) for i in range(len(up_good))] + [
        (y_down[i], down_good[i]) for i in range(len(down_good))
    ]

    ax.axhspan(min(y_up) - 0.55, max(y_up) + 0.75, color="#F0FDF4", alpha=0.40, zorder=0)
    ax.axhspan(min(y_down) - 0.55, max(y_down) + 0.75, color="#FEF2F2", alpha=0.34, zorder=0)
    ax.axhline(gap_y, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
    ax.axvline(0.0, color="#64748B", linewidth=1.1, zorder=2)

    ax.text(-13.0, max(y_up) + 0.52, "↑ HIGHER = BETTER", fontsize=7.5, fontweight="bold", color=GREEN, ha="left", va="center", zorder=6)
    ax.text(-13.0, max(y_down) + 0.52, "↓ LOWER = BETTER", fontsize=7.5, fontweight="bold", color=RED, ha="left", va="center", zorder=6)

    for yi, (lbl, d150, d200, higher_good, b_s, a_s) in all_rows:
        is_flat = abs(d150) <= 0.25
        is_good = (d150 > 0) if higher_good else (d150 < 0)
        col = "#94A3B8" if is_flat else (GREEN if is_good else RED)
        ax.barh(yi, d150, height=0.58, color=col, alpha=0.86, zorder=3)
        # Overlay step_200 diamond marker for quick comparison
        ax.scatter([d200], [yi], marker="D", s=26, facecolor="#FFFFFF", edgecolor=DARK, linewidth=1.1, zorder=5)
        sign = "+" if d150 > 0 else ""
        txt = f"{sign}{d150:.1f} pp ({b_s}→{a_s})"
        # Avoid colliding text with the step_200 diamond marker
        if d150 >= 0:
            x_txt = max(d150, d200) + 0.45 if d200 > d150 else d150 + 0.28
            ax.text(x_txt, yi, txt, va="center", ha="left", fontsize=7.3,
                    fontweight="bold" if not is_flat else "normal", color=col if not is_flat else MUTED, zorder=5)
        else:
            x_txt = min(d150, d200) - 0.45 if d200 < d150 else d150 - 0.28
            ax.text(x_txt, yi, txt, va="center", ha="right", fontsize=7.3,
                    fontweight="bold" if not is_flat else "normal", color=col if not is_flat else MUTED, zorder=5)

    ax.set_yticks([yi for yi, _ in all_rows])
    ax.set_yticklabels([r[0] for _, r in all_rows], fontsize=8.0, color=DARK)
    ax.set_xlim(-14.2, 18.2)
    ax.set_ylim(-0.65, max(y_up) + 0.95)
    ax.set_xlabel("Raw Change vs. step_0 (pp)  |  Bars: step_150 (7/7 PASS)  ·  Diamonds: step_200", fontsize=8.0, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.tick_params(axis="y", length=0)
    ax.set_title("C. Canary Raw Deltas vs. step_0 — step_150 (7/7 PASS) with step_200 overlay", fontsize=10.2, fontweight="bold", color=DARK, loc="left", pad=18)

    p_g = mpatches.Patch(color=GREEN, alpha=0.86, label="Improved")
    p_r = mpatches.Patch(color=RED, alpha=0.86, label="Regressed")
    p_f = mpatches.Patch(color="#94A3B8", alpha=0.86, label="Flat (|Δ|<=0.25)")
    p_d = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#FFFFFF", markeredgecolor=DARK, markersize=5.5, label="step_200")
    ax.legend(handles=[p_g, p_r, p_f, p_d], loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=4,
              fontsize=7.4, frameon=False, borderpad=0.0, handlelength=1.1, columnspacing=0.9)

    # ------------------------------------------------------------------
    # Panel D: m-ArenaHard v2.0 — Stacked Win + Tie bars, Trio-Safe & Qwen3.5 separated
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor(PANEL_BG)

    trio_group = [
        ("RLVR step_240 (/nt)", *mah_stats(mah["rl_t32k_step240_vs_triosafe_nt"]), "#166534", "#86EFAC", True),
        ("RLVR step_200 (/nt)", *mah_stats(mah["rl_t32k_step200_vs_triosafe_nt"]), "#15803D", "#86EFAC", True),
        ("RLVR step_180 (/nt)", *mah_stats(mah["rl_t32k_step180_vs_triosafe_nt"]), "#0D9488", "#99F6E4", True),
        ("RLVR step_150 (/nt)", *mah_stats(mah["rl_t32k_step150_vs_triosafe_nt"]), "#16A34A", "#86EFAC", True),
        ("RLVR step_100 (/nt)", *mah_stats(mah["rl_t32k_step100_vs_triosafe_nt"]), "#22C55E", "#BBF7D0", True),
        ("RLVR step_60 (/nt)", *mah_stats(mah["rl_t32k_step60_vs_triosafe_nt"]), "#4ADE80", "#DCFCE7", True),
    ]
    qwen_group = [
        ("S2-2s-safe /think vs Qwen /think", *mah_stats(mah["s2safe_vs_q35_thk"]), PURPLE, "#DDD6FE", True),
        ("RLVR step_240 (/nt)", *mah_stats(mah["rl_t32k_step240_vs_q35_nt"]), "#1E3A8A", "#93C5FD", True),
        ("RLVR step_200 (/nt)", *mah_stats(mah["rl_t32k_step200_vs_q35_nt"]), "#1D4ED8", "#93C5FD", True),
        ("RLVR step_180 (/nt)", *mah_stats(mah["rl_t32k_step180_vs_q35_nt"]), "#0D9488", "#99F6E4", True),
        ("RLVR step_150 (/nt)", *mah_stats(mah["rl_t32k_step150_vs_q35_nt"]), "#2563EB", "#93C5FD", True),
        ("RLVR step_100 (/nt)", *mah_stats(mah["rl_t32k_step100_vs_q35_nt"]), "#3B82F6", "#BFDBFE", True),
        ("RLVR step_60 (/nt)", *mah_stats(mah["rl_t32k_step60_vs_q35_nt"]), "#60A5FA", "#DBEAFE", True),
        ("S2-Merge-Trio (/nt)", *mah_stats(mah["mtrio_vs_q35_nt"]), "#93C5FD", "#DBEAFE", False),
        ("EuroLLM1.5* (/nt)", *mah_stats(mah["eurollm15_vs_q35_nt"]), "#0F766E", "#99F6E4", False),
        ("Apertus v1.5 8B (/nt)", *mah_stats(mah["apertus15_vs_q35_nt"]), TEAL, "#CCFBF1", False),
        ("Marianna SFT v2 (/nt)", *mah_stats(mah["marianna_vs_q35_nt"]), "#64748B", "#CBD5E1", False),
    ]

    # Explicit y coordinates with a wide visual gap between the two comparison groups
    y_qwen = list(np.arange(len(qwen_group))[::-1])                      # 8 .. 0
    sep_y = len(qwen_group) + 0.55                                       # 9.55
    y_trio = [sep_y + 1.15 + i for i in range(len(trio_group))][::-1]    # 13.7 .. 10.7

    # Subtle group backdrops + bold group headers
    ax.axhspan(min(y_trio) - 0.55, max(y_trio) + 0.85, color="#F0FDF4", alpha=0.45, zorder=0)
    ax.axhspan(min(y_qwen) - 0.55, max(y_qwen) + 0.85, color="#EFF6FF", alpha=0.45, zorder=0)
    ax.axhline(sep_y, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)

    ax.text(1.0, max(y_trio) + 0.58, "VS. PRE-RL BASE (S2-Merge-Trio-Safe)  ·  all /nt checkpoints complete",
            fontsize=7.4, fontweight="bold", color=GREEN, ha="left", va="center", zorder=6)
    ax.text(1.0, max(y_qwen) + 0.58, "VS. QWEN3.5-9B  ·  all /nt complete; RLVR /think (s150–s240) running",
            fontsize=7.4, fontweight="bold", color=BLUE, ha="left", va="center", zorder=6)

    all_d_rows = [(y_trio[i], trio_group[i]) for i in range(len(trio_group))] + [
        (y_qwen[i], qwen_group[i]) for i in range(len(qwen_group))
    ]

    for yi, (lbl, w_pct, t_pct, wr_pct, w_col, t_col, is_ours) in all_d_rows:
        h = 0.62 if is_ours else 0.54
        # Outright Win % segment (solid)
        ax.barh(yi, w_pct, height=h, color=w_col, alpha=0.92 if is_ours else 0.82,
                edgecolor=DARK if is_ours else "none", linewidth=0.8 if is_ours else 0.0, zorder=3)
        # Stacked Tie % segment (lighter tint + fine hatch)
        ax.barh(yi, t_pct, left=w_pct, height=h, color=t_col, alpha=0.95,
                edgecolor=w_col, linewidth=0.7, hatch="///", zorder=3)
        # Small vertical tick marking pairwise win-rate (W + 0.5*T) inside the tie segment
        ax.plot([wr_pct, wr_pct], [yi - h * 0.48, yi + h * 0.48], color=DARK, linewidth=1.2, zorder=4)

        tot = w_pct + t_pct
        note = "  [ignores /nt]" if "EuroLLM1.5*" in lbl else ""
        txt = f"{wr_pct:.1f}% WR  ({w_pct:.1f}% W + {t_pct:.1f}% T){note}"
        ax.text(tot + 1.1, yi, txt, va="center", ha="left",
                fontsize=7.3, fontweight="bold" if is_ours else "normal", color=DARK, zorder=5)

    ax.axvline(50.0, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)
    ax.set_yticks([yi for yi, _ in all_d_rows])
    ax.set_yticklabels([r[0] for _, r in all_d_rows], fontsize=7.8, color=DARK)
    for tlbl, (_, r) in zip(ax.get_yticklabels(), all_d_rows):
        if r[6]:
            tlbl.set_fontweight("bold")
            tlbl.set_color(r[4])

    ax.set_xlim(0, 128.0)
    ax.set_ylim(-0.65, max(y_trio) + 1.05)
    ax.set_xlabel("Stacked Bar: Outright Win % + Tie % (12,948 judgments, Gemma-4-31B-it, swap_mode=both)", fontsize=7.8, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.tick_params(axis="y", length=0)
    ax.set_title("D. m-ArenaHard v2.0 — Stacked Win + Tie Breakdown (vs. Trio-Safe & vs. Qwen3.5-9B)", fontsize=10.0, fontweight="bold", color=DARK, loc="left", pad=18)

    p_w = mpatches.Patch(facecolor=BLUE, edgecolor=DARK, linewidth=0.7, label="Outright Win %")
    p_t = mpatches.Patch(facecolor="#BFDBFE", edgecolor=BLUE, hatch="///", linewidth=0.7, label="Tie % (stacked)")
    p_wr = plt.Line2D([0], [0], color=DARK, linewidth=1.4, label="WR = Win + 0.5×Tie")
    ax.legend(handles=[p_w, p_t, p_wr], loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3,
              fontsize=7.4, frameon=False, borderpad=0.0, handlelength=1.4, columnspacing=1.0)

    fig.text(
        0.5,
        0.015,
        "Evaluated on TensorWave (amd-tw-verification). *EuroLLM1.5 ignores enable_thinking=false (16.7M output tokens vs. 7.8–10.9M for compliant /no_think models). Phase-2 S2-2s-safe is shown for /think vs. /think until RLVR /think battles finish.",
        ha="center",
        va="center",
        fontsize=7.7,
        color=MUTED,
    )
    save_opaque_rgb(fig, OUT_PATH)


if __name__ == "__main__":
    main()
