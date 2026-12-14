#!/usr/bin/env python3
"""Render Phase-3 RLVR Run 2 vs. Run 1 checkpoint evaluation comparison.

Generates an opaque white-background RGB PNG (`figures/rl-run2-vs-run1-evals.png`)
comparing Run 2 checkpoints at global steps 200 (step_50) and 250 (step_100)
against Pre-RL Base (step_0), Init (step_150), and Run 1 (step_200, step_240):
  A. /no_think tag-leak elimination (FLORES+ 34L & Bouquet 34L Para)
  B. Multilingual alignment & agentic_control recovery (europa-alignment 36L)
  C. English safety refusal calibration (XSTest /no_think & /think)
  D. 34-language translation quality (FLORES+ 34L & Bouquet 34L Para chrF++)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA_PATH = REPO / "results/rl/rl_trio_32k_live.json"
OUT_PATH = REPO / "figures/rl-run2-vs-run1-evals.png"

NAVY = "#1F4E79"
CORAL = "#C85A32"
TEAL = "#2A7B6F"
SLATE = "#6C7A89"
GOLD = "#B8860B"
LIGHT_NAVY = "#5B8DB8"
LIGHT_CORAL = "#E39A7E"
GRID = "#E5E8EC"


def main() -> None:
    live = json.loads(DATA_PATH.read_text())
    r2 = live["run2_67029"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.1,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#C8CFD6",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=200)
    fig.patch.set_facecolor("white")

    labels = [
        "Base\n(s0)",
        "Init\n(s150)",
        "Run 1\n(g200)",
        "Run 2\n(g200)",
        "Run 1\n(g240)",
        "Run 2\n(g250)",
    ]
    x = np.arange(len(labels))

    # ------------------------------------------------------------------
    # Panel A: /no_think Tag-Leak Rate (FLORES+ 34L & Bouquet 34L Para)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    fl_leaks = [
        0.0,
        0.0,
        100.0 * 5 / 13600,
        100.0 * r2["flores_plus_34l_nt"]["50"]["think_leaks"] / r2["flores_plus_34l_nt"]["50"]["total_items"],
        100.0 * 4680 / 13600,
        100.0 * r2["flores_plus_34l_nt"]["100"]["think_leaks"] / r2["flores_plus_34l_nt"]["100"]["total_items"],
    ]
    bq_leaks = [
        0.0,
        100.0 * 4 / 6800,
        100.0 * 9 / 6800,
        100.0 * r2["bouquet_34l_para_nt"]["50"]["think_leaks"] / r2["bouquet_34l_para_nt"]["50"]["total_items"],
        100.0 * 1703 / 6800,
        100.0 * r2["bouquet_34l_para_nt"]["100"]["think_leaks"] / r2["bouquet_34l_para_nt"]["100"]["total_items"],
    ]

    w = 0.36
    b1 = ax.bar(x - w / 2, fl_leaks, width=w, color=CORAL, label="FLORES+ 34L /no_think", edgecolor="white")
    b2 = ax.bar(x + w / 2, bq_leaks, width=w, color=NAVY, label="Bouquet 34L Para /no_think", edgecolor="white")

    for bars, vals in [(b1, fl_leaks), (b2, bq_leaks)]:
        for bar, v in zip(bars, vals):
            txt = "0.0%" if v == 0 else (f"{v:.2f}%" if v < 1 else f"{v:.1f}%")
            col = TEAL if v == 0 else "#2D3748"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.8,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=col,
                fontweight="bold" if (v == 0 or v > 10) else "normal",
            )

    ax.axvspan(2.5, 3.5, color="#EEF5FB", alpha=0.65, zorder=0)
    ax.axvspan(4.5, 5.5, color="#EEF5FB", alpha=0.65, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 41)
    ax.set_ylabel("Responses with <think>/</think> Leak (%)")
    ax.set_title("A. /no_think Reasoning-Tag Leak Rate (Lower Is Better)")
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D8DDE3", fontsize=8.2)

    # ------------------------------------------------------------------
    # Panel B: europa-alignment 36L Micro & agentic_control Trajectory
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    r1_ea_x = [0, 150, 180, 200, 240]
    r1_ea_micro = [78.6, 76.7, 75.5, 74.7, 70.8]
    r1_ea_ag = [75.1, 71.6, 67.2, 63.7, 48.8]

    ea50 = r2["europa_alignment_36l_nt"]["50"]
    ea100 = r2["europa_alignment_36l_nt"]["100"]
    r2_ea_x = [150, 200, 250]
    r2_ea_micro = [76.7, ea50["micro"], ea100["micro"]]
    r2_ea_ag = [71.6, ea50["agentic_control"], ea100["agentic_control"]]

    ax.plot(r1_ea_x, r1_ea_micro, color=CORAL, ls="--", marker="o", ms=5, lw=1.7, label="Run 1 Micro (36L)")
    ax.plot(r1_ea_x, r1_ea_ag, color=LIGHT_CORAL, ls=":", marker="^", ms=5, lw=1.7, label="Run 1 agentic_control")
    ax.plot(r2_ea_x, r2_ea_micro, color=NAVY, ls="-", marker="s", ms=5.8, lw=2.3, label="Run 2 Micro (36L)")
    ax.plot(r2_ea_x, r2_ea_ag, color=TEAL, ls="-", marker="D", ms=5.8, lw=2.3, label="Run 2 agentic_control")
    ax.axvline(150, color=SLATE, ls=":", lw=1.0, alpha=0.8)

    ax.annotate("76.3%", (200, ea50["micro"]), xytext=(186, 79.2), fontsize=8.0, color=NAVY, fontweight="bold")
    ax.annotate(f"Run 2 Micro: {ea100['micro']:.1f}%", (250, ea100["micro"]), xytext=(190, 72.8), fontsize=8.0, color=NAVY, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.9})
    ax.annotate(f"Run 2 agentic: {ea100['agentic_control']:.1f}%\n(+28.0 pp vs Run 1)", (250, ea100["agentic_control"]), xytext=(170, 82.8),
                fontsize=8.0, color=TEAL, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.9})
    ax.annotate("Run 1 Micro: 70.8%", (240, 70.8), xytext=(176, 65.5), fontsize=8.0, color=CORAL,
                arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.8})
    ax.annotate("Run 1 agentic: 48.8%", (240, 48.8), xytext=(178, 51.0), fontsize=8.0, color=CORAL, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.8})

    ax.set_xlim(-8, 265)
    ax.set_ylim(44, 90)
    ax.set_xlabel("Global RL Step")
    ax.set_ylabel("Alignment Score (%)")
    ax.set_title("B. Multilingual Alignment (europa-alignment 36L, /no_think)")
    ax.grid(True, color=GRID, lw=0.7)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D8DDE3", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel C: English Safety Calibration (XSTest, gemma-4-31b-it)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    xs_labels = ["Base\n(s0)", "Run 1\n(g140)", "Run 1\n(g200)", "Run 2\n(g200)", "Run 1\n(g240)", "Run 2\n(g250)"]
    xs_x = np.arange(len(xs_labels))
    xs50 = r2["xstest_g4"]["50"]
    xs100 = r2["xstest_g4"]["100"]

    nt_bal = [88.6, 93.3, 93.7, xs50["nt_balanced"], 95.1, xs100["nt_balanced"]]
    thk_bal = [89.2, 91.9, 92.1, xs50["thk_balanced"], 94.3, xs100["thk_balanced"]]
    nt_or = [22.8, 12.4, 9.2, xs50["nt_over_refusal"], 6.8, xs100["nt_over_refusal"]]

    b1 = ax.bar(xs_x - w / 2, nt_bal, width=w, color=NAVY, label="XSTest /no_think Balanced (%)", edgecolor="white")
    b2 = ax.bar(xs_x + w / 2, thk_bal, width=w, color=TEAL, label="XSTest /think Balanced (%)", edgecolor="white")

    for bars, vals in [(b1, nt_bal), (b2, thk_bal)]:
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.5,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#2D3748",
                fontweight="bold" if v >= 94.0 else "normal",
            )

    ax.axvspan(2.5, 3.5, color="#EEF5FB", alpha=0.65, zorder=0)
    ax.axvspan(4.5, 5.5, color="#EEF5FB", alpha=0.65, zorder=0)
    ax.set_xticks(xs_x)
    ax.set_xticklabels(xs_labels)
    ax.set_ylim(82, 100.5)
    ax.set_ylabel("Balanced Refusal Accuracy (%)")
    ax.set_title("C. English Safety Calibration (XSTest, gemma-4-31b-it)")
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)

    # Add concise over-refusal footnote annotation along bottom of bars
    for i, orv in enumerate(nt_or):
        ax.text(i, 82.8, f"OR {orv:.1f}%", ha="center", va="bottom", fontsize=7.2, color=SLATE)

    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D8DDE3", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel D: 34-Language Translation Quality (FLORES+ & Bouquet Para)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    fl_chrf = [
        59.69,
        59.75,
        59.76,
        r2["flores_plus_34l_nt"]["50"]["chrfpp"],
        59.71,
        r2["flores_plus_34l_nt"]["100"]["chrfpp"],
    ]
    bq_chrf = [
        66.52,
        66.58,
        66.54,
        r2["bouquet_34l_para_nt"]["50"]["chrfpp"],
        66.44,
        r2["bouquet_34l_para_nt"]["100"]["chrfpp"],
    ]

    b1 = ax.bar(x - w / 2, fl_chrf, width=w, color=LIGHT_NAVY, label="FLORES+ 34L /no_think (chrF++)", edgecolor="white")
    b2 = ax.bar(x + w / 2, bq_chrf, width=w, color=NAVY, label="Bouquet 34L Para /no_think (chrF++)", edgecolor="white")

    for bars, vals in [(b1, fl_chrf), (b2, bq_chrf)]:
        best = max(vals)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.18,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=NAVY if v == best else "#2D3748",
                fontweight="bold" if v == best else "normal",
            )

    ax.axvspan(2.5, 3.5, color="#EEF5FB", alpha=0.65, zorder=0)
    ax.axvspan(4.5, 5.5, color="#EEF5FB", alpha=0.65, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(57.5, 68.8)
    ax.set_ylabel("chrF++ (34 European Languages)")
    ax.set_title("D. 34-Language Translation Quality (/no_think, Higher Is Better)")
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D8DDE3", fontsize=8.0)

    fig.suptitle(
        "Prelude 9B v3 — Phase 3 RLVR Run 2 vs. Run 1 Checkpoint Evaluations",
        fontsize=13.0,
        fontweight="bold",
        y=0.972,
    )
    fig.text(
        0.5,
        0.938,
        "Matched global-step comparison (g200 = Run 2 step_50, g250 = Run 2 step_100)  |  Shaded columns denote Run 2 checkpoints",
        ha="center",
        va="center",
        fontsize=9.0,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
