#!/usr/bin/env python3
"""Render Phase-3 RLVR Run 2 live training curves vs. Run 1 baseline.

Generates an opaque white-background RGB PNG (`figures/rl-run2-live-curves.png`)
comparing Run 2 (resumed from Run 1 global step 150 with PRs #7-#9, kl_tau=1e-3,
cosine LR, and reduced safety ratio) against Run 1 across:
  A. Trainer-inference Mismatch KL (log scale, global steps 1..270+)
  B. Per-environment batch composition (SampleMixer vs. unconstrained async)
  C. Token-level /no_think format validity (ThinkFormatPenaltyConfig)
  D. Native European fluency guard (Lingsoft LFBx 23L, global steps 0..260+)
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
OUT_PATH = REPO / "figures/rl-run2-live-curves.png"

NAVY = "#1F4E79"
CORAL = "#C85A32"
TEAL = "#2A7B6F"
SLATE = "#5C6B73"
GOLD = "#B8860B"
PURPLE = "#6A4C93"
GRID = "#E5E8EC"


def rolling_mean(xs: list[float], ys: list[float], win: int = 5) -> tuple[np.ndarray, np.ndarray]:
    if len(ys) < win:
        return np.array(xs), np.array(ys)
    kernel = np.ones(win) / win
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    padded = np.pad(ys, (pad_l, pad_r), mode="edge")
    return np.array(xs), np.convolve(padded, kernel, mode="valid")


def main() -> None:
    live = json.loads(DATA_PATH.read_text())
    r1_steps = live["steps"]
    r2 = live["run2_67029"]
    r2_steps = r2["steps"]

    max_r2_local = max(s["step"] for s in r2_steps)
    max_r2_global = 150 + max_r2_local

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.5,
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

    # ------------------------------------------------------------------
    # Panel A: Trainer-Inference Mismatch KL (Run 1 vs Run 2)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    r1_kl_x = [s["step"] for s in r1_steps if s.get("mismatch_kl") is not None and s["mismatch_kl"] > 0]
    r1_kl_y = [s["mismatch_kl"] for s in r1_steps if s.get("mismatch_kl") is not None and s["mismatch_kl"] > 0]
    r2_kl_x = [s["global_step"] for s in r2_steps if s.get("mismatch_kl") is not None and s["mismatch_kl"] > 0]
    r2_kl_y = [s["mismatch_kl"] for s in r2_steps if s.get("mismatch_kl") is not None and s["mismatch_kl"] > 0]

    ax.plot(r1_kl_x, r1_kl_y, color=CORAL, ls="--", lw=1.6, alpha=0.9, label="Run 1 (KL=0, off-policy<=4)")
    ax.plot(r2_kl_x, r2_kl_y, color=NAVY, lw=2.3, label="Run 2 (kl_tau=1e-3, off-policy<=1)")
    ax.axvline(150, color=SLATE, ls=":", lw=1.1, alpha=0.85)
    ax.axvline(249, color=CORAL, ls=":", lw=1.1, alpha=0.7)
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 3e-1)
    ax.set_xlim(0, max_r2_global + 8)
    ax.text(152, 1.4e-1, "Run 2 resume\n(step 150)", fontsize=8.0, color=SLATE, va="top")
    ax.text(247, 4.5e-2, "Run 1 halted\n(step 249)", fontsize=8.0, color=CORAL, ha="right", va="top")
    ax.annotate(
        f"Run 2 flat at 0.0005\n(step {r2_kl_x[-1]})",
        xy=(r2_kl_x[-1], r2_kl_y[-1]),
        xytext=(max_r2_global - 70, 1.6e-3),
        fontsize=8.2,
        color=NAVY,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.0},
    )
    ax.set_title("A. Trainer-Inference Mismatch KL (Log Scale)")
    ax.set_xlabel("Global RL Step")
    ax.set_ylabel("Mismatch KL")
    ax.grid(True, which="major", color=GRID, lw=0.7)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D8DDE3", fontsize=8.3)

    # ------------------------------------------------------------------
    # Panel B: Batch Composition Control (SampleMixer, PR #8)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    r1_sx = [s["step"] for s in r1_steps if "judge-safety-nothink" in s.get("envs", {})]
    r1_sy = [s["envs"]["judge-safety-nothink"]["ratio"] for s in r1_steps if "judge-safety-nothink" in s.get("envs", {})]
    r2_sx = [s["global_step"] for s in r2_steps if "judge-safety-nothink" in s.get("envs", {})]
    r2_sy = [s["envs"]["judge-safety-nothink"]["ratio"] for s in r2_steps if "judge-safety-nothink" in s.get("envs", {})]

    r2_etx = [s["global_step"] for s in r2_steps if "judge-eu31-think" in s.get("envs", {})]
    r2_ety = [s["envs"]["judge-eu31-think"]["ratio"] for s in r2_steps if "judge-eu31-think" in s.get("envs", {})]
    r2_emx = [s["global_step"] for s in r2_steps if "english-math" in s.get("envs", {})]
    r2_emy = [s["envs"]["english-math"]["ratio"] for s in r2_steps if "english-math" in s.get("envs", {})]

    ax.plot(r1_sx, r1_sy, color=CORAL, alpha=0.25, lw=0.9)
    rx, ry = rolling_mean(r1_sx, r1_sy, 7)
    ax.plot(rx, ry, color=CORAL, ls="--", lw=1.8, label="Run 1 judge-safety-nothink (15% nom.)")

    ax.plot(r2_sx, r2_sy, color=NAVY, alpha=0.25, lw=0.9)
    rx, ry = rolling_mean(r2_sx, r2_sy, 5)
    ax.plot(rx, ry, color=NAVY, lw=2.2, label="Run 2 judge-safety-nothink (6% target)")

    rx, ry = rolling_mean(r2_etx, r2_ety, 5)
    ax.plot(rx, ry, color=TEAL, lw=1.7, label="Run 2 judge-eu31-think (18% target)")

    rx, ry = rolling_mean(r2_emx, r2_emy, 5)
    ax.plot(rx, ry, color=GOLD, lw=1.7, label="Run 2 english-math (16% target)")

    ax.axvline(150, color=SLATE, ls=":", lw=1.1, alpha=0.85)
    ax.set_xlim(0, max_r2_global + 8)
    ax.set_ylim(0, 52)
    ax.set_title("B. Per-Environment Batch Share (SampleMixer, PR #8)")
    ax.set_xlabel("Global RL Step")
    ax.set_ylabel("Actual Batch Share (%)")
    ax.grid(True, color=GRID, lw=0.7)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D8DDE3", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel C: Token-Level Format Validity (ThinkFormatPenaltyConfig, PR #9)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    tfv = r2.get("think_format_valid", {})
    series_cfg = [
        ("judge-eu31-nothink", "judge-eu31-nothink (/no_think)", CORAL, 2.0, "-"),
        ("judge-safety-nothink", "judge-safety-nothink (/no_think)", TEAL, 2.0, "-"),
        ("agg", "All 9 environments (aggregate)", NAVY, 2.2, "-"),
        ("judge-eu31-think", "judge-eu31-think (/think)", PURPLE, 1.5, "--"),
    ]
    for key, lbl, col, lw, ls in series_cfg:
        pts = tfv.get(key, [])
        if not pts:
            continue
        xs = [150 + p[0] for p in pts]
        ys = [100.0 * p[1] for p in pts]
        ax.plot(xs, ys, color=col, lw=lw, ls=ls, label=lbl, alpha=0.92)

    if tfv.get("judge-eu31-nothink"):
        s0, v0 = tfv["judge-eu31-nothink"][0]
        s1, v1 = tfv["judge-eu31-nothink"][-1]
        ax.annotate(
            f"Step 1: {v0*100:.1f}%",
            xy=(150 + s0, v0 * 100),
            xytext=(150 + s0 + 10, v0 * 100 - 2.2),
            fontsize=8.0,
            color=CORAL,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.9},
        )
        ax.annotate(
            f"Step {s1}: {v1*100:.1f}%",
            xy=(150 + s1, v1 * 100),
            xytext=(150 + s1 - 36, 94.0),
            fontsize=8.0,
            color=CORAL,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.9},
        )

    ax.set_xlim(150, max_r2_global + 5)
    ax.set_ylim(76, 101.2)
    ax.set_title("C. Format Validity under ThinkFormatPenaltyConfig (PR #9)")
    ax.set_xlabel("Global RL Step (Run 2 Continuation from Step 150)")
    ax.set_ylabel("Valid Format Rate (%)")
    ax.grid(True, color=GRID, lw=0.7)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D8DDE3", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel D: Lingsoft LFBx 23L Native European Fluency Guard
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    r1_lfbx = sorted((int(k), float(v)) for k, v in live["lfbx"].items())
    r2_lfbx = sorted((150 + int(k), float(v)) for k, v in r2["lfbx"].items())
    # Prepend init point step_150 to Run 2 curve for visual continuity
    init_val = float(live["lfbx"]["150"])
    r2_lfbx_full = [(150, init_val)] + r2_lfbx

    ax.plot(
        [p[0] for p in r1_lfbx],
        [p[1] for p in r1_lfbx],
        color=CORAL,
        ls="--",
        marker="o",
        ms=3.6,
        lw=1.5,
        alpha=0.85,
        label="Run 1 (steps 0-240)",
    )
    ax.plot(
        [p[0] for p in r2_lfbx_full],
        [p[1] for p in r2_lfbx_full],
        color=NAVY,
        marker="s",
        ms=4.8,
        lw=2.2,
        label="Run 2 (global steps 150-260)",
    )
    ax.axhline(49.5, color="#B22222", ls=":", lw=1.3, label="Fluency guardrail floor (49.5%)")
    ax.axvline(150, color=SLATE, ls=":", lw=1.1, alpha=0.85)

    # Annotate key endpoints cleanly without collisions
    ax.annotate(
        f"Base {r1_lfbx[0][1]:.2f}%",
        xy=(0, r1_lfbx[0][1]),
        xytext=(6, 50.28),
        fontsize=7.9,
        color=SLATE,
    )
    ax.annotate(
        f"Run 1 s240: {r1_lfbx[-1][1]:.2f}%",
        xy=(r1_lfbx[-1][0], r1_lfbx[-1][1]),
        xytext=(192, 49.38),
        fontsize=7.9,
        color=CORAL,
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.9},
    )
    last_r2 = r2_lfbx[-1]
    ax.annotate(
        f"Run 2 g{last_r2[0]}: {last_r2[1]:.2f}%",
        xy=(last_r2[0], last_r2[1]),
        xytext=(last_r2[0] - 58, 50.28),
        fontsize=8.1,
        color=NAVY,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.9},
    )

    ax.set_xlim(-5, max(268, last_r2[0] + 10))
    ax.set_ylim(49.35, 50.48)
    ax.set_title("D. Native European Fluency Guard (Lingsoft LFBx 23L)")
    ax.set_xlabel("Global RL Step")
    ax.set_ylabel("LFBx Shared-23L Score (%)")
    ax.grid(True, color=GRID, lw=0.7)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D8DDE3", fontsize=8.0)

    fig.suptitle(
        "Prelude 9B v3 — Phase 3 RLVR Run 2 Live Dynamics vs. Run 1 Baseline",
        fontsize=13.0,
        fontweight="bold",
        y=0.972,
    )
    fig.text(
        0.5,
        0.938,
        f"Resumed from Run 1 step_150 (local steps 1-{max_r2_local}, global steps 151-{max_r2_global})  |  "
        "LumiOpen/prime-rl@prelude (PRs #7-#9)  |  kl_tau=1e-3, cosine LR 1e-6->1e-7",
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
