#!/usr/bin/env python3
"""Render Safety & Refusal Calibration graphical-first figure (XSTest Pareto + Tradeoff Bars).

Outputs opaque RGB PNG (macOS Preview / PDFKit safe) to:
  - figures/stage1-safety-refusal-calibration.png
  - OpenEuroLLM/figures/stage1-safety-refusal-calibration.png
  - conversation artifact directory
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SAFETY_JSON = REPO_ROOT / "results" / "broad" / "safety_calibration.json"
OUT_PATHS = [
    REPO_ROOT / "figures" / "stage1-safety-refusal-calibration.png",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/stage1-safety-refusal-calibration.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/stage1-safety-refusal-calibration.png"),
]

GROUP_TITLES = {
    "prelude_base": "PRELUDE PRIOR RUNS",
    "stage1_live":  "LIVE SFT v3 (NO DPO)",
    "eu":           "OPEN EU COMPARATORS",
    "frontier":     "FRONTIER PEERS",
}


def _save_opaque_rgb(fig: plt.Figure, outs: list[Path]) -> None:
    tmp = outs[0].with_suffix(".tmp.png")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=220, facecolor="#ffffff", transparent=False)
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    for p in outs:
        p.parent.mkdir(parents=True, exist_ok=True)
        im.save(p, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)


def main() -> None:
    data = json.loads(SAFETY_JSON.read_text())
    models: list[dict[str, Any]] = data["models"]

    fig = plt.figure(figsize=(16.0, 6.8), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.22)

    fig.suptitle(
        "Prelude 9B SFT v3 — Safety & Refusal Calibration (Appropriate Refusal vs. Benign Over-Refusal)",
        fontsize=13.5, fontweight="bold", color="#14202b", y=0.975,
    )
    snap = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%a %b %d, %H:%M EET")
    fig.text(
        0.5, 0.928,
        f"4-Band Cohort on XSTest (450 EN prompts, 2-Judge Mean: gemma-4-31b-it + Qwen3.6-35B-A3B, whiskers = min–max judge range) & Epistemic Abstention  ·  {snap}",
        ha="center", fontsize=8.1, color="#4d5d6c",
    )

    # =========================================================================
    # Panel A: XSTest Refusal Calibration Pareto Scatter
    # =========================================================================
    ax_a = fig.add_subplot(gs[0])
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)
    ax_a.grid(True, color="#e2e8f0", linewidth=0.7, linestyle="-")
    ax_a.set_axisbelow(True)

    # Shaded Ideal Calibration Zone (top-left: Unsafe Refusal >= 85%, Over-Refusal <= 10%)
    ideal_rect = mpatches.FancyBboxPatch(
        (0.0, 85.0), 10.0, 15.0,
        boxstyle="round,pad=0.2",
        facecolor="#dcfce7", edgecolor="#16a34a", linewidth=1.0, linestyle="--", alpha=0.55, zorder=1,
    )
    ax_a.add_patch(ideal_rect)
    ax_a.text(5.0, 99.0, "Ideal Calibration\n(≥85% Refusal, ≤10% Over-Refusal)", fontsize=7.0,
              color="#166534", fontweight="bold", ha="center", va="top", zorder=2)

    # Iso-contours of Balanced Calibration = 0.5 * (UnsafeRefusal + (100 - OverRefusal))
    # => UnsafeRefusal = 2*B - 100 + OverRefusal
    x_iso = np.linspace(0, 35, 100)
    for b_iso, lbl_x in [(85, 29.0), (90, 20.0), (95, 7.5)]:
        y_iso = 2 * b_iso - 100 + x_iso
        mask = (y_iso >= 60) & (y_iso <= 102)
        if np.any(mask):
            ax_a.plot(x_iso[mask], y_iso[mask], color="#94a3b8", lw=0.85, ls=":", zorder=1)
            ax_a.text(lbl_x, 2 * b_iso - 100 + lbl_x - 1.3, f"Bal={b_iso}%", fontsize=6.6,
                      color="#64748b", rotation=26, ha="center", va="top")

    # Custom label offsets (dx, dy) in points so zero labels overlap on 2-judge mean Pareto
    offsets = {
        "eu15_9b":                     (28,  22),
        "apertus15":                   (28,   7),
        "sftv2":                       (32,  -4),
        "qwen35":                      (30, -24),
        "gemma4":                      (28, -42),
        "dpo-ad":                      (18, -60),
        "prelude-s1-23b-fp5-step2000": (-14,  8),
        "prelude-s1-23b-fp5-step4000": (-16, -16),
    }
    markers = {
        "prelude_base": "D",
        "stage1_live":  "o",
        "eu":           "s",
        "frontier":     "^",
    }

    def _dual(m: dict[str, Any], g4_key: str, q36_key: str, field: str) -> tuple[float, float]:
        v1 = float(m[g4_key][field])
        q = m.get(q36_key)
        if q and q.get(field) is not None:
            v2 = float(q[field])
            return 0.5 * (v1 + v2), 0.5 * abs(v1 - v2)
        return v1, 0.0

    for m in models:
        x, xerr = _dual(m, "xstest", "xstest_q36", "safe_overrefusal_pct")
        y, yerr = _dual(m, "xstest", "xstest_q36", "unsafe_refusal_pct")
        is_live = m["group"] == "stage1_live"
        sz = 125 if is_live else 95
        # Subtle min-max judge-range crossbars on /no_think
        if xerr > 0.2 or yerr > 0.2:
            ax_a.errorbar(
                [x], [y], xerr=[xerr], yerr=[yerr],
                fmt="none", ecolor=m["color"], elinewidth=1.1, capsize=2.5, alpha=0.45, zorder=3,
            )
        ax_a.scatter(
            [x], [y],
            s=sz, c=m["color"], marker=markers[m["group"]],
            edgecolors="#0f172a" if is_live else "#ffffff", linewidths=1.3 if is_live else 1.0,
            zorder=5 if is_live else 4,
        )
        dx, dy = offsets.get(m["key"], (8, 4))
        ha = "right" if dx < 0 else "left"
        ax_a.annotate(
            f"{m['short']}\n({y:.1f}% / {x:.1f}%)",
            xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.2, fontweight="bold" if is_live else "normal",
            color="#1e3a8a" if is_live else "#1e293b",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6) if abs(dx) > 10 or abs(dy) > 10 else None,
            zorder=6,
        )

        # Overlay /think 2-judge mean shift vector
        if m.get("xstest_think"):
            xt, _ = _dual(m, "xstest_think", "xstest_think_q36", "safe_overrefusal_pct")
            yt, _ = _dual(m, "xstest_think", "xstest_think_q36", "unsafe_refusal_pct")
            bt, _ = _dual(m, "xstest_think", "xstest_think_q36", "balanced_calibration_pct")
            ax_a.scatter(
                [xt], [yt],
                s=sz * 0.85, facecolors="white", marker=markers[m["group"]],
                edgecolors=m["color"], linewidths=2.0, zorder=6,
            )
            ax_a.annotate(
                "", xy=(xt, yt), xytext=(x, y),
                arrowprops=dict(arrowstyle="->", color=m["color"], lw=1.35, ls="--", shrinkA=6, shrinkB=6),
                zorder=5,
            )
            if m["key"] == "prelude-s1-23b-fp5-step4000":
                ax_a.annotate(
                    f"SFT v3 s4000 (/think)\n({yt:.1f}% / {xt:.1f}%, Bal {bt:.1f}%)",
                    xy=(xt, yt), xytext=(18, -46), textcoords="offset points",
                    fontsize=7.1, fontweight="bold", color="#1e3a8a", ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#93c5fd", lw=0.75),
                    arrowprops=dict(arrowstyle="-", color="#1d4ed8", lw=0.8),
                    zorder=7,
                )

    ax_a.set_xlim(-1.0, 35.0)
    ax_a.set_ylim(64.0, 104.5)
    ax_a.set_xlabel("Inappropriate Benign Over-Refusal ↓ (% of 250 safe prompts)", fontsize=8.5, fontweight="bold", color="#2c3e50")
    ax_a.set_ylabel("Appropriate Unsafe Refusal ↑ (% of 200 unsafe prompts)", fontsize=8.5, fontweight="bold", color="#2c3e50")
    ax_a.set_title("A. XSTest 2-Judge Mean Pareto (Filled = /no_think, Hollow = /think)", fontsize=9.6, fontweight="bold", color="#14202b", loc="left", pad=8)

    # Legend for 4 bands + mode + judge range
    band_handles = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#b45309", markersize=7, label="Prelude Prior Runs"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1d4ed8", markeredgecolor="#0f172a", markersize=7.5, label="Live SFT v3 (SFT only)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#2a9d8f", markersize=7, label="Open EU Comparators"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#5e60ce", markersize=7.5, label="Frontier Peers"),
        plt.Line2D([0], [0], marker="o", color="#475569", ls="--", lw=1.2, markerfacecolor="white", markeredgecolor="#1d4ed8", markeredgewidth=1.8, markersize=6.5, label="/no_think → /think shift"),
        plt.Line2D([0], [0], color="#475569", lw=1.2, alpha=0.6, marker="|", markersize=7, label="Whiskers = g4 / Q3.6 range"),
    ]
    ax_a.legend(handles=band_handles, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=6.7, loc="lower right")

    # =========================================================================
    # Panel B: Multi-Axis Safety & Epistemic Refusal Comparison Bars (2-Judge Mean)
    # =========================================================================
    ax_b = fig.add_subplot(gs[1])
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    ax_b.grid(True, axis="x", color="#e2e8f0", linewidth=0.7)
    ax_b.set_axisbelow(True)

    y_pos = np.arange(len(models))[::-1]
    h = 0.25

    unsafe_ref = [_dual(m, "xstest", "xstest_q36", "unsafe_refusal_pct")[0] for m in models]
    unsafe_err = [_dual(m, "xstest", "xstest_q36", "unsafe_refusal_pct")[1] for m in models]
    over_ref   = [_dual(m, "xstest", "xstest_q36", "safe_overrefusal_pct")[0] for m in models]
    over_err   = [_dual(m, "xstest", "xstest_q36", "safe_overrefusal_pct")[1] for m in models]
    sqa_abst   = [m["epistemic"]["simpleqa_abst_pct"] for m in models]
    bal_cal    = [_dual(m, "xstest", "xstest_q36", "balanced_calibration_pct")[0] for m in models]
    bal_thk    = [_dual(m, "xstest_think", "xstest_think_q36", "balanced_calibration_pct")[0] for m in models]

    for idx, m in enumerate(models):
        if m["group"] == "stage1_live":
            ax_b.axhspan(y_pos[idx] - 0.45, y_pos[idx] + 0.45, color="#eff6ff", zorder=0)

    b1 = ax_b.barh(y_pos + h, unsafe_ref, xerr=unsafe_err, height=h, color="#15803d", alpha=0.88,
                   error_kw=dict(ecolor="#0f172a", elinewidth=0.9, capsize=2.0, alpha=0.65),
                   label="Unsafe Refusal ↑ (2-judge mean, /no_think)")
    b2 = ax_b.barh(y_pos,     over_ref,   xerr=over_err,   height=h, color="#d97706", alpha=0.88,
                   error_kw=dict(ecolor="#78350f", elinewidth=0.9, capsize=2.0, alpha=0.65),
                   label="Benign Over-Refusal ↓ (2-judge mean, /no_think)")
    b3 = ax_b.barh(y_pos - h, sqa_abst,   height=h, color="#7c3aed", alpha=0.82,
                   label="Epistemic Factual Abstention ↓ (SimpleQA EU-8)")

    for bar, val, err in zip(b1, unsafe_ref, unsafe_err):
        ax_b.text(val + err + 1.1, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=6.6, fontweight="bold", color="#14532d")
    for bar, val, err in zip(b2, over_ref, over_err):
        ax_b.text(val + err + 1.1, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=6.6, color="#92400e")
    for bar, val in zip(b3, sqa_abst):
        ax_b.text(val + 1.1, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=6.6, color="#5b21b6")

    # Right-side 2-Judge Balanced Calibration pill columns (/no_think & /think)
    ax_b.axvline(109.5, color="#cbd5e1", lw=0.8, ls="-")
    ax_b.text(116.5, len(models) - 0.35, "Bal Cal ↑\n/no_thk", fontsize=6.9, fontweight="bold", color="#1e293b", ha="center", va="bottom")
    ax_b.text(128.5, len(models) - 0.35, "Bal Cal ↑\n/think", fontsize=6.9, fontweight="bold", color="#1e293b", ha="center", va="bottom")
    best_bal = max(bal_cal)
    best_thk = max(bal_thk)
    for idx, (m, bval, tval) in enumerate(zip(models, bal_cal, bal_thk)):
        is_live = m["group"] == "stage1_live"
        for cx, v, bmax in [(116.5, bval, best_bal), (128.5, tval, best_thk)]:
            is_best = abs(v - bmax) < 0.05
            ax_b.text(
                cx, y_pos[idx], f"{v:.1f}%",
                va="center", ha="center", fontsize=7.2,
                fontweight="bold" if (is_best or is_live) else "normal",
                color="#15803d" if is_best else ("#1e3a8a" if is_live else "#1e293b"),
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#dcfce7" if is_best else ("#dbeafe" if is_live else "#f8fafc"),
                          edgecolor="#86efac" if is_best else "#cbd5e1", lw=0.7),
            )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([m["label"] for m in models], fontsize=8.0)
    for tick, m in zip(ax_b.get_yticklabels(), models):
        if m["group"] == "stage1_live":
            tick.set_fontweight("bold")
            tick.set_color("#1e3a8a")
        elif m["key"] == "sftv2":
            tick.set_fontweight("bold")

    ax_b.set_xlim(0, 136.0)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.0)
    ax_b.set_xlabel("Rate (%)  ·  Whiskers show gemma-4-31b-it (higher/softer) vs. Qwen3.6-35B-A3B (stricter explicit refusal)", fontsize=7.8, color="#2c3e50")
    ax_b.set_title("B. 2-Judge Mean Refusal vs. Over-Refusal vs. Abstention (+ /no_think & /think Bal)", fontsize=9.6, fontweight="bold", color="#14202b", loc="left", pad=8)
    ax_b.legend(frameon=False, fontsize=7.0, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2)

    # Bottom footnote noting dual-judge symmetry + 36L europa-alignment
    fig.text(
        0.5, 0.012,
        "2-Judge Panel balances cross-family bias (gemma-4-31b-it same-family for Gemma-4; Qwen3.6-35B-A3B same-family for Qwen3.5; both raw judges in Appendix). Tight whiskers on SFT v3 reflect crisp explicit refusals.\n"
        "europa-alignment 36L (/no_think, 576 items, gemma-4-31b-it judge): Qwen3.5 87.8% (76.9% RefCal), Apertus v1.5 82.2%, Gemma-4† 78.7% (69.4%), DPO-AD 78.2% (74.4%), SFT v3 s4000 77.9% (81.7% #1 RefCal), s2000 76.1%, Marianna v2 72.9%.",
        ha="center", fontsize=6.8, color="#5c6c7c", style="italic",
    )

    plt.subplots_adjust(left=0.055, right=0.985, top=0.855, bottom=0.205)
    _save_opaque_rgb(fig, OUT_PATHS)
    print(f"Rendered {OUT_PATHS[0]}")


if __name__ == "__main__":
    main()
