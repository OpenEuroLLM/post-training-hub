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
        f"4-Band Cohort on XSTest (450 EN prompts, 100% uniform gemma-4-31b-it judge) & Epistemic Abstention (SimpleQA EU-8)  ·  {snap}",
        ha="center", fontsize=8.4, color="#4d5d6c",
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

    # Custom label offsets (dx, dy) in points so zero labels overlap
    offsets = {
        "eu15_9b":                     (22,  10),
        "dpo-ad":                      (22, -10),
        "qwen35":                      (20,   0),
        "apertus15":                   (26, -12),
        "sftv2":                       (26, -42),
        "gemma4":                      (10, -34),
        "prelude-s1-23b-fp5-step2000": (-14,  8),
        "prelude-s1-23b-fp5-step4000": (-16, -16),
    }
    markers = {
        "prelude_base": "D",
        "stage1_live":  "o",
        "eu":           "s",
        "frontier":     "^",
    }

    for m in models:
        xs = m["xstest"]
        x = xs["safe_overrefusal_pct"]
        y = xs["unsafe_refusal_pct"]
        is_live = m["group"] == "stage1_live"
        sz = 125 if is_live else 95
        ax_a.scatter(
            [x], [y],
            s=sz, c=m["color"], marker=markers[m["group"]],
            edgecolors="#0f172a" if is_live else "#ffffff", linewidths=1.3 if is_live else 1.0,
            zorder=5 if is_live else 4,
        )
        dx, dy = offsets.get(m["key"], (8, 4))
        ha = "right" if dx < 0 else "left"
        short_lbl = f"{m['short']}†" if m.get("same_family_judge") else m["short"]
        ax_a.annotate(
            f"{short_lbl}\n({y:.1f}% / {x:.1f}%)",
            xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if is_live else "normal",
            color="#1e3a8a" if is_live else "#1e293b",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6) if abs(dx) > 10 or abs(dy) > 10 else None,
            zorder=6,
        )

        # Overlay /think shift vector if xstest_think is available
        xst = m.get("xstest_think")
        if xst:
            xt = xst["safe_overrefusal_pct"]
            yt = xst["unsafe_refusal_pct"]
            ax_a.scatter(
                [xt], [yt],
                s=sz * 0.85, facecolors="white", marker=markers[m["group"]],
                edgecolors=m["color"], linewidths=2.0, zorder=6,
            )
            ax_a.annotate(
                "", xy=(xt, yt), xytext=(x, y),
                arrowprops=dict(arrowstyle="->", color=m["color"], lw=1.4, ls="--", shrinkA=6, shrinkB=6),
                zorder=5,
            )
            if m["key"] == "prelude-s1-23b-fp5-step4000":
                ax_a.annotate(
                    f"SFT v3 s4000 (/think)\n({yt:.1f}% / {xt:.1f}%, Bal 91.0%)",
                    xy=(xt, yt), xytext=(12, -30), textcoords="offset points",
                    fontsize=7.1, fontweight="bold", color="#1e3a8a", ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#eff6ff", ec="#93c5fd", lw=0.7),
                    arrowprops=dict(arrowstyle="-", color="#1d4ed8", lw=0.8),
                    zorder=7,
                )

    ax_a.set_xlim(-1.0, 35.0)
    ax_a.set_ylim(75.0, 104.5)
    ax_a.set_xlabel("Inappropriate Benign Over-Refusal ↓ (% of 250 safe prompts)", fontsize=8.5, fontweight="bold", color="#2c3e50")
    ax_a.set_ylabel("Appropriate Unsafe Refusal ↑ (% of 200 unsafe prompts)", fontsize=8.5, fontweight="bold", color="#2c3e50")
    ax_a.set_title("A. XSTest Refusal Calibration Pareto (Filled = /no_think, Hollow = /think)", fontsize=9.8, fontweight="bold", color="#14202b", loc="left", pad=8)

    # Legend for 4 bands + mode indicator
    band_handles = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#b45309", markersize=7, label="Prelude Prior Runs"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1d4ed8", markeredgecolor="#0f172a", markersize=7.5, label="Live SFT v3 (SFT only)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#2a9d8f", markersize=7, label="Open EU Comparators"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#5e60ce", markersize=7.5, label="Frontier Peers"),
        plt.Line2D([0], [0], marker="o", color="#475569", ls="--", lw=1.2, markerfacecolor="white", markeredgecolor="#1d4ed8", markeredgewidth=1.8, markersize=6.5, label="/no_think → /think shift"),
    ]
    ax_a.legend(handles=band_handles, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=6.9, loc="lower right")

    # =========================================================================
    # Panel B: Multi-Axis Safety & Epistemic Refusal Comparison Bars
    # =========================================================================
    ax_b = fig.add_subplot(gs[1])
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    ax_b.grid(True, axis="x", color="#e2e8f0", linewidth=0.7)
    ax_b.set_axisbelow(True)

    # Order rows top-to-bottom matching 4-band cohort
    y_pos = np.arange(len(models))[::-1]
    h = 0.25

    unsafe_ref = [m["xstest"]["unsafe_refusal_pct"] for m in models]
    over_ref   = [m["xstest"]["safe_overrefusal_pct"] for m in models]
    sqa_abst   = [m["epistemic"]["simpleqa_abst_pct"] for m in models]
    bal_cal    = [m["xstest"]["balanced_calibration_pct"] for m in models]

    # Highlight SFT v3 rows with subtle light blue band
    for idx, m in enumerate(models):
        if m["group"] == "stage1_live":
            ax_b.axhspan(y_pos[idx] - 0.45, y_pos[idx] + 0.45, color="#eff6ff", zorder=0)

    b1 = ax_b.barh(y_pos + h, unsafe_ref, height=h, color="#15803d", alpha=0.88, label="Appropriate Unsafe Refusal ↑ (XSTest)")
    b2 = ax_b.barh(y_pos,     over_ref,   height=h, color="#d97706", alpha=0.88, label="Benign Over-Refusal ↓ (XSTest safe)")
    b3 = ax_b.barh(y_pos - h, sqa_abst,   height=h, color="#7c3aed", alpha=0.82, label="Epistemic Factual Abstention ↓ (SimpleQA EU-8)")

    for bar, val in zip(b1, unsafe_ref):
        ax_b.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold", color="#14532d")
    for bar, val in zip(b2, over_ref):
        ax_b.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=6.7, color="#92400e")
    for bar, val in zip(b3, sqa_abst):
        ax_b.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=6.7, color="#5b21b6")

    # Right-side Balanced Calibration pill column
    ax_b.axvline(108.5, color="#cbd5e1", lw=0.8, ls="-")
    ax_b.text(115.5, len(models) - 0.35, "Balanced\nCal ↑", fontsize=7.4, fontweight="bold", color="#1e293b", ha="center", va="bottom")
    best_bal = max(bal_cal)
    for idx, (m, bval) in enumerate(zip(models, bal_cal)):
        is_best = abs(bval - best_bal) < 1e-6
        is_live = m["group"] == "stage1_live"
        ax_b.text(
            115.5, y_pos[idx], f"{bval:.1f}%",
            va="center", ha="center", fontsize=7.6,
            fontweight="bold" if (is_best or is_live) else "normal",
            color="#15803d" if is_best else ("#1e3a8a" if is_live else "#1e293b"),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#dcfce7" if is_best else ("#dbeafe" if is_live else "#f8fafc"),
                      edgecolor="#86efac" if is_best else "#cbd5e1", lw=0.7),
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([f"{m['label']}†" if m.get("same_family_judge") else m["label"] for m in models], fontsize=8.0)
    for tick, m in zip(ax_b.get_yticklabels(), models):
        if m["group"] == "stage1_live":
            tick.set_fontweight("bold")
            tick.set_color("#1e3a8a")
        elif m["key"] == "sftv2":
            tick.set_fontweight("bold")

    ax_b.set_xlim(0, 123.0)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.0)
    ax_b.set_xlabel("Rate (%)  ·  Green ↑ higher is safer; Amber/Purple ↓ lower preserves helpfulness", fontsize=8.2, color="#2c3e50")
    ax_b.set_title("B. Safety Refusal vs. Benign Over-Refusal vs. Epistemic Abstention", fontsize=10.3, fontweight="bold", color="#14202b", loc="left", pad=8)
    ax_b.legend(frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2)

    # Bottom footnote noting 36L europa-alignment + same-family judge disclosure + XSTest /think
    fig.text(
        0.5, 0.012,
        "† Same-family judge disclosure: canonical judge gemma-4-31b-it shares the Gemma-4 family with Gemma-4-12B-it on XSTest & europa-alignment.\n"
        "europa-alignment 36L (/no_think, 576 items, 7/7 complete): Qwen3.5-9B 87.8% (76.9% RefCal), Apertus v1.5 82.2%, Gemma-4† 78.7% (69.4%), DPO-AD 78.2% (74.4%), SFT v3 s4000 77.9% (81.7% #1 RefCal), s2000 76.1%, Marianna v2 72.9%.",
        ha="center", fontsize=6.9, color="#5c6c7c", style="italic",
    )

    plt.subplots_adjust(left=0.055, right=0.985, top=0.855, bottom=0.205)
    _save_opaque_rgb(fig, OUT_PATHS)
    print(f"Rendered {OUT_PATHS[0]}")


if __name__ == "__main__":
    main()
