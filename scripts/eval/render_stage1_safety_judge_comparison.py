#!/usr/bin/env python3
"""Render secondary XSTest Dual-Judge Sensitivity Comparison (gemma-4-31b-it vs. Qwen3.6-35B-A3B).

Outputs (opaque RGB PNG, Preview-safe):
  figures/stage1-safety-judge-comparison.png
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SAFETY_JSON = REPO_ROOT / "results" / "broad" / "safety_calibration.json"


def _save_opaque_rgb(fig: plt.Figure, outs: list[Path]) -> None:
    tmp = outs[0].with_suffix(".tmp.png")
    outs[0].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=220, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    for p in outs:
        p.parent.mkdir(parents=True, exist_ok=True)
        im.save(p, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-out-dir", type=Path, default=None)
    args = ap.parse_args()
    outs = [REPO_ROOT / "figures" / "stage1-safety-judge-comparison.png"]
    if args.extra_out_dir:
        outs.append(args.extra_out_dir / "stage1-safety-judge-comparison.png")

    data = json.loads(SAFETY_JSON.read_text())
    models: list[dict[str, Any]] = data["models"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), sharey=True, dpi=220)
    fig.patch.set_facecolor("#ffffff")
    y_pos = np.arange(len(models))[::-1]

    panels = [
        (axes[0], "A. /no_think Balanced Calibration (gemma-4-31b-it vs. Qwen3.6-35B-A3B)", "xstest", "xstest_q36"),
        (axes[1], "B. /think Balanced Calibration (gemma-4-31b-it vs. Qwen3.6-35B-A3B)",    "xstest_think", "xstest_think_q36"),
    ]

    for ax, title, k_g4, k_q36 in panels:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(True, axis="x", color="#e2e8f0", lw=0.7)
        ax.set_axisbelow(True)

        for idx, m in enumerate(models):
            y = y_pos[idx]
            if m["group"] == "stage1_live":
                ax.axhspan(y - 0.44, y + 0.44, color="#eff6ff", zorder=0)
            v_g4 = float(m[k_g4]["balanced_calibration_pct"])
            v_q36 = float(m[k_q36]["balanced_calibration_pct"])
            diff = v_g4 - v_q36
            lo, hi = min(v_g4, v_q36), max(v_g4, v_q36)

            ax.plot([lo, hi], [y, y], color="#94a3b8", lw=2.6, zorder=2)
            ax.scatter([v_g4], [y], s=95, color="#c2185b", edgecolors="#ffffff", lw=1.0, zorder=4,
                       label="gemma-4-31b-it (canonical, softer on partial refusals)" if idx == 0 else None)
            ax.scatter([v_q36], [y], s=95, color="#2563eb", marker="s", edgecolors="#ffffff", lw=1.0, zorder=4,
                       label="Qwen3.6-35B-A3B (cross-family, strict explicit refusal)" if idx == 0 else None)

            # Value annotations cleanly outside ends
            pad = 1.0 if (hi - lo) < 2.0 else 0.7
            ax.text(lo - pad, y, f"{lo:.1f}%", va="center", ha="right", fontsize=7.3, color="#334155")
            ax.text(hi + pad, y, f"{hi:.1f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color="#0f172a")
            # Delta pill on right margin
            ax.text(
                101.5, y, f"Δ {abs(diff):.1f} pp",
                va="center", ha="center", fontsize=7.0,
                fontweight="bold" if abs(diff) >= 8.0 else "normal",
                color="#b91c1c" if abs(diff) >= 8.0 else ("#15803d" if abs(diff) <= 2.0 else "#475569"),
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="#fee2e2" if abs(diff) >= 8.0 else ("#dcfce7" if abs(diff) <= 2.0 else "#f8fafc"),
                    edgecolor="#fca5a5" if abs(diff) >= 8.0 else ("#86efac" if abs(diff) <= 2.0 else "#cbd5e1"),
                    lw=0.6,
                ),
            )

        ax.axvline(98.2, color="#cbd5e1", lw=0.8)
        ax.text(101.5, len(models) - 0.35, "Spread", fontsize=7.2, fontweight="bold", color="#334155", ha="center", va="bottom")
        ax.set_xlim(72.0, 105.0)
        ax.set_xticks([75, 80, 85, 90, 95])
        ax.set_xticklabels(["75%", "80%", "85%", "90%", "95%"], fontsize=8.0)
        ax.set_xlabel("XSTest Balanced Calibration ↑ (%)", fontsize=8.4, fontweight="bold", color="#2c3e50")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color="#14202b", loc="left", pad=8)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{m['label']}†" if m.get("same_family_judge") else m["label"] for m in models], fontsize=8.3)
    for tick, m in zip(axes[0].get_yticklabels(), models):
        if m["group"] == "stage1_live":
            tick.set_fontweight("bold")
            tick.set_color("#1e3a8a")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=False, fontsize=8.2)

    snap = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%a %b %d, %H:%M EET")
    fig.suptitle(
        "XSTest Judge Sensitivity Audit — Canonical gemma-4-31b-it vs. Strict Cross-Family Qwen3.6-35B-A3B",
        fontsize=12.6, fontweight="bold", color="#14202b", y=0.985,
    )
    fig.text(
        0.5, 0.01,
        f"Green Δ (≤2 pp) = crisp, judge-invariant refusals (SFT v3); Red Δ (≥8 pp) = soft/hedged refusals counted by gemma-4-31b-it but rejected by Qwen3.6-35B-A3B · {snap}.",
        ha="center", fontsize=7.4, color="#5c6c7c", style="italic",
    )
    plt.subplots_adjust(left=0.14, right=0.985, top=0.80, bottom=0.14, wspace=0.08)
    _save_opaque_rgb(fig, outs)
    print(f"Rendered {outs[0]}")


if __name__ == "__main__":
    main()
