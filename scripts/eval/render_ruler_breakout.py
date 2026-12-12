#!/usr/bin/env python3
"""Render RULER 4k -> 131k Long-Context Breakout chart (opaque RGB, Preview-safe).

Reads all JSON files in `results/ruler/` (both full-scale baselines and 0.5B/full-scale
clean SFT runs) and renders a 2x2 visual breakdown:
  1. RULER 9-Task Macro Average (4k -> 131k) comparing full-scale baselines
     (Prelude Base 256k, Marianna SFT v2 37.7B, Prelude DPO-AD 50B) directly
     against Exp 2C, Exp 4A-4D, and Stage-1/2 checkpoints.
  2. Real Long-Context Multi-Hop QA: HotpotQA (4k -> 131k).
  3. Real Long-Context Reading Comprehension: SQuAD (4k -> 131k).
  4. Per-Task Breakdown Heatmap at 65k & 131k across all 9 RULER subtasks
     (separating synthetic NIAH/CWE from real HotpotQA/SQuAD).
"""
from __future__ import annotations

import json
import shutil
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
RULER_DIR = REPO_ROOT / "results" / "ruler"
OUT_PATHS = [
    REPO_ROOT / "figures" / "clean-ablation-ruler-breakout.png",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/clean-ablation-ruler-breakout.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/clean-ablation-ruler-breakout.png"),
]

LENGTHS = ["4096", "8192", "16384", "32768", "65536", "131072"]
LEN_LABELS = ["4k", "8k", "16k", "32k", "65k", "131k"]

TASKS = [
    ("niah_single_1",   "NIAH-S1"),
    ("niah_multikey_1", "MK-1"),
    ("niah_multikey_2", "MK-2"),
    ("niah_multikey_3", "MK-3"),
    ("niah_multiquery", "MQ"),
    ("niah_multivalue", "MV"),
    ("ruler_cwe",       "CWE"),
    ("ruler_qa_hotpot", "HotpotQA"),
    ("ruler_qa_squad",  "SQuAD"),
]

# Display metadata: (order, label, short_label, color, linestyle, marker, lw, group)
MODEL_META: dict[str, tuple[int, str, str, str, str, str, float, str]] = {
    "baseline-prelude-base-256k": (0,  "Prelude Base (256k anchor)",          "Base (256k)",        "#1e293b", "--", "X", 2.4, "base"),
    "baseline-marianna-sft-v2":   (1,  "Marianna SFT v2 (37.7B, 64k+2xYaRN)", "Marianna v2 (38B)",  "#92400e", "--", "P", 2.0, "base"),
    "baseline-prelude-dpo-ad":    (2,  "Prelude DPO-AD (50B legacy)",         "DPO-AD (50B)",       "#991b1b", "--", "x", 2.0, "base"),
    "exp2c-silo-en-norep24-500m": (10, "Exp 2C: 0% LC (0.5B, 32k pack)",      "Exp 2C (0% LC)",     "#64748b", "-.", "s", 2.0, "pilot"),
    "exp4a-lc-clean-500m":        (11, "Exp 4A: 5% clean LC (Stage-1 locked)","Exp 4A (clean LC)",  "#15803d", "-",  "o", 2.9, "pilot"),
    "exp4b-lc-flag1-ruler-500m":  (12, "Exp 4B: +Flag #1 RULER overlap*",     "Exp 4B (+RULER*)",   "#ef4444", ":",  "^", 2.1, "pilot"),
    "exp4c-lc-flag2-echoes-500m": (13, "Exp 4C: +Flag #2 >8k doc echoes",     "Exp 4C (+echoes)",   "#f59e0b", "-.", "D", 2.1, "pilot"),
    "exp4d-lc-plus-idk-500m":     (14, "Exp 4D: +idk MCQ rows",               "Exp 4D (+idk)",      "#0284c7", "-",  "v", 2.2, "pilot"),
    "prelude-s1-23b-fp5-step1000":(19, "Stage-1 step-1000 (4.1B LIVE)",       "S1 s1000 (4.1B)",    "#2563eb", "-",  "*", 2.9, "full"),
    "prelude-s1-23b-fp5-step2000":(20, "Stage-1 step-2000 (8.3B)",            "S1 s2000 (8.3B)",    "#1d4ed8", "-",  "o", 2.5, "full"),
    "prelude-s1-23b-fp5-step4000":(21, "Stage-1 step-4000 (16.6B)",           "S1 s4000 (16.6B)",   "#4f46e5", "-",  "o", 2.5, "full"),
    "prelude-s1-23b-fp5-final":   (22, "Stage-1 final (23.1B)",               "S1 final (23.1B)",   "#0f766e", "-",  "*", 2.9, "full"),
    "prelude-s2a-1p1b-nolc":      (30, "Stage-2A (0% LC cooldown)",           "S2-A (0% LC)",       "#0369a1", "--", "s", 2.5, "full"),
    "prelude-s2b-1p3b-lc":        (31, "Stage-2B (+15.4% LC cooldown)",       "S2-B (+LC)",         "#7c3aed", "-",  "P", 2.7, "full"),
    "prelude-s2-merge":           (32, "Stage-2 Merge (S2-A + S2-LC)",        "S2-Merge",           "#059669", "-",  "*", 2.9, "full"),
}


def _save_opaque_rgb(fig: plt.Figure, paths: list[Path], dpi: int = 220) -> None:
    tmp = paths[0].with_suffix(".tmp.png")
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        if im.mode == "RGBA":
            bg.paste(im, mask=im.split()[3])
        else:
            bg.paste(im)
        im = bg
    im.save(paths[0], format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    for extra in paths[1:]:
        extra.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paths[0], extra)


def load_models() -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for p in sorted(RULER_DIR.glob("*.json")):
        tag = p.stem
        d = json.loads(p.read_text())
        meta = MODEL_META.get(tag, (99, tag, tag, "#334155", "-", "o", 2.0, "other"))
        models.append({
            "tag": tag,
            "order": meta[0],
            "label": meta[1],
            "short": meta[2],
            "color": meta[3],
            "ls": meta[4],
            "marker": meta[5],
            "lw": meta[6],
            "group": meta[7],
            "average": d.get("average") or {},
            "scores": d.get("scores") or {},
        })
    models.sort(key=lambda r: r["order"])
    return models


def _plot_valid(ax: plt.Axes, x: np.ndarray, ys: list[float], m: dict[str, Any], use_full_label: bool = False) -> None:
    pts_x = [xi for xi, yi in zip(x, ys) if not np.isnan(yi)]
    pts_y = [yi for yi in ys if not np.isnan(yi)]
    if not pts_x:
        return
    z = 5 if m["tag"] == "exp4a-lc-clean-500m" else (4 if m["group"] == "full" else 3)
    ax.plot(
        pts_x, pts_y,
        color=m["color"], linestyle=m["ls"], marker=m["marker"],
        linewidth=m["lw"], markersize=6.2 if m["marker"] in ("X", "P", "*") else 5.5,
        label=m["label"] if use_full_label else m["short"],
        zorder=z,
    )


def main() -> int:
    models = load_models()
    if not models:
        print("No RULER JSON files found in", RULER_DIR)
        return 1

    x = np.arange(len(LENGTHS))
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.4))
    fig.patch.set_facecolor("white")

    def _style_line_ax(ax: plt.Axes, title: str, ylabel: str, ylim: tuple[float, float]) -> None:
        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)
        ax.set_ylabel(ylabel, fontsize=9.2, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels(LEN_LABELS, fontsize=9.0)
        ax.set_xlabel("Context Length (tokens)", fontsize=9.0, color="#334155")
        ax.set_ylim(ylim)
        ax.grid(True, color="#e2e8f0", linewidth=0.75)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # Panel 1: RULER 9-Task Macro Average (4k -> 131k)
    ax = axes[0, 0]
    dy_macro = {
        "exp4b-lc-flag1-ruler-500m":  3.2,
        "exp4c-lc-flag2-echoes-500m": 2.2,
        "exp4d-lc-plus-idk-500m":     0.4,
        "exp4a-lc-clean-500m":       -1.8,
        "exp2c-silo-en-norep24-500m": -3.2,
        "prelude-s1-23b-fp5-step1000": -5.6,
        "baseline-prelude-base-256k": -1.5,
        "baseline-marianna-sft-v2":    0.0,
        "baseline-prelude-dpo-ad":     1.2,
    }
    for m in models:
        ys = [m["average"].get(L, np.nan) * 100.0 for L in LENGTHS]
        _plot_valid(ax, x, ys, m, use_full_label=True)
        if not np.isnan(ys[-1]):
            ax.text(
                x[-1] + 0.10, ys[-1] + dy_macro.get(m["tag"], 0.0),
                f"{ys[-1]:.1f}%", fontsize=7.8, fontweight="bold", color=m["color"], va="center",
            )
    ax.set_xlim(-0.25, len(LENGTHS) - 0.10)
    _style_line_ax(ax, "RULER 9-Task Macro Average ↑ (4k → 131k)", "Macro Accuracy (%)", (-4.0, 102.0))
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Panel 2: Real QA — HotpotQA (4k -> 131k)
    ax = axes[0, 1]
    dy_hp = {
        "exp4b-lc-flag1-ruler-500m":  2.0,
        "exp4a-lc-clean-500m":       -0.2,
        "exp4c-lc-flag2-echoes-500m": -2.4,
        "exp2c-silo-en-norep24-500m": -1.0,
        "baseline-prelude-base-256k": -1.0,
        "baseline-marianna-sft-v2":    0.5,
        "baseline-prelude-dpo-ad":     1.2,
    }
    for m in models:
        ys = [(m["scores"].get("ruler_qa_hotpot") or {}).get(L, np.nan) * 100.0 for L in LENGTHS]
        _plot_valid(ax, x, ys, m, use_full_label=False)
        if not np.isnan(ys[-1]):
            ax.text(
                x[-1] + 0.10, ys[-1] + dy_hp.get(m["tag"], 0.0),
                f"{ys[-1]:.0f}%", fontsize=7.6, fontweight="bold", color=m["color"], va="center",
            )
    ax.set_xlim(-0.25, len(LENGTHS) - 0.25)
    _style_line_ax(ax, "Real Long-Context Multi-Hop QA: HotpotQA ↑", "Accuracy (%)", (-3.0, 65.0))
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Panel 3: Real QA — SQuAD (4k -> 131k)
    ax = axes[1, 0]
    dy_sq = {
        "exp4b-lc-flag1-ruler-500m":  2.2,
        "prelude-s1-23b-fp5-step1000": 3.8,
        "exp4d-lc-plus-idk-500m":     0.6,
        "exp4c-lc-flag2-echoes-500m": -0.9,
        "exp4a-lc-clean-500m":       -2.8,
        "exp2c-silo-en-norep24-500m": -1.0,
        "baseline-prelude-base-256k": 0.5,
        "baseline-marianna-sft-v2":  -0.5,
        "baseline-prelude-dpo-ad":    1.2,
    }
    for m in models:
        ys = [(m["scores"].get("ruler_qa_squad") or {}).get(L, np.nan) * 100.0 for L in LENGTHS]
        _plot_valid(ax, x, ys, m, use_full_label=False)
        if not np.isnan(ys[-1]):
            ax.text(
                x[-1] + 0.10, ys[-1] + dy_sq.get(m["tag"], 0.0),
                f"{ys[-1]:.1f}%", fontsize=7.6, fontweight="bold", color=m["color"], va="center",
            )
    ax.set_xlim(-0.25, len(LENGTHS) - 0.18)
    _style_line_ax(ax, "Real Long-Context Reading QA: SQuAD ↑", "Accuracy (%)", (-4.0, 88.0))
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Panel 4: Per-Task Heatmap at 65k & 131k across ALL models (baselines + pilots + full-scale)
    ax = axes[1, 1]
    row_labels: list[str] = []
    mat: list[list[float]] = []
    for m in models:
        for L_key, L_lbl in [("65536", "65k"), ("131072", "131k")]:
            row_labels.append(f"{m['short']} · {L_lbl}")
            row_vals = [((m["scores"].get(tk) or {}).get(L_key, np.nan)) * 100.0 for tk, _ in TASKS]
            mat.append(row_vals)
    arr = np.array(mat, dtype=float)
    im = ax.imshow(arr, cmap="RdYlGn", vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(np.arange(len(TASKS)))
    ax.set_xticklabels([lbl for _, lbl in TASKS], fontsize=8.3, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7.9)
    # Separator between synthetic NIAH/CWE (0..6) and real QA (7..8)
    ax.axvline(6.5, color="#0f172a", linewidth=2.0)
    # Separators between models (thicker dark separator between full-scale baselines and clean SFT)
    n_base = sum(1 for m in models if m["group"] == "base")
    for idx in range(2, len(row_labels), 2):
        if idx == n_base * 2:
            ax.axhline(idx - 0.5, color="#0f172a", linewidth=2.4)
        else:
            ax.axhline(idx - 0.5, color="#ffffff", linewidth=1.8)
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            v = arr[r, c]
            if not np.isnan(v):
                txt_c = "#ffffff" if (v < 26.0 or v > 86.0) else "#0f172a"
                ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7.3, fontweight="bold", color=txt_c)
    ax.set_title("Per-Task RULER Heatmap at 65k & 131k (%)\n(Top: Full Baselines · Bottom: Clean SFT | Left: NIAH/CWE · Right: Real QA)",
                 fontsize=10.2, fontweight="bold", color="#0f172a", pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.ax.tick_params(labelsize=8.0)
    cbar.set_label("Accuracy (%)", fontsize=8.5, color="#334155")

    ts = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%Y-%m-%d %H:%M EET")
    fig.suptitle(
        "RULER 4k → 131k Long-Context Breakout: Full-Scale Baselines vs. Clean SFT Ablations (9 Tasks · n=100/len)",
        fontsize=13.5, fontweight="bold", y=1.01, color="#0f172a",
    )
    fig.text(
        0.5, -0.015,
        f"Baselines (dashed) evaluated on 5 lengths (4k,16k,32k,65k,131k); clean pilots & Stage-1/2 on 6 lengths (+8k). *Exp 4B includes verbatim RULER template overlap. Generated {ts}.",
        ha="center", fontsize=8.3, color="#475569",
    )
    plt.tight_layout()
    _save_opaque_rgb(fig, OUT_PATHS)
    print(f"Rendered clean-ablation-ruler-breakout.png ({len(models)} models) -> {OUT_PATHS[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
