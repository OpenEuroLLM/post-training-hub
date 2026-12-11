#!/usr/bin/env python3
"""Render the two multi-panel Per-Language Heatmaps across all completed Canary runs.

Outputs strict opaque RGB PNGs (zero alpha channel / SMask for macOS Preview safety):
  1. clean-ablation-per-lang-flores-wmt.png
     - Panel A: FLORES+ 35L delta-bpb vs. Prelude Base (256k) (lower = better retention)
     - Panel B: WMT24++ EU 15L avg chrF++ (higher = better translation)
  2. clean-ablation-per-lang-halu-europa.png
     - Panel A: OELLM-Hallucination 10L /think Language Match % (higher = better)
     - Panel B: OELLM-Hallucination 10L /think Fabrication % (lower = better)
     - Panel C: EUROPA 36L /think Accuracy % (higher = better)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PER_LANG_DIR = REPO_ROOT / "results" / "canary" / "per_lang"

OUT_DIRS = [
    REPO_ROOT / "figures",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae"),
]

SHORT_LABELS: dict[str, tuple[int, str]] = {
    "exp1a-r03-raw-500m":           (10, "1A r03-raw"),
    "exp1b-r03-clean-500m":         (11, "1B r03-clean"),
    "exp1c-propella-raw-500m":      (12, "1C Propella"),
    "exp1d-ref-prelude-sft-run3-500m": (13, "1D run3-ref"),
    "exp1e-ref-marianna-sft-v2-500m":  (14, "1E Marianna-ref"),
    "exp2a-silo-en-think-500m":     (20, "2A Silo-EN"),
    "exp2b-dolci-think-en-500m":    (21, "2B Dolci-Thk"),
    "exp2c-silo-en-norep24-500m":   (22, "2C Silo-raw"),
    "exp2d-silo50-dolcimt50-500m":  (23, "2D Silo/MT"),
    "exp2e-silo2c50-dolcimt50-500m": (24, "2E Silo2C/MT"),
    "exp3a-eu40-500m":              (30, "3A 40% EU"),
    "exp3b-finepdfs-500m":          (31, "3B +FinePDFs"),
    "exp3c-eu-think-bridge-500m":   (32, "3C +EU Bridge"),
    "exp3d-smoltalk2-mt-if-500m":   (33, "3D +MT-IF"),
    "exp4a-lc-clean-500m":          (40, "4A LC-clean"),
    "exp4b-lc-flag1-ruler-500m":    (41, "4B LC+RULER"),
    "exp4c-lc-flag2-echoes-500m":   (42, "4C LC+echo"),
    "exp4d-lc-plus-idk-500m":       (43, "4D LC+idk"),
    "exp5a-lr1e5-500m":             (50, "5A LR 1e-5"),
    "exp5b-lr4e5-500m":             (51, "5B LR 4e-5"),
    "exp6b-mix-b-500m":             (60, "6B Mix-B"),
    "exp6d-mix-10b-fp5-500m":       (61, "6D 10B-FP5"),
    "exp6h-mix-10b-fp0-500m":       (62, "6H 10B-FP0"),
    "exp6e-mix-23b-max1x-fp0-500m": (63, "6E 23B-FP0"),
    "exp6f-mix-43p5b-max2x-fp0-500m": (64, "6F 43.5B-FP0"),
    "exp6g-mix-47b-max2x-fp7-500m": (65, "6G 47B-FP7"),
    "exp7d-finepdfs-fr15-500m":     (70, "7D FR-15%"),
    "exp7e-finepdfs-mt15-500m":     (71, "7E MT-15%"),
}


def save_rgb(fig: plt.Figure, filename: str) -> None:
    tmp = OUT_DIRS[0] / filename
    tmp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=200, facecolor="white", edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    # Flatten RGBA -> opaque RGB for macOS Preview / Apple PDFKit safety
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        if im.mode == "RGBA":
            bg.paste(im, mask=im.split()[3])
        else:
            bg = im.convert("RGB")
        bg.save(tmp, format="PNG")
    for d in OUT_DIRS[1:]:
        d.mkdir(parents=True, exist_ok=True)
        out = d / filename
        if out.resolve() != tmp.resolve():
            out.write_bytes(tmp.read_bytes())
    print(f"[wrote RGB] {filename} -> {len(OUT_DIRS)} locations")


def load_runs() -> tuple[dict[str, Any], list[tuple[str, str, dict[str, Any]]]]:
    base = json.loads((PER_LANG_DIR / "prelude-base-256k.json").read_text())
    items = []
    for p in sorted(PER_LANG_DIR.glob("*.json")):
        if p.stem == "prelude-base-256k":
            continue
        d = json.loads(p.read_text())
        tag = d.get("run_tag", p.stem)
        order, label = SHORT_LABELS.get(tag, (90, tag[:14]))
        items.append((order, tag, label, d))
    items.sort(key=lambda x: (x[0], x[1]))
    return base, [(t, lbl, d) for _, t, lbl, d in items]


def render_flores_wmt(base: dict[str, Any], runs: list[tuple[str, str, dict[str, Any]]]) -> None:
    base_fl = base["flores_35l"]
    fl_langs = sorted(base_fl.keys(), key=lambda l: (l != "eng_Latn", l))
    wmt_langs = sorted(base["wmt24pp_15l"].keys())

    n_runs = len(runs)
    fig_h = max(8.5, 0.34 * n_runs + 3.2)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16.5, fig_h * 1.45), facecolor="white",
        gridspec_kw={"height_ratios": [1.08, 1.0], "hspace": 0.36}
    )

    # Panel A: FLORES+ 35L delta-bpb vs Base
    mat_fl = np.full((n_runs, len(fl_langs)), np.nan)
    for i, (_, _, d) in enumerate(runs):
        fl = d.get("flores_35l", {})
        for j, lg in enumerate(fl_langs):
            if lg in fl and lg in base_fl:
                mat_fl[i, j] = (fl[lg] - base_fl[lg]) * 1000.0  # millibits (mbpb)

    im1 = ax1.imshow(mat_fl, aspect="auto", cmap="RdYlGn_r", vmin=-10, vmax=80)
    ax1.set_yticks(range(n_runs))
    ax1.set_yticklabels([lbl for _, lbl, _ in runs], fontsize=8.5, fontweight="bold")
    ax1.set_xticks(range(len(fl_langs)))
    ax1.set_xticklabels([l.split("_")[0] for l in fl_langs], rotation=45, ha="right", fontsize=8)
    ax1.set_title(
        f"A. FLORES+ 35-Language Retention: Δbpb vs. Prelude Base (256k) in millibits (mbpb ↓, lower = less forgetting; n={n_runs} runs)",
        fontsize=11.5, fontweight="bold", pad=10, color="#0f172a"
    )
    for i in range(n_runs):
        for j in range(len(fl_langs)):
            v = mat_fl[i, j]
            if not np.isnan(v):
                txt_col = "white" if v > 55 or v < -5 else "#0f172a"
                ax1.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=6.5, color=txt_col)
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.018, pad=0.01)
    cb1.set_label("Δbpb (mbpb ↓)", fontsize=8.5)

    # Panel B: WMT24++ EU 15L avg chrF++
    mat_wmt = np.full((n_runs + 1, len(wmt_langs)), np.nan)
    for j, lg in enumerate(wmt_langs):
        v = base["wmt24pp_15l"][lg]
        mat_wmt[0, j] = v["avg"] if isinstance(v, dict) else float(v)
    for i, (_, _, d) in enumerate(runs):
        w = d.get("wmt24pp_15l", {})
        for j, lg in enumerate(wmt_langs):
            if lg in w:
                v = w[lg]
                mat_wmt[i + 1, j] = v["avg"] if isinstance(v, dict) else float(v)

    im2 = ax2.imshow(mat_wmt, aspect="auto", cmap="RdYlGn", vmin=46.0, vmax=66.0)
    ax2.set_yticks(range(n_runs + 1))
    ax2.set_yticklabels(["Base (256k)"] + [lbl for _, lbl, _ in runs], fontsize=8.5, fontweight="bold")
    ax2.set_xticks(range(len(wmt_langs)))
    ax2.set_xticklabels([l.split("_")[0] for l in wmt_langs], fontsize=8.5)
    ax2.set_title(
        "B. WMT24++ EU 15-Language Translation Quality: Avg chrF++ (↑, higher = better; bidirectional en↔xx mean)",
        fontsize=11.5, fontweight="bold", pad=10, color="#0f172a"
    )
    for i in range(n_runs + 1):
        for j in range(len(wmt_langs)):
            v = mat_wmt[i, j]
            if not np.isnan(v):
                txt_col = "white" if v < 50.0 or v > 63.0 else "#0f172a"
                ax2.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.2, color=txt_col)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.018, pad=0.01)
    cb2.set_label("chrF++ (↑)", fontsize=8.5)

    fig.suptitle("Prelude 9B Clean Ablations — Per-Language EU Retention & Translation Heatmaps", fontsize=14, fontweight="bold", y=0.995, color="#0f172a")
    save_rgb(fig, "clean-ablation-per-lang-flores-wmt.png")


def render_halu_europa(runs: list[tuple[str, str, dict[str, Any]]]) -> None:
    halu_langs = ["en", "de", "fr", "es", "it", "nl", "pl", "pt", "fi", "sv"]
    eu_langs = sorted(l for l in runs[-1][2].get("europa_36l_think", {}).keys() if l != "kat")

    n_runs = len(runs)
    fig_h = max(9.0, 0.34 * n_runs + 3.4)
    fig = plt.figure(figsize=(17.0, fig_h * 1.45), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.35, wspace=0.14)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_f = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, :])

    # Panel A: Hallucination /think LangOK
    mat_l = np.full((n_runs, len(halu_langs)), np.nan)
    mat_f = np.full((n_runs, len(halu_langs)), np.nan)
    for i, (_, _, d) in enumerate(runs):
        h = d.get("hallucination_10l", {})
        for j, lg in enumerate(halu_langs):
            if lg in h:
                mat_l[i, j] = h[lg].get("language_ok", np.nan)
                mat_f[i, j] = h[lg].get("fabrication", np.nan)

    im_l = ax_l.imshow(mat_l, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    ax_l.set_yticks(range(n_runs))
    ax_l.set_yticklabels([lbl for _, lbl, _ in runs], fontsize=8.2, fontweight="bold")
    ax_l.set_xticks(range(len(halu_langs)))
    ax_l.set_xticklabels(halu_langs, fontsize=8.5, fontweight="bold")
    ax_l.set_title("A. OELLM-Hallucination 10L (/think): Target Language Match % (↑)", fontsize=10.8, fontweight="bold", pad=8)
    for i in range(n_runs):
        for j in range(len(halu_langs)):
            v = mat_l[i, j]
            if not np.isnan(v):
                txt_col = "white" if v < 30 or v > 85 else "#0f172a"
                ax_l.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.0, color=txt_col)
    fig.colorbar(im_l, ax=ax_l, fraction=0.032, pad=0.015)

    # Panel B: Hallucination /think Fabrication
    im_f = ax_f.imshow(mat_f, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=80)
    ax_f.set_yticks(range(n_runs))
    ax_f.set_yticklabels(["" for _ in runs])
    ax_f.set_xticks(range(len(halu_langs)))
    ax_f.set_xticklabels(halu_langs, fontsize=8.5, fontweight="bold")
    ax_f.set_title("B. OELLM-Hallucination 10L (/think): Fabrication Rate % (↓)", fontsize=10.8, fontweight="bold", pad=8)
    for i in range(n_runs):
        for j in range(len(halu_langs)):
            v = mat_f[i, j]
            if not np.isnan(v):
                txt_col = "white" if v > 58 or v < 12 else "#0f172a"
                ax_f.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.0, color=txt_col)
    fig.colorbar(im_f, ax=ax_f, fraction=0.032, pad=0.015)

    # Panel C: EUROPA 36L /think Accuracy
    mat_e = np.full((n_runs, len(eu_langs)), np.nan)
    for i, (_, _, d) in enumerate(runs):
        eu = d.get("europa_36l_think", {})
        for j, lg in enumerate(eu_langs):
            if lg in eu:
                mat_e[i, j] = eu[lg]

    im_e = ax_e.imshow(mat_e, aspect="auto", cmap="RdYlGn", vmin=45, vmax=100)
    ax_e.set_yticks(range(n_runs))
    ax_e.set_yticklabels([lbl for _, lbl, _ in runs], fontsize=8.2, fontweight="bold")
    ax_e.set_xticks(range(len(eu_langs)))
    ax_e.set_xticklabels(eu_langs, rotation=45, ha="right", fontsize=8.0)
    ax_e.set_title("C. EUROPA 35-Language Reasoning Accuracy (/think, % ↑ — Prelude 35 target languages)", fontsize=11.0, fontweight="bold", pad=8)
    for i in range(n_runs):
        for j in range(len(eu_langs)):
            v = mat_e[i, j]
            if not np.isnan(v):
                txt_col = "white" if v < 58 or v > 92 else "#0f172a"
                ax_e.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.4, color=txt_col)
    fig.colorbar(im_e, ax=ax_e, fraction=0.018, pad=0.01)

    fig.suptitle("Prelude 9B Clean Ablations — Per-Language Hallucination (/think) & EUROPA Reasoning Heatmaps", fontsize=14, fontweight="bold", y=0.995, color="#0f172a")
    save_rgb(fig, "clean-ablation-per-lang-halu-europa.png")


def main() -> None:
    base, runs = load_runs()
    render_flores_wmt(base, runs)
    render_halu_europa(runs)


if __name__ == "__main__":
    main()
