#!/usr/bin/env python3
"""Render the 8-panel Reasoning, Repetition, Function-Calling & Hallucination Scorecard.

Complements `clean-ablation-scorecard.png` by visualizing the metrics Jonathan specifically
requested: AIME25 (TW + MF merged), GPQA Diamond (MF), EUROPA /think Acc, EUROPA Repetition
(Rep24 rate, reversed so right = better), BFCL nonlive (MF), OELLM-Hallucination Fabrication
(reversed so right = better), Multi-IF Turn-3 Strict, and FLORES+ Tier-C bpb (reversed).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from PIL import Image
from render_ablation_scorecard import PILOT_META, _pick_metric

REPO_ROOT = Path(__file__).resolve().parents[2]
CANARY_DIR = REPO_ROOT / "results" / "canary"
OUT_PATHS = [
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/clean-ablation-reasoning-hygiene.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/clean-ablation-reasoning-hygiene.png"),
    REPO_ROOT / "figures" / "clean-ablation-reasoning-hygiene.png",
]

# Model Factory extended metrics (AIME25 DP=8 for SKIP_AIME25=1 runs, BFCL nonlive, GPQA Diamond)
MF_EXTENDED: dict[str, dict[str, float]] = {
    "exp1a-r03-raw-500m":            {"bfcl": 82.37},
    "exp1b-r03-clean-500m":          {"bfcl": 81.44},
    "exp1c-propella-raw-500m":       {"bfcl": 71.44},
    "exp1d-ref-prelude-sft-run3-500m": {"bfcl": 63.70},
    "exp1e-ref-marianna-sft-v2-500m":  {"bfcl": 71.20},
    "exp6g-mix-47b-max2x-fp7-500m":    {"bfcl": 82.50},
    "exp6h-mix-10b-fp0-500m":          {"bfcl": 75.90},
    "exp6i-mix-stage1-23b-fp5-500m":   {"bfcl": 81.60},
    "exp2a-silo-en-think-500m":      {"bfcl": 83.24, "gpqa": 19.70},
    "exp2b-dolci-think-en-500m":     {"bfcl": 79.64, "gpqa": 29.29},
    "exp2c-silo-en-norep24-500m":    {"bfcl": 84.10, "gpqa": 22.73},
    "exp2d-silo50-dolcimt50-500m":   {"bfcl": 83.31, "gpqa": 18.18},
    "exp2e-silo2c50-dolcimt50-500m": {"bfcl": 77.34, "gpqa": 12.63, "aime25": 33.33},
    "exp3a-eu40-500m":               {"bfcl": 82.37, "aime25": 6.67},
    "exp3b-finepdfs-500m":           {"bfcl": 79.78, "aime25": 16.67},
    "exp3c-eu-think-bridge-500m":    {"bfcl": 79.35, "aime25": 6.67},
    "exp3d-smoltalk2-mt-if-500m":    {"bfcl": 83.60, "aime25": 13.33},
    "exp4a-lc-clean-500m":           {"bfcl": 82.45},
    "exp4b-lc-flag1-ruler-500m":     {"bfcl": 80.36},
    "exp4c-lc-flag2-echoes-500m":    {"bfcl": 79.35},
    "exp4d-lc-plus-idk-500m":        {"bfcl": 83.88},
}

# Partial live fallback for Exp 2E if its Canary JSON is still wrapping up
LIVE_FALLBACK: dict[str, dict[str, float | None]] = {
    "exp2e-silo2c50-dolcimt50-500m": {
        "flores_35l": 0.863,
        "tier_c": None,
        "halu_known": 78.8,
        "halu_fab": 89.5,
        "europa_def": 86.0,
        "europa_thk": 84.1,
        "europa_rep24": 9.6,
        "multiif_t3": None,
        "aime25": 33.33,
    }
}

BASE_ANCHOR: dict[str, float | None] = {
    "tier_c": 0.886,
}

# /think-mode OELLM-Hallucination language compliance (language_ok %) & fabrication (fab_pct %)
HALU_THINK: dict[str, dict[str, float]] = {
    "exp2a-silo-en-think-500m":      {"lang_ok": 81.4, "fab": 35.5},
    "exp2b-dolci-think-en-500m":     {"lang_ok": 10.2, "fab": 60.9},
    "exp2c-silo-en-norep24-500m":    {"lang_ok": 79.8, "fab": 36.8},
    "exp2d-silo50-dolcimt50-500m":   {"lang_ok": 81.0, "fab": 46.4},
    "exp2e-silo2c50-dolcimt50-500m": {"lang_ok": 80.8, "fab": 36.4},
    "exp3a-eu40-500m":               {"lang_ok": 70.6, "fab": 20.0},
    "exp3b-finepdfs-500m":           {"lang_ok": 78.0, "fab": 26.8},
    "exp3c-eu-think-bridge-500m":    {"lang_ok": 89.0, "fab": 11.8},
    "exp3d-smoltalk2-mt-if-500m":    {"lang_ok": 76.2, "fab": 33.2},
}

# (key, title, unit, higher_is_better, min_target, xlim)
PANELS: list[tuple[str, str, str, bool, float | None, tuple[float, float]]] = [
    ("aime25",         "AIME25 Pass@1 (↑)\nSingle-Pass (n=30, noisy)",     "%",   True,  40.0, (0.0, 46.0)),
    ("gpqa",           "GPQA Diamond (↑)\nSingle-Pass (n=198)",            "%",   True,  30.0, (0.0, 38.0)),
    ("europa_thk",     "EUROPA /think Acc (↑)\n35 Prelude Languages",       "%",   True,  90.0, (72.0, 100.5)),
    ("europa_rep24",   "EUROPA Repetition Rep24 (↓)\nRight-anchored: shorter = less","%", False, 15.0, (32.0, 0.0)),
    ("bfcl",           "BFCL Non-Live Tool Use (↑)\nAST Scorer (n=1390)",  "%",   True,  80.0, (66.0, 92.0)),
    ("multiif_t3",     "Multi-IF EN Turn-3 Strict (↑)\nMulti-Turn IF",     "%",   True,  40.0, (8.0, 56.0)),
    ("halu_known",     "OELLM-Halu Known EU Recall (↑)\n10 EU Languages",  "%",   True,  45.0, (50.0, 86.0)),
    ("halu_fab",       "OELLM-Halu Fabrication (↓)\nRight-anchored: shorter = less","%", False, 75.0, (118.0, 0.0)),
    ("halu_thk_lang",  "Halu /think Language Match (↑)\nDrift to EN Check","%",   True,  90.0, (0.0, 108.0)),
]


def load_arms() -> list[dict[str, Any]]:
    arms: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in sorted(CANARY_DIR.glob("*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        tag = raw.get("run_tag") or p.stem
        if tag not in PILOT_META:
            continue
        seen.add(tag)
        order, label, _ = PILOT_META[tag]
        bm = raw.get("benchmarks") or {}
        bpb_d = (bm.get("bpb") or {}).get("details") or {}
        hal_d = (bm.get("hallucination") or {}).get("details") or {}
        eu_d = (bm.get("europa") or {}).get("details") or {}
        if_d = (bm.get("if_multiif") or {}).get("details") or {}
        cm_d = (bm.get("code_math") or {}).get("details") or {}
        mf = MF_EXTENDED.get(tag, {})

        aime = _pick_metric(cm_d.get("aime25") or {}, ("math_verify", "accuracy", "mean", "pass"))
        if aime is None:
            aime = cm_d.get("aime25_pct")
        if aime is None:
            aime = mf.get("aime25")
        rep = eu_d.get("rep_span_pct")
        if rep is None:
            rep = eu_d.get("think_rep_pct") or eu_d.get("def_rep_pct")

        eu_thk = eu_d.get("think_acc")
        if eu_thk is None:
            eu_thk = eu_d.get("think_pct")
        eu_def = eu_d.get("def_acc")
        if eu_def is None:
            eu_def = eu_d.get("def_pct")
        pl_path = p.parent / "per_lang" / p.name
        if pl_path.exists():
            pl = json.loads(pl_path.read_text())
            ed35 = [v for k, v in (pl.get("europa_36l_def") or {}).items() if k != "kat"]
            et35 = [v for k, v in (pl.get("europa_36l_think") or {}).items() if k != "kat"]
            if ed35:
                eu_def = sum(ed35) / len(ed35)
            if et35:
                eu_thk = sum(et35) / len(et35)

        mif_t3 = _pick_metric(if_d.get("multiif_en") or {}, ("turn_3_prompt_level_strict", "turn_3", "mean"))
        if mif_t3 is None:
            mif_t3 = if_d.get("multiif_en_t3")

        hal_thk_d = hal_d.get("thinking") if isinstance(hal_d.get("thinking"), dict) else {}
        thk_lang = hal_thk_d.get("lang_match_pct")
        if thk_lang is None:
            thk_lang = HALU_THINK.get(tag, {}).get("lang_ok")

        arms.append({
            "tag": tag,
            "order": order,
            "label": label,
            "aime25": aime,
            "gpqa": mf.get("gpqa"),
            "europa_thk": eu_thk if eu_thk is not None else eu_def,
            "europa_is_def_only": eu_thk is None,
            "europa_rep24": rep,
            "bfcl": mf.get("bfcl"),
            "halu_known": hal_d.get("known_pct"),
            "halu_fab": hal_d.get("fab_pct"),
            "halu_thk_lang": thk_lang,
            "multiif_t3": mif_t3,
        })

    # Include Exp 2E live fallback if Canary JSON not yet written
    for tag, fb in LIVE_FALLBACK.items():
        if tag not in seen and tag in PILOT_META:
            order, label, _ = PILOT_META[tag]
            mf = MF_EXTENDED.get(tag, {})
            arms.append({
                "tag": tag,
                "order": order,
                "label": label + " *",
                "aime25": mf.get("aime25"),
                "gpqa": mf.get("gpqa"),
                "europa_thk": fb.get("europa_thk"),
                "europa_is_def_only": False,
                "europa_rep24": fb.get("europa_rep24"),
                "bfcl": mf.get("bfcl"),
                "halu_known": fb.get("halu_known"),
                "halu_fab": fb.get("halu_fab"),
                "halu_thk_lang": HALU_THINK.get(tag, {}).get("lang_ok"),
                "multiif_t3": fb.get("multiif_t3"),
            })

    arms.sort(key=lambda r: r["order"])
    return arms


def main() -> int:
    arms = load_arms()
    n = len(arms)
    fig, axes = plt.subplots(3, 3, figsize=(20.5, max(12.2, 0.96 * n + 3.2)), sharey=True)
    axes_flat = axes.flatten()
    y_pos = np.arange(n)[::-1]

    for ax, (key, title, unit, hib, min_target, xlim) in zip(axes_flat, PANELS):
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlim(xlim)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        ax.set_axisbelow(True)

        # Base anchor line where defined (Tier-C bpb)
        base_val = BASE_ANCHOR.get(key)
        if base_val is not None:
            ax.axvline(base_val, color="#111827", linestyle="-", linewidth=1.6, alpha=0.85, zorder=2)
            ax.text(base_val, n - 0.35, f"Base {base_val:.3f}", fontsize=7.8, fontweight="bold",
                    color="#111827", ha="right" if not hib else "left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

        # Subtle dashed min target line
        if min_target is not None:
            ax.axvline(min_target, color="#6b7280", linestyle="--", linewidth=1.2, alpha=0.8, zorder=1)
            lo, hi = xlim
            # Only label if inside axis bounds
            if min(lo, hi) <= min_target <= max(lo, hi):
                lbl = f"min target ({min_target:g}{'%' if unit=='%' else ''})"
                ax.text(min_target, -0.58, lbl, fontsize=7.5, color="#4b5563", ha="center", va="top")

        # Determine best value in this panel to highlight top performer
        valid_vals = [a[key] for a in arms if a.get(key) is not None]
        best_val = (max(valid_vals) if hib else min(valid_vals)) if valid_vals else None

        for y, arm in zip(y_pos, arms):
            v = arm.get(key)
            if v is None:
                mid = (xlim[0] + xlim[1]) / 2.0
                ax.text(mid, y, "—", ha="center", va="center", fontsize=8.5, color="#9ca3af")
                continue

            # Color coding:
            # - Green if meets/beats min target (or beats Base for Tier-C)
            # - Red if clearly regressed / severe pathology (e.g., Propella Rep24 > 20, BFCL < 75, MIF < 20)
            # - Blue otherwise (neutral chat metric)
            if key == "tier_c" and base_val is not None:
                color = "#16a34a" if v <= base_val else ("#2563eb" if v <= 0.915 else "#dc2626")
            elif key == "europa_rep24":
                color = "#16a34a" if v <= 12.0 else ("#2563eb" if v <= 16.5 else "#dc2626")
            elif key == "bfcl":
                color = "#16a34a" if v >= 82.0 else ("#2563eb" if v >= 78.0 else "#dc2626")
            elif key == "halu_known":
                color = "#16a34a" if v >= 75.0 else ("#2563eb" if v >= 60.0 else "#dc2626")
            elif key == "halu_thk_lang":
                color = "#16a34a" if v >= 85.0 else ("#2563eb" if v >= 75.0 else "#dc2626")
            elif key == "halu_fab":
                color = "#16a34a" if v <= 75.0 else ("#2563eb" if v <= 88.0 else "#dc2626")
            elif min_target is not None:
                good = (v >= min_target) if hib else (v <= min_target)
                bad = (v < min_target * 0.5) if hib else (v > min_target * 1.4)
                color = "#16a34a" if good else ("#dc2626" if bad else "#2563eb")
            else:
                color = "#2563eb"

            is_best = (best_val is not None and abs(v - best_val) < 1e-6)
            edge = "#111827" if is_best else "white"
            lw = 1.6 if is_best else 0.7
            # For higher-is-better panels, extend bar from left edge (low -> v).
            # For lower-is-better reversed panels (right=0/less), extend bar from the RIGHT edge (0 -> v)
            # so shorter bar = literally less repetition/fabrication AND further-right dot = better!
            bar_origin = xlim[0] if hib else xlim[1]
            ax.hlines(y, bar_origin, v, color=color, alpha=0.35, linewidth=6.5, zorder=2)
            ax.scatter([v], [y], color=color, edgecolor=edge, linewidth=lw, s=78 if is_best else 58, zorder=4)

            # Place label cleanly outside the bar tip (to the right for hib=True, to the left for hib=False)
            span = xlim[1] - xlim[0]  # negative when reversed!
            txt = f"{v:.3f}" if unit == "bpb" else f"{v:.1f}%"
            if key == "europa_thk" and arm.get("europa_is_def_only"):
                txt += "†"
            if hib:
                ax.text(v + span * 0.025, y, txt, va="center", ha="left",
                        fontsize=8.2, fontweight="bold" if is_best else "normal",
                        color="#111827" if is_best else "#374151", zorder=5)
            else:
                # span is negative; v - span * 0.025 moves LEFT (toward larger values, outside the right-anchored bar!)
                ax.text(v - span * 0.025, y, txt, va="center", ha="right",
                        fontsize=8.2, fontweight="bold" if is_best else "normal",
                        color="#111827" if is_best else "#374151", zorder=5)

        ax.set_ylim(-0.75, n - 0.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Set y-tick labels on left column only
    for r in (0, 3, 6):
        axes_flat[r].set_yticks(y_pos)
        axes_flat[r].set_yticklabels([a["label"] for a in arms], fontsize=8.3)

    fig.suptitle(
        "Prelude 9B Clean Post-Training — Reasoning, Repetition, Tool-Use, Recall & /think Language Drift (Right = Better Everywhere)",
        fontsize=13.5, fontweight="bold", y=0.988,
    )
    legend_handles = [
        Patch(facecolor="#16a34a", label="Strong / meets min target"),
        Patch(facecolor="#2563eb", label="Mid-pack / active trade-off"),
        Patch(facecolor="#dc2626", label="Regression / pathology (high Rep24, low BFCL, /think language drift)"),
        Patch(facecolor="white", edgecolor="#111827", linewidth=1.5, label="Bold ring = best pilot († = /no_think only)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.958),
               ncol=4, frameon=False, fontsize=9.0)
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.94])

    tmp = OUT_PATHS[0]
    tmp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=180, facecolor="white", edgecolor="none")
    plt.close(fig)
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        if im.mode == "RGBA":
            bg.paste(im, mask=im.split()[3])
        else:
            bg = im.convert("RGB")
        bg.save(tmp, format="PNG")
    for out in OUT_PATHS[1:]:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(tmp.read_bytes())
    print(f"Rendered reasoning/hygiene scorecard ({n} pilots, 9 panels, RGB) -> {[str(p) for p in OUT_PATHS]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
