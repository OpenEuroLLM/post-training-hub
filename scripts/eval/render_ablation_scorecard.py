#!/usr/bin/env python3
"""Render a dedicated single-point zoomed comparison visualization for Prelude 9B Clean Ablations.

Designed to stay legible even with 8-15 tightly clustered Wave 1-3 ablation arms by using
horizontal lollipop / dot-range small multiples with zoomed per-metric axes, shaded Go/No-Go
pass zones, and Base 256k / Marianna SFT v2 vertical reference lines.

Reads all Canary JSON files from `--canary-dir` (default: `results/canary/` or
`figures/dataset_audit/canary_*.json`) and outputs `clean-ablation-scorecard.png`.
"""

from __future__ import annotations

import argparse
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


# Ordered reference anchors + known Wave 1-3 pilot display labels
ANCHORS: list[dict[str, Any]] = [
    {
        "id": "base-256k",
        "label": "Prelude Base (256k)",
        "group": "anchor",
        "color": "#475569",
        "bpb_35l": 0.829,
        "bpb_tier_c": 0.886,
        "wmt_chrf": 58.99,
        "sqa_eu8": 4.44,
        "sqa_abst": 0.06,
        "halu_known": None,
        "halu_fab": None,
        "europa_def": None,
        "europa_thk": None,
        "ifbench": None,
        "multiif_t3": None,
        "he_plus": 56.1,
        "aime25": None,
    },
    {
        "id": "marianna-sft-v2",
        "label": "Marianna SFT v2 (37.7B)",
        "group": "anchor",
        "color": "#0f766e",
        "bpb_35l": 0.862,
        "bpb_tier_c": 0.921,
        "wmt_chrf": 57.80,
        "sqa_eu8": 4.19,
        "sqa_abst": 0.11,
        "halu_known": 53.8,
        "halu_fab": 97.7,
        "europa_def": 75.4,
        "europa_thk": 70.9,
        "ifbench": 18.3,
        "multiif_t3": 27.8,
        "he_plus": 75.0,
        "aime25": 42.9,
    },
    {
        "id": "sft-run3-8e5",
        "label": "SFT run3 (50B, LR 8e-5)",
        "group": "bad_ref",
        "color": "#d97706",
        "bpb_35l": 1.304,
        "bpb_tier_c": 1.476,
        "wmt_chrf": 55.98,
        "sqa_eu8": 2.56,
        "sqa_abst": 3.28,
        "halu_known": 16.2,
        "halu_fab": 72.3,
        "europa_def": None,
        "europa_thk": None,
        "ifbench": None,
        "multiif_t3": None,
        "he_plus": None,
        "aime25": None,
    },
    {
        "id": "prelude-dpo-ad",
        "label": "Prelude DPO-AD (legacy)",
        "group": "bad_ref",
        "color": "#c0392b",
        "bpb_35l": 1.397,
        "bpb_tier_c": 1.563,
        "wmt_chrf": 49.40,
        "sqa_eu8": 0.56,
        "sqa_abst": 35.33,
        "halu_known": 18.8,
        "halu_fab": 8.2,
        "europa_def": 90.5,
        "europa_thk": 88.7,
        "ifbench": 20.0,
        "multiif_t3": 41.1,
        "he_plus": 65.2,
        "aime25": 31.7,
    },
]

PILOT_META: dict[str, tuple[int, str, str]] = {
    "exp1a-r03-raw-500m":         (10, "Exp 1A: r03-raw (0.5B)\n71% Dolci-EN · 29% raw EuroMS",           "#2563eb"),
    "exp1b-r03-clean-500m":       (11, "Exp 1B: r03-clean (0.5B)\n75% Dolci-EN · 25% clean EuroMS",       "#16a34a"),
    "exp1c-propella-raw-500m":       (12, "Exp 1C: Propella@2e-5 (0.5B)\n100% Propella (78% 5L MT)",         "#9333ea"),
    "exp1c-propella-stripped-500m":  (13, "Exp 1C-strip: Propella no-think\n100% Propella (<think> stripped)",  "#a855f7"),
    "exp1d-ref-prelude-sft-run3-500m": (14, "Exp 1D: SFT run3 ref (0.5B)\n80% Prop · 10% D-Thk · 10% EuroMS",  "#7c3aed"),
    "exp1e-ref-marianna-sft-v2-500m":  (15, "Exp 1E: Marianna v2 ref (0.5B)\n76% INT3 · 19% AgTrv · 5% SWE/IF", "#0f766e"),
    "exp2a-silo-en-think-500m":   (20, "Exp 2A: Silo-EN clean (0.5B)\n40% Silo · 35% Dolci · 25% EU",     "#0284c7"),
    "exp2b-dolci-think-en-500m":  (21, "Exp 2B: Dolci-Think EN (0.5B)\n40% Dolci-Thk · 35% Dolci · 25% EU","#0891b2"),
    "exp2c-silo-en-norep24-500m": (22, "Exp 2C: Silo no-Rep24 (0.5B)\n40% raw Silo · 35% Dolci · 25% EU", "#ea580c"),
    "exp2d-silo50-dolcimt50-500m":   (23, "Exp 2D: Silo50/DolciMT50 (0.5B)\n20% Silo · 20% MT-Dolci · 25% EU", "#0d9488"),
    "exp2e-silo2c50-dolcimt50-500m": (24, "Exp 2E: Silo2C-50/DolciMT-50 (0.5B)\n20% raw Silo · 20% MT-Dolci · 25% EU", "#0f766e"),
    "exp3a-eu40-500m":               (30, "Exp 3A: 40% EU share (0.5B)\n35% Silo-2C · 25% Dolci · 40% EU",  "#15803d"),
    "exp3b-finepdfs-500m":           (31, "Exp 3B: +5% FinePDFs EU (0.5B)\nExp 2C + 5% FinePDFs 34L",        "#15803d"),
    "exp3c-eu-think-bridge-500m":    (32, "Exp 3C: +6% Silo EU Bridge (0.5B)\nExp 2C + 6% 12L EN-think->EU", "#15803d"),
    "exp3d-smoltalk2-mt-if-500m":    (33, "Exp 3D: +7% SmolTalk2 MT-IF (0.5B)\nExp 2C + 7% Apache-2.0 MT-IF","#15803d"),
    "exp4a-lc-clean-500m":           (40, "Exp 4A: LC clean (65k pack)\n+5% LC (no RULER, asst<=8k)",        "#4f46e5"),
    "exp4b-lc-flag1-ruler-500m":     (41, "Exp 4B: LC +RULER overlap (65k)\n+5% LC (incl. 11.7% RULER)",     "#4f46e5"),
    "exp4c-lc-flag2-echoes-500m":    (42, "Exp 4C: LC +doc echoes (65k)\n+5% LC (incl. 23.8% asst>8k)",      "#4f46e5"),
    "exp4d-lc-plus-idk-500m":        (43, "Exp 4D: LC +idk MCQ (65k)\n+5% LC (incl. 18.0% idk MCQ)",         "#4f46e5"),
    "exp5a-lr1e5-500m":              (50, "Exp 5A: LR 1e-5 (0.5B)\nExp 2C mix @ LR 1e-5 -> 1e-6",            "#b45309"),
    "exp5b-lr4e5-500m":              (51, "Exp 5B: LR 4e-5 (0.5B)\nExp 2C mix @ LR 4e-5 -> 4e-6",            "#b45309"),
    "exp6b-mix-b-500m":              (60, "Exp 6B: 24B-ratio +10% FP (65k)\n~24B max-scale w/ 10% FinePDFs",  "#be123c"),
    "exp6d-mix-10b-fp5-500m":        (61, "Exp 6D: 10B-FP5 (65k)\n14.5% EU dial · 5% FinePDFs",             "#1d4ed8"),
    "exp6h-mix-10b-fp0-500m":        (62, "Exp 6H: 10B-FP0 (65k)\n14.5% EU dial · 0% FinePDFs",             "#2563eb"),
    "exp6e-mix-23b-max1x-fp0-500m":  (63, "Exp 6E: 23B-FP0 (65k)\n100% 1x EN thk · 0% FinePDFs",            "#0369a1"),
    "exp6f-mix-43p5b-max2x-fp0-500m":(64, "Exp 6F: 43.5B-FP0 (65k)\n2x EN thk · 0% FinePDFs",               "#0284c7"),
    "exp6g-mix-47b-max2x-fp7-500m":  (65, "Exp 6G: 47B-FP7 (65k)\n2x EN thk · 7.4% FinePDFs",               "#be123c"),
    "exp7d-finepdfs-fr15-500m":      (70, "Exp 7D: 15% French FP (65k)\nHigh-res single-lang verbosity test","#dc2626"),
    "exp7e-finepdfs-mt15-500m":      (71, "Exp 7E: 15% Maltese FP (65k)\nLow-res single-lang verbosity test","#e11d48"),
    "exp6-clean-2b":                 (80, "Exp 6: Winning Clean Mix (2.0B)\nScaled 4x · Full Prelude Suite", "#1d4ed8"),
}


def _pick_metric(d: dict[str, Any], substrs: tuple[str, ...]) -> float | None:
    if not isinstance(d, dict):
        return None
    for sub in substrs:
        for k, v in d.items():
            if sub in k.lower() and isinstance(v, (int, float)):
                return float(v) * 100.0 if float(v) <= 1.0 else float(v)
    return None


def _parse_canary_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    tag = raw.get("run_tag") or path.stem.replace("canary_", "").replace("_", "-")
    bm = raw.get("benchmarks") or {}

    bpb_d = (bm.get("bpb") or {}).get("details") or {}
    wmt_d = (bm.get("wmt24pp") or {}).get("details") or {}
    sqa_d = (bm.get("simpleqa") or {}).get("details") or {}
    halu_d = (bm.get("hallucination") or {}).get("details") or {}
    eur_d = (bm.get("europa") or {}).get("details") or {}
    if_d = (bm.get("if_multiif") or {}).get("details") or {}
    cm_d = (bm.get("code_math") or {}).get("details") or {}

    eur_def = eur_d.get("def_acc")
    eur_thk = eur_d.get("think_acc")
    pl_path = path.parent / "per_lang" / path.name
    if pl_path.exists():
        pl = json.loads(pl_path.read_text())
        ed35 = [v for k, v in (pl.get("europa_36l_def") or {}).items() if k != "kat"]
        et35 = [v for k, v in (pl.get("europa_36l_think") or {}).items() if k != "kat"]
        if ed35:
            eur_def = sum(ed35) / len(ed35)
        if et35:
            eur_thk = sum(et35) / len(et35)

    order, label, color = PILOT_META.get(tag, (50, tag, "#2563eb"))
    return {
        "id": tag,
        "order": order,
        "label": label,
        "group": "pilot",
        "color": color,
        "bpb_35l": bpb_d.get("macro_bpb"),
        "bpb_tier_c": bpb_d.get("tier_c_bpb"),
        "wmt_chrf": wmt_d.get("chrf2"),
        "sqa_eu8": sqa_d.get("eu8_acc_pct"),
        "sqa_abst": sqa_d.get("eu8_abst_pct"),
        "halu_known": halu_d.get("known_pct"),
        "halu_fab": halu_d.get("fab_pct"),
        "europa_def": eur_def,
        "europa_thk": eur_thk,
        "ifbench": _pick_metric(if_d.get("ifbench") or {}, ("prompt_level_strict", "strict", "accuracy", "mean")),
        "multiif_t3": _pick_metric(if_d.get("multiif_en") or {}, ("turn_3_prompt_level_strict", "turn_3", "mean")),
        "he_plus": _pick_metric(cm_d.get("humaneval_plus") or {}, ("pass@1", "pass", "accuracy", "mean")),
        "aime25": _pick_metric(cm_d.get("aime25") or {}, ("math_verify", "accuracy", "mean", "pass")),
    }


def load_pilots(canary_paths: list[Path]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for p in canary_paths:
        rec = _parse_canary_json(p)
        if rec:
            seen[rec["id"]] = rec
    return sorted(seen.values(), key=lambda r: (r["order"], r["id"]))


def render_scorecard(
    pilots: list[dict[str, Any]],
    out_paths: list[Path],
    include_refs: bool = False,
) -> None:
    # Default: ONLY Prelude Base (256k) + our clean ablation runs (no Marianna/DPO-AD blowing out the scale)
    anchors = [a for a in ANCHORS if a["id"] == "base-256k" or include_refs]
    rows = anchors + pilots
    n_rows = len(rows)

    has_if_code = any(
        p.get(k) is not None for p in pilots for k in ("ifbench", "multiif_t3", "he_plus", "aime25")
    )

    panels = [
        {
            "key": "bpb_35l",
            "title": "FLORES+ 35L Macro bpb ↓",
            "fmt": "{:.3f}",
            "gate": (0.78, 0.95),
            "gate_label": "Gate <= 0.95",
            "base_ref": 0.829,
            "zoom_pad": 0.025,
            "lower_better": True,
        },
        {
            "key": "bpb_tier_c",
            "title": "FLORES+ Tier-C (13L) bpb ↓",
            "fmt": "{:.3f}",
            "gate": (0.82, 1.05),
            "gate_label": "Gate <= 1.05",
            "base_ref": 0.886,
            "zoom_pad": 0.03,
            "lower_better": True,
        },
        {
            "key": "wmt_chrf",
            "title": "WMT24++ EU 15L chrF++ ↑",
            "fmt": "{:.2f}",
            "gate": (57.0, 62.0),
            "gate_label": "Gate >= 57.0",
            "base_ref": 58.99,
            "zoom_pad": 1.0,
            "lower_better": False,
        },
        {
            "key": "halu_known",
            "title": "OELLM-Halu Known EU Recall ↑ (%)",
            "fmt": "{:.1f}%",
            "gate": (45.0, 100.0),
            "gate_label": "Gate >= 45%",
            "base_ref": None,
            "zoom_pad": 8.0,
            "lower_better": False,
        },
        {
            "key": "sqa_eu8",
            "title": "SimpleQA Verified EU-8 Acc ↑ (%)",
            "fmt": "{:.2f}%",
            "gate": (3.5, 8.0),
            "gate_label": "Gate >= 3.5%",
            "base_ref": 4.44,
            "zoom_pad": 0.45,
            "lower_better": False,
        },
        {
            "key": "europa_best",
            "title": "EUROPA 35L Acc ↑ (%) [Def / Thk]",
            "fmt": "{:.1f}%",
            "gate": (88.0, 100.0),
            "gate_label": "Hybrid Gate >= 88%",
            "base_ref": None,
            "zoom_pad": 6.0,
            "lower_better": False,
        },
    ]

    if has_if_code:
        panels.extend([
            {
                "key": "ifbench",
                "title": "IFBench Strict ↑ (%)",
                "fmt": "{:.1f}%",
                "gate": (25.0, 70.0),
                "gate_label": "Gate >= 25%",
                "base_ref": None,
                "zoom_pad": 6.0,
                "lower_better": False,
            },
            {
                "key": "he_plus",
                "title": "HumanEval+ Pass@1 ↑ (%)",
                "fmt": "{:.1f}%",
                "gate": (75.0, 100.0),
                "gate_label": "Gate >= 75%",
                "base_ref": 56.1,
                "zoom_pad": 4.5,
                "lower_better": False,
            },
        ])

    ncols = 4 if len(panels) == 8 else 3
    nrows_grid = 2
    fig_h = max(5.6, 2.3 + 0.52 * n_rows * nrows_grid)
    fig, axes = plt.subplots(
        nrows_grid, ncols, figsize=(4.5 * ncols + 2.2, fig_h), dpi=220, sharey=True
    )
    fig.patch.set_facecolor("#ffffff")

    snap = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%Y-%m-%d %H:%M EET")
    fig.suptitle(
        "Prelude 9B Clean Post-Training — Single-Point Ablation Comparison vs. Base 256k",
        fontsize=13.2, fontweight="bold", color="#14202b", y=0.985,
    )
    fig.text(
        0.5, 0.946,
        f"Zoomed per-metric comparison ({len(pilots)} pilot arm(s))  ·  Color shows direction vs. Base 256k where defined; blue = chat-only (no Base score)  ·  Updated {snap}",
        ha="center", fontsize=8.0, color="#4d5d6c",
    )

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#475569", markeredgecolor="#0f172a", markersize=6.5, label="Base 256k"),
        Line2D([0], [0], marker="*", color="#15803d", lw=2.4, markerfacecolor="#15803d", markeredgecolor="#0f172a", markersize=10, label="Better than Base 256k"),
        Line2D([0], [0], marker="*", color="#dc2626", lw=2.4, markerfacecolor="#dc2626", markeredgecolor="#0f172a", markersize=10, label="Worse than Base 256k"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#2563eb", markeredgecolor="#0f172a", markersize=10, label="Chat-only (no Base)"),
        Line2D([0], [0], color="#0d9488", linestyle="--", lw=1.1, alpha=0.7, label="Min target (ref)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.5, 0.922), ncol=5,
        frameon=True, facecolor="#f8fafc", edgecolor="#dce3ea", fontsize=7.3,
    )

    y_pos = np.arange(n_rows)
    y_labels = [r["label"] for r in rows]

    for idx, pspec in enumerate(panels):
        ax = axes[idx // ncols, idx % ncols]
        ax.set_facecolor("#fbfcfd")
        ax.grid(axis="x", linestyle="--", linewidth=0.55, color="#cbd5e1", alpha=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")

        vals: list[float | None] = []
        for r in rows:
            if pspec["key"] == "europa_best":
                v = r.get("europa_thk") if r.get("europa_thk") is not None else r.get("europa_def")
            else:
                v = r.get(pspec["key"])
            vals.append(v)

        present = [v for v in vals if isinstance(v, (int, float))]
        pad = pspec["zoom_pad"]
        g_lo, g_hi = pspec["gate"]
        target_v = g_hi if pspec["lower_better"] else g_lo
        if present:
            vmin = min(present)
            vmax = max(present)
            if pspec["base_ref"] is not None:
                vmin = min(vmin, pspec["base_ref"])
                vmax = max(vmax, pspec["base_ref"])
            # Include the soft target line if it sits within a reasonable zoom neighborhood
            if abs(target_v - vmax) <= pad * 5.0 or abs(target_v - vmin) <= pad * 5.0:
                vmin = min(vmin, target_v)
                vmax = max(vmax, target_v)
            span = max(vmax - vmin, pad)
            lo = max(0.0, vmin - span * 0.45)
            hi = vmax + span * 0.55
            # Reverse x-axis on lower-is-better metrics so RIGHT is ALWAYS better across all panels!
            if pspec["lower_better"]:
                ax.set_xlim(hi, lo)
            else:
                ax.set_xlim(lo, hi)
        else:
            lo, hi = 0.0, 1.0

        for yi in y_pos:
            ax.axhline(yi, color="#e2e8f0", linestyle="-", lw=0.6, zorder=0)
        sep_y = len(anchors) - 0.5
        ax.axhline(sep_y, color="#64748b", linestyle="-", lw=0.9, alpha=0.75, zorder=1)

        if pspec["base_ref"] is not None:
            ax.axvline(pspec["base_ref"], color="#475569", linestyle=":", lw=1.2, zorder=2)
        if lo <= target_v <= hi:
            ax.axvline(target_v, color="#0d9488", linestyle="--", lw=1.0, alpha=0.6, zorder=2)
            ax.text(
                target_v, -0.46, f"min target {pspec['fmt'].format(target_v)}",
                ha="center", va="top", fontsize=6.2, color="#0f766e", alpha=0.85,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#f0fdfa", edgecolor="none", alpha=0.85),
                zorder=4,
            )

        for yi, (r, v) in enumerate(zip(rows, vals)):
            if v is None:
                na_txt = "N/A (chat-only)" if r["id"] == "base-256k" else "pending"
                x_left_edge = hi if pspec["lower_better"] else lo
                x_dir = -1.0 if pspec["lower_better"] else 1.0
                ax.text(x_left_edge + x_dir * (hi - lo) * 0.05, yi, na_txt, va="center", ha="left", fontsize=7.0, style="italic", color="#64748b")
                continue

            if r["id"] == "base-256k":
                pt_col = "#475569"
                marker, ms = "D", 75
                lbl = pspec["fmt"].format(v)
                pilot_vals = [x for rr, x in zip(rows, vals) if rr["id"] != "base-256k" and isinstance(x, (int, float))]
                # Place Base label on the visual opposite side of the pilots
                pilots_visually_right = bool(
                    pilot_vals and (
                        (sum(pilot_vals) / len(pilot_vals) < v) if pspec["lower_better"]
                        else (sum(pilot_vals) / len(pilot_vals) > v)
                    )
                )
                visually_left = pilots_visually_right
            else:
                if pspec["base_ref"] is not None:
                    delta = v - pspec["base_ref"]
                    improved = (delta <= 0.0) if pspec["lower_better"] else (delta >= 0.0)
                    pt_col = "#15803d" if improved else "#dc2626"
                    d_fmt = "{:+.3f}" if ".3f" in pspec["fmt"] else ("{:+.2f}" if ".2f" in pspec["fmt"] else "{:+.1f}")
                    lbl = f"{pspec['fmt'].format(v)} ({d_fmt.format(delta)})"
                    # Worse points sit visually LEFT of Base -> label goes LEFT; better sit RIGHT -> label goes RIGHT
                    visually_left = not improved
                else:
                    pt_col = "#2563eb"
                    lbl = pspec["fmt"].format(v)
                    visually_left = False
                marker = "*" if r["group"] == "pilot" else "P"
                ms = 145 if r["group"] == "pilot" else 80

            if pspec["base_ref"] is not None and r["id"] != "base-256k":
                ax.hlines(yi, min(pspec["base_ref"], v), max(pspec["base_ref"], v), color=pt_col, lw=2.8, alpha=0.85, zorder=3)
            ax.scatter([v], [yi], color=pt_col, marker=marker, s=ms, zorder=5, edgecolor="#0f172a", lw=0.6)

            offset = (hi - lo) * 0.035
            if pspec["lower_better"]:
                # On reversed axis: visually left = larger x (+offset), visually right = smaller x (-offset)
                txt_x = (v + offset) if visually_left else (v - offset)
            else:
                txt_x = (v - offset) if visually_left else (v + offset)
            ha = "right" if visually_left else "left"
            ax.text(
                txt_x, yi, lbl,
                va="center", ha=ha,
                fontsize=7.3 if r["group"] == "pilot" else 7.0,
                fontweight="bold" if r["group"] == "pilot" else "normal",
                color=pt_col, zorder=6,
            )

        dir_hint = "better (lower bpb) →  [reversed axis]" if pspec["lower_better"] else "better →"
        no_base_hint = "  ·  no Base score" if pspec["base_ref"] is None else "  ·  vs Base 256k"
        ax.set_title(pspec["title"], fontsize=9.0, fontweight="bold", color="#14202b", loc="left", pad=6)
        ax.set_xlabel(f"{dir_hint}{no_base_hint}", fontsize=7.1, color="#475569", fontweight="bold")
        ax.set_yticks(y_pos)
        if idx % ncols == 0:
            ax.set_yticklabels(y_labels, fontsize=8.3)
            for tick, r in zip(ax.get_yticklabels(), rows):
                if r["group"] == "pilot":
                    tick.set_fontweight("bold")
                    tick.set_color("#0f172a")
                else:
                    tick.set_color("#334155")
        ax.invert_yaxis()
        ax.set_ylim(n_rows - 0.5, -0.5)

    plt.tight_layout(rect=[0, 0.02, 1, 0.875])
    out_paths[0].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_paths[0], bbox_inches="tight", pad_inches=0.16, facecolor="#ffffff")
    plt.close(fig)
    for extra in out_paths[1:]:
        extra.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_paths[0], extra)
    print(f"Rendered ablation scorecard ({len(pilots)} pilots, {len(panels)} panels) -> {[str(p) for p in out_paths]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Prelude 9B single-point Clean Ablation Scorecard.")
    ap.add_argument(
        "--canary-dir",
        type=Path,
        default=Path("/Users/jonathanburdge/git/post-training-hub/results/canary"),
        help="Directory containing Canary JSON summaries (*.json)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        nargs="+",
        default=[
            Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/clean-ablation-scorecard.png"),
            Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/clean-ablation-scorecard.png"),
            Path("/Users/jonathanburdge/git/post-training-hub/figures/clean-ablation-scorecard.png"),
        ],
    )
    ap.add_argument(
        "--include-refs",
        action="store_true",
        help="Also include Marianna SFT v2, legacy LR 8e-5 SFT run3, and Prelude DPO-AD rows",
    )
    args = ap.parse_args()

    canary_files = sorted(args.canary_dir.glob("*.json")) if args.canary_dir.is_dir() else []
    pilots = load_pilots(canary_files)
    render_scorecard(pilots, args.out, include_refs=args.include_refs)


if __name__ == "__main__":
    main()
