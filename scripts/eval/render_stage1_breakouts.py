#!/usr/bin/env python3
"""Render Weekend-Plan Per-Language European Breakouts and Token-Use / Repetition / Caps
Breakout (opaque RGB, Preview-safe), matching the 4-band Unified Scorecard cohort:

  1. Prelude Base & Full Post-Train Baselines (Base 256k, Marianna SFT v2, Prelude DPO-AD)
  2. Clean Stage-1 / Stage-2 Live Checkpoints (auto-loaded from results/canary/per_lang & broad)
  3. Open European Comparators (Apertus v1.5 8B, EuroLLM1.5-9B-SFT)
  4. Open-Weights Frontier Comparators (Qwen3.5-9B, Gemma-4-12B-it)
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
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
BROAD_DIR = REPO_ROOT / "results" / "broad"
PER_LANG_DIR = REPO_ROOT / "results" / "canary" / "per_lang"

PEER_PL_JSON = BROAD_DIR / "peer_per_lang.json"
PEER_TEL_JSON = BROAD_DIR / "peer_telemetry.json"
S1_TEL_JSON = BROAD_DIR / "telemetry_stage1.json"
LANGOK_JSON = BROAD_DIR / "langok_10l.json"

PER_LANG_OUTS = [
    REPO_ROOT / "figures" / "stage1-per-lang-breakout.png",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/stage1-per-lang-breakout.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/stage1-per-lang-breakout.png"),
]
LANGOK_OUTS = [
    REPO_ROOT / "figures" / "stage1-langok-breakout.png",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/stage1-langok-breakout.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/stage1-langok-breakout.png"),
]
TELEM_OUTS = [
    REPO_ROOT / "figures" / "stage1-token-usage-caps.png",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/stage1-token-usage-caps.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/stage1-token-usage-caps.png"),
]

SCORE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "faroese_score",
    ["#f6e8e5", "#f7f3ea", "#e3efe8", "#b9decb", "#86c7a7"],
)
DELTA_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "delta_div",
    ["#d97a73", "#f0beb8", "#f7f6f2", "#c3e4d2", "#76be99"],
)

GROUP_TITLES = {
    "prelude_base": "PRELUDE BASE & FULL POST-TRAIN BASELINES",
    "stage1_live":  "SFT v3 — STAGE-1 / STAGE-2 LIVE CHECKPOINTS (OPTION 1)",
    "eu":           "OPEN EUROPEAN COMPARATORS",
    "frontier":     "OPEN-WEIGHTS FRONTIER COMPARATORS (9B–12B)",
}

CHECKPOINT_ORDER = [
    ("prelude-s1-23b-fp5-step1000", "Stage-1 step-1000 (4.1B)",  "S1 s1000", "#93c5fd"),
    ("prelude-s1-23b-fp5-step2000", "Stage-1 step-2000 (8.3B)",  "S1 s2000", "#3b82f6"),
    ("prelude-s1-23b-fp5-step3000", "Stage-1 step-3000 (12.4B)", "S1 s3000", "#1d4ed8"),
    ("prelude-s1-23b-fp5-step4000", "Stage-1 step-4000 (16.6B)", "S1 s4000", "#1e40af"),
    ("prelude-s1-23b-fp5-step5000", "Stage-1 step-5000 (20.7B)", "S1 s5000", "#1e3a8a"),
    ("prelude-s1-23b-fp5-final",    "Stage-1 final (23.1B)",     "S1 final", "#172554"),
    ("prelude-s2a-1p1b-nolc",       "Stage-2A (0% LC)",          "S2-A",     "#0ea5e9"),
    ("prelude-s2b-1p3b-lc",         "Stage-2B (+15.4% LC)",      "S2-B",     "#0284c7"),
    ("prelude-s2-merge",            "Stage-2 Merge (A + LC)",    "S2-Merge", "#0369a1"),
]

# 35 OpenEuroLLM release languages grouped by tier (24 EU Official | 3 Co-Official | 8 Candidate/EEA)
FLORES_35_ORDERED = [
    # EU Official (24)
    ("eng_Latn", "eng"), ("deu_Latn", "deu"), ("fra_Latn", "fra"), ("spa_Latn", "spa"),
    ("ita_Latn", "ita"), ("por_Latn", "por"), ("nld_Latn", "nld"), ("pol_Latn", "pol"),
    ("ces_Latn", "ces"), ("ron_Latn", "ron"), ("hun_Latn", "hun"), ("swe_Latn", "swe"),
    ("dan_Latn", "dan"), ("fin_Latn", "fin"), ("bul_Cyrl", "bul"), ("ell_Grek", "ell"),
    ("slk_Latn", "slk"), ("hrv_Latn", "hrv"), ("slv_Latn", "slv"), ("lit_Latn", "lit"),
    ("lvs_Latn", "lvs"), ("ekk_Latn", "ekk"), ("gle_Latn", "gle"), ("mlt_Latn", "mlt"),
    # Co-Official (3)
    ("cat_Latn", "cat"), ("eus_Latn", "eus"), ("glg_Latn", "glg"),
    # EEA / Candidate / Regional (8)
    ("nob_Latn", "nob"), ("isl_Latn", "isl"), ("ukr_Cyrl", "ukr"), ("srp_Cyrl", "srp"),
    ("bos_Latn", "bos"), ("mkd_Cyrl", "mkd"), ("als_Latn", "als"), ("tur_Latn", "tur"),
]

WMT_15_ORDERED = [
    ("de", "deu"), ("fr", "fra"), ("es", "spa"), ("it", "ita"), ("pt", "por"),
    ("nl", "nld"), ("pl", "pol"), ("cs", "ces"), ("ro", "ron"), ("hu", "hun"),
    ("fi", "fin"), ("et", "ekk"), ("el", "ell"), ("uk", "ukr"), ("is", "isl"),
]

# MF GPQA cap-hits for Stage-1 checkpoints (from tw-mf results)
MF_GPQA_TRUNC = {
    "prelude-s1-23b-fp5-step1000": round(100.0 * 73 / 198, 2),
    "prelude-s1-23b-fp5-step2000": round(100.0 * 71 / 198, 2),
}


def _save_opaque_rgb(fig: plt.Figure, paths: list[Path], dpi: int = 220) -> None:
    tmp = paths[0].with_suffix(".tmp.png")
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=dpi, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.18)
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


def _norm_wmt(wmt_raw: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in wmt_raw.items():
        code = k.split("_")[0].lower()
        if isinstance(v, dict) and v.get("avg") is not None:
            out[code] = float(v["avg"])
        elif isinstance(v, (int, float)):
            out[code] = float(v)
    return out


def render_per_lang_breakout(snap: str) -> None:
    peer_pl = json.loads(PEER_PL_JSON.read_text())["models"]
    base_flores = peer_pl["pbase"]["flores_35l"]

    # Build 4-band row list for Per-Language heatmaps
    rows: list[dict[str, Any]] = [
        {"group": "prelude_base", "key": "pbase",  "label": "Prelude Base (256k anchor)", "bold": False, "is_base": True,  "flores": peer_pl["pbase"]["flores_35l"],  "wmt": peer_pl["pbase"]["wmt24pp_15l"]},
        {"group": "prelude_base", "key": "sftv2",  "label": "Marianna SFT v2 (37.7B)",    "bold": True,  "is_base": False, "flores": peer_pl["sftv2"]["flores_35l"],  "wmt": peer_pl["sftv2"]["wmt24pp_15l"]},
        {"group": "prelude_base", "key": "dpo-ad", "label": "Prelude DPO-AD (50B legacy)","bold": False, "is_base": False, "flores": peer_pl["dpo-ad"]["flores_35l"], "wmt": peer_pl["dpo-ad"]["wmt24pp_15l"]},
    ]
    for tag, lbl, _, _ in CHECKPOINT_ORDER:
        pl_p = PER_LANG_DIR / f"{tag}.json"
        if pl_p.exists():
            pl = json.loads(pl_p.read_text())
            rows.append({
                "group": "stage1_live",
                "key": tag,
                "label": lbl,
                "bold": True,
                "is_base": False,
                "flores": pl.get("flores_35l") or {},
                "wmt": _norm_wmt(pl.get("wmt24pp_15l") or {}),
            })
    rows.extend([
        {"group": "eu",       "key": "apertus15", "label": "Apertus v1.5 8B",   "bold": False, "is_base": False, "flores": peer_pl["apertus15"]["flores_35l"], "wmt": peer_pl["apertus15"]["wmt24pp_15l"]},
        {"group": "eu",       "key": "eu15_9b",   "label": "EuroLLM1.5-9B-SFT", "bold": False, "is_base": False, "flores": peer_pl["eu15_9b"]["flores_35l"],   "wmt": peer_pl["eu15_9b"]["wmt24pp_15l"]},
        {"group": "frontier", "key": "qwen35",    "label": "Qwen3.5-9B",        "bold": False, "is_base": False, "flores": peer_pl["qwen35"]["flores_35l"],    "wmt": peer_pl["qwen35"]["wmt24pp_15l"]},
        {"group": "frontier", "key": "gemma4",    "label": "Gemma-4-12B-it",    "bold": False, "is_base": False, "flores": peer_pl["gemma4"]["flores_35l"],    "wmt": peer_pl["gemma4"]["wmt24pp_15l"]},
    ])

    display_items: list[tuple[str, dict[str, Any]]] = []
    prev_g = None
    for r in rows:
        if r["group"] != prev_g:
            display_items.append(("header", {"title": GROUP_TITLES[r["group"]], "group": r["group"]}))
            prev_g = r["group"]
        display_items.append(("row", r))

    n_disp = len(display_items)
    row_h = 0.36
    label_w = 3.10

    # Panel A uses 35 language cols + Avg + Worst = 37 cols
    col_w_a = 0.45
    gap_a = {24, 27, 35}
    gap_w_a = 0.16
    total_w = label_w + 37 * col_w_a + len(gap_a) * gap_w_a + 0.25

    panel_a_h = 1.05 + n_disp * row_h
    panel_b_h = 1.05 + n_disp * row_h
    fig_h = 0.90 + panel_a_h + 0.48 + panel_b_h + 0.72

    fig, ax = plt.subplots(figsize=(total_w, fig_h), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axis("off")
    ax.set_xlim(0, total_w)
    ax.set_ylim(0, fig_h)

    y = fig_h - 0.12
    ax.text(0.08, y, "Prelude 9B SFT v3 — Per-Language European Retention & Translation Breakouts", fontsize=14.2, fontweight="bold", color="#14202b", va="top", ha="left")
    ax.text(0.08, y - 0.35, f"All 35 OpenEuroLLM Release Languages (FLORES+ Δ bpb vs. Base 256k ↓) & 15-Language WMT24++ Bidirectional MT (chrF++ ↑) with Avg & Worst-Lang  ·  {snap}", fontsize=8.4, color="#4d5d6c", va="top", ha="left")

    # ---- PANEL A: FLORES+ 35L Δ bpb vs Base 256k ----
    y_top_a = y - 0.78
    ax.text(0.08, y_top_a, "Panel A — FLORES+ 35 European Languages: Base LM Retention (Base 256k absolute bpb; all other rows Δ bpb vs. Base ↓ — green = minimal drift / improved)", fontsize=10.2, fontweight="bold", color="#14202b", va="top", ha="left")
    grid_top_a = y_top_a - 0.96

    col_x_a = []
    cx_cur = label_w
    for j in range(37):
        if j in gap_a:
            cx_cur += gap_w_a
        col_x_a.append(cx_cur)
        cx_cur += col_w_a
    panel_right_a = col_x_a[-1] + col_w_a

    # Tier super-headers
    tiers_a = [
        (0, 23, "EU Official Languages (24L)", "#1f4e79"),
        (24, 26, "Co-Off.", "#234f3d"),
        (27, 34, "EEA / Candidate (8L)", "#5b4372"),
        (35, 36, "35L Roll-Up", "#7a5118"),
    ]
    for c0, c1, stitle, sc in tiers_a:
        mid = (col_x_a[c0] + col_x_a[c1] + col_w_a) / 2
        ax.text(mid, grid_top_a + 0.48, stitle, fontsize=7.6, fontweight="bold", color=sc, ha="center", va="bottom")
        ax.plot([col_x_a[c0] + 0.03, col_x_a[c1] + col_w_a - 0.03], [grid_top_a + 0.43, grid_top_a + 0.43], color=sc, alpha=0.4, lw=1.1)

    for j, (_, short_l) in enumerate(FLORES_35_ORDERED):
        ax.text(col_x_a[j] + col_w_a / 2, grid_top_a + 0.18, short_l, fontsize=6.8, fontweight="bold", color="#1b2631", ha="center", va="center")
    ax.text(col_x_a[35] + col_w_a / 2, grid_top_a + 0.18, "Avg", fontsize=7.0, fontweight="bold", color="#7a5118", ha="center", va="center")
    ax.text(col_x_a[36] + col_w_a / 2, grid_top_a + 0.18, "Worst", fontsize=6.6, fontweight="bold", color="#991b1b", ha="center", va="center")
    ax.plot([0.08, panel_right_a], [grid_top_a - 0.01, grid_top_a - 0.01], color="#cfd8e3", lw=0.9)

    base_avg = float(np.mean([base_flores[k] for k, _ in FLORES_35_ORDERED if k in base_flores]))
    best_delta_a: dict[str, float] = {}
    for lk, _ in FLORES_35_ORDERED:
        bv = base_flores.get(lk)
        if bv is None:
            continue
        ds = [r["flores"][lk] - bv for r in rows if not r["is_base"] and lk in r["flores"]]
        if ds:
            best_delta_a[lk] = min(ds)
    for i, (kind, payload) in enumerate(display_items):
        y_bot = grid_top_a - (i + 1) * row_h
        y_mid = y_bot + row_h / 2
        if kind == "header":
            is_live = payload["group"] == "stage1_live"
            ax.add_patch(plt.Rectangle((0.08, y_bot + 0.04), panel_right_a - 0.08, row_h - 0.08, facecolor="#dbeafe" if is_live else "#eef3f7", edgecolor="none"))
            ax.text(0.14, y_mid, payload["title"], fontsize=7.4, fontweight="bold", color="#1e3a8a" if is_live else "#2c3e50", va="center", ha="left")
            continue
        r = payload
        is_live = r["group"] == "stage1_live"
        if is_live:
            ax.add_patch(plt.Rectangle((0.08, y_bot + 0.02), label_w - 0.10, row_h - 0.04, facecolor="#eff6ff", edgecolor="none"))
        ax.text(0.14, y_mid, r["label"], fontsize=7.7, fontweight="bold" if r["bold"] else "normal", color="#1e3a8a" if is_live else "#14202b", va="center", ha="left")

        vals_35 = []
        deltas_35 = []
        for j, (lk, _) in enumerate(FLORES_35_ORDERED):
            v = r["flores"].get(lk)
            bv = base_flores.get(lk)
            x0 = col_x_a[j]
            if v is None or bv is None:
                bg, txt = "#f7f8fa", "—"
            elif r["is_base"]:
                bg, txt = "#e2e8f0", f"{v:.2f}"
                vals_35.append(v)
            else:
                dv = v - bv
                vals_35.append(v)
                deltas_35.append(dv)
                if dv <= 0.0:
                    norm = 0.5 + min(0.5, (-dv / 0.06) * 0.5)
                else:
                    norm = max(0.0, 0.5 - (dv / 0.35) * 0.5)
                bg = DELTA_CMAP(norm)
                txt = f"{dv:+.2f}" if abs(dv) < 1.0 else f"+{dv:.1f}"
            is_col_best_a = (
                not r["is_base"]
                and v is not None
                and bv is not None
                and lk in best_delta_a
                and abs(round(v - bv, 2) - round(best_delta_a[lk], 2)) < 1e-9
            )
            ax.add_patch(plt.Rectangle((x0 + 0.015, y_bot + 0.025), col_w_a - 0.03, row_h - 0.05, facecolor=bg, edgecolor="#ffffff", lw=0.5))
            ax.text(x0 + col_w_a / 2, y_mid, txt, fontsize=5.8, fontweight="bold" if is_col_best_a else "normal", color="#111b24", ha="center", va="center")

        # Macro Avg column (j=35)
        x0 = col_x_a[35]
        if vals_35:
            mval = float(np.mean(vals_35))
            if r["is_base"]:
                bg, txt = "#cbd5e1", f"{mval:.2f}"
            else:
                dm = mval - base_avg
                norm = 0.5 + min(0.5, (-dm / 0.06) * 0.5) if dm <= 0.0 else max(0.0, 0.5 - (dm / 0.35) * 0.5)
                bg = DELTA_CMAP(norm)
                txt = f"{dm:+.2f}" if abs(dm) < 1.0 else f"+{dm:.1f}"
        else:
            bg, txt = "#f7f8fa", "—"
        ax.add_patch(plt.Rectangle((x0 + 0.015, y_bot + 0.025), col_w_a - 0.03, row_h - 0.05, facecolor=bg, edgecolor="#0f172a", lw=0.6))
        ax.text(x0 + col_w_a / 2, y_mid, txt, fontsize=6.0, fontweight="bold", color="#111b24", ha="center", va="center")

        # Worst-language column (j=36: max Δ bpb vs Base, or max bpb for Base row)
        x0 = col_x_a[36]
        if r["is_base"] and vals_35:
            wval = max(vals_35)
            bg, txt = "#cbd5e1", f"{wval:.2f}"
        elif deltas_35:
            wd = max(deltas_35)
            norm = 0.5 + min(0.5, (-wd / 0.06) * 0.5) if wd <= 0.0 else max(0.0, 0.5 - (wd / 0.35) * 0.5)
            bg = DELTA_CMAP(norm)
            txt = f"{wd:+.2f}" if abs(wd) < 1.0 else f"+{wd:.1f}"
        else:
            bg, txt = "#f7f8fa", "—"
        ax.add_patch(plt.Rectangle((x0 + 0.015, y_bot + 0.025), col_w_a - 0.03, row_h - 0.05, facecolor=bg, edgecolor="#991b1b", lw=0.6))
        ax.text(x0 + col_w_a / 2, y_mid, txt, fontsize=6.0, fontweight="bold", color="#111b24", ha="center", va="center")

    # ---- PANEL B: WMT24++ 15 EU Languages (avg chrF++ ↑) + Avg + Worst ----
    y_top_b = grid_top_a - n_disp * row_h - 0.44
    ax.text(0.08, y_top_b, "Panel B — WMT24++ 15 European Languages: Bidirectional Machine Translation (mean en→xx & xx→en chrF++ ↑ — includes 15L Avg & Worst-Lang)", fontsize=10.2, fontweight="bold", color="#14202b", va="top", ha="left")
    grid_top_b = y_top_b - 0.72

    col_w_b = (panel_right_a - label_w - 0.22) / 17.0
    col_x_b = [label_w + j * col_w_b + (0.22 if j >= 15 else 0.0) for j in range(17)]

    # Per-column bounds across rows
    wmt_bounds: dict[str, tuple[float, float]] = {}
    for code, _ in WMT_15_ORDERED:
        vs = [r["wmt"][code] for r in rows if code in r["wmt"]]
        wmt_bounds[code] = (min(vs), max(vs)) if vs else (40.0, 70.0)
    avg_vs = [float(np.mean(list(r["wmt"].values()))) for r in rows if r["wmt"]]
    min_vs = [float(min(r["wmt"].values())) for r in rows if r["wmt"]]
    wmt_bounds["avg"] = (min(avg_vs), max(avg_vs)) if avg_vs else (45.0, 62.0)
    wmt_bounds["worst"] = (min(min_vs), max(min_vs)) if min_vs else (35.0, 55.0)

    for j, (_, l3) in enumerate(WMT_15_ORDERED):
        ax.text(col_x_b[j] + col_w_b / 2, grid_top_b + 0.18, l3, fontsize=7.5, fontweight="bold", color="#1b2631", ha="center", va="center")
    ax.text(col_x_b[15] + col_w_b / 2, grid_top_b + 0.18, "15L Avg", fontsize=7.3, fontweight="bold", color="#7a5118", ha="center", va="center")
    ax.text(col_x_b[16] + col_w_b / 2, grid_top_b + 0.18, "Worst", fontsize=7.3, fontweight="bold", color="#991b1b", ha="center", va="center")
    ax.plot([0.08, panel_right_a], [grid_top_b - 0.01, grid_top_b - 0.01], color="#cfd8e3", lw=0.9)

    for i, (kind, payload) in enumerate(display_items):
        y_bot = grid_top_b - (i + 1) * row_h
        y_mid = y_bot + row_h / 2
        if kind == "header":
            is_live = payload["group"] == "stage1_live"
            ax.add_patch(plt.Rectangle((0.08, y_bot + 0.04), panel_right_a - 0.08, row_h - 0.08, facecolor="#dbeafe" if is_live else "#eef3f7", edgecolor="none"))
            ax.text(0.14, y_mid, payload["title"], fontsize=7.4, fontweight="bold", color="#1e3a8a" if is_live else "#2c3e50", va="center", ha="left")
            continue
        r = payload
        is_live = r["group"] == "stage1_live"
        if is_live:
            ax.add_patch(plt.Rectangle((0.08, y_bot + 0.02), label_w - 0.10, row_h - 0.04, facecolor="#eff6ff", edgecolor="none"))
        ax.text(0.14, y_mid, r["label"], fontsize=7.7, fontweight="bold" if r["bold"] else "normal", color="#1e3a8a" if is_live else "#14202b", va="center", ha="left")

        vals_15 = []
        for j, (code, _) in enumerate(WMT_15_ORDERED):
            v = r["wmt"].get(code)
            x0 = col_x_b[j]
            if v is None:
                bg, txt = "#f7f8fa", "—"
            else:
                vals_15.append(v)
                lo, hi = wmt_bounds[code]
                norm = 0.5 if hi <= lo else max(0.0, min(1.0, (v - lo) / (hi - lo)))
                bg, txt = SCORE_CMAP(norm), f"{v:.1f}"
            is_col_best = (v is not None and abs(round(v, 1) - round(wmt_bounds[code][1], 1)) < 1e-9)
            ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.025), col_w_b - 0.04, row_h - 0.05, facecolor=bg, edgecolor="#ffffff", lw=0.6))
            ax.text(x0 + col_w_b / 2, y_mid, txt, fontsize=7.2, fontweight="bold" if is_col_best else "normal", color="#111b24", ha="center", va="center")

        x0 = col_x_b[15]
        if vals_15:
            mv = float(np.mean(vals_15))
            lo, hi = wmt_bounds["avg"]
            norm = 0.5 if hi <= lo else max(0.0, min(1.0, (mv - lo) / (hi - lo)))
            bg, txt = SCORE_CMAP(norm), f"{mv:.1f}"
        else:
            bg, txt = "#f7f8fa", "—"
        ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.025), col_w_b - 0.04, row_h - 0.05, facecolor=bg, edgecolor="#0f172a", lw=0.6))
        ax.text(x0 + col_w_b / 2, y_mid, txt, fontsize=7.4, fontweight="bold", color="#111b24", ha="center", va="center")

        x0 = col_x_b[16]
        if vals_15:
            wv = float(min(vals_15))
            lo, hi = wmt_bounds["worst"]
            norm = 0.5 if hi <= lo else max(0.0, min(1.0, (wv - lo) / (hi - lo)))
            bg, txt = SCORE_CMAP(norm), f"{wv:.1f}"
        else:
            bg, txt = "#f7f8fa", "—"
        ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.025), col_w_b - 0.04, row_h - 0.05, facecolor=bg, edgecolor="#991b1b", lw=0.6))
        ax.text(x0 + col_w_b / 2, y_mid, txt, fontsize=7.4, fontweight="bold", color="#111b24", ha="center", va="center")

    y_foot = grid_top_b - n_disp * row_h - 0.14
    ax.text(0.08, y_foot, "Note: Stage-1 checkpoints evaluated on the exact 35-language FLORES+ bpb & 15-language WMT24++ (/no_think) harness as peer models (Prelude Base uses 5-shot completion). Stage-1 step-3000+ auto-populate as Canary completes.", fontsize=7.0, color="#566573", va="top", ha="left")
    ax.text(0.08, y_foot - 0.22, "Gemma-4-12B-it large positive Δ bpb (+3.08) reflects RL logit sharpening outside its chat template (not translation loss — WMT24++ = 59.5 chrF++).", fontsize=7.0, color="#566573", va="top", ha="left")

    _save_opaque_rgb(fig, PER_LANG_OUTS)
    print(f"Rendered stage1-per-lang-breakout.png ({len(rows)} rows) -> {PER_LANG_OUTS[0]}")


def render_token_usage_caps(snap: str) -> None:
    peer_tel = json.loads(PEER_TEL_JSON.read_text())["models"]
    s1_tel = json.loads(S1_TEL_JSON.read_text()) if S1_TEL_JSON.exists() else {}

    # Inject MF GPQA cap-hits into Stage-1 telemetry
    for tag, pct in MF_GPQA_TRUNC.items():
        if tag in s1_tel:
            s1_tel[tag].setdefault("gpqa", {})["truncated_rate_pct"] = pct

    rows: list[dict[str, Any]] = [
        {"group": "prelude_base", "key": "pbase",  "label": "Prelude Base (256k anchor)", "short": "Base (256k)",    "bold": False, "color": "#64748b", "tel": peer_tel.get("pbase", {})},
        {"group": "prelude_base", "key": "sftv2",  "label": "Marianna SFT v2 (37.7B)",    "short": "Marianna v2",    "bold": True,  "color": "#b45309", "tel": peer_tel.get("sftv2", {})},
        {"group": "prelude_base", "key": "dpo-ad", "label": "Prelude DPO-AD (50B legacy)","short": "DPO-AD",         "bold": False, "color": "#dc2626", "tel": peer_tel.get("dpo-ad", {})},
    ]
    for tag, lbl, short, col in CHECKPOINT_ORDER:
        if tag in s1_tel:
            rows.append({
                "group": "stage1_live",
                "key": tag,
                "label": lbl,
                "short": short,
                "bold": True,
                "color": col,
                "tel": s1_tel[tag],
            })
    rows.extend([
        {"group": "eu",       "key": "apertus15", "label": "Apertus v1.5 8B",   "short": "Apertus v1.5", "bold": False, "color": "#2a9d8f", "tel": peer_tel.get("apertus15", {})},
        {"group": "eu",       "key": "eu15_9b",   "label": "EuroLLM1.5-9B-SFT", "short": "EuroLLM1.5",   "bold": False, "color": "#7b6d8d", "tel": peer_tel.get("eu15_9b", {})},
        {"group": "frontier", "key": "qwen35",    "label": "Qwen3.5-9B",        "short": "Qwen3.5-9B",   "bold": False, "color": "#5e60ce", "tel": peer_tel.get("qwen35", {})},
        {"group": "frontier", "key": "gemma4",    "label": "Gemma-4-12B-it",    "short": "Gemma-4-12B",  "bold": False, "color": "#c2185b", "tel": peer_tel.get("gemma4", {})},
    ])

    def _get(r: dict[str, Any], bench: str, field: str) -> float | None:
        return ((r["tel"].get(bench)) or {}).get(field)

    hm_cols = [
        ("er_loop", "EUROPA\nRep24 ↓",  "24-tok %", lambda r: _get(r, "europa_think", "trace_loop_rate_pct")),
        ("er_cap",  "EUROPA\nCap ↓",    "8k exh %", lambda r: _get(r, "europa_think", "budget_exhausted_rate_pct")),
        ("aime",    "AIME 25\n32k ↓",   "trunc %",  lambda r: _get(r, "aime25", "truncated_rate_pct")),
        ("heplus",  "HumanEval+\n16k ↓","trunc %",  lambda r: _get(r, "humaneval_plus", "truncated_rate_pct")),
        ("ifb",     "IFBench\n16k ↓",   "trunc %",  lambda r: _get(r, "ifbench", "truncated_rate_pct")),
        ("mifen",   "Multi-IF\n8k ↓",   "trunc %",  lambda r: _get(r, "multiif_en", "truncated_rate_pct")),
        ("gpqa",    "GPQA\n32k ↓",      "trunc %",  lambda r: _get(r, "gpqa", "truncated_rate_pct")),
        ("lcb",     "LCB v6\n32k ↓",    "trunc %",  lambda r: _get(r, "lcbv6", "truncated_rate_pct")),
        ("lb2",     "LB v2\nInv ↓",     "128k %",   lambda r: _get(r, "longbench2", "invalid_rate_pct")),
        ("pmath",   "PolyMath\n16k ↓",  "trunc %",  lambda r: _get(r, "polymath_eu", "truncated_rate_pct")),
        ("mpro",    "MMLU-Pro\n16k ↓",  "trunc %",  lambda r: _get(r, "mmlu_pro", "truncated_rate_pct")),
        ("mprox",   "ProX-Lite\n16k ↓", "trunc %",  lambda r: _get(r, "mmlu_prox_lite", "truncated_rate_pct")),
        ("or18",    "1Ruler\n18L ↓",    "trunc %",  lambda r: _get(r, "oneruler_oellm_eu", "truncated_rate_pct")),
        ("wmt",     "WMT24++\nMT ↓",    "trunc %",  lambda r: _get(r, "wmt24pp_eu", "truncated_rate_pct")),
        ("sqa",     "SimpleQA\nEU ↓",   "trunc %",  lambda r: _get(r, "simpleqa_verified_eu", "truncated_rate_pct")),
    ]

    display_items: list[tuple[str, dict[str, Any]]] = []
    prev_g = None
    for r in rows:
        if r["group"] != prev_g:
            display_items.append(("header", {"title": GROUP_TITLES[r["group"]], "group": r["group"]}))
            prev_g = r["group"]
        display_items.append(("row", r))

    fig = plt.figure(figsize=(16.5, 10.6), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.28)

    fig.suptitle("Prelude 9B SFT v3 — Token Usage, Repetition Loops & Cap-Hit / Truncation Breakout", fontsize=13.8, fontweight="bold", color="#14202b", y=0.985)
    fig.text(0.5, 0.952, f"Direct telemetry from TensorWave EUROPA, WMT24++, SimpleQA & LightEval logs across 4-Band Cohort  ·  Greener = cleaner  ·  {snap}", ha="center", fontsize=8.3, color="#4d5d6c")

    # Panel A: Cap-hit & Repetition Heatmap
    ax = fig.add_subplot(gs[0])
    ax.axis("off")
    label_w = 3.05
    col_w = 0.86
    row_h = 0.37
    n_disp = len(display_items)
    total_w = label_w + len(hm_cols) * col_w + 0.20
    top_y = 1.00 + n_disp * row_h
    ax.set_xlim(0, total_w)
    ax.set_ylim(-0.10, top_y + 0.14)
    ax.text(0.06, top_y + 0.08, "A. Repetition-Loop (Rep24), Budget-Exhaustion & Truncation Rates Across Benchmarks (↓ Lower = Cleaner)", fontsize=10.3, fontweight="bold", color="#14202b", va="top", ha="left")

    grid_top = top_y - 0.80
    for j, (_, hdr, unit, _) in enumerate(hm_cols):
        cx = label_w + j * col_w + col_w / 2
        ax.text(cx, grid_top + 0.34, hdr, fontsize=7.4, fontweight="bold", color="#1b2631", ha="center", va="center", linespacing=1.08)
        ax.text(cx, grid_top + 0.06, unit, fontsize=6.4, color="#5c6c7c", ha="center", va="center")
    panel_right = label_w + len(hm_cols) * col_w
    ax.plot([0.06, panel_right], [grid_top - 0.01, grid_top - 0.01], color="#cfd8e3", lw=0.9)

    base_allowed = {"wmt", "sqa"}
    eu15_na = {"lb2"}
    # Compute column-best (lowest) for bolding using 1-decimal displayed precision
    col_best: dict[str, str | None] = {}
    for ckey, _, _, fn in hm_cols:
        vals = [fn(r) for r in rows if fn(r) is not None]
        col_best[ckey] = f"{min(vals):.1f}" if vals else None

    for i, (kind, payload) in enumerate(display_items):
        y_bot = grid_top - (i + 1) * row_h
        y_mid = y_bot + row_h / 2
        if kind == "header":
            is_live = payload["group"] == "stage1_live"
            ax.add_patch(plt.Rectangle((0.06, y_bot + 0.04), panel_right - 0.06, row_h - 0.08, facecolor="#dbeafe" if is_live else "#eef3f7", edgecolor="none"))
            ax.text(0.12, y_mid, payload["title"], fontsize=7.4, fontweight="bold", color="#1e3a8a" if is_live else "#2c3e50", va="center", ha="left")
            continue
        r = payload
        is_live = r["group"] == "stage1_live"
        if is_live:
            ax.add_patch(plt.Rectangle((0.06, y_bot + 0.02), label_w - 0.08, row_h - 0.04, facecolor="#eff6ff", edgecolor="none"))
        ax.text(0.12, y_mid, r["label"], fontsize=7.8, fontweight="bold" if r["bold"] else "normal", color="#1e3a8a" if is_live else "#14202b", va="center", ha="left")
        for j, (ckey, _, _, fn) in enumerate(hm_cols):
            val = fn(r)
            x0 = label_w + j * col_w
            is_best = val is not None and col_best[ckey] is not None and f"{val:.1f}" == col_best[ckey]
            if val is None:
                if (r["key"] == "pbase" and ckey not in base_allowed) or (r["key"] == "eu15_9b" and ckey in eu15_na):
                    bg, fg_c, txt = "#cfd7df", "#4d5d6c", "N/A"
                else:
                    bg, fg_c, txt = "#f7f8fa", "#8b98a5", "—"
            else:
                if val <= 15.0:
                    norm = 1.0 - (val / 15.0) * 0.5
                else:
                    norm = max(0.0, 0.5 - ((val - 15.0) / 45.0) * 0.5)
                bg, fg_c, txt = SCORE_CMAP(norm), "#111b24", f"{val:.1f}%"
            ax.add_patch(plt.Rectangle((x0 + 0.025, y_bot + 0.028), col_w - 0.05, row_h - 0.056, facecolor=bg, edgecolor="#ffffff", lw=0.7))
            ax.text(x0 + col_w / 2, y_mid, txt, fontsize=7.1, fontweight="bold" if is_best else "normal", color=fg_c, ha="center", va="center")

    # Panel B: Average Completion Tokens across Canary Thinking & Non-Thinking Benchmarks
    ax_b = fig.add_subplot(gs[1])
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    ax_b.grid(True, axis="y", color="#e2e8f0", linewidth=0.7)
    ax_b.set_axisbelow(True)

    bar_rows = [r for r in rows if r["key"] not in ("pbase", "eu15_9b")]
    tok_benches = [
        ("aime25",               "AIME 2025\n(32k /think)",      1000.0, "{:.1f}k"),
        ("ifbench",              "IFBench\n(16k /think)",        1000.0, "{:.1f}k"),
        ("humaneval_plus",       "HumanEval+\n(16k /think)",     1000.0, "{:.1f}k"),
        ("europa_think",         "EUROPA 35L\n(8k /think)",      1000.0, "{:.2f}k"),
        ("simpleqa_verified_eu", "SimpleQA EU\n(/no_think ×10)", 100.0,  "{:.0f}"),
        ("wmt24pp_eu",           "WMT24++ MT\n(/no_think ×10)",  100.0,  "{:.0f}"),
    ]
    xs = np.arange(len(tok_benches), dtype=float)
    # Insert a small visual spacer before and after our Stage-1/2 live checkpoint block
    # so the monotone blue checkpoint bars stand out as a distinct visual group.
    slots: list[float] = []
    cur = 0.0
    prev_live: bool | None = None
    for r in bar_rows:
        is_live = r["group"] == "stage1_live"
        if prev_live is not None and is_live != prev_live:
            cur += 0.42
        slots.append(cur)
        cur += 1.0
        prev_live = is_live
    span = cur - 1.0 if len(slots) > 1 else 1.0
    center = span / 2.0
    unit_w = 0.80 / (span + 1.0)
    bar_w = unit_w * 0.88
    for i, r in enumerate(bar_rows):
        vals_plot = []
        raw_vals = []
        for bkey, _, div, _ in tok_benches:
            v = _get(r, bkey, "avg_completion_tokens")
            raw_vals.append(v)
            vals_plot.append((v / div) if v is not None else 0.0)
        x_bars = xs + (slots[i] - center) * unit_w
        bars = ax_b.bar(x_bars, vals_plot, width=bar_w, color=r["color"], label=r["short"], edgecolor="#ffffff", lw=0.5)
        for bar, rv, (_, _, div, fstr) in zip(bars, raw_vals, tok_benches):
            if rv is not None:
                lbl_t = fstr.format(rv / 1000.0 if div == 1000.0 else rv)
                ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.45, lbl_t, ha="center", va="bottom", fontsize=6.2, fontweight="bold" if r["group"] == "stage1_live" else "normal", color="#1b2631", rotation=90)

    # Concise callout on Stage-1 vs. prior baselines
    s1_latest = [r for r in rows if r["group"] == "stage1_live"][-1]
    wmt_t = _get(s1_latest, "wmt24pp_eu", "avg_completion_tokens")
    wmt_tr = _get(s1_latest, "wmt24pp_eu", "truncated_rate_pct")
    eur_t = _get(s1_latest, "europa_think", "avg_completion_tokens")
    eur_l = _get(s1_latest, "europa_think", "trace_loop_rate_pct")
    box_txt = (
        f"Latest Live Hygiene ({s1_latest['short']}):\n"
        f"• EUROPA /think: {eur_l:.1f}% Rep24, {eur_t:.0f} avg tok (vs. Marianna 31.9%, Qwen3.5 42.5%)\n"
        f"• WMT24++ /no_think: {wmt_t:.0f} avg tok, {wmt_tr:.2f}% trunc (0.0% unclosed <think>)\n"
        f"• SimpleQA & WMT24++ bars scaled ×10 on y-axis (raw avg tokens printed above bars)"
    )
    ax_b.text(0.99, 0.96, box_txt, transform=ax_b.transAxes, ha="right", va="top", fontsize=7.2, color="#1e293b",
              bbox=dict(boxstyle="round,pad=0.45", facecolor="#eff6ff", edgecolor="#93c5fd", lw=0.9))

    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([lbl for _, lbl, _, _ in tok_benches], fontsize=8.4, fontweight="bold")
    ax_b.set_ylim(0, 37.5)
    ax_b.set_ylabel("Avg Completion Tokens (k, or ×100 on /no_think)", fontsize=8.4, color="#2c3e50")
    ax_b.set_title("B. Average Completion Tokens per Prompt: Thinking Budget Discipline vs. Non-Thinking Conciseness", fontsize=10.3, fontweight="bold", color="#14202b", loc="left", pad=8)
    ax_b.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper left", bbox_to_anchor=(0.0, 1.0))

    plt.subplots_adjust(left=0.04, right=0.98, top=0.91, bottom=0.07)
    _save_opaque_rgb(fig, TELEM_OUTS)
    print(f"Rendered stage1-token-usage-caps.png ({len(rows)} rows) -> {TELEM_OUTS[0]}")


def render_langok_breakout(snap: str) -> None:
    """Render 10-language Prompt-Language Match (LangOK ↑) across /no_think (Default) & /think,
    showing both 10L Avg and Worst-Language performance across the 4-band cohort."""
    if not LANGOK_JSON.exists():
        print("Skipping stage1-langok-breakout.png: missing", LANGOK_JSON)
        return
    data = json.loads(LANGOK_JSON.read_text())["models"]
    langs = [
        ("de", "deu"), ("en", "eng"), ("es", "spa"), ("fi", "fin"), ("fr", "fra"),
        ("it", "ita"), ("nl", "nld"), ("pl", "pol"), ("pt", "por"), ("sv", "swe"),
    ]
    rows: list[dict[str, Any]] = [
        {"group": "prelude_base", "key": "sftv2",  "label": "Marianna SFT v2 (37.7B)",    "bold": True,  "d": data.get("sftv2", {})},
        {"group": "prelude_base", "key": "dpo-ad", "label": "Prelude DPO-AD (50B legacy)","bold": False, "d": data.get("dpo-ad", {})},
    ]
    for tag, lbl, _, _ in CHECKPOINT_ORDER:
        if tag in data:
            rows.append({"group": "stage1_live", "key": tag, "label": lbl, "bold": True, "d": data[tag]})
    rows.extend([
        {"group": "eu",       "key": "apertus15", "label": "Apertus v1.5 8B",   "bold": False, "d": data.get("apertus15", {})},
        {"group": "frontier", "key": "qwen35",    "label": "Qwen3.5-9B",        "bold": False, "d": data.get("qwen35", {})},
        {"group": "frontier", "key": "gemma4",    "label": "Gemma-4-12B-it",    "bold": False, "d": data.get("gemma4", {})},
    ])

    display_items: list[tuple[str, dict[str, Any]]] = []
    prev_g = None
    for r in rows:
        if r["group"] != prev_g:
            display_items.append(("header", {"title": GROUP_TITLES[r["group"]], "group": r["group"]}))
            prev_g = r["group"]
        display_items.append(("row", r))

    n_disp = len(display_items)
    row_h = 0.38
    label_w = 3.15
    col_w = 0.84
    gap_w = 0.28
    col_x = [label_w + j * col_w + (gap_w if j >= 10 else 0.0) for j in range(12)]
    panel_right = col_x[-1] + col_w
    total_w = panel_right + 0.22
    panel_h = 0.85 + n_disp * row_h
    fig_h = 0.90 + 2 * panel_h + 0.50 + 0.55

    fig, ax = plt.subplots(figsize=(total_w, fig_h), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axis("off")
    ax.set_xlim(0, total_w)
    ax.set_ylim(0, fig_h)

    y = fig_h - 0.12
    ax.text(0.08, y, "Prelude 9B SFT v3 — Prompt-Language Compliance (LangOK ↑) by Language", fontsize=13.4, fontweight="bold", color="#14202b", va="top", ha="left")
    ax.text(0.08, y - 0.35, f"OELLM-Hallucination (10 EU Languages, n=50/lang/mode): Answering in the Prompt's Language — Avg & Worst-Case Language  ·  {snap}", fontsize=8.3, color="#4d5d6c", va="top", ha="left")

    def _color_langok(val: float) -> Any:
        # Nonlinear scale emphasizing high compliance: 100% -> bright green, 90% -> soft green, 75% -> neutral, <=45% -> red
        if val >= 90.0:
            norm = 0.65 + ((val - 90.0) / 10.0) * 0.35
        elif val >= 70.0:
            norm = 0.30 + ((val - 70.0) / 20.0) * 0.35
        else:
            norm = max(0.0, (val - 35.0) / 35.0 * 0.30)
        return SCORE_CMAP(max(0.0, min(1.0, norm)))

    def _draw_mode_panel(y_top: float, title: str, mode_key: str) -> float:
        ax.text(0.08, y_top, title, fontsize=10.2, fontweight="bold", color="#14202b", va="top", ha="left")
        grid_top = y_top - 0.62
        for j, (_, l3) in enumerate(langs):
            ax.text(col_x[j] + col_w / 2, grid_top + 0.18, l3, fontsize=7.8, fontweight="bold", color="#1b2631", ha="center", va="center")
        ax.text(col_x[10] + col_w / 2, grid_top + 0.18, "10L Avg", fontsize=7.6, fontweight="bold", color="#1f4e79", ha="center", va="center")
        ax.text(col_x[11] + col_w / 2, grid_top + 0.18, "Worst", fontsize=7.6, fontweight="bold", color="#991b1b", ha="center", va="center")
        ax.plot([0.08, panel_right], [grid_top - 0.01, grid_top - 0.01], color="#cfd8e3", lw=0.9)

        for i, (kind, payload) in enumerate(display_items):
            y_bot = grid_top - (i + 1) * row_h
            y_mid = y_bot + row_h / 2
            if kind == "header":
                is_live = payload["group"] == "stage1_live"
                ax.add_patch(plt.Rectangle((0.08, y_bot + 0.04), panel_right - 0.08, row_h - 0.08, facecolor="#dbeafe" if is_live else "#eef3f7", edgecolor="none"))
                ax.text(0.14, y_mid, payload["title"], fontsize=7.4, fontweight="bold", color="#1e3a8a" if is_live else "#2c3e50", va="center", ha="left")
                continue
            r = payload
            is_live = r["group"] == "stage1_live"
            if is_live:
                ax.add_patch(plt.Rectangle((0.08, y_bot + 0.02), label_w - 0.10, row_h - 0.04, facecolor="#eff6ff", edgecolor="none"))
            ax.text(0.14, y_mid, r["label"], fontsize=7.9, fontweight="bold" if r["bold"] else "normal", color="#1e3a8a" if is_live else "#14202b", va="center", ha="left")

            md = r["d"].get(mode_key) or {}
            vals = []
            col_best = {
                code: max(
                    (rr["d"].get(mode_key) or {}).get(code)
                    for rr in rows
                    if (rr["d"].get(mode_key) or {}).get(code) is not None
                )
                for code, _ in langs
            }
            for j, (code, _) in enumerate(langs):
                v = md.get(code)
                x0 = col_x[j]
                if v is None:
                    bg, txt = "#f7f8fa", "—"
                else:
                    vals.append((v, code))
                    bg, txt = _color_langok(v), f"{v:.0f}%"
                is_col_best = v is not None and abs(round(v) - round(col_best[code])) < 1e-9
                ax.add_patch(plt.Rectangle((x0 + 0.025, y_bot + 0.028), col_w - 0.05, row_h - 0.056, facecolor=bg, edgecolor="#ffffff", lw=0.7))
                ax.text(x0 + col_w / 2, y_mid, txt, fontsize=7.5, fontweight="bold" if is_col_best else "normal", color="#111b24", ha="center", va="center")

            # Avg (col 10)
            x0 = col_x[10]
            if vals:
                avg_v = sum(v for v, _ in vals) / len(vals)
                bg, txt = _color_langok(avg_v), f"{avg_v:.1f}%"
            else:
                bg, txt = "#f7f8fa", "—"
            ax.add_patch(plt.Rectangle((x0 + 0.025, y_bot + 0.028), col_w - 0.05, row_h - 0.056, facecolor=bg, edgecolor="#0f172a", lw=0.7))
            ax.text(x0 + col_w / 2, y_mid, txt, fontsize=7.6, fontweight="bold", color="#111b24", ha="center", va="center")

            # Worst-case language (col 11)
            x0 = col_x[11]
            if vals:
                wv = min(v for v, _ in vals)
                wls = [c for v, c in vals if v == wv]
                wl_str = "/".join(wls[:2]) + ("+" if len(wls) > 2 else "")
                bg, txt = _color_langok(wv), f"{wv:.0f}% ({wl_str})"
            else:
                bg, txt = "#f7f8fa", "—"
            ax.add_patch(plt.Rectangle((x0 + 0.025, y_bot + 0.028), col_w - 0.05, row_h - 0.056, facecolor=bg, edgecolor="#991b1b", lw=0.7))
            ax.text(x0 + col_w / 2, y_mid, txt, fontsize=6.4 if "/" in txt else 6.9, fontweight="bold", color="#111b24", ha="center", va="center")
        return grid_top - n_disp * row_h

    y_after_a = _draw_mode_panel(y - 0.80, "Panel A — /no_think (Default) Mode: Prompt-Language Compliance by Language (↑ Higher = Better)", "default")
    y_after_b = _draw_mode_panel(y_after_a - 0.44, "Panel B — /think Mode: Prompt-Language Compliance by Language (↑ Higher = Better)", "thinking")

    ax.text(0.08, y_after_b - 0.14, "Note: Measures whether the model's final answer matches the user's prompt language across 10 EU languages (50 queries/lang/mode). Stage-1's /no_think dip (notably es/nl) reflects 4:1 EN:EU /no_think dialogue imbalance in Stage-1 and is targeted in Stage-2.", fontsize=7.0, color="#566573", va="top", ha="left")
    _save_opaque_rgb(fig, LANGOK_OUTS)
    print(f"Rendered stage1-langok-breakout.png ({len(rows)} rows) -> {LANGOK_OUTS[0]}")


def main() -> int:
    snap = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%Y-%m-%d %H:%M EET")
    render_per_lang_breakout(snap)
    render_langok_breakout(snap)
    render_token_usage_caps(snap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
