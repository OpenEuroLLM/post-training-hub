#!/usr/bin/env python3
"""Render the live Weekend-Plan Unified Capability & European Support Scorecard
(opaque RGB, Preview-safe), modeled on §1.2 of the Prelude 9B Eval Report.

4-Band Cohort Layout:
  1. Prelude Base & Full Post-Train Baselines (Base 256k, Marianna SFT v2, Prelude DPO-AD)
  2. Clean Stage-1 / Stage-2 Live Checkpoints (auto-populated from results/{canary,ruler,broad}/)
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
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
CANARY_DIR = REPO_ROOT / "results" / "canary"
RULER_DIR = REPO_ROOT / "results" / "ruler"
BROAD_DIR = REPO_ROOT / "results" / "broad"
PEER_JSON = BROAD_DIR / "peer_baselines.json"

OUT_PATHS = [
    REPO_ROOT / "figures" / "stage1-unified-scorecard.png",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/stage1-unified-scorecard.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/stage1-unified-scorecard.png"),
]

SCORE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "faroese_score",
    ["#f6e8e5", "#f7f3ea", "#e3efe8", "#b9decb", "#86c7a7"],
)
SUMMARY_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "faroese_avg",
    ["#f3e6e4", "#f5f1e8", "#dceaf5", "#b0d2ec", "#7eb4de"],
)

GROUP_TITLES = {
    "prelude_base": "PRELUDE BASE & FULL POST-TRAIN BASELINES",
    "stage1_live":  "SFT v3 — STAGE-1 / STAGE-2 LIVE CHECKPOINTS (OPTION 1)",
    "eu":           "OPEN EUROPEAN COMPARATORS",
    "frontier":     "OPEN-WEIGHTS FRONTIER COMPARATORS (9B–12B)",
}

CHECKPOINT_ORDER = [
    ("prelude-s1-23b-fp5-step1000", "Stage-1 step-1000 (4.1B)",  True),
    ("prelude-s1-23b-fp5-step2000", "Stage-1 step-2000 (8.3B)",  True),
    ("prelude-s1-23b-fp5-step3000", "Stage-1 step-3000 (12.4B)", True),
    ("prelude-s1-23b-fp5-step4000", "Stage-1 step-4000 (16.6B)", True),
    ("prelude-s1-23b-fp5-step5000", "Stage-1 step-5000 (20.7B)", True),
    ("prelude-s1-23b-fp5-final",    "Stage-1 final (23.1B)",     True),
    ("prelude-s2a-1p1b-nolc",       "Stage-2A (0% LC cooldown)", True),
    ("prelude-s2b-1p3b-lc",         "Stage-2B (+15.4% LC)",      True),
    ("prelude-s2-merge",            "Stage-2 Merge (A + LC)",    True),
]

BASE_256K_ALLOWED_COLS = {
    "heplus", "mmlu_pro", "belebele", "global_mmlu", "ruler_131k",
    "sqa_eu8", "wmt_chrf", "flores_chrf", "bouquet_chrf", "flores_bpb",
}
EU15_40K_EXCEEDS_CTX_COLS = {"lb2", "ruler_96k", "ruler_131k"}
GEMMA4_RAW_INVALID_COLS = {"global_mmlu"}
GEMMA4_CHAT_TEMPLATED_COLS = {"belebele"}
GEMMA4_BOS_SHIFT_COLS = {"flores_bpb"}


def _is_not_applicable(row: dict[str, Any], key: str) -> bool:
    twk = row.get("twk")
    if twk == "pbase":
        return key not in BASE_256K_ALLOWED_COLS
    if twk == "eu15_9b":
        return key in EU15_40K_EXCEEDS_CTX_COLS
    return False


def _is_harness_invalid(row: dict[str, Any], key: str) -> bool:
    return row.get("twk") == "gemma4" and key in GEMMA4_RAW_INVALID_COLS


def _is_bos_shifted(row: dict[str, Any], key: str) -> bool:
    return row.get("twk") == "gemma4" and key in GEMMA4_BOS_SHIFT_COLS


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


def _load_checkpoint_values(tag: str) -> dict[str, float] | None:
    c_path = CANARY_DIR / f"{tag}.json"
    r_path = RULER_DIR / f"{tag}.json"
    b_path = BROAD_DIR / f"{tag}.json"
    if not (c_path.exists() or r_path.exists() or b_path.exists()):
        return None

    vals: dict[str, float] = {}
    if c_path.exists():
        c = json.loads(c_path.read_text()).get("benchmarks") or {}
        cm = (c.get("code_math") or {}).get("details") or {}
        if (cm.get("aime25") or {}).get("aime25/accuracy") is not None:
            vals["aime25"] = float(cm["aime25"]["aime25/accuracy"]) * 100.0
        if (cm.get("humaneval_plus") or {}).get("humaneval_plus/accuracy") is not None:
            vals["heplus"] = float(cm["humaneval_plus"]["humaneval_plus/accuracy"]) * 100.0

        ifm = (c.get("if_multiif") or {}).get("details") or {}
        if (ifm.get("ifbench") or {}).get("prompt_level_strict_acc/accuracy") is not None:
            vals["ifbench"] = float(ifm["ifbench"]["prompt_level_strict_acc/accuracy"]) * 100.0
        for lang_k, pfx in [("multiif_en", "mif_en"), ("multiif_fr", "mif_fr")]:
            ld = ifm.get(lang_k) or {}
            if ld.get("turn_1_prompt_level_strict_acc/accuracy") is not None:
                vals[pfx] = float(ld["turn_1_prompt_level_strict_acc/accuracy"]) * 100.0
            if ld.get("turn_2_prompt_level_strict_acc/accuracy") is not None:
                vals[f"{pfx}_t2"] = float(ld["turn_2_prompt_level_strict_acc/accuracy"]) * 100.0
            if ld.get("turn_3_prompt_level_strict_acc/accuracy") is not None:
                vals[f"{pfx}_t3"] = float(ld["turn_3_prompt_level_strict_acc/accuracy"]) * 100.0
        enfr_parts = [vals.get(x) for x in ("mif_en", "mif_en_t2", "mif_en_t3", "mif_fr", "mif_fr_t2", "mif_fr_t3")]
        if all(x is not None for x in enfr_parts):
            vals["mif_enfr_avg"] = sum(enfr_parts) / 6.0  # type: ignore[arg-type]

        eur = (c.get("europa") or {}).get("details") or {}
        if eur.get("def_acc") is not None:
            vals["europa_nothink"] = float(eur["def_acc"])
        if eur.get("think_acc") is not None:
            vals["europa_think"] = float(eur["think_acc"])
        if eur.get("rep_span_pct") is not None:
            vals["europa_loops"] = float(eur["rep_span_pct"])

        sqa = (c.get("simpleqa") or {}).get("details") or {}
        if sqa.get("eu8_acc_pct") is not None:
            vals["sqa_eu8"] = float(sqa["eu8_acc_pct"])

        halu = (c.get("hallucination") or {}).get("details") or {}
        if halu.get("fab_pct") is not None:
            vals["halu_fab"] = float(halu["fab_pct"])
        if halu.get("known_pct") is not None:
            vals["halu_known"] = float(halu["known_pct"])
        if halu.get("lang_match_pct") is not None:
            vals["halu_lang"] = float(halu["lang_match_pct"])
        thk = halu.get("thinking") or {}
        if thk.get("fab_pct") is not None:
            vals["halu_thk_fab"] = float(thk["fab_pct"])
        if thk.get("known_pct") is not None:
            vals["halu_thk_known"] = float(thk["known_pct"])
        if thk.get("lang_match_pct") is not None:
            vals["halu_thk_lang"] = float(thk["lang_match_pct"])

        wmt = (c.get("wmt24pp") or {}).get("details") or {}
        if wmt.get("chrf2") is not None:
            vals["wmt_chrf"] = float(wmt["chrf2"])

        bpb = (c.get("bpb") or {}).get("details") or {}
        if bpb.get("macro_bpb") is not None:
            vals["flores_bpb"] = float(bpb["macro_bpb"])

    if r_path.exists():
        rd = json.loads(r_path.read_text())
        avg = rd.get("average") or {}
        if avg.get("131072") is not None:
            vals["ruler_131k"] = float(avg["131072"]) * 100.0

    if b_path.exists():
        bd = json.loads(b_path.read_text()).get("values") or {}
        for k, v in bd.items():
            if v is not None:
                vals[k] = float(v)

    # Compute 5-language Multi-IF T1/T3 averages if EN/FR/ES/IT/PT all present
    mif5_t1 = [vals.get("mif_en"), vals.get("mif_fr"), vals.get("mif_es_t1"), vals.get("mif_it_t1"), vals.get("mif_pt_t1")]
    if all(v is not None for v in mif5_t1):
        vals["mif5"] = sum(mif5_t1) / 5.0  # type: ignore[arg-type]
    mif5_t3 = [vals.get("mif_en_t3"), vals.get("mif_fr_t3"), vals.get("mif_es_t3"), vals.get("mif_it_t3"), vals.get("mif_pt_t3")]
    if all(v is not None for v in mif5_t3):
        vals["mif5_t3"] = sum(mif5_t3) / 5.0  # type: ignore[arg-type]

    return vals


def build_rows() -> list[dict[str, Any]]:
    peers = json.loads(PEER_JSON.read_text())["models"]
    rows: list[dict[str, Any]] = []

    def _peer_row(twk: str, group: str, label: str, bold: bool = False) -> dict[str, Any]:
        p = peers[twk]
        return {
            "group": group,
            "twk": twk,
            "label": label,
            "bold": bold,
            "values": dict(p["values"]),
        }

    # Band 1: Prelude Base + Prior Full Post-Trains
    rows.append(_peer_row("pbase",  "prelude_base", "Prelude Base (256k extended)", bold=False))
    rows.append(_peer_row("sftv2",  "prelude_base", "Marianna SFT v2 (37.7B)",      bold=True))
    rows.append(_peer_row("dpo-ad", "prelude_base", "Prelude DPO-AD (50B legacy)",  bold=False))

    # Band 2: Clean Stage-1 / Stage-2 Live Checkpoints
    for tag, label, bold in CHECKPOINT_ORDER:
        vals = _load_checkpoint_values(tag)
        if vals is not None:
            rows.append({
                "group": "stage1_live",
                "twk": tag,
                "label": label,
                "bold": bold,
                "values": vals,
            })

    # Band 3: Open European Comparators
    rows.append(_peer_row("apertus15", "eu", "Apertus v1.5 8B",   bold=False))
    rows.append(_peer_row("eu15_9b",   "eu", "EuroLLM1.5-9B-SFT", bold=False))

    # Band 4: Frontier Open-Weights Comparators
    rows.append(_peer_row("qwen35", "frontier", "Qwen3.5-9B",     bold=False))
    rows.append(_peer_row("gemma4", "frontier", "Gemma-4-12B-it", bold=False))
    return rows


def _draw_panel(
    ax: plt.Axes,
    *,
    y_top: float,
    panel_title: str,
    rows: list[dict[str, Any]],
    cols: list[tuple[str, str, str, bool, str, bool]],
    sections: list[tuple[int, int, str, str]],
    gap_before: set[int],
    label_w: float,
    col_w: float,
    gap_w: float,
    row_h: float,
    total_w: float,
) -> float:
    display_items: list[tuple[str, dict[str, Any]]] = []
    prev_grp = None
    for r in rows:
        g = r["group"]
        if g != prev_grp:
            display_items.append(("header", {"title": GROUP_TITLES[g], "group": g}))
            prev_grp = g
        display_items.append(("row", r))

    n_rows = len(display_items)
    n_cols = len(cols)
    bounds: dict[str, tuple[float, float, bool]] = {}
    best_val: dict[str, float | None] = {}
    for key, _, _, lib, _, _ in cols:
        vals = [
            r["values"].get(key)
            for r in rows
            if r["values"].get(key) is not None and not _is_harness_invalid(r, key)
        ]
        if vals:
            best_val[key] = min(vals) if lib else max(vals)
            lo_v, hi_v = min(vals), max(vals)
            if key == "flores_bpb":
                hi_v = min(hi_v, 1.65)
            bounds[key] = (lo_v, hi_v, lib)
        else:
            best_val[key] = None
            bounds[key] = (0.0, 0.0, lib)

    col_x, x = [], label_w
    for j in range(n_cols):
        if j in gap_before:
            x += gap_w
        col_x.append(x)
        x += col_w

    ax.text(0.08, y_top, panel_title, fontsize=10.6, fontweight="bold", color="#14202b", va="top", ha="left")
    grid_top = y_top - 1.12
    sec_y = grid_top + 0.66
    sec_artists: list[tuple[str, float, float, object]] = []
    for c0, c1, stitle, scolor in sections:
        cx = (col_x[c0] + col_x[c1] + col_w) / 2
        t_sec = ax.text(cx, sec_y, stitle, fontsize=7.6, fontweight="bold", color=scolor, ha="center", va="bottom")
        sec_artists.append((stitle, col_x[c0], col_x[c1] + col_w, t_sec))
        ax.plot([col_x[c0] + 0.04, col_x[c1] + col_w - 0.04], [sec_y - 0.05, sec_y - 0.05], color=scolor, alpha=0.35, lw=1.1)

    hdr_y = grid_top + 0.04
    col_artists: list[tuple[str, object]] = []
    for j, (_, cname, unit, _, _, _) in enumerate(cols):
        cx = col_x[j] + col_w / 2
        t_col = ax.text(cx, hdr_y + 0.36, cname, fontsize=7.4, fontweight="bold", color="#1b2631", ha="center", va="center", linespacing=1.08)
        col_artists.append((cname.replace("\n", " "), t_col))
        ax.text(cx, hdr_y + 0.06, unit, fontsize=6.4, color="#5c6c7c", ha="center", va="center")

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    sec_bbs = []
    for stitle, span_l, span_r, t_obj in sec_artists:
        bb_px = t_obj.get_window_extent(renderer=renderer)
        bb_d = bb_px.transformed(ax.transData.inverted())
        assert bb_d.x0 >= span_l - 0.08 and bb_d.x1 <= span_r + 0.08, (
            f"Section super-header {stitle!r} overflows [{span_l:.2f}, {span_r:.2f}] -> [{bb_d.x0:.2f}, {bb_d.x1:.2f}]"
        )
        sec_bbs.append((stitle, bb_px))
    for i in range(len(sec_bbs) - 1):
        assert sec_bbs[i][1].x1 < sec_bbs[i + 1][1].x0 - 2.0, (
            f"Section collision: {sec_bbs[i][0]!r} vs {sec_bbs[i + 1][0]!r}"
        )
    col_bbs = [(cname, t_obj.get_window_extent(renderer=renderer)) for cname, t_obj in col_artists]
    for i in range(len(col_bbs) - 1):
        assert col_bbs[i][1].x1 < col_bbs[i + 1][1].x0 - 1.0, (
            f"Column collision: {col_bbs[i][0]!r} vs {col_bbs[i + 1][0]!r}"
        )

    panel_right = (col_x[-1] + col_w) if col_x else (total_w - 0.10)
    ax.plot([0.08, panel_right], [grid_top - 0.01, grid_top - 0.01], color="#cfd8e3", lw=0.9)

    for i, (kind, payload) in enumerate(display_items):
        y_bot = grid_top - (i + 1) * row_h
        y_mid = y_bot + row_h / 2
        if kind == "header":
            is_live = payload["group"] == "stage1_live"
            hdr_bg = "#dbeafe" if is_live else "#eef3f7"
            hdr_fg = "#1e3a8a" if is_live else "#2c3e50"
            ax.add_patch(
                plt.Rectangle(
                    (0.08, y_bot + 0.045), panel_right - 0.08, row_h - 0.09,
                    facecolor=hdr_bg, edgecolor="none",
                )
            )
            ax.text(0.14, y_mid, payload["title"], fontsize=7.7, fontweight="bold", color=hdr_fg, va="center", ha="left")
            continue

        row = payload
        is_live_row = row["group"] == "stage1_live"
        if is_live_row:
            ax.add_patch(
                plt.Rectangle(
                    (0.08, y_bot + 0.025), label_w - 0.10, row_h - 0.05,
                    facecolor="#eff6ff", edgecolor="none",
                )
            )
        ax.text(
            0.14, y_mid, row["label"],
            fontsize=8.1,
            fontweight="bold" if row.get("bold") else "normal",
            color="#1e3a8a" if is_live_row else "#14202b",
            va="center", ha="left",
        )
        for j, (key, _, _, lib, fmt_s, is_sum) in enumerate(cols):
            val = row["values"].get(key)
            x0 = col_x[j]
            if _is_harness_invalid(row, key):
                bg, fg, text = "#e2e8f0", "#475569", "N/A*"
                val = None
            elif _is_bos_shifted(row, key) and val is not None:
                bg, fg, text = "#e2e8f0", "#475569", f"{fmt_s.format(val)}*"
                val = None
            elif val is None:
                if _is_not_applicable(row, key):
                    bg, fg, text = "#cfd7df", "#4d5d6c", "N/A"
                else:
                    bg, fg, text = "#f7f8fa", "#8b98a5", "—"
            else:
                lo, hi, _ = bounds[key]
                if hi <= lo:
                    norm = 0.5
                else:
                    norm = (val - lo) / (hi - lo)
                    if lib:
                        norm = 1.0 - norm
                    norm = max(0.0, min(1.0, norm))
                bg = (SUMMARY_CMAP if is_sum else SCORE_CMAP)(norm)
                fg = "#111b24"
                text = fmt_s.format(val)
                if row.get("twk") == "gemma4" and key in GEMMA4_CHAT_TEMPLATED_COLS:
                    text = f"{text}†"
            ax.add_patch(
                plt.Rectangle(
                    (x0 + 0.025, y_bot + 0.032), col_w - 0.05, row_h - 0.064,
                    facecolor=bg, edgecolor="#ffffff", linewidth=0.7,
                )
            )
            bv = best_val.get(key)
            is_best = (
                val is not None
                and bv is not None
                and abs(float(fmt_s.format(val).rstrip("%")) - float(fmt_s.format(bv).rstrip("%"))) < 1e-9
            )
            ax.text(
                x0 + col_w / 2, y_mid, text,
                fontsize=7.7,
                fontweight="bold" if is_best else "normal",
                color=fg, va="center", ha="center",
            )
    return grid_top - n_rows * row_h


def main() -> int:
    rows = build_rows()
    snap = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%Y-%m-%d %H:%M EET")

    cols_a = [
        ("aime25",      "AIME\n2025",      "avg@8 %",  False, "{:.1f}", False),
        ("gpqa",        "GPQA\nDiamond",   "acc %",    False, "{:.1f}", False),
        ("lcbv6",       "LCB v6\nCode",    "avg@4 %",  False, "{:.1f}", False),
        ("heplus",      "HE+\nCode",       "avg@8 %",  False, "{:.1f}", False),
        ("polymath",    "PolyMath\n6 EU*", "16k %",    False, "{:.1f}", False),
        ("mmlu_pro",    "MMLU-Pro\nEN 2k", "gen. %",   False, "{:.1f}", False),
        ("mmlu_prox",   "ProX-Lite\n10 EU","gen. %",   False, "{:.1f}", False),
        ("belebele",    "Belebele\n29 EU", "5-sh %",   False, "{:.1f}", False),
        ("global_mmlu", "Global-\nMMLU",   "16L %",    False, "{:.1f}", False),
        ("bfcl",        "BFCL\nNonlive",   "AST %",    False, "{:.1f}", False),
        ("lb2",         "LB v2\n128k",     "/think %", False, "{:.1f}", False),
        ("ruler_96k",   "1Ruler\n96k EU",  "18L %",    False, "{:.1f}", False),
        ("ruler_131k",  "RULER\n131k",     "9-task %", False, "{:.1f}", False),
    ]
    sec_a = [
        (0, 4, "Math, Science & Code", "#1f4e79"),
        (5, 8, "Knowledge & Base Retention", "#234f3d"),
        (9, 9, "Tools", "#5b4372"),
        (10, 12, "Long Context (96k–131k)", "#7a5118"),
    ]
    gap_a = {5, 9, 10}

    cols_b = [
        ("ifbench",       "IFBench\nStrict",      "prompt %",  False, "{:.1f}",  False),
        ("mif_enfr_avg",  "Multi-IF\nT1–3 Avg",   "EN+FR %",   False, "{:.1f}",  True),
        ("mif_en_t3",     "Multi-IF\nEN T3",      "Turn 3 %",  False, "{:.1f}",  False),
        ("mif_fr_t3",     "Multi-IF\nFR T3",      "Turn 3 %",  False, "{:.1f}",  False),
        ("mif5",          "Multi-IF\n5-EU T1",    "Turn 1 %",  False, "{:.1f}",  True),
        ("mif5_t3",       "Multi-IF\n5-EU T3",    "Turn 3 %",  False, "{:.1f}",  True),
        ("europa_nothink","EUROPA\nDefault",      "35L %",     False, "{:.1f}",  False),
        ("europa_think",  "EUROPA\nThink 8k",     "35L %",     False, "{:.1f}",  False),
        ("europa_loops",  "EUROPA\nRep24 ↓",      "24-tok %",  True,  "{:.1f}%", False),
        ("sqa_eu8",       "SimpleQA\nEU-8",       "acc %",     False, "{:.1f}",  False),
        ("halu_fab",      "Halu Fab\nDefault ↓",  "/no_thk %", True,  "{:.1f}%", False),
        ("halu_thk_fab",  "Halu Fab\nThink ↓",    "/think %",  True,  "{:.1f}%", False),
        ("halu_known",    "Known EU\nDefault ↑",  "/no_thk %", False, "{:.1f}",  False),
        ("halu_thk_known","Known EU\nThink ↑",    "/think %",  False, "{:.1f}",  False),
        ("halu_lang",     "Lang Fol.\nDefault ↑", "/no_thk %", False, "{:.1f}",  False),
        ("halu_thk_lang", "Lang Fol.\nThink ↑",   "/think %",  False, "{:.1f}",  False),
        ("wmt_chrf",      "WMT24++\n15 EU",       "chrF++",    False, "{:.1f}",  False),
        ("flores_chrf",   "FLORES+\n34 EU",       "chrF++",    False, "{:.1f}",  False),
        ("bouquet_chrf",  "Bouquet\n34 EU",       "chrF++",    False, "{:.1f}",  False),
        ("flores_bpb",    "FLORES+\nbpb ↓",       "35L lower", True,  "{:.2f}",  False),
    ]
    sec_b = [
        (0, 5, "Inst. Following & Multi-Turn (Turn 1–3)", "#1f4e79"),
        (6, 8, "EUROPA 35L & Loops", "#234f3d"),
        (9, 15, "Factuality, Halu Fab / Known / Lang (Def & Thk)", "#5b4372"),
        (16, 18, "EU Translation (chrF++)", "#7a5118"),
        (19, 19, "LM Ret.", "#244c6e"),
    ]
    gap_b = {6, 9, 16, 19}

    label_w = 3.10
    col_w = 0.80
    gap_w = 0.24
    row_h = 0.40
    total_w = label_w + len(cols_b) * col_w + len(gap_b) * gap_w + 0.22
    n_groups = len({r["group"] for r in rows})
    n_display_rows = len(rows) + n_groups
    panel_h = 1.12 + n_display_rows * row_h

    notes = [
        "Per-column color scaling across displayed models: green = single-split metrics, blue = multi-turn/multi-language composite summaries (Multi-IF T1–3 Avg, 5-EU T1/T3); bold = best value in column (lowest for ↓ metrics).",
        "HumanEval+ reports avg@8 (epochs=8, temp=0.6, 1,312 rollouts) across all 10 chat models (Prelude Base = 0-shot lm-eval; Prelude DPO-AD = /no_think avg@8). OELLM-Hallucination shows both /no_think (Default) and /think.",
        "Dark grey (N/A) = base/40k-window N/A. † on Gemma-4-12B-it Belebele (91.8†): special-case --apply_chat_template --fewshot_as_multiturn rerun (TW 66380; raw lm-eval omits <bos>). * on Global-MMLU (N/A*, rerun TW 66386 live) & FLORES+ bpb (3.91*): add_bos_token=False + IT chat-template shift.",
    ]
    header_h = 0.92
    gap_between = 0.44
    footer_h = 0.25 + 0.24 * len(notes)
    fig_h = header_h + 2 * panel_h + gap_between + footer_h + 0.20

    fig, ax = plt.subplots(figsize=(total_w, fig_h), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axis("off")
    ax.set_xlim(0, total_w)
    ax.set_ylim(0, fig_h)

    y = fig_h - 0.12
    ax.text(0.08, y, "Prelude 9B SFT v3 — Unified Capability & European Support Scorecard", fontsize=14.0, fontweight="bold", color="#14202b", va="top", ha="left")
    ax.text(0.08, y - 0.36, f"Live Stage-1 / Stage-2 Checkpoints vs. Prelude Baselines, European Peers & Frontier Peers (9B–12B)  ·  TensorWave + Model Factory  ·  Snapshot: {snap}", fontsize=8.4, color="#4d5d6c", va="top", ha="left")

    y_after_a = _draw_panel(
        ax,
        y_top=y - 0.82,
        panel_title="Panel A — Math, Science, Code, Multilingual Knowledge, Tool Use & Long Context",
        rows=rows,
        cols=cols_a,
        sections=sec_a,
        gap_before=gap_a,
        label_w=label_w,
        col_w=col_w,
        gap_w=gap_w,
        row_h=row_h,
        total_w=total_w,
    )
    y_after_b = _draw_panel(
        ax,
        y_top=y_after_a - gap_between,
        panel_title="Panel B — Instruction Following, EUROPA Hygiene, Factuality/Calibration, EU MT & Base LM Retention",
        rows=rows,
        cols=cols_b,
        sections=sec_b,
        gap_before=gap_b,
        label_w=label_w,
        col_w=col_w,
        gap_w=gap_w,
        row_h=row_h,
        total_w=total_w,
    )
    for idx_n, note in enumerate(notes):
        ax.text(0.08, y_after_b - 0.14 - 0.23 * idx_n, note, fontsize=7.0, color="#566573", va="top", ha="left")

    _save_opaque_rgb(fig, OUT_PATHS)
    print(f"Rendered stage1-unified-scorecard.png ({len(rows)} rows) -> {OUT_PATHS[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
