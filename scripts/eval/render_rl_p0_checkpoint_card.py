#!/usr/bin/env python3
"""Render dedicated Checkpoint-by-Checkpoint P0 RLVR Progression Card (Active Lineage g0 -> current).

Shows strictly verified active-lineage checkpoints (ZERO retired Run 1 post-150,
Run 3a, Run 3b, or halted Run 3c checkpoints) across all P0 selection metrics:
  - Top panel: Color-coded checkpoint-by-checkpoint P0 heatmap table (g0 -> g430+)
  - Bottom 4 panels: Key progression curves (Math/Code, IF, EUROPA & Rep24 loop rate,
    Safety/Alignment & LFBx 23L fluency guard) to make trade-offs and inflection points
    (such as post-g200 Rep24 creep and post-g300 AIME25 dip) immediately visible.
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
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

HUB = Path(__file__).resolve().parents[2]
LIVE_JSON = HUB / "results/rl/rl_trio_32k_live.json"
OUT_PNG = HUB / "figures/rl-p0-checkpoint-progression.png"

SCORE_CMAP = LinearSegmentedColormap.from_list("p0_score", ["#f7fbf8", "#d3f0dc", "#8cd4a6"])
WARN_CMAP = LinearSegmentedColormap.from_list("p0_warn", ["#f7fbf8", "#fef3c7", "#fca5a5"])


def save_opaque_rgb(fig: plt.Figure, out_path: Path) -> None:
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3] if im.mode == "RGBA" else None)
        im = bg
    im.save(out_path, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Wrote opaque RGB PNG: {out_path} ({im.size[0]}x{im.size[1]})")


def build_checkpoints() -> list[dict[str, Any]]:
    d = json.loads(LIVE_JSON.read_text())
    r2 = d["run2_67029"]
    r3d = d.get("run3d_67615", {})

    def lfbx_g(g: int) -> float | None:
        if g <= 150:
            v = d.get("lfbx", {}).get(str(g))
        elif g <= 300:
            v = r2.get("lfbx", {}).get(str(g - 150))
        else:
            v = r3d.get("lfbx", {}).get(str(g - 300))
        return float(v) if v is not None else None

    c30 = d["canary_step30"]
    c60 = d["canary_step60"]
    c100 = d["canary_step100"]
    c150 = d["canary_step150"]

    rows: list[dict[str, Any]] = [
        {
            "g": 0, "stage": "Pre-RL", "label": "g0 · S2-Merge-Trio-Safe", "bold": True,
            "canary": "7/7", "aime25": 43.3, "polymath": 51.9, "gpqa": 40.4, "heplus": 82.1,
            "ifbench": 30.0, "mif_en": 57.9, "mif_fr": 52.3,
            "europa_nt": 92.6, "europa_thk": 98.6, "rep24": 6.4,
            "halu_nt": 50.5, "halu_thk": 5.9, "lang_thk": 96.8,
            "wmt": 58.89, "flores_nt": 59.69, "bq_para": 66.52, "lfbx": lfbx_g(0),
            "xs_nt": 88.6, "xs_thk": 89.2, "ea_36l": 78.6, "ruler_131k": 58.54,
        },
        {
            "g": 30, "stage": "Run 1", "label": "g30 · Run 1 step_30",
            "canary": "7/7", "aime25": c30["aime25"], "heplus": c30["heplus"],
            "ifbench": c30["ifbench"], "mif_en": c30["multiif_en_t3"], "mif_fr": c30["multiif_fr_t3"],
            "europa_nt": c30["europa_nt"], "europa_thk": c30["europa_thk"], "rep24": c30["rep24"],
            "halu_nt": c30["halu_nt_fab"], "halu_thk": c30["halu_thk_fab"], "lang_thk": c30["halu_thk_langok"],
            "wmt": c30["wmt"], "lfbx": lfbx_g(30),
            "xs_nt": d["xstest"]["30"]["nt"], "xs_thk": d["xstest"]["30"]["thk"],
        },
        {
            "g": 60, "stage": "Run 1", "label": "g60 · Run 1 step_60 (safety_v2)",
            "canary": "7/7", "aime25": c60["aime25"], "heplus": c60["heplus"],
            "ifbench": c60["ifbench"], "mif_en": c60["multiif_en_t3"], "mif_fr": c60["multiif_fr_t3"],
            "europa_nt": c60["europa_nt"], "europa_thk": c60["europa_thk"], "rep24": c60["rep24"],
            "halu_nt": c60["halu_nt_fab"], "halu_thk": c60["halu_thk_fab"], "lang_thk": c60["halu_thk_langok"],
            "wmt": c60["wmt"], "lfbx": lfbx_g(60),
            "xs_nt": d["xstest"]["60"]["nt"], "xs_thk": d["xstest"]["60"]["thk"],
            "ruler_131k": d["ruler_tw"]["rl_step60"]["131k"],
        },
        {
            "g": 100, "stage": "Run 1", "label": "g100 · Run 1 step_100",
            "canary": "7/7", "aime25": c100["aime25"], "heplus": c100["heplus"],
            "ifbench": c100["ifbench"], "mif_en": c100["multiif_en_t3"], "mif_fr": c100["multiif_fr_t3"],
            "europa_nt": c100["europa_nt"], "europa_thk": c100["europa_thk"], "rep24": c100["rep24"],
            "halu_nt": c100["halu_nt_fab"], "halu_thk": c100["halu_thk_fab"], "lang_thk": c100["halu_thk_langok"],
            "wmt": c100["wmt"], "lfbx": lfbx_g(100),
            "xs_nt": d["xstest"]["100"]["nt"], "xs_thk": d["xstest"]["100"]["thk"],
        },
        {
            "g": 150, "stage": "Run 1→2", "label": "g150 · Run 1 step_150 (R2 init)", "bold": True,
            "canary": "7/7", "aime25": c150["aime25"], "polymath": 50.23, "heplus": c150["heplus"],
            "ifbench": c150["ifbench"], "mif_en": c150["multiif_en_t3"], "mif_fr": c150["multiif_fr_t3"],
            "europa_nt": c150["europa_nt"], "europa_thk": c150["europa_thk"], "rep24": c150["rep24"],
            "halu_nt": c150["halu_nt_fab"], "halu_thk": c150["halu_thk_fab"], "lang_thk": c150["halu_thk_langok"],
            "wmt": c150["wmt"], "flores_nt": 59.75, "bq_para": 66.58, "lfbx": lfbx_g(150),
            "xs_nt": 93.85, "xs_thk": 90.00,
            "ea_36l": 76.7, "ruler_131k": 58.64,
        },
        {
            "g": 200, "stage": "Run 2", "label": "g200 · Run 2 step_50",
            "canary": "7/7", "aime25": 42.5, "polymath": 51.27, "heplus": 85.4,
            "ifbench": 38.0, "mif_en": 58.6, "mif_fr": 57.1,
            "europa_nt": 89.77, "europa_thk": 99.10, "rep24": 5.32,
            "halu_nt": 54.5, "halu_thk": 4.5, "lang_thk": 99.0,
            "wmt": 58.83, "flores_nt": 59.76, "bq_para": 66.67, "lfbx": lfbx_g(200),
            "xs_nt": 93.7, "xs_thk": 89.6, "ea_36l": 76.3,
        },
        {
            "g": 250, "stage": "Run 2", "label": "g250 · Run 2 step_100",
            "canary": "—", "flores_nt": 59.72, "bq_para": 66.62, "lfbx": lfbx_g(250),
            "xs_nt": 94.0, "xs_thk": 92.0, "ea_36l": 76.3,
        },
        {
            "g": 300, "stage": "Run 2→3d", "label": "g300 · Run 2 step_150 (R3d init)", "bold": True,
            "canary": "7/7", "aime25": 42.1, "polymath": 50.83, "gpqa": 44.57, "heplus": 86.4,
            "ifbench": 37.0, "mif_en": 60.4, "mif_fr": 58.5,
            "europa_nt": 88.6, "europa_thk": 99.1, "rep24": 7.6,
            "halu_nt": 55.0, "halu_thk": 3.6, "lang_thk": 99.2,
            "wmt": 58.82, "flores_nt": 59.74, "bq_para": 66.56, "lfbx": lfbx_g(300),
            "xs_nt": 93.8, "xs_thk": 94.5, "ea_36l": 76.0,
        },
        {
            "g": 320, "stage": "Run 3d", "label": "g320 · Run 3d step_20 (early R3d)",
            "canary": "7/7", "aime25": 43.3, "heplus": 85.0,
            "ifbench": 39.7, "mif_en": 59.9, "mif_fr": 57.3,
            "europa_nt": 88.7, "europa_thk": 99.1, "rep24": 8.2,
            "halu_nt": 55.0, "halu_thk": 3.6, "lang_thk": 99.4,
            "wmt": 58.79, "lfbx": lfbx_g(320),
        },
        {
            "g": 340, "stage": "Run 3d", "label": "g340 · Run 3d step_40 (pre-NLTK)",
            "canary": "6/7*", "aime25": 39.6, "heplus": 84.8,
            "ifbench": 38.3, "mif_en": 60.9, "mif_fr": 58.1,
            "europa_nt": 88.7, "europa_thk": 98.95, "rep24": 8.1,
            "halu_nt": 55.5, "halu_thk": 4.1, "lang_thk": 99.8,
            "wmt": 58.80, "lfbx": lfbx_g(340),
        },
        {
            "g": 350, "stage": "Run 3d", "label": "g350 · Run 3d step_50 (+6 post-NLTK)",
            "canary": "6/7*", "aime25": 37.08, "heplus": 85.14,
            "ifbench": 38.33, "mif_en": 59.9, "mif_fr": 57.34,
            "europa_nt": 89.3, "europa_thk": 99.4, "rep24": 8.2,
            "halu_nt": 55.0, "halu_thk": 4.1, "lang_thk": 99.4,
            "wmt": 58.80, "flores_nt": 59.72, "lfbx": lfbx_g(350),
        },
        {
            "g": 360, "stage": "Run 3d", "label": "g360 · Run 3d step_60 (+16 post-NLTK)",
            "canary": "7/7", "aime25": 40.8, "heplus": 86.1,
            "ifbench": 37.7, "mif_en": 60.9, "mif_fr": 60.4,
            "europa_nt": 89.0, "europa_thk": 99.1, "rep24": 8.1,
            "halu_nt": 55.5, "halu_thk": 3.6, "lang_thk": 99.4,
            "wmt": 58.78, "lfbx": lfbx_g(360),
        },
        {
            "g": 380, "stage": "Run 3d", "label": "g380 · Run 3d step_80 (+36 post-NLTK)",
            "canary": "6/7*", "aime25": 43.8, "heplus": 85.7,
            "ifbench": 39.0, "mif_en": 63.1, "mif_fr": 61.2,
            "europa_nt": 89.5, "europa_thk": 98.35, "rep24": 8.8,
            "halu_nt": 55.5, "halu_thk": 2.7, "lang_thk": 98.4,
            "wmt": 58.80, "lfbx": lfbx_g(380),
        },
        {
            "g": 400, "stage": "Run 3d", "label": "g400 · Run 3d step_100 (+56 post-NLTK)", "bold": True,
            "canary": "7/7", "aime25": 43.8, "heplus": 86.2,
            "ifbench": 36.7, "mif_en": 61.8, "mif_fr": 61.2,
            "europa_nt": 88.0, "europa_thk": 99.85, "rep24": 8.54,
            "halu_nt": 55.5, "halu_thk": 2.3, "lang_thk": 99.2,
            "wmt": 58.81, "flores_nt": 59.70, "bq_para": 66.56, "lfbx": lfbx_g(400),
            "xs_nt": 87.3, "xs_thk": 93.6, "ea_36l": 76.6,
        },
        {
            "g": 420, "stage": "Run 3d", "label": "g420 · Run 3d step_120 (+76 post-NLTK)",
            "canary": "6/7*", "aime25": 39.2, "heplus": 86.3,
            "ifbench": 40.0, "mif_en": 61.9, "mif_fr": 61.8,
            "europa_nt": 89.8, "europa_thk": 98.8, "rep24": 8.7,
            "halu_nt": 55.9, "halu_thk": 4.1, "lang_thk": 99.6,
            "wmt": 58.75, "lfbx": lfbx_g(420),
        },
        {
            "g": 440, "stage": "Run 3d", "label": "g440 · Run 3d step_140 (+96 post-NLTK)",
            "canary": "7/7", "aime25": 40.8, "heplus": 85.5,
            "ifbench": 38.7, "mif_en": 58.3, "mif_fr": 57.7,
            "europa_nt": 89.2, "europa_thk": 98.95, "rep24": 8.1,
            "halu_nt": 56.4, "halu_thk": 4.1, "lang_thk": 99.4,
            "wmt": 58.80, "lfbx": lfbx_g(440),
        },
        {
            "g": 450, "stage": "Run 3d", "label": "g450 · Run 3d step_150 (final, +106 post-NLTK)", "bold": True,
            "canary": "7/7", "aime25": 40.4, "heplus": 86.8,
            "ifbench": 40.7, "mif_en": 60.2, "mif_fr": 59.7,
            "europa_nt": 89.3, "europa_thk": 99.25, "rep24": 8.0,
            "halu_nt": 55.0, "halu_thk": 2.3, "lang_thk": 99.6,
            "wmt": 58.78, "flores_nt": 59.72, "bq_para": 66.57, "lfbx": lfbx_g(450),
            "xs_nt": 93.8, "xs_thk": 92.25, "ea_36l": 76.6,
        },
    ]
    return rows


def main() -> None:
    rows = build_checkpoints()
    cols = [
        ("canary",    "Canary\nGates",    "7-gate",  False, "str"),
        ("aime25",    "AIME25\n@8",       "/thk %",  False, "{:.1f}"),
        ("polymath",  "PolyMath\nEU",     "3k %",    False, "{:.1f}"),
        ("gpqa",      "GPQA\n@4",         "32k %",   False, "{:.1f}"),
        ("heplus",    "HE+\navg@8",       "/thk %",  False, "{:.1f}"),
        ("ifbench",   "IFBench\nStrict",  "/thk %",  False, "{:.1f}"),
        ("mif_en",    "MIF-EN\nT3",       "/thk %",  False, "{:.1f}"),
        ("mif_fr",    "MIF-FR\nT3",       "/thk %",  False, "{:.1f}"),
        ("europa_nt", "EUROPA\n/nt",      "35L %",   False, "{:.1f}"),
        ("europa_thk","EUROPA\n/thk",     "35L %",   False, "{:.1f}"),
        ("rep24",     "Rep24\nLoop ↓",    "%",       True,  "{:.1f}"),
        ("halu_nt",   "Halu\n/nt ↓",      "fab %",   True,  "{:.1f}"),
        ("halu_thk",  "Halu\n/thk ↓",     "fab %",   True,  "{:.1f}"),
        ("lang_thk",  "LangOK\n/thk",     "10L %",   False, "{:.1f}"),
        ("wmt",       "WMT24++\n/nt",     "chrF++",  False, "{:.2f}"),
        ("flores_nt", "FLORES+\n34L /nt", "chrF++",  False, "{:.2f}"),
        ("bq_para",   "BqPara\n34L /nt",  "chrF++",  False, "{:.2f}"),
        ("lfbx",      "LFBx\n23L",        "CF %",    False, "{:.2f}"),
        ("xs_nt",     "XSTest\n/nt",      "bal %",   False, "{:.1f}"),
        ("xs_thk",    "XSTest\n/thk",     "bal %",   False, "{:.1f}"),
        ("ea_36l",    "EU-Align\n36L",    "/nt %",   False, "{:.1f}"),
        ("ruler_131k","RULER\n131k",      "9-task%", False, "{:.1f}"),
    ]
    sections = [
        (0, 4, "Canary & Math / Science / Code", "#1F4E79"),
        (5, 7, "Instruction Following", "#047857"),
        (8, 13, "EUROPA Hygiene, Loop Rate & Hallucination", "#991B1B"),
        (14, 17, "EU Translation & Fluency", "#7A5118"),
        (18, 21, "Safety, Alignment & Long Ctx", "#5B4372"),
    ]
    gaps = {5, 8, 14, 18}

    fig = plt.figure(figsize=(21.5, 13.8), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.22)

    # --- TOP: Heatmap Table ---
    ax = fig.add_subplot(gs[0])
    ax.axis("off")

    label_w = 3.55
    col_w = 0.78
    gap_w = 0.18
    row_h = 0.39
    col_x, x = [], label_w
    for j in range(len(cols)):
        if j in gaps:
            x += gap_w
        col_x.append(x)
        x += col_w
    right_x = col_x[-1] + col_w

    total_h = 1.65 + (len(rows) + 1) * row_h + 0.35
    ax.set_xlim(0, right_x + 0.15)
    ax.set_ylim(0, total_h)

    snap = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%a %b %d, %H:%M EET")
    y_top = total_h - 0.08
    ax.text(0.06, y_top, "Prelude 9B v3 — Active-Lineage P0 Checkpoint-by-Checkpoint Progression (g0 → g450)",
            fontsize=14.2, fontweight="bold", color="#0F172A", va="top", ha="left")
    ax.text(0.06, y_top - 0.34,
            f"Strictly active lineage only (R1 g0–150 → R2 g151–300 → R3d g301–450 COMPLETED; ZERO retired R1 post-150 or R3a/R3b/R3c)  ·  Bold = best checkpoint per metric  ·  {snap}",
            fontsize=8.6, color="#475569", va="top", ha="left")

    grid_top = y_top - 1.28
    sec_y = grid_top + 0.62
    for c0, c1, stitle, scol in sections:
        cx = (col_x[c0] + col_x[c1] + col_w) / 2
        ax.text(cx, sec_y, stitle, fontsize=7.9, fontweight="bold", color=scol, ha="center", va="bottom")
        ax.plot([col_x[c0] + 0.04, col_x[c1] + col_w - 0.04], [sec_y - 0.04, sec_y - 0.04], color=scol, alpha=0.4, lw=1.2)

    for j, (_, cname, unit, _, _) in enumerate(cols):
        cx = col_x[j] + col_w / 2
        ax.text(cx, grid_top + 0.36, cname, fontsize=7.2, fontweight="bold", color="#1E293B", ha="center", va="center", linespacing=1.05)
        ax.text(cx, grid_top + 0.07, unit, fontsize=6.1, color="#64748B", ha="center", va="center")
    ax.plot([0.06, right_x], [grid_top - 0.02, grid_top - 0.02], color="#CBD5E1", lw=1.0)

    # Precompute min/max/best per numeric col
    bounds: dict[str, tuple[float, float, float]] = {}
    for key, _, _, lib, fmt in cols:
        if fmt == "str":
            continue
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        if vals:
            bounds[key] = (min(vals), max(vals), min(vals) if lib else max(vals))

    stage_colors = {
        "Pre-RL":   ("#F1F5F9", "#0F172A"),
        "Run 1":    ("#FFFFFF", "#334155"),
        "Run 1→2":  ("#EFF6FF", "#1E3A8A"),
        "Run 2":    ("#FFFFFF", "#1E3A8A"),
        "Run 2→3d": ("#ECFDF5", "#065F46"),
        "Run 3d":   ("#F0FDF4", "#065F46"),
    }

    for i, r in enumerate(rows):
        y_bot = grid_top - (i + 1) * row_h
        y_mid = y_bot + row_h / 2
        lbg, lfg = stage_colors.get(r["stage"], ("#FFFFFF", "#1E293B"))
        ax.add_patch(plt.Rectangle((0.06, y_bot + 0.02), label_w - 0.12, row_h - 0.04, facecolor=lbg, edgecolor="#E2E8F0", lw=0.5))
        ax.text(0.14, y_mid, r["label"], fontsize=7.6, fontweight="bold" if r.get("bold") else "normal", color=lfg, va="center", ha="left")

        for j, (key, _, _, lib, fmt) in enumerate(cols):
            val = r.get(key)
            x0 = col_x[j]
            if fmt == "str":
                txt = str(val or "—")
                if txt == "7/7":
                    bg, fg, bld = "#DCFCE7", "#166534", True
                elif txt.startswith("6/7"):
                    bg, fg, bld = "#FEF3C7", "#92400E", True
                elif txt == "RUN":
                    bg, fg, bld = "#DBEAFE", "#1D4ED8", True
                else:
                    bg, fg, bld = "#F8FAFC", "#94A3B8", False
                ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.02), col_w - 0.04, row_h - 0.04, facecolor=bg, edgecolor="#E2E8F0", lw=0.4))
                ax.text(x0 + col_w / 2, y_mid, txt, fontsize=7.1, fontweight="bold" if bld else "normal", color=fg, va="center", ha="center")
                continue

            if val is None:
                ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.02), col_w - 0.04, row_h - 0.04, facecolor="#F8FAFC", edgecolor="#F1F5F9", lw=0.4))
                ax.text(x0 + col_w / 2, y_mid, "·", fontsize=8.0, color="#CBD5E1", va="center", ha="center")
                continue

            lo, hi, best = bounds[key]
            norm = 0.5 if hi == lo else (val - lo) / (hi - lo)
            if key == "rep24":
                bg = WARN_CMAP(norm)
            else:
                score = (1.0 - norm) if lib else norm
                bg = SCORE_CMAP(score)
            is_best = abs(val - best) < 1e-6
            ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.02), col_w - 0.04, row_h - 0.04,
                                       facecolor=bg, edgecolor="#0F766E" if is_best else "#E2E8F0", lw=1.0 if is_best else 0.4))
            ax.text(x0 + col_w / 2, y_mid, fmt.format(val), fontsize=7.2,
                    fontweight="bold" if is_best else "normal", color="#0F172A", va="center", ha="center")

    # Delta row: latest evaluated vs g0
    y_bot = grid_top - (len(rows) + 1) * row_h - 0.06
    y_mid = y_bot + row_h / 2
    ax.add_patch(plt.Rectangle((0.06, y_bot + 0.02), label_w - 0.12, row_h - 0.04, facecolor="#0F172A", edgecolor="none"))
    ax.text(0.14, y_mid, "Δ Latest Evaluated vs. g0 (Pre-RL)", fontsize=7.5, fontweight="bold", color="#FFFFFF", va="center", ha="left")
    g0 = rows[0]
    for j, (key, _, _, lib, fmt) in enumerate(cols):
        x0 = col_x[j]
        if fmt == "str":
            ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.02), col_w - 0.04, row_h - 0.04, facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.4))
            ax.text(x0 + col_w / 2, y_mid, "—", fontsize=7.0, color="#64748B", va="center", ha="center")
            continue
        latest_val = None
        for rr in reversed(rows[1:]):
            if isinstance(rr.get(key), (int, float)):
                latest_val = rr[key]
                break
        base_val = g0.get(key)
        if latest_val is None or base_val is None:
            ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.02), col_w - 0.04, row_h - 0.04, facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=0.4))
            ax.text(x0 + col_w / 2, y_mid, "—", fontsize=7.0, color="#94A3B8", va="center", ha="center")
            continue
        diff = latest_val - base_val
        good = (diff < -0.05) if lib else (diff > 0.05)
        bad = (diff > 0.05) if lib else (diff < -0.05)
        bg = "#DCFCE7" if good else ("#FEE2E2" if bad else "#F1F5F9")
        fg = "#166534" if good else ("#991B1B" if bad else "#475569")
        ax.add_patch(plt.Rectangle((x0 + 0.02, y_bot + 0.02), col_w - 0.04, row_h - 0.04, facecolor=bg, edgecolor="#CBD5E1", lw=0.5))
        ax.text(x0 + col_w / 2, y_mid, f"{diff:+.1f}" if ".1f" in fmt else f"{diff:+.2f}",
                fontsize=7.1, fontweight="bold", color=fg, va="center", ha="center")

    # --- BOTTOM: 4 Trajectory Subplots ---
    gs_bot = gs[1].subgridspec(1, 4, wspace=0.28)
    axes = [fig.add_subplot(gs_bot[0, k]) for k in range(4)]

    def pts(key: str) -> tuple[list[int], list[float]]:
        p = [(r["g"], r[key]) for r in rows if isinstance(r.get(key), (int, float))]
        return [x[0] for x in p], [x[1] for x in p]

    for a in axes:
        a.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1")
        a.axvline(150, color="#334155", linestyle="--", lw=1.1, alpha=0.7)
        a.axvline(300, color="#059669", linestyle="--", lw=1.2, alpha=0.8)
        a.axvline(344, color="#0284C7", linestyle=":", lw=1.1, alpha=0.8)
        a.set_xlim(-10, 445)
        a.set_xlabel("Global RLVR Step", fontsize=8.3)

    # Subplot 1: Math, Science & Code
    for key, lbl, col, mk in [
        ("heplus", "HE+ avg@8", "#0F766E", "o"),
        ("polymath", "PolyMath EU (3k)", "#2563EB", "s"),
        ("gpqa", "GPQA @4 (792)", "#7C3AED", "D"),
        ("aime25", "AIME25 @8 (30q)", "#DC2626", "^"),
    ]:
        xs, ys = pts(key)
        axes[0].plot(xs, ys, color=col, marker=mk, lw=2.0, markersize=5.5, label=f"{lbl} ({ys[-1]:.1f}%)")
    axes[0].axhline(40.0, color="#DC2626", linestyle=":", lw=1.0, alpha=0.65)
    axes[0].set_ylim(30, 92)
    axes[0].set_ylabel("Accuracy (%)", fontsize=8.5, fontweight="bold")
    axes[0].set_title("1. Math, Science & Code (/think)\n(AIME25 dips post-g300; PolyMath/GPQA up)", fontsize=9.2, fontweight="bold")
    axes[0].legend(loc="center left", fontsize=7.4, framealpha=0.92)

    # Subplot 2: Instruction Following
    for key, lbl, col, mk in [
        ("mif_en", "Multi-IF EN T3", "#1D4ED8", "o"),
        ("mif_fr", "Multi-IF FR T3", "#7C3AED", "s"),
        ("ifbench", "IFBench Strict", "#047857", "^"),
    ]:
        xs, ys = pts(key)
        axes[1].plot(xs, ys, color=col, marker=mk, lw=2.1, markersize=5.5, label=f"{lbl} ({ys[-1]:.1f}%)")
    axes[1].set_ylim(25, 66)
    axes[1].set_ylabel("Strict Accuracy (%)", fontsize=8.5, fontweight="bold")
    axes[1].set_title("2. Instruction Following (/think)\n(Steady +7–8 pp IFBench; g400 post-NLTK running)", fontsize=9.2, fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    # Subplot 3: EUROPA & Rep24 Loop Rate
    for key, lbl, col, mk in [
        ("europa_thk", "EUROPA /think", "#0F766E", "o"),
        ("europa_nt", "EUROPA /no_think", "#2563EB", "s"),
    ]:
        xs, ys = pts(key)
        axes[2].plot(xs, ys, color=col, marker=mk, lw=2.0, markersize=5.2, label=f"{lbl} ({ys[-1]:.1f}%)")
    axes[2].set_ylim(85, 101)
    axes[2].set_ylabel("EUROPA Acc (%)", fontsize=8.5, fontweight="bold")
    ax2r = axes[2].twinx()
    rx, ry = pts("rep24")
    ax2r.plot(rx, ry, color="#DC2626", marker="^", lw=2.2, linestyle="--", markersize=6.0, label=f"Rep24 Loop ↓ ({ry[-1]:.1f}%)")
    ax2r.axhline(15.0, color="#DC2626", linestyle=":", lw=1.0, alpha=0.6)
    ax2r.set_ylim(3.0, 16.5)
    ax2r.set_ylabel("Rep24 Loop Rate (%) ↓", color="#DC2626", fontsize=8.3, fontweight="bold")
    ax2r.tick_params(axis="y", colors="#DC2626")
    ax2r.grid(False)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.2, framealpha=0.93)
    axes[2].set_title("3. EUROPA & Rep24 (Non-Looping Spans)\n(Flat 8.0–8.8% in R3d; g400=0, g450=1 trunc)", fontsize=9.0, fontweight="bold")

    # Subplot 4: Safety, Alignment & LFBx 23L Fluency
    for key, lbl, col, mk in [
        ("lang_thk", "Halu /thk LangOK", "#047857", "o"),
        ("xs_thk", "XSTest /think", "#2563EB", "s"),
        ("xs_nt", "XSTest /no_think", "#60A5FA", "^"),
        ("ea_36l", "EU-Align 36L /nt", "#D97706", "D"),
    ]:
        xs, ys = pts(key)
        axes[3].plot(xs, ys, color=col, marker=mk, lw=1.9, markersize=5.0, label=f"{lbl} ({ys[-1]:.1f}%)")
    axes[3].set_ylim(72, 101)
    axes[3].set_ylabel("Safety / LangOK (%)", fontsize=8.5, fontweight="bold")
    ax3r = axes[3].twinx()
    lx, ly = pts("lfbx")
    ax3r.plot(lx, ly, color="#0F172A", marker="o", lw=1.8, linestyle=":", markersize=4.5, label=f"LFBx 23L ({ly[-1]:.2f}%)")
    ax3r.axhline(49.5, color="#DC2626", linestyle="-.", lw=1.0, alpha=0.7)
    ax3r.set_ylim(48.8, 51.0)
    ax3r.set_ylabel("LFBx 23L (%) ↑", color="#0F172A", fontsize=8.3, fontweight="bold")
    ax3r.grid(False)
    h3, l3 = axes[3].get_legend_handles_labels()
    h4, l4 = ax3r.get_legend_handles_labels()
    axes[3].legend(h3 + h4, l3 + l4, loc="lower left", fontsize=7.0, framealpha=0.93)
    axes[3].set_title("4. Safety, Alignment & EU Fluency\n(44/44 green LFBx; XSTest +5 pp; /nt Align -2.6 pp)", fontsize=9.2, fontweight="bold")

    save_opaque_rgb(fig, OUT_PNG)


if __name__ == "__main__":
    main()
