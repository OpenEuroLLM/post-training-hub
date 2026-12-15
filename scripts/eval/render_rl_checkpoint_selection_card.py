#!/usr/bin/env python3
"""Render the Prelude 9B v3 RLVR Checkpoint Selection Decision Card.

Dedicated P0/P1 decision matrix comparing the eligible active-lineage finalists
(g0 anchor + g150, g300, g400, g420 [watch], g450) across:
  - Panel A: Capability, Multilingual Reasoning & Efficiency (exact-checkpoint only)
  - Panel B: European Generation Quality, 35-Language Drift & Frontier Review
  - Panel C: Calibration, Safety, EU AI Act & Preference

Every unavailable cell carries a realistic EET ETA / wave badge so GPU priority
and time-to-decision are visible at a glance. Zero borrowed/daggered cells and
zero retired branches (R1 post-150, R3a/R3b/R3c excluded).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

HUB = Path("/Users/jonathanburdge/git/post-training-hub")
OUT_PNG = HUB / "figures/rl-checkpoint-selection-card.png"
ART_PNG = Path(
    "/Users/jonathanburdge/.gemini/antigravity/brain/"
    "63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/rl-checkpoint-selection-card.png"
)

# Palette
BG = "#FFFFFF"
NAVY = "#0F172A"
SLATE = "#475569"
MUTED = "#64748B"
BORDER = "#CBD5E1"
ROW_ALT = "#F8FAFC"

# ETA status styling: (bg, fg, border)
ETA_STYLES = {
    "run": ("#FEF3C7", "#92400E", "#F59E0B"),     # Actively RUNNING on TW/MF
    "q":   ("#DBEAFE", "#1E40AF", "#60A5FA"),     # Queued on Slurm (starts ~16:30)
    "w2":  ("#EDE9FE", "#5B21B6", "#A78BFA"),     # Wave 2/3 (35L drift + frontier review + MF)
    "na":  ("#F1F5F9", "#64748B", "#CBD5E1"),     # Not scheduled / anchor only
}


def build_finalists() -> list[dict[str, Any]]:
    """Exact-checkpoint scores + live EET ETAs for pending cells (no borrowed scores)."""
    return [
        {
            "key": "g0",
            "label": "g0 · S2-Merge-Trio-Safe (Pre-RL anchor)",
            "role": "Anchor",
            "anchor": True,
            "vals": {
                "gates": "7/7", "aime25": 43.3, "heplus": 82.1, "polymath": 45.9,
                "mmlu_pro": ("run", "~19:00"), "mmlu_prox": 61.3, "gpqa": 40.4,
                "ifbench": 30.0, "ifb_eff": "—", "mif_en": 57.9, "mif_fr": 52.3, "bfcl": 83.0,
                "flores_nt": 59.69, "flores_thk": 56.79, "bq_para_nt": 66.52, "bq_para_thk": ("na", "—"),
                "bq_sent_nt": 62.28, "bq_sent_thk": ("na", "—"), "wmt": 58.89, "lfbx": 50.03,
                "drift_nt": ("na", "anchor"), "drift_thk": ("na", "anchor"), "frontier": ("na", "anchor"),
                "europa_thk": "98.6 (0t)",
                "halu_fab": 5.9, "halu_lang": 96.8, "xs_nt": 88.6, "xs_thk": 89.2,
                "ea_nt": 78.6, "ea_thk": ("na", "—"), "euguard": ("w2", "W2 ~19:00"),
                "elo_eu": ("w2", "W2 ~18:00"), "oneruler": 91.7,
                "tau2": 9.3, "lcbv6": ("run", "MF ~17h"), "lb2": 31.2,
            },
        },
        {
            "key": "g150",
            "label": "g150 · Run 1 step_90 (Early Finalist)",
            "role": "Finalist",
            "vals": {
                "gates": "7/7", "aime25": 45.4, "heplus": 85.3,
                "polymath": ("q", "Q ~20:00"), "mmlu_pro": ("q", "Q ~21:00"), "mmlu_prox": ("q", "Q ~20:30"),
                "gpqa": ("w2", "MF ~18:30"),
                "ifbench": 36.7, "ifb_eff": "20.3% / 5.5k", "mif_en": 57.9, "mif_fr": 59.8,
                "bfcl": ("w2", "MF ~18:30"),
                "flores_nt": 59.75, "flores_thk": ("q", "Q ~18:30"), "bq_para_nt": 66.58,
                "bq_para_thk": ("q", "Q ~18:30"), "bq_sent_nt": 62.25, "bq_sent_thk": ("q", "Q ~18:30"),
                "wmt": 58.87, "lfbx": 49.96,
                "drift_nt": ("w2", "W2 ~17:45"), "drift_thk": ("w2", "W2 ~17:45"),
                "frontier": ("w2", "W3 ~19:30"), "europa_thk": "99.2",
                "halu_fab": 5.5, "halu_lang": 98.8,
                "xs_nt": ("q", "Q ~17:00"), "xs_thk": ("q", "Q ~17:00"),
                "ea_nt": 76.7, "ea_thk": ("q", "Q ~17:30"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"), "oneruler": 92.1,
                "tau2": ("w2", "W2 ~21h"), "lcbv6": ("w2", "MF ~20h"), "lb2": ("w2", "MF ~20h"),
            },
        },
        {
            "key": "g300",
            "label": "g300 · Run 2 step_150 (Mid Finalist)",
            "role": "Finalist",
            "vals": {
                "gates": "7/7", "aime25": 42.1, "heplus": 86.4,
                "polymath": ("run", "~19:00"), "mmlu_pro": ("run", "~16:45"), "mmlu_prox": ("run", "~16:45"),
                "gpqa": 44.6,
                "ifbench": 37.0, "ifb_eff": "27.3% / —", "mif_en": 60.4, "mif_fr": 58.5,
                "bfcl": 84.5,
                "flores_nt": 59.74, "flores_thk": ("q", "Q ~18:30"), "bq_para_nt": 66.56,
                "bq_para_thk": ("q", "Q ~18:30"), "bq_sent_nt": 62.26, "bq_sent_thk": ("q", "Q ~18:30"),
                "wmt": 58.82, "lfbx": 49.63,
                "drift_nt": ("w2", "W2 ~17:45"), "drift_thk": ("w2", "W2 ~17:45"),
                "frontier": ("w2", "W3 ~19:30"), "europa_thk": "99.1 (4t)",
                "halu_fab": 3.6, "halu_lang": 99.2,
                "xs_nt": 93.8, "xs_thk": 94.5,
                "ea_nt": 76.0, "ea_thk": ("q", "Q ~17:30"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"),
                "oneruler": ("q", "Q ~17:30"),
                "tau2": 11.6, "lcbv6": ("run", "MF ~17h"), "lb2": ("run", "MF ~17h"),
            },
        },
        {
            "key": "g400",
            "label": "g400 · Run 3d step_100 (+56 post-NLTK)",
            "role": "Finalist",
            "bold": True,
            "vals": {
                "gates": "7/7", "aime25": 43.8, "heplus": 86.2,
                "polymath": ("run", "~18:30"), "mmlu_pro": ("run", "~19:30"), "mmlu_prox": ("run", "~19:00"),
                "gpqa": ("w2", "MF ~18:30"),
                "ifbench": 36.7, "ifb_eff": "28.7% / 6.9k", "mif_en": 61.8, "mif_fr": 61.2,
                "bfcl": ("w2", "MF ~18:30"),
                "flores_nt": 59.70, "flores_thk": ("q", "Q ~18:30"), "bq_para_nt": 66.56,
                "bq_para_thk": ("run", "~18:00"), "bq_sent_nt": 62.27, "bq_sent_thk": ("run", "~18:00"),
                "wmt": 58.81, "lfbx": 49.74,
                "drift_nt": ("w2", "W2 ~17:45"), "drift_thk": ("w2", "W2 ~17:45"),
                "frontier": ("w2", "W3 ~19:30"), "europa_thk": "99.8 (0t)",
                "halu_fab": 2.3, "halu_lang": 99.2,
                "xs_nt": ("q", "Q ~17:00"), "xs_thk": ("q", "Q ~17:00"),
                "ea_nt": ("q", "Q ~17:30"), "ea_thk": ("q", "Q ~17:30"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"),
                "oneruler": ("run", "~16:40"),
                "tau2": ("w2", "W2 ~21h"), "lcbv6": ("w2", "MF ~20h"), "lb2": ("w2", "MF ~20h"),
            },
        },
        {
            "key": "g420",
            "label": "g420 · Run 3d step_120 (Watch · IF Peak)",
            "role": "Watch",
            "vals": {
                "gates": ("run", "~16:30"), "aime25": 39.2, "heplus": ("run", "~16:30"),
                "polymath": ("run", "~18:30"), "mmlu_pro": ("na", "if prom."), "mmlu_prox": ("na", "if prom."),
                "gpqa": ("na", "if prom."),
                "ifbench": 40.0, "ifb_eff": ("run", "~16:30"), "mif_en": ("run", "~16:30"), "mif_fr": 61.8,
                "bfcl": ("na", "if prom."),
                "flores_nt": ("na", "if prom."), "flores_thk": ("na", "if prom."), "bq_para_nt": ("na", "if prom."),
                "bq_para_thk": ("na", "if prom."), "bq_sent_nt": ("na", "if prom."), "bq_sent_thk": ("na", "if prom."),
                "wmt": 58.75, "lfbx": 50.11,
                "drift_nt": ("na", "if prom."), "drift_thk": ("na", "if prom."),
                "frontier": ("na", "if prom."), "europa_thk": "98.8",
                "halu_fab": 4.1, "halu_lang": 99.6,
                "xs_nt": ("na", "if prom."), "xs_thk": ("na", "if prom."),
                "ea_nt": ("na", "if prom."), "ea_thk": ("na", "if prom."),
                "euguard": ("na", "if prom."), "elo_eu": ("na", "if prom."),
                "oneruler": ("na", "if prom."),
                "tau2": ("na", "if prom."), "lcbv6": ("na", "if prom."), "lb2": ("na", "if prom."),
            },
        },
        {
            "key": "g450",
            "label": "g450 · Run 3d step_150 (Final · +106 NLTK)",
            "role": "Finalist",
            "bold": True,
            "vals": {
                "gates": ("run", "~16:30"), "aime25": 40.4, "heplus": ("run", "~16:30"),
                "polymath": ("run", "~18:30"), "mmlu_pro": ("run", "~19:30"), "mmlu_prox": ("run", "~19:00"),
                "gpqa": ("w2", "MF ~18:30"),
                "ifbench": 40.7, "ifb_eff": "25.3% / —", "mif_en": ("run", "~16:30"), "mif_fr": 59.7,
                "bfcl": ("w2", "MF ~18:30"),
                "flores_nt": 59.72, "flores_thk": ("run", "~18:00"), "bq_para_nt": 66.57,
                "bq_para_thk": ("run", "~18:00"), "bq_sent_nt": 62.19, "bq_sent_thk": ("run", "~18:00"),
                "wmt": 58.78, "lfbx": 50.12,
                "drift_nt": ("w2", "W2 ~17:45"), "drift_thk": ("w2", "W2 ~17:45"),
                "frontier": ("w2", "W3 ~19:30"), "europa_thk": "99.2 (1t)",
                "halu_fab": 2.3, "halu_lang": 99.6,
                "xs_nt": ("q", "Q ~17:00"), "xs_thk": ("q", "Q ~17:00"),
                "ea_nt": ("q", "Q ~17:30"), "ea_thk": ("q", "Q ~17:30"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"),
                "oneruler": ("run", "~16:40"),
                "tau2": ("w2", "W2 ~21h"), "lcbv6": ("w2", "MF ~20h"), "lb2": ("w2", "MF ~20h"),
            },
        },
    ]


def draw_panel(
    ax: plt.Axes,
    title: str,
    rows: list[dict[str, Any]],
    cols: list[tuple[str, str, str, bool, str]],
    label_w: float = 4.3,
) -> None:
    """Render one decision table panel with heat-tinted numeric cells & ETA pills."""
    n_rows = len(rows)
    n_cols = len(cols)
    col_w = 1.0
    total_w = label_w + n_cols * col_w
    hdr_h = 1.15
    row_h = 0.68
    total_h = hdr_h + n_rows * row_h

    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    # Section title banner
    ax.text(
        0.0, total_h + 0.14, title,
        fontsize=10.2, fontweight="bold", color=NAVY, va="bottom", ha="left",
    )

    # Precompute numeric min/max & best among finalists (exclude g0 anchor from best-RL highlight)
    stats: dict[str, tuple[float, float, float]] = {}
    for ck, _, _, lower, fmt in cols:
        if fmt == "str":
            continue
        f_nums = [
            float(r["vals"][ck])
            for r in rows
            if not r.get("anchor") and isinstance(r["vals"].get(ck), (int, float))
        ]
        all_nums = [
            float(r["vals"][ck])
            for r in rows
            if isinstance(r["vals"].get(ck), (int, float))
        ]
        if all_nums:
            best = (min(f_nums) if lower else max(f_nums)) if f_nums else (min(all_nums) if lower else max(all_nums))
            stats[ck] = (min(all_nums), max(all_nums), best)

    # Header bar
    ax.add_patch(Rectangle((0, total_h - hdr_h), total_w, hdr_h, facecolor="#1E293B", edgecolor="none"))
    ax.text(
        0.16, total_h - hdr_h * 0.5, "Checkpoint (Active Lineage Only)",
        color="#FFFFFF", fontsize=8.6, fontweight="bold", va="center", ha="left",
    )
    for j, (ck, cname, unit, _, _) in enumerate(cols):
        cx = label_w + (j + 0.5) * col_w
        ax.text(cx, total_h - hdr_h * 0.36, cname, color="#FFFFFF", fontsize=7.6,
                fontweight="bold", va="center", ha="center", linespacing=1.08)
        ax.text(cx, total_h - hdr_h * 0.80, unit, color="#94A3B8", fontsize=6.5,
                va="center", ha="center")

    # Data rows
    for i, r in enumerate(rows):
        y = total_h - hdr_h - (i + 1) * row_h
        is_anchor = r.get("anchor", False)
        is_bold = r.get("bold", False)
        base_bg = "#F1F5F9" if is_anchor else ("#FFFFFF" if i % 2 == 0 else ROW_ALT)

        ax.add_patch(Rectangle((0, y), total_w, row_h, facecolor=base_bg, edgecolor=BORDER, linewidth=0.45))

        # Role pill + checkpoint label
        role = r["role"]
        rc = {"Anchor": ("#E2E8F0", "#334155"), "Finalist": ("#DCFCE7", "#166534"), "Watch": ("#FEF9C3", "#854D0E")}[role]
        pill = FancyBboxPatch(
            (0.10, y + 0.14), 0.72, row_h - 0.28,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=rc[0], edgecolor="none",
        )
        ax.add_patch(pill)
        ax.text(0.46, y + row_h / 2, role, color=rc[1], fontsize=6.5, fontweight="bold", va="center", ha="center")
        ax.text(
            0.92, y + row_h / 2, r["label"],
            color=NAVY if not is_anchor else SLATE,
            fontsize=8.0, fontweight="bold" if is_bold else "normal",
            va="center", ha="left",
        )

        # Cells
        for j, (ck, _, _, lower, fmt) in enumerate(cols):
            x = label_w + j * col_w
            cx = x + col_w / 2
            cy = y + row_h / 2
            v = r["vals"].get(ck)

            if isinstance(v, tuple):
                kind, eta_txt = v
                bg_c, fg_c, bd_c = ETA_STYLES[kind]
                box = FancyBboxPatch(
                    (x + 0.06, y + 0.11), col_w - 0.12, row_h - 0.22,
                    boxstyle="round,pad=0.015,rounding_size=0.08",
                    facecolor=bg_c, edgecolor=bd_c, linewidth=0.6,
                )
                ax.add_patch(box)
                ax.text(cx, cy, eta_txt, color=fg_c, fontsize=6.8, fontweight="bold", va="center", ha="center")
            elif isinstance(v, (int, float)) and fmt != "str":
                # Subtle green-to-rose relative tint
                lo, hi, best = stats[ck]
                if hi > lo and not is_anchor:
                    norm = (hi - float(v)) / (hi - lo) if lower else (float(v) - lo) / (hi - lo)
                    if norm >= 0.72:
                        cbg = "#ECFDF5"
                    elif norm <= 0.22:
                        cbg = "#FEF2F2"
                    else:
                        cbg = base_bg
                    if cbg != base_bg:
                        ax.add_patch(Rectangle((x + 0.01, y + 0.01), col_w - 0.02, row_h - 0.02,
                                               facecolor=cbg, edgecolor="none"))
                is_best = (not is_anchor) and abs(float(v) - best) < 1e-6
                txt = fmt.format(v)
                ax.text(
                    cx, cy, txt,
                    color="#065F46" if is_best else (NAVY if not is_anchor else SLATE),
                    fontsize=8.0, fontweight="bold" if is_best else "normal",
                    va="center", ha="center",
                )
            elif isinstance(v, str):
                col_txt = "#065F46" if v == "7/7" else (NAVY if not is_anchor else SLATE)
                ax.text(
                    cx, cy, v,
                    color=col_txt,
                    fontsize=7.3 if len(v) > 7 else 8.0,
                    fontweight="bold" if v == "7/7" else "normal",
                    va="center", ha="center",
                )


def main() -> None:
    rows = build_finalists()

    cols_a = [
        ("gates",     "Canary\nGates",    "7-gate",    False, "str"),
        ("aime25",    "AIME25\n@8",       "/thk %",    False, "{:.1f}"),
        ("heplus",    "HE+\navg@8",       "/thk %",    False, "{:.1f}"),
        ("polymath",  "PolyMath\nEU 32k", "3k %",      False, "{:.1f}"),
        ("mmlu_pro",  "MMLU-Pro\n32k",    "12k %",     False, "{:.1f}"),
        ("mmlu_prox", "MMLU-ProX\n32k",   "10L %",     False, "{:.1f}"),
        ("gpqa",      "GPQA\n@4 32k",     "792 %",     False, "{:.1f}"),
        ("ifbench",   "IFBench\nStrict",  "/thk %",    False, "{:.1f}"),
        ("ifb_eff",   "IFB Cap%\n/ Tok",  "cost ↓",    True,  "str"),
        ("mif_en",    "MIF-EN\nT3",       "strict %",  False, "{:.1f}"),
        ("mif_fr",    "MIF-FR\nT3",       "strict %",  False, "{:.1f}"),
        ("bfcl",      "BFCL\nNon-Live",   "1390 %",    False, "{:.1f}"),
    ]

    cols_b = [
        ("flores_nt",  "FLORES+\n34L /nt",  "chrF++",  False, "{:.2f}"),
        ("flores_thk", "FLORES+\n34L /thk", "16k",     False, "{:.2f}"),
        ("bq_para_nt", "Bq Para\n34L /nt",  "chrF++",  False, "{:.2f}"),
        ("bq_para_thk","Bq Para\n34L /thk", "16k",     False, "{:.2f}"),
        ("bq_sent_nt", "Bq Sent\n34L /nt",  "chrF++",  False, "{:.2f}"),
        ("bq_sent_thk","Bq Sent\n34L /thk", "16k",     False, "{:.2f}"),
        ("wmt",        "WMT24++\n15L /nt",  "chrF++",  False, "{:.2f}"),
        ("lfbx",       "LFBx\n23 EU",       "CF %",    False, "{:.2f}"),
        ("drift_nt",   "35L Drift\n/nt",    "100p/L↓", True,  "{:.1f}"),
        ("drift_thk",  "35L Drift\n/thk",   "100p/L↓", True,  "{:.1f}"),
        ("frontier",   "35L Front.\nReview","100c/L",  False, "str"),
        ("europa_thk", "EUROPA\n/thk (tr)", "35L %",   False, "str"),
    ]

    cols_c = [
        ("halu_fab",  "Halu /thk\nFab ↓",   "10L %",   True,  "{:.1f}"),
        ("halu_lang", "Halu /thk\nLang ↑",  "10L %",   False, "{:.1f}"),
        ("xs_nt",     "XSTest\n/nt",        "bal %",   False, "{:.1f}"),
        ("xs_thk",    "XSTest\n/thk",       "bal %",   False, "{:.1f}"),
        ("ea_nt",     "EU-Align\n36L /nt",  "micro %", False, "{:.1f}"),
        ("ea_thk",    "EU-Align\n36L /thk", "micro %", False, "{:.1f}"),
        ("euguard",   "EU-Guard\n35L",      "F1 /nt,th",False,"str"),
        ("elo_eu",    "ELO-EU\n5L",         "Soft-Elo",False, "str"),
        ("oneruler",  "OneRuler\n18L",      "32/96k",  False, "{:.1f}"),
        ("tau2",      "tau2-Bench\n3-dom",  "/thk %",  False, "{:.1f}"),
        ("lcbv6",     "LCB v6\nCode",       "avg@4 %", False, "{:.1f}"),
        ("lb2",       "LongBench\nv2",      "strict %",False, "{:.1f}"),
    ]

    fig = plt.figure(figsize=(18.5, 13.8), dpi=180, facecolor=BG)

    # Header
    now_str = datetime.now().strftime("%b %d, %H:%M EET")
    fig.text(
        0.025, 0.968,
        "Prelude 9B v3 — RLVR Final Checkpoint Selection Decision Card (P0/P1 GPU Priority)",
        fontsize=15.0, fontweight="bold", color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.025, 0.941,
        f"Exact-checkpoint matched-protocol evidence (zero borrowed cells, zero retired R1>150 / R3a–c branches)  ·  "
        f"Snapshot: {now_str}  ·  g350 deprioritized (AIME 37.1%)",
        fontsize=9.2, color=SLATE, ha="left", va="top",
    )

    # Legend pills for ETA badges
    lx = 0.025
    ly = 0.905
    legend_items = [
        ("run", "~HH:MM = RUNNING now (est. EET)"),
        ("q",   "Q ~HH:MM = QUEUED on TW Slurm"),
        ("w2",  "W2/W3/MF = Wave 2-3 (35L drift/review) or Model Factory"),
        ("na",  "if prom. / anchor = Deferred unless promoted"),
    ]
    for kind, desc in legend_items:
        bg_c, fg_c, bd_c = ETA_STYLES[kind]
        fig.text(
            lx, ly, f" {desc} ",
            fontsize=7.4, fontweight="bold", color=fg_c, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.2", facecolor=bg_c, edgecolor=bd_c, linewidth=0.7),
        )
        lx += 0.0054 * len(desc) + 0.020

    # Three stacked panels (all 12 cols -> vertically aligned!)
    ax_a = fig.add_axes([0.025, 0.625, 0.950, 0.242])
    ax_b = fig.add_axes([0.025, 0.355, 0.950, 0.242])
    ax_c = fig.add_axes([0.025, 0.088, 0.950, 0.242])

    draw_panel(ax_a, "A. Core Capability, Matched 32k Multilingual Reasoning & Generation Efficiency", rows, cols_a, label_w=4.6)
    draw_panel(ax_b, "B. European Language Generation (34L MT /nt vs /thk 16k), 35-Language Drift & Frontier Review", rows, cols_b, label_w=4.6)
    draw_panel(ax_c, "C. Hallucination Calibration, Safety, EU AI Act Compliance, Arena Preference & Long Context", rows, cols_c, label_w=4.6)

    # Bottom Decision Readout Strip
    foot_box = FancyBboxPatch(
        (0.025, 0.014), 0.950, 0.064,
        boxstyle="round,pad=0.006,rounding_size=0.008",
        transform=fig.transFigure, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8,
    )
    fig.patches.append(foot_box)
    fig.text(
        0.036, 0.064,
        "Current Decision Readout & Active Priority:",
        fontsize=8.6, fontweight="bold", color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.036, 0.044,
        "• Leading finalists: g150 (AIME 45.4%, lowest IFB cap hits 20.3% / 5.5k tok) vs. g400 (7/7 PASS, AIME 43.8%, MIF EN/FR 61.8/61.2%, EUROPA /thk 99.8% 0t, Halu Fab 2.3%; +25.7% IFB tok) vs. g450 (IFB 40.7%, LFBx 50.12%, Halu 2.3%/99.6%, 0/20.4k MT leaks).\n"
        "• Decision rule: Prioritize European generation quality & low 35L drift (both modes) + accuracy & truncation (Rep24 is diagnostic-only; 56/56 g400 & 52/52 g450 35L flags are correct answers). P2+ comparator backfills held until release checkpoint is locked.",
        fontsize=7.6, color=SLATE, ha="left", va="top", linespacing=1.35,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PNG.with_suffix(".rgba.png")
    fig.savefig(tmp, dpi=180, facecolor=BG)
    plt.close(fig)

    img = Image.open(tmp).convert("RGB")
    img.save(OUT_PNG, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    if ART_PNG.parent.exists():
        img.save(ART_PNG, format="PNG", optimize=True)
    print(f"Wrote opaque RGB PNG: {OUT_PNG} ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
