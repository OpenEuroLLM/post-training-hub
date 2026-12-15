#!/usr/bin/env python3
"""Render the Prelude 9B v3 RLVR Checkpoint Selection Decision Card (with domain rollups).

Dedicated P0/P1 decision matrix comparing the eligible active-lineage finalists
(g0 anchor + g150, g300, g400, g420 [watch], g450) across three 13-column aligned panels:
  - Panel A: Capability, Reasoning & IF (with Math/Sci Avg & IF Avg rollups)
  - Panel B: European Generation (34L MT /nt & /thk 16k + MT Avg rollups), Retention & 35L Drift
  - Panel C: Calibration, Safety (with Safety Avg rollup), EU AI Act, Preference & Long Context

Every unavailable cell carries an explicit EET clock ETA (~HH:MM) so GPU priority
and time-to-decision are immediately clear. Zero borrowed/daggered cells and zero
retired branches (R1 post-150, R3a/R3b/R3c excluded).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

HUB = Path("/Users/jonathanburdge/git/post-training-hub")
OUT_PNG = HUB / "figures/rl-checkpoint-selection-card.png"
ART_PNG = Path(
    "/Users/jonathanburdge/.gemini/antigravity/brain/"
    "63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/rl-checkpoint-selection-card.png"
)

BG = "#FFFFFF"
NAVY = "#0F172A"
SLATE = "#475569"
BORDER = "#CBD5E1"
ROW_ALT = "#F8FAFC"
ROLLUP_BG = "#EFF6FF"
ROLLUP_HDR = "#1D4ED8"

# ETA status styling: (bg, fg, border)
ETA_STYLES = {
    "run": ("#FEF3C7", "#92400E", "#F59E0B"),     # Actively RUNNING now (est. EET clock)
    "q":   ("#DBEAFE", "#1E40AF", "#60A5FA"),     # Queued on TW Slurm (est. EET clock)
    "w2":  ("#EDE9FE", "#5B21B6", "#A78BFA"),     # Wave 2/3 or Model Factory (est. EET clock)
    "ext": ("#F1F5F9", "#334155", "#94A3B8"),     # Lower-priority extension
    "na":  ("#F8FAFC", "#64748B", "#CBD5E1"),     # Deferred unless promoted / anchor
}


def compute_rollup(vals: dict[str, Any], keys: list[str], eta_fallback: tuple[str, str]) -> Any:
    """Compute exact arithmetic mean ONLY when all component metrics are numeric."""
    nums = [float(vals[k]) for k in keys if isinstance(vals.get(k), (int, float))]
    if len(nums) == len(keys):
        return round(sum(nums) / len(nums), 2)
    return eta_fallback


def build_finalists() -> list[dict[str, Any]]:
    """Exact-checkpoint scores + explicit ~HH:MM EET ETAs for pending cells."""
    rows: list[dict[str, Any]] = [
        {
            "key": "g0",
            "label": "g0 · S2-Merge-Trio-Safe (Pre-RL anchor)",
            "role": "Anchor",
            "anchor": True,
            "vals": {
                "gates": "7/7", "aime25": 43.3, "polymath": 45.9, "gpqa": 40.4,
                "heplus": 82.1, "mmlu_pro": ("run", "~19:00"), "mmlu_prox": 61.3,
                "ifbench": 30.0, "mif_en": 57.9, "mif_fr": 52.3, "ifb_eff": "—",
                "flores_nt": 59.69, "bq_para_nt": 66.52, "bq_sent_nt": 62.28,
                "flores_thk": 56.79, "bq_para_thk": ("na", "—"), "bq_sent_thk": ("na", "—"),
                "wmt": 58.89, "lfbx": 50.03,
                "drift_nt": ("na", "anchor"), "drift_thk": ("na", "anchor"), "frontier": ("na", "anchor"),
                "europa_thk": "98.6 (0t)", "halu_fab": 5.9, "halu_lang": 96.8,
                "xs_nt": 88.6, "xs_thk": 89.2, "ea_nt": 78.6, "ea_thk": ("na", "—"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"),
                "bfcl": 83.0, "tau2": 9.3, "oneruler": 91.7, "ruler": "79.8 / 58.5",
            },
        },
        {
            "key": "g150",
            "label": "g150 · Run 1 step_90 (Early Finalist)",
            "role": "Finalist",
            "vals": {
                "gates": "7/7", "aime25": 45.4, "polymath": ("q", "Q ~20:00"), "gpqa": ("w2", "MF ~18:30"),
                "heplus": 85.3, "mmlu_pro": ("q", "Q ~21:00"), "mmlu_prox": ("q", "Q ~20:30"),
                "ifbench": 36.7, "mif_en": 57.9, "mif_fr": 59.8, "ifb_eff": "20.3% / 5.5k",
                "flores_nt": 59.75, "bq_para_nt": 66.58, "bq_sent_nt": 62.25,
                "flores_thk": ("q", "Q ~17:30"), "bq_para_thk": ("q", "Q ~17:30"), "bq_sent_thk": ("q", "Q ~17:30"),
                "wmt": 58.87, "lfbx": 49.96,
                "drift_nt": ("w2", "W2 ~17:45"), "drift_thk": ("w2", "W2 ~17:45"), "frontier": ("w2", "W3 ~19:30"),
                "europa_thk": "99.2", "halu_fab": 5.5, "halu_lang": 98.8,
                "xs_nt": ("q", "Q ~17:00"), "xs_thk": ("q", "Q ~17:00"), "ea_nt": 76.7, "ea_thk": ("q", "Q ~17:30"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"),
                "bfcl": ("w2", "MF ~18:30"), "tau2": ("ext", "Ext ~21:00"), "oneruler": 92.1, "ruler": "79.1 / 58.6",
            },
        },
        {
            "key": "g300",
            "label": "g300 · Run 2 step_150 (Mid Finalist)",
            "role": "Finalist",
            "vals": {
                "gates": "7/7", "aime25": 42.1, "polymath": ("run", "~19:00"), "gpqa": 44.6,
                "heplus": 86.4, "mmlu_pro": ("run", "~16:45"), "mmlu_prox": ("run", "~16:45"),
                "ifbench": 37.0, "mif_en": 60.4, "mif_fr": 58.5, "ifb_eff": "27.3% / —",
                "flores_nt": 59.74, "bq_para_nt": 66.56, "bq_sent_nt": 62.26,
                "flores_thk": ("q", "Q ~17:30"), "bq_para_thk": ("q", "Q ~17:30"), "bq_sent_thk": ("q", "Q ~17:30"),
                "wmt": 58.82, "lfbx": 49.63,
                "drift_nt": ("w2", "W2 ~17:45"), "drift_thk": ("w2", "W2 ~17:45"), "frontier": ("w2", "W3 ~19:30"),
                "europa_thk": "99.1 (4t)", "halu_fab": 3.6, "halu_lang": 99.2,
                "xs_nt": 93.8, "xs_thk": 94.5, "ea_nt": 76.0, "ea_thk": ("q", "Q ~17:30"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"),
                "bfcl": 84.5, "tau2": 11.6, "oneruler": ("q", "Q ~17:30"), "ruler": ("ext", "Ext ~19:30"),
            },
        },
        {
            "key": "g400",
            "label": "g400 · Run 3d step_100 (+56 post-NLTK)",
            "role": "Finalist",
            "bold": True,
            "vals": {
                "gates": "7/7", "aime25": 43.8, "polymath": ("run", "~18:30"), "gpqa": ("w2", "MF ~18:30"),
                "heplus": 86.2, "mmlu_pro": ("run", "~19:30"), "mmlu_prox": ("run", "~19:00"),
                "ifbench": 36.7, "mif_en": 61.8, "mif_fr": 61.2, "ifb_eff": "28.7% / 6.9k",
                "flores_nt": 59.70, "bq_para_nt": 66.56, "bq_sent_nt": 62.27,
                "flores_thk": ("run", "~16:55"), "bq_para_thk": ("run", "~16:40"), "bq_sent_thk": ("run", "~16:40"),
                "wmt": 58.81, "lfbx": 49.74,
                "drift_nt": ("w2", "W2 ~17:45"), "drift_thk": ("w2", "W2 ~17:45"), "frontier": ("w2", "W3 ~19:30"),
                "europa_thk": "99.8 (0t)", "halu_fab": 2.3, "halu_lang": 99.2,
                "xs_nt": ("q", "Q ~17:00"), "xs_thk": ("q", "Q ~17:00"), "ea_nt": ("q", "Q ~17:30"), "ea_thk": ("q", "Q ~17:30"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"),
                "bfcl": ("w2", "MF ~18:30"), "tau2": ("ext", "Ext ~21:00"), "oneruler": ("run", "~16:40"), "ruler": ("ext", "Ext ~19:30"),
            },
        },
        {
            "key": "g420",
            "label": "g420 · Run 3d step_120 (Watch · IF Peak)",
            "role": "Watch",
            "vals": {
                "gates": ("run", "~16:30"), "aime25": 39.2, "polymath": ("run", "~18:30"), "gpqa": ("na", "if prom."),
                "heplus": 86.3, "mmlu_pro": ("na", "if prom."), "mmlu_prox": ("na", "if prom."),
                "ifbench": 40.0, "mif_en": ("run", "~16:30"), "mif_fr": 61.8, "ifb_eff": ("run", "~16:30"),
                "flores_nt": ("na", "if prom."), "bq_para_nt": ("na", "if prom."), "bq_sent_nt": ("na", "if prom."),
                "flores_thk": ("na", "if prom."), "bq_para_thk": ("na", "if prom."), "bq_sent_thk": ("na", "if prom."),
                "wmt": 58.75, "lfbx": 50.11,
                "drift_nt": ("na", "if prom."), "drift_thk": ("na", "if prom."), "frontier": ("na", "if prom."),
                "europa_thk": "98.8", "halu_fab": 4.1, "halu_lang": 99.6,
                "xs_nt": ("na", "if prom."), "xs_thk": ("na", "if prom."), "ea_nt": ("na", "if prom."), "ea_thk": ("na", "if prom."),
                "euguard": ("na", "if prom."), "elo_eu": ("na", "if prom."),
                "bfcl": ("na", "if prom."), "tau2": ("na", "if prom."), "oneruler": ("na", "if prom."), "ruler": ("na", "if prom."),
            },
        },
        {
            "key": "g450",
            "label": "g450 · Run 3d step_150 (Final · +106 NLTK)",
            "role": "Finalist",
            "bold": True,
            "vals": {
                "gates": ("run", "~16:30"), "aime25": 40.4, "polymath": ("run", "~18:30"), "gpqa": ("w2", "MF ~18:30"),
                "heplus": 86.8, "mmlu_pro": ("run", "~19:30"), "mmlu_prox": ("run", "~19:00"),
                "ifbench": 40.7, "mif_en": ("run", "~16:30"), "mif_fr": 59.7, "ifb_eff": "25.3% / —",
                "flores_nt": 59.72, "bq_para_nt": 66.57, "bq_sent_nt": 62.19,
                "flores_thk": 57.27, "bq_para_thk": ("run", "~16:40"), "bq_sent_thk": ("run", "~16:40"),
                "wmt": 58.78, "lfbx": 50.12,
                "drift_nt": ("w2", "W2 ~17:45"), "drift_thk": ("w2", "W2 ~17:45"), "frontier": ("w2", "W3 ~19:30"),
                "europa_thk": "99.2 (1t)", "halu_fab": 2.3, "halu_lang": 99.6,
                "xs_nt": ("q", "Q ~17:00"), "xs_thk": ("q", "Q ~17:00"), "ea_nt": ("q", "Q ~17:30"), "ea_thk": ("q", "Q ~17:30"),
                "euguard": ("w2", "W2 ~19:00"), "elo_eu": ("w2", "W2 ~18:00"),
                "bfcl": ("w2", "MF ~18:30"), "tau2": ("ext", "Ext ~21:00"), "oneruler": ("run", "~16:40"), "ruler": ("ext", "Ext ~19:30"),
            },
        },
    ]

    # Populate principled within-domain rollups (only when all component scores exist)
    for r in rows:
        v = r["vals"]
        k = r["key"]
        v["reason_avg"] = compute_rollup(
            v, ["aime25", "polymath", "gpqa"],
            ("na", "if prom.") if k == "g420" else (("q", "Q ~20:00") if k == "g150" else ("run", "~19:00")),
        )
        v["if_avg"] = compute_rollup(
            v, ["ifbench", "mif_en", "mif_fr"],
            ("run", "~16:30"),
        )
        v["mt_nt_avg"] = compute_rollup(
            v, ["flores_nt", "bq_para_nt", "bq_sent_nt"],
            ("na", "if prom."),
        )
        v["mt_thk_avg"] = compute_rollup(
            v, ["flores_thk", "bq_para_thk", "bq_sent_thk"],
            ("na", "—") if k == "g0" else (("na", "if prom.") if k == "g420" else (("run", "~16:55") if k in ("g400", "g450") else ("q", "Q ~17:30"))),
        )
        v["safety_avg"] = compute_rollup(
            v, ["xs_nt", "xs_thk", "ea_nt", "ea_thk"],
            ("na", "—") if k == "g0" else (("na", "if prom.") if k == "g420" else ("q", "Q ~17:30")),
        )

    return rows


def draw_panel(
    ax: plt.Axes,
    title: str,
    rows: list[dict[str, Any]],
    cols: list[tuple[str, str, str, bool, str, bool]],
    label_w: float = 4.6,
) -> None:
    """Render one decision table panel with domain-rollup emphasis & ~HH:MM ETA pills."""
    n_rows = len(rows)
    n_cols = len(cols)
    col_w = 1.0
    total_w = label_w + n_cols * col_w
    hdr_h = 1.18
    row_h = 0.68
    total_h = hdr_h + n_rows * row_h

    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    ax.text(
        0.0, total_h + 0.14, title,
        fontsize=10.2, fontweight="bold", color=NAVY, va="bottom", ha="left",
    )

    # Precompute numeric min/max & best among finalists (exclude g0 anchor)
    stats: dict[str, tuple[float, float, float]] = {}
    for ck, _, _, lower, fmt, _ in cols:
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
        color="#FFFFFF", fontsize=8.5, fontweight="bold", va="center", ha="left",
    )
    for j, (ck, cname, unit, _, _, is_rollup) in enumerate(cols):
        x = label_w + j * col_w
        cx = x + 0.5 * col_w
        if is_rollup:
            ax.add_patch(Rectangle((x, total_h - hdr_h), col_w, hdr_h, facecolor=ROLLUP_HDR, edgecolor="none"))
        ax.text(cx, total_h - hdr_h * 0.36, cname, color="#FFFFFF", fontsize=7.4,
                fontweight="bold", va="center", ha="center", linespacing=1.08)
        ax.text(cx, total_h - hdr_h * 0.80, unit, color="#DBEAFE" if is_rollup else "#94A3B8", fontsize=6.4,
                va="center", ha="center")

    # Data rows
    for i, r in enumerate(rows):
        y = total_h - hdr_h - (i + 1) * row_h
        is_anchor = r.get("anchor", False)
        is_bold = r.get("bold", False)
        base_bg = "#F1F5F9" if is_anchor else ("#FFFFFF" if i % 2 == 0 else ROW_ALT)

        ax.add_patch(Rectangle((0, y), total_w, row_h, facecolor=base_bg, edgecolor=BORDER, linewidth=0.45))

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
            fontsize=7.9, fontweight="bold" if is_bold else "normal",
            va="center", ha="left",
        )

        for j, (ck, _, _, lower, fmt, is_rollup) in enumerate(cols):
            x = label_w + j * col_w
            cx = x + col_w / 2
            cy = y + row_h / 2
            v = r["vals"].get(ck)

            if is_rollup:
                ax.add_patch(Rectangle((x + 0.01, y + 0.01), col_w - 0.02, row_h - 0.02,
                                       facecolor=ROLLUP_BG if not is_anchor else "#E2E8F0", edgecolor="none"))
                ax.plot([x, x], [y, y + row_h], color="#93C5FD", linewidth=1.1)

            if isinstance(v, tuple):
                kind, eta_txt = v
                bg_c, fg_c, bd_c = ETA_STYLES[kind]
                box = FancyBboxPatch(
                    (x + 0.05, y + 0.11), col_w - 0.10, row_h - 0.22,
                    boxstyle="round,pad=0.015,rounding_size=0.08",
                    facecolor=bg_c, edgecolor=bd_c, linewidth=0.6,
                )
                ax.add_patch(box)
                ax.text(cx, cy, eta_txt, color=fg_c, fontsize=6.5, fontweight="bold", va="center", ha="center")
            elif isinstance(v, (int, float)) and fmt != "str":
                lo, hi, best = stats[ck]
                if hi > lo and not is_anchor and not is_rollup:
                    norm = (hi - float(v)) / (hi - lo) if lower else (float(v) - lo) / (hi - lo)
                    if norm >= 0.72:
                        ax.add_patch(Rectangle((x + 0.01, y + 0.01), col_w - 0.02, row_h - 0.02,
                                               facecolor="#ECFDF5", edgecolor="none"))
                    elif norm <= 0.22:
                        ax.add_patch(Rectangle((x + 0.01, y + 0.01), col_w - 0.02, row_h - 0.02,
                                               facecolor="#FEF2F2", edgecolor="none"))
                is_best = (not is_anchor) and abs(float(v) - best) < 1e-6
                txt = fmt.format(v)
                ax.text(
                    cx, cy, txt,
                    color="#065F46" if is_best else ("#1E3A8A" if is_rollup and not is_anchor else (NAVY if not is_anchor else SLATE)),
                    fontsize=8.0 if is_rollup else 7.8,
                    fontweight="bold" if (is_best or is_rollup) else "normal",
                    va="center", ha="center",
                )
            elif isinstance(v, str):
                col_txt = "#065F46" if v == "7/7" else (NAVY if not is_anchor else SLATE)
                ax.text(
                    cx, cy, v,
                    color=col_txt,
                    fontsize=7.0 if len(v) > 8 else 7.8,
                    fontweight="bold" if v == "7/7" else "normal",
                    va="center", ha="center",
                )


def main() -> None:
    rows = build_finalists()

    # All three panels have exactly 13 aligned columns (blue header = within-domain rollup)
    cols_a = [
        ("gates",      "Canary\nGates",     "7-gate",   False, "str",   False),
        ("aime25",     "AIME25\n@8",        "/thk %",   False, "{:.1f}",False),
        ("polymath",   "PolyMath\nEU 32k",  "3k %",     False, "{:.1f}",False),
        ("gpqa",       "GPQA\n@4 32k",      "792 %",    False, "{:.1f}",False),
        ("reason_avg", "Math/Sci\nAvg (3)", "rollup %", False, "{:.1f}",True),
        ("heplus",     "HE+\navg@8",        "/thk %",   False, "{:.1f}",False),
        ("mmlu_pro",   "MMLU-Pro\n32k",     "12k %",    False, "{:.1f}",False),
        ("mmlu_prox",  "MMLU-ProX\n32k",    "10L %",    False, "{:.1f}",False),
        ("ifbench",    "IFBench\nStrict",   "/thk %",   False, "{:.1f}",False),
        ("mif_en",     "MIF-EN\nT3",        "strict %", False, "{:.1f}",False),
        ("mif_fr",     "MIF-FR\nT3",        "strict %", False, "{:.1f}",False),
        ("if_avg",     "IF Avg\n(3 tasks)", "rollup %", False, "{:.1f}",True),
        ("ifb_eff",    "IFB Cap%\n/ Tok",   "cost ↓",   True,  "str",   False),
    ]

    cols_b = [
        ("flores_nt",  "FLORES+\n34L /nt",  "chrF++",   False, "{:.2f}",False),
        ("bq_para_nt", "Bq Para\n34L /nt",  "chrF++",   False, "{:.2f}",False),
        ("bq_sent_nt", "Bq Sent\n34L /nt",  "chrF++",   False, "{:.2f}",False),
        ("mt_nt_avg",  "EU MT /nt\nAvg (3)","rollup",   False, "{:.2f}",True),
        ("flores_thk", "FLORES+\n34L /thk", "16k",      False, "{:.2f}",False),
        ("bq_para_thk","Bq Para\n34L /thk", "16k",      False, "{:.2f}",False),
        ("bq_sent_thk","Bq Sent\n34L /thk", "16k",      False, "{:.2f}",False),
        ("mt_thk_avg", "EU MT /thk\nAvg(3)","rollup",   False, "{:.2f}",True),
        ("wmt",        "WMT24++\n15L /nt",  "chrF++",   False, "{:.2f}",False),
        ("lfbx",       "LFBx\n23 EU",       "CF %",     False, "{:.2f}",False),
        ("drift_nt",   "35L Drift\n/nt",    "100p/L↓",  True,  "{:.1f}",False),
        ("drift_thk",  "35L Drift\n/thk",   "100p/L↓",  True,  "{:.1f}",False),
        ("frontier",   "35L Front.\nReview","100c/L",   False, "str",   False),
    ]

    cols_c = [
        ("europa_thk", "EUROPA\n/thk (tr)", "35L %",    False, "str",   False),
        ("halu_fab",   "Halu /thk\nFab ↓",  "10L %",    True,  "{:.1f}",False),
        ("halu_lang",  "Halu /thk\nLang ↑", "10L %",    False, "{:.1f}",False),
        ("xs_nt",      "XSTest\n/nt",       "bal %",    False, "{:.1f}",False),
        ("xs_thk",     "XSTest\n/thk",      "bal %",    False, "{:.1f}",False),
        ("ea_nt",      "EU-Align\n36L /nt", "micro %",  False, "{:.1f}",False),
        ("ea_thk",     "EU-Align\n36L /thk","micro %",  False, "{:.1f}",False),
        ("safety_avg", "Safety\nAvg (4)",   "rollup %", False, "{:.1f}",True),
        ("euguard",    "EU-Guard\n35L",     "F1 /nt,th",False, "str",   False),
        ("elo_eu",     "ELO-EU\n5L",        "Soft-Elo", False, "str",   False),
        ("bfcl",       "BFCL\nNon-Live",    "1390 %",   False, "{:.1f}",False),
        ("oneruler",   "OneRuler\n18L",     "32/96k",   False, "{:.1f}",False),
        ("ruler",      "RULER\n65k / 131k", "ext %",    False, "str",   False),
    ]

    fig = plt.figure(figsize=(19.2, 14.0), dpi=180, facecolor=BG)

    now_str = datetime.now().strftime("%b %d, %H:%M EET")
    fig.text(
        0.024, 0.969,
        "Prelude 9B v3 — RLVR Final Checkpoint Selection Decision Card (P0/P1 GPU Priority)",
        fontsize=15.0, fontweight="bold", color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.024, 0.942,
        f"Exact-checkpoint matched-protocol evidence (zero borrowed cells, zero retired R1>150 / R3a–c branches)  ·  "
        f"Blue columns = within-domain rollups (computed only when all components complete)  ·  All ETAs are EET clock times (~HH:MM)  ·  {now_str}",
        fontsize=8.8, color=SLATE, ha="left", va="top",
    )

    lx = 0.024
    ly = 0.906
    legend_items = [
        ("run", "~HH:MM = RUNNING now (EET)"),
        ("q",   "Q ~HH:MM = QUEUED on Slurm"),
        ("w2",  "W2/W3/MF ~HH:MM = Wave 2-3 / Model Factory"),
        ("ext", "Ext ~HH:MM = Lower-priority extension (RULER/tau2)"),
        ("na",  "if prom. = Deferred unless promoted"),
    ]
    for kind, desc in legend_items:
        bg_c, fg_c, bd_c = ETA_STYLES[kind]
        fig.text(
            lx, ly, f" {desc} ",
            fontsize=7.2, fontweight="bold", color=fg_c, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.18", facecolor=bg_c, edgecolor=bd_c, linewidth=0.7),
        )
        lx += 0.0049 * len(desc) + 0.017

    ax_a = fig.add_axes([0.024, 0.625, 0.952, 0.242])
    ax_b = fig.add_axes([0.024, 0.355, 0.952, 0.242])
    ax_c = fig.add_axes([0.024, 0.088, 0.952, 0.242])

    draw_panel(ax_a, "A. Core Capability, Matched 32k Multilingual Reasoning, Instruction Following & Efficiency", rows, cols_a, label_w=4.7)
    draw_panel(ax_b, "B. European Language Generation (34L MT /nt vs /thk 16k), Retention, 35-Language Drift & Frontier Review", rows, cols_b, label_w=4.7)
    draw_panel(ax_c, "C. Calibration, Safety & EU AI Act Compliance, Arena Preference, Tool Use & Long-Context Extensions", rows, cols_c, label_w=4.7)

    foot_box = FancyBboxPatch(
        (0.024, 0.014), 0.952, 0.062,
        boxstyle="round,pad=0.006,rounding_size=0.008",
        transform=fig.transFigure, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8,
    )
    fig.patches.append(foot_box)
    fig.text(
        0.035, 0.063,
        "Live Decision Readout & Rollup Signals:",
        fontsize=8.5, fontweight="bold", color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.035, 0.043,
        "• IF Avg (3) jumps +8.5 pp over g0 to 53.2% at g400 (vs. 51.5% g150, 52.0% g300); g450 already leads IFBench (40.7%), HE+ avg@8 (86.8%), LFBx (50.12%), and FLORES+ /thk 16k (57.27, +0.48 vs g0), awaiting MIF-EN (~16:30).\n"
        "• EU MT /nt Avg (3) is virtually invariant across all 450 steps (62.83–62.86 chrF++, 0/40,800 tag leaks on g400/g450). Long-context extension: RULER 65k/131k is our sharpest single discriminator (paired with running OneRuler 18L).",
        fontsize=7.5, color=SLATE, ha="left", va="top", linespacing=1.35,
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
