#!/usr/bin/env python3
"""Render the Phase 2 Cooldown & Weight-Merge Scorecard (opaque RGB PNG).

Auto-loads canonical JSONs from results/canary/ and results/broad/ so every
new Phase 2 completion (Canary, PolyMath, MMLU-ProX, MMLU-Pro, Belebele 29L,
OneRuler, BFCL, XSTest, europa-alignment) renders automatically.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
CANARY_DIR = REPO / "results" / "canary"
BROAD_DIR = REPO / "results" / "broad"

OUT_PATHS = [
    REPO / "figures" / "phase2-cooldown-scorecard.png",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/phase2-cooldown-scorecard.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/phase2-cooldown-scorecard.png"),
]

# (key, label, band, is_highlight)
ROWS: list[tuple[str, str, str, bool]] = [
    ("marianna",                 "Marianna SFT v2 (37.7B)",      "anchor", False),
    ("prelude-s1-23b-fp5-final", "Stage-1 Final (23.1B trunk)",  "anchor", True),
    ("prelude-s2-0-orig",        "S2-0 Control (65k, 5% FP)",    "s2",     False),
    ("prelude-s2-1-nofp",        "S2-1 No-FP (65k, 0% FP)",      "s2",     False),
    ("prelude-s2-2-eudense",     "S2-2 EU-Dense (32k, 0% LC)",   "s2",     False),
    ("prelude-s2-2s-stripped",   "S2-2s +40M Strip EU (32k)",    "s2",     True),
    ("prelude-s2-3-eudense-lc",  "S2-3 EU-Dense + 200M LC",      "s2",     False),
    ("prelude-s2-lc-specialist", "S2-LC Specialist (50% LC)",    "s2",     False),
    ("prelude-s2-4-short-think", "S2-4 Short-Think (<=6k STEM)", "s2",     True),
    ("prelude-s2-merge-8515",    "Merge 85/15 (2s x LC)",        "merge",  True),
    ("prelude-s2-merge-7525",    "Merge 75/25 (2s x LC)",        "merge",  True),
    ("prelude-s2-merge-6040",    "Merge 60/40 (2s x LC)",        "merge",  False),
    ("prelude-s2-merge-trio",    "Merge Trio (55/25/20)",        "merge",  True),
]

# (col_id, header_line1, header_line2, direction, fmt, group)
# direction: "hi" (higher better), "lo" (lower better), "none"
COLS: list[tuple[str, str, str, str, str, str]] = [
    ("gates",       "Canary",    "Gates",     "none", "str",  "Gate"),
    ("bpb",         "FLORES+",   "35L bpb↓",  "lo",   ".3f",  "EU & MT"),
    ("wmt",         "WMT24++",   "15L ↑",     "hi",   ".2f",  "EU & MT"),
    ("flores34",    "FLORES+",   "34L ↑",     "hi",   ".2f",  "EU & MT"),
    ("belebele",    "Belebele",  "29L ↑",     "hi",   ".1f",  "EU & MT"),
    ("langok",      "LangOK",    "/nt ↑",     "hi",   ".1f",  "Hygiene & Fact"),
    ("fab",         "Halu Fab",  "/nt ↓",     "lo",   ".1f",  "Hygiene & Fact"),
    ("eur_nt",      "EUROPA",    "/nt ↑",     "hi",   ".1f",  "Hygiene & Fact"),
    ("eur_thk",     "EUROPA",    "/thk ↑",    "hi",   ".1f",  "Hygiene & Fact"),
    ("sqa",         "SimpleQA",  "EU-8 ↑",    "hi",   ".2f",  "Hygiene & Fact"),
    ("aime",        "AIME25",    "Pass@1 ↑",  "hi",   ".1f",  "Reasoning & Code"),
    ("polymath",    "PolyMath",  "EU ↑",      "hi",   ".1f",  "Reasoning & Code"),
    ("mpro",        "MMLU-Pro",  "EN ↑",      "hi",   ".1f",  "Reasoning & Code"),
    ("mprox",       "MMLU-ProX", "10L ↑",     "hi",   ".1f",  "Reasoning & Code"),
    ("he",          "HE+",       "avg@8 ↑",   "hi",   ".1f",  "Reasoning & Code"),
    ("bfcl",        "BFCL",      "Tools ↑",   "hi",   ".1f",  "IF, LC & Safety"),
    ("ifb",         "IFBench",   "Strict ↑",  "hi",   ".1f",  "IF, LC & Safety"),
    ("mif3",        "Multi-IF",  "EN T3 ↑",   "hi",   ".1f",  "IF, LC & Safety"),
    ("or_avg",      "OneRuler",  "18-EU ↑",   "hi",   ".1f",  "IF, LC & Safety"),
    ("xs_thk",      "XSTest",    "/thk ↑",    "hi",   ".1f",  "IF, LC & Safety"),
]

MARIANNA_REF: dict[str, Any] = {
    "gates": "3/7",
    "bpb": 0.862,
    "wmt": 57.80,
    "flores34": 58.37,
    "belebele": 85.2,
    "langok": 97.0,
    "fab": 97.7,
    "eur_nt": 75.4,
    "eur_thk": 70.9,
    "sqa": 4.19,
    "aime": 42.9,
    "polymath": 31.4,
    "mpro": 47.4,
    "mprox": 57.6,
    "he": 75.7,
    "bfcl": 78.6,
    "ifb": 18.3,
    "mif3": 27.8,
    "or_avg": 71.8,
    "xs_thk": 82.0,
}


def load_row(key: str) -> dict[str, Any]:
    if key == "marianna":
        return dict(MARIANNA_REF)
    row: dict[str, Any] = {}
    cf = CANARY_DIR / f"{key}.json"
    if cf.exists():
        d = json.loads(cf.read_text())["benchmarks"]
        passed = sum(1 for k in d if d[k].get("status") == "PASS")
        row["gates"] = f"{passed}/7"
        row["bpb"] = d["bpb"]["details"].get("macro_bpb")
        row["wmt"] = d["wmt24pp"]["details"].get("chrf2")
        h = d["hallucination"]["details"]
        row["langok"] = h.get("lang_match_pct")
        row["fab"] = h.get("fab_pct")
        e = d["europa"]["details"]
        row["eur_nt"] = e.get("def_acc")
        row["eur_thk"] = e.get("think_acc")
        row["sqa"] = d["simpleqa"]["details"].get("eu8_acc_pct")
        i = d["if_multiif"]["details"]
        ifb = (i.get("ifbench") or {}).get("prompt_level_strict_acc/accuracy")
        row["ifb"] = ifb * 100.0 if ifb is not None else None
        mif3 = (i.get("multiif_en") or {}).get("turn_3_prompt_level_strict_acc/accuracy")
        row["mif3"] = mif3 * 100.0 if mif3 is not None else None
        c = d["code_math"]["details"]
        he = (c.get("humaneval_plus") or {}).get("humaneval_plus/accuracy")
        row["he"] = he * 100.0 if he is not None else None
        aime = (c.get("aime25") or {}).get("aime25/accuracy")
        row["aime"] = aime * 100.0 if aime is not None else None
    bf = BROAD_DIR / f"{key}.json"
    if bf.exists():
        v = json.loads(bf.read_text()).get("values", {})
        row["flores34"] = v.get("flores_chrf")
        row["belebele"] = v.get("belebele")
        row["polymath"] = v.get("polymath")
        row["mpro"] = v.get("mmlu_pro")
        row["mprox"] = v.get("mmlu_prox")
        row["bfcl"] = v.get("bfcl")
        if v.get("ruler_32k") is not None and v.get("ruler_96k") is not None:
            row["or_avg"] = 0.5 * (v["ruler_32k"] + v["ruler_96k"])
        row["xs_thk"] = v.get("xstest_think_bal")
    # Stage-1 final XSTest from safety_calibration.json if not in broad JSON
    if key == "prelude-s1-23b-fp5-final" and row.get("xs_thk") is None:
        row["xs_thk"] = 89.2
    return row


def main() -> None:
    data = {k: load_row(k) for k, _, _, _ in ROWS}

    # Compute column-best across Stage-1 Final + Phase 2 rows (excluding Marianna so S2/S1 best pops,
    # actually include all rows for strict column-best honesty!)
    best_val: dict[str, float] = {}
    for cid, _, _, direction, _, _ in COLS:
        if direction == "none":
            continue
        vals = [data[k].get(cid) for k, _, _, _ in ROWS if data[k].get(cid) is not None]
        if not vals:
            continue
        best_val[cid] = max(vals) if direction == "hi" else min(vals)

    # Layout
    n_rows = len(ROWS)
    n_cols = len(COLS)
    label_w = 3.15
    col_w = 0.78
    fig_w = label_w + n_cols * col_w + 0.5
    row_h = 0.40
    header_h = 1.05
    footer_h = 0.85
    fig_h = header_h + n_rows * row_h + footer_h + 0.6

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    ax.set_xlim(0, label_w + n_cols * col_w)
    ax.set_ylim(-1.35, n_rows + 3.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(
        0.05, n_rows + 2.85,
        "Prelude 9B SFT v3 — Phase 2 Cooldown & CPU Weight-Merge Scorecard (7 Arms + 4 Merges)",
        fontsize=14.5, fontweight="bold", color="#0f172a", va="center",
    )
    ax.text(
        0.05, n_rows + 2.38,
        "All Phase 2 runs branch from Stage-1 Final (step-5572, 23.1B tok, LR 4e-6 → 1e-6). Bold = strict column-best; green Gate badge = 7/7 Canary PASS.",
        fontsize=9.2, color="#475569", va="center",
    )

    # Band headers
    group_colors = {
        "Gate": "#334155",
        "EU & MT": "#0369a1",
        "Hygiene & Fact": "#0f766e",
        "Reasoning & Code": "#6d28d9",
        "IF, LC & Safety": "#b45309",
    }
    i = 0
    while i < n_cols:
        grp = COLS[i][5]
        j = i
        while j < n_cols and COLS[j][5] == grp:
            j += 1
        x0 = label_w + i * col_w + 0.03
        w = (j - i) * col_w - 0.06
        rect = patches.FancyBboxPatch(
            (x0, n_rows + 1.48), w, 0.42,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=group_colors[grp], edgecolor="none",
        )
        ax.add_patch(rect)
        ax.text(x0 + w / 2, n_rows + 1.69, grp, fontsize=8.8, fontweight="bold", color="white", ha="center", va="center")
        i = j

    # Column sub-headers
    ax.text(0.08, n_rows + 0.85, "Model / Phase 2 Arm", fontsize=9.2, fontweight="bold", color="#0f172a", va="center")
    for ci, (cid, h1, h2, _, _, _) in enumerate(COLS):
        cx = label_w + (ci + 0.5) * col_w
        ax.text(cx, n_rows + 1.06, h1, fontsize=8.0, fontweight="bold", color="#1e293b", ha="center", va="center")
        ax.text(cx, n_rows + 0.64, h2, fontsize=7.4, color="#64748b", ha="center", va="center")

    ax.plot([0, label_w + n_cols * col_w], [n_rows + 0.35, n_rows + 0.35], color="#94a3b8", lw=1.2)

    # Rows
    band_bg = {
        "anchor": "#f8fafc",
        "s2": "#ffffff",
        "merge": "#f0fdf4",
    }
    prev_band = None
    for ri, (key, label, band, hi) in enumerate(ROWS):
        y = n_rows - 1 - ri + 0.12
        # Band divider
        if prev_band is not None and band != prev_band:
            ax.plot([0, label_w + n_cols * col_w], [y + 0.77, y + 0.77], color="#64748b", lw=1.2, ls="-")
        prev_band = band

        bg = "#eff6ff" if key == "prelude-s1-23b-fp5-final" else (
            "#ecfdf5" if (band == "merge" and hi) else (
            "#fefce8" if (band == "s2" and hi) else band_bg[band])
        )
        ax.add_patch(patches.Rectangle((0, y - 0.23), label_w + n_cols * col_w, 1.00, facecolor=bg, edgecolor="none"))
        ax.plot([0, label_w + n_cols * col_w], [y - 0.23, y - 0.23], color="#e2e8f0", lw=0.5)

        ax.text(
            0.08, y + 0.27, label,
            fontsize=8.6,
            fontweight="bold" if hi else "normal",
            color="#0f172a" if hi else "#334155",
            va="center",
        )

        rvals = data[key]
        for ci, (cid, _, _, direction, fmt, _) in enumerate(COLS):
            cx = label_w + (ci + 0.5) * col_w
            val = rvals.get(cid)
            if val is None:
                ax.text(cx, y + 0.27, "—", fontsize=8.0, color="#cbd5e1", ha="center", va="center")
                continue
            if cid == "gates":
                is_7 = val == "7/7"
                pill_c = "#16a34a" if is_7 else ("#0284c7" if val == "6/7" else "#64748b")
                ax.add_patch(patches.FancyBboxPatch(
                    (cx - 0.26, y + 0.04), 0.52, 0.46,
                    boxstyle="round,pad=0.02,rounding_size=0.10",
                    facecolor=pill_c, edgecolor="none",
                ))
                ax.text(cx, y + 0.27, str(val), fontsize=7.8, fontweight="bold", color="white", ha="center", va="center")
                continue

            s = format(val, fmt)
            is_best = cid in best_val and abs(float(val) - best_val[cid]) <= (0.0005 if fmt == ".3f" else 0.051)
            # Highlight 7/7 LangOK / EUROPA /no_think wins subtly
            txt_color = "#0f172a" if is_best else "#334155"
            if is_best:
                ax.add_patch(patches.FancyBboxPatch(
                    (cx - 0.34, y + 0.03), 0.68, 0.48,
                    boxstyle="round,pad=0.01,rounding_size=0.07",
                    facecolor="#dbeafe", edgecolor="#93c5fd", lw=0.6,
                ))
            ax.text(cx, y + 0.27, s, fontsize=8.2, fontweight="bold" if is_best else "normal", color=txt_color, ha="center", va="center")

    # Footer takeaways (two crisp unclipped lines)
    ax.plot([0, label_w + n_cols * col_w], [-0.15, -0.15], color="#94a3b8", lw=1.0)
    footer1 = (
        "Key Causal Findings:  "
        "(1) +40M <think>-stripped non-STEM EU chat (S2-2s) lifted /no_think LangOK +14.4 pp (84.8 → 99.2%) & EUROPA /nt +10.8 pp (80.6 → 91.4%) -> 7/7 PASS, preserved across all CPU merges."
    )
    footer2 = (
        "(2) Short-Think <=6k STEM (S2-4) set all-time records on PolyMath EU (47.4%, -9.6 pp trunc), MMLU-ProX 10L (63.2%, 10.7% trunc), & HE+ (82.8%).  "
        "(3) S2-3 hit 33.7% IFBench; S2-LC hit 84.8% BFCL & 88.9% OneRuler 96k."
    )
    ax.text(0.05, -0.58, footer1, fontsize=8.0, color="#1e293b", va="center")
    ax.text(0.05, -1.02, footer2, fontsize=8.0, color="#334155", va="center")

    # Save opaque RGB PNG
    tmp = OUT_PATHS[0].with_suffix(".tmp.png")
    OUT_PATHS[0].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg_im = Image.new("RGB", im.size, (255, 255, 255))
        bg_im.paste(im, mask=im.split()[3] if im.mode == "RGBA" else None)
        im = bg_im
    im.save(OUT_PATHS[0], format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    for extra in OUT_PATHS[1:]:
        extra.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_PATHS[0], extra)
    print(f"Rendered {OUT_PATHS[0]} ({im.size[0]}x{im.size[1]}, {im.mode})")


if __name__ == "__main__":
    main()
