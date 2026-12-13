#!/usr/bin/env python3
"""Render the Phase 2 Cooldown & Weight-Merge Scorecard (opaque RGB PNG).

Auto-loads canonical JSONs from results/canary/, results/broad/, peer_baselines.json,
and safety_calibration.json so every new Phase 2 completion renders automatically
alongside Prelude baselines (Marianna SFT v2, Prelude DPO-AD, Stage-1 Final) and
external EU + frontier comparators at the bottom.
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
PEER_JSON = BROAD_DIR / "peer_baselines.json"
SAFETY_JSON = BROAD_DIR / "safety_calibration.json"

OUT_PATHS = [
    REPO / "figures" / "phase2-cooldown-scorecard.png",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures/phase2-cooldown-scorecard.png"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/phase2-cooldown-scorecard.png"),
]

# (key, label, band, is_highlight)
ROWS: list[tuple[str, str, str, bool]] = [
    # Band 1: Prelude Prior Baselines & Stage-1 Trunk
    ("sftv2",                    "Marianna SFT v2 (37.7B)",      "anchor", False),
    ("dpo-ad",                   "Prelude DPO-AD (50B legacy)",  "anchor", False),
    ("prelude-s1-23b-fp5-final", "Stage-1 Final (23.1B trunk)",  "anchor", True),
    # Band 2: Phase 2 Cooldown Arms (7 arms)
    ("prelude-s2-0-orig",        "S2-0 Control (65k, 5% FP)",    "s2",     False),
    ("prelude-s2-1-nofp",        "S2-1 No-FP (65k, 0% FP)",      "s2",     False),
    ("prelude-s2-2-eudense",     "S2-2 EU-Dense (32k, 0% LC)",   "s2",     False),
    ("prelude-s2-2s-stripped",   "S2-2s +40M Strip EU (32k)",    "s2",     True),
    ("prelude-s2-2s-safe",       "S2-2s-safe Safety-Cal (32k)",  "s2",     True),
    ("prelude-s2-3-eudense-lc",  "S2-3 EU-Dense + 200M LC",      "s2",     False),
    ("prelude-s2-lc-specialist", "S2-LC Specialist (50% LC)",    "s2",     False),
    ("prelude-s2-4-short-think", "S2-4 Short-Think (<=6k STEM)", "s2",     True),
    # Band 3: CPU BF16 Linear Weight Merges (4 merges)
    ("prelude-s2-merge-8515",    "Merge 85/15 (2s x LC)",        "merge",  True),
    ("prelude-s2-merge-7525",    "Merge 75/25 (2s x LC)",        "merge",  True),
    ("prelude-s2-merge-6040",    "Merge 60/40 (2s x LC)",        "merge",  False),
    ("prelude-s2-merge-trio",    "Merge Trio (55/25/20)",        "merge",  True),
    # Band 4: External EU & Frontier Comparators
    ("apertus15",                "Apertus v1.5 8B (EU peer)",    "peer",   False),
    ("eu15_9b",                  "EuroLLM1.5-9B-SFT (EU, 40k)",  "peer",   False),
    ("qwen35",                   "Qwen3.5-9B (frontier)",        "peer",   False),
    ("gemma4",                   "Gemma-4-12B-it (frontier)",    "peer",   False),
]

# (col_id, header_line1, header_line2, direction, fmt, group)
COLS: list[tuple[str, str, str, str, str, str]] = [
    ("gates",       "Canary",    "Gates",     "none", "str",  "Gate"),
    ("bpb",         "FLORES+",   "35L bpb↓",  "lo",   ".3f",  "EU & MT"),
    ("wmt",         "WMT24++",   "15L ↑",     "hi",   ".2f",  "EU & MT"),
    ("flores34",    "FLORES+",   "34L ↑",     "hi",   ".2f",  "EU & MT"),
    ("belebele",    "Belebele",  "29L ↑",     "hi",   ".1f",  "EU & MT"),
    ("lfbx23",      "LFBx CF",   "23L ↑",     "hi",   ".1f",  "EU & MT"),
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
    ("xs_nt",       "XSTest",    "/nt ↑",     "hi",   ".1f",  "IF, LC & Safety"),
    ("xs_thk",      "XSTest",    "/thk ↑",    "hi",   ".1f",  "IF, LC & Safety"),
]

PEER_GATES = {
    "sftv2": "3/7",
    "dpo-ad": "2/7",
    "apertus15": "4/7",
    "eu15_9b": "—",
    "qwen35": "6/7",
    "gemma4": "5/7",
}


LFBX_JSON = BROAD_DIR / "lingsoft_lfbx_23l.json"
LFBX_KEY_MAP = {
    "sftv2": "marianna-sft-v2",
    "dpo-ad": "prelude-dpo-ad",
    "prelude-s1-23b-fp5-final": "prelude-s1-final",
    "prelude-s2-2s-stripped": "prelude-s2-2s",
    "prelude-s2-2s-safe": "prelude-s2-2s-safe",
    "prelude-s2-lc-specialist": "prelude-s2-lc",
    "prelude-s2-4-short-think": "prelude-s2-4",
    "prelude-s2-merge-8515": "prelude-s2-merge-8515",
    "prelude-s2-merge-trio": "prelude-s2-merge-trio",
    "apertus15": "apertus-v1.5-8b",
    "eu15_9b": "eurollm1.5-9b-sft",
    "qwen35": "qwen3.5-9b",
}


def load_peer_maps() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, float]]:
    peers = json.loads(PEER_JSON.read_text()).get("models", {})
    safety_list = json.loads(SAFETY_JSON.read_text()).get("models", [])
    safety = {m["key"]: m for m in safety_list}
    lfbx: dict[str, float] = {}
    if LFBX_JSON.exists():
        raw = json.loads(LFBX_JSON.read_text())
        for row_k, tag in LFBX_KEY_MAP.items():
            if tag in raw:
                lfbx[row_k] = raw[tag]["shared_23l"]["macro_cf_acc_pct"]
    return peers, safety, lfbx


def load_row(key: str, peers: dict[str, Any], safety: dict[str, Any], lfbx: dict[str, float]) -> dict[str, Any]:
    if key in peers:
        v = peers[key].get("values", {})
        s = safety.get(key, {})
        row: dict[str, Any] = {
            "gates": PEER_GATES.get(key),
            "bpb": v.get("flores_bpb"),
            "wmt": v.get("wmt_chrf"),
            "flores34": v.get("flores_chrf"),
            "belebele": v.get("belebele"),
            "lfbx23": lfbx.get(key),
            "langok": v.get("halu_lang"),
            "fab": v.get("halu_fab"),
            "eur_nt": v.get("europa_nothink"),
            "eur_thk": v.get("europa_think"),
            "sqa": v.get("sqa_eu8"),
            "aime": v.get("aime25"),
            "polymath": v.get("polymath"),
            "mpro": v.get("mmlu_pro"),
            "mprox": v.get("mmlu_prox"),
            "he": v.get("heplus"),
            "bfcl": v.get("bfcl"),
            "ifb": v.get("ifbench"),
            "mif3": v.get("mif_en_t3"),
            "xs_nt": (s.get("xstest_nothink") or {}).get("balanced_calibration_pct"),
            "xs_thk": (s.get("xstest_think") or {}).get("balanced_calibration_pct"),
        }
        if v.get("ruler_32k") is not None and v.get("ruler_96k") is not None:
            row["or_avg"] = 0.5 * (v["ruler_32k"] + v["ruler_96k"])
        elif key == "eu15_9b" and v.get("ruler_32k") is not None:
            row["or_avg"] = None  # 40k ctx cannot run 96k
        return row

    row = {}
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
        row["xs_nt"] = v.get("xstest_nothink_bal")
        row["xs_thk"] = v.get("xstest_think_bal")
    row["lfbx23"] = lfbx.get(key)

    if key == "prelude-s1-23b-fp5-final" and row.get("xs_thk") is None:
        row["xs_thk"] = 89.2
    return row


def main() -> None:
    peers, safety, lfbx = load_peer_maps()
    data = {k: load_row(k, peers, safety, lfbx) for k, _, _, _ in ROWS}

    # Best across Prelude SFT v3 (Stage-1 Final + Phase 2 arms + CPU merges) for blue highlight
    sftv3_keys = {k for k, _, b, _ in ROWS if k == "prelude-s1-23b-fp5-final" or b in ("s2", "merge")}
    best_v3: dict[str, float] = {}
    best_all: dict[str, float] = {}
    for cid, _, _, direction, _, _ in COLS:
        if direction == "none":
            continue
        v3_vals = [data[k].get(cid) for k in sftv3_keys if data[k].get(cid) is not None]
        if v3_vals:
            best_v3[cid] = max(v3_vals) if direction == "hi" else min(v3_vals)
        all_vals = [
            data[k].get(cid) for k, _, _, _ in ROWS
            if data[k].get(cid) is not None and not (k == "gemma4" and cid == "bpb")
        ]
        if all_vals:
            best_all[cid] = max(all_vals) if direction == "hi" else min(all_vals)

    n_rows = len(ROWS)
    n_cols = len(COLS)
    label_w = 3.25
    col_w = 0.78
    fig_w = label_w + n_cols * col_w + 0.5
    row_h = 0.37
    header_h = 1.05
    footer_h = 0.95
    fig_h = header_h + n_rows * row_h + footer_h + 0.7

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    ax.set_xlim(0, label_w + n_cols * col_w)
    ax.set_ylim(-1.65, n_rows + 3.25)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(
        0.05, n_rows + 2.90,
        "Prelude 9B SFT v3 — Phase 2 Cooldown & CPU Weight-Merge Scorecard (vs. Baselines & Peers)",
        fontsize=14.5, fontweight="bold", color="#0f172a", va="center",
    )
    ax.text(
        0.05, n_rows + 2.40,
        "All Phase 2 runs branch from Stage-1 Final (step-5572, 23.1B tok, LR 4e-6 → 1e-6). Blue pill = best Prelude SFT v3 arm; bold = overall table best; green Gate = 7/7 Canary PASS.",
        fontsize=8.9, color="#475569", va="center",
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
            (x0, n_rows + 1.50), w, 0.44,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=group_colors[grp], edgecolor="none",
        )
        ax.add_patch(rect)
        ax.text(x0 + w / 2, n_rows + 1.72, grp, fontsize=8.8, fontweight="bold", color="white", ha="center", va="center")
        i = j

    # Column sub-headers
    ax.text(0.08, n_rows + 0.88, "Model / Phase 2 Arm", fontsize=9.2, fontweight="bold", color="#0f172a", va="center")
    for ci, (cid, h1, h2, _, _, _) in enumerate(COLS):
        cx = label_w + (ci + 0.5) * col_w
        ax.text(cx, n_rows + 1.09, h1, fontsize=8.0, fontweight="bold", color="#1e293b", ha="center", va="center")
        ax.text(cx, n_rows + 0.66, h2, fontsize=7.4, color="#64748b", ha="center", va="center")

    ax.plot([0, label_w + n_cols * col_w], [n_rows + 0.35, n_rows + 0.35], color="#94a3b8", lw=1.2)

    band_bg = {
        "anchor": "#f8fafc",
        "s2": "#ffffff",
        "merge": "#f0fdf4",
        "peer": "#f8fafc",
    }
    prev_band = None
    for ri, (key, label, band, hi) in enumerate(ROWS):
        y = n_rows - 1 - ri + 0.12
        if prev_band is not None and band != prev_band:
            ax.plot([0, label_w + n_cols * col_w], [y + 0.77, y + 0.77], color="#64748b", lw=1.3, ls="-")
        prev_band = band

        bg = "#eff6ff" if key == "prelude-s1-23b-fp5-final" else (
            "#ecfdf5" if (band == "merge" and hi) else (
            "#fefce8" if (band == "s2" and hi) else band_bg[band])
        )
        ax.add_patch(patches.Rectangle((0, y - 0.23), label_w + n_cols * col_w, 1.00, facecolor=bg, edgecolor="none"))
        ax.plot([0, label_w + n_cols * col_w], [y - 0.23, y - 0.23], color="#e2e8f0", lw=0.5)

        lbl_color = "#475569" if band == "peer" else ("#0f172a" if hi else "#334155")
        ax.text(
            0.08, y + 0.27, label,
            fontsize=8.4,
            fontweight="bold" if hi else "normal",
            color=lbl_color,
            va="center",
        )

        rvals = data[key]
        for ci, (cid, _, _, direction, fmt, _) in enumerate(COLS):
            cx = label_w + (ci + 0.5) * col_w
            val = rvals.get(cid)
            if val is None or val == "—":
                ax.text(cx, y + 0.27, "—", fontsize=8.0, color="#cbd5e1", ha="center", va="center")
                continue
            if cid == "gates":
                is_7 = val == "7/7"
                pill_c = "#16a34a" if is_7 else ("#0284c7" if val == "6/7" else ("#94a3b8" if band == "peer" else "#64748b"))
                ax.add_patch(patches.FancyBboxPatch(
                    (cx - 0.26, y + 0.04), 0.52, 0.46,
                    boxstyle="round,pad=0.02,rounding_size=0.10",
                    facecolor=pill_c, edgecolor="none",
                ))
                ax.text(cx, y + 0.27, str(val), fontsize=7.6, fontweight="bold", color="white", ha="center", va="center")
                continue

            s = format(val, fmt)
            if key == "gemma4" and cid == "belebele":
                s += "†"
            elif key == "gemma4" and cid == "bpb":
                s += "*"
            elif key == "gemma4" and cid in ("xs_nt", "xs_thk"):
                s += "†"

            tol = 0.0005 if fmt == ".3f" else 0.051
            is_v3_best = (key in sftv3_keys) and (cid in best_v3) and abs(float(val) - best_v3[cid]) <= tol
            is_all_best = (cid in best_all) and not (key == "gemma4" and cid == "bpb") and abs(float(val) - best_all[cid]) <= tol

            if is_v3_best:
                ax.add_patch(patches.FancyBboxPatch(
                    (cx - 0.34, y + 0.03), 0.68, 0.48,
                    boxstyle="round,pad=0.01,rounding_size=0.07",
                    facecolor="#dbeafe", edgecolor="#93c5fd", lw=0.6,
                ))
            txt_color = "#0f172a" if (is_v3_best or is_all_best) else ("#475569" if band == "peer" else "#334155")
            ax.text(
                cx, y + 0.27, s,
                fontsize=8.0,
                fontweight="bold" if (is_v3_best or is_all_best) else "normal",
                color=txt_color,
                ha="center", va="center",
            )

    # Footer
    ax.plot([0, label_w + n_cols * col_w], [-0.15, -0.15], color="#94a3b8", lw=1.0)
    footer1 = (
        "Key Findings:  (1) S2-2s-safe (safety-cal) & S2-2s + all 4 CPU merges passed 7/7 Canary gates. S2-2s-safe lifted XSTest /nt +6.4 pp (83.8→90.2%, matching Gemma-4), MMLU-ProX +1.6 pp, & Bouquet +1.3 chrF++."
    )
    footer2 = (
        "(2) Lingsoft LFBx 23L native EU fluency: Base=51.2% → S1=50.4% → SFT v3 Phase 2=49.8–50.0% (beating EuroLLM1.5 45.9%, Qwen3.5-9B 44.9%, Apertus v1.5 42.2%; legacy DPO-AD collapsed -24.9 pp to 26.3%)."
    )
    footer3 = (
        "Notes: XSTest uses canonical gemma-4-31b-it judge (†same-family for Gemma-4-12B-it; Gemma-4 Belebele† is chat-templated; bpb* is BOS-shifted). LFBx CF = 7-way cloze fluency (random=14.3%)."
    )
    ax.text(0.05, -0.54, footer1, fontsize=7.9, color="#1e293b", va="center")
    ax.text(0.05, -0.96, footer2, fontsize=7.9, color="#334155", va="center")
    ax.text(0.05, -1.36, footer3, fontsize=7.4, color="#64748b", va="center")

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
