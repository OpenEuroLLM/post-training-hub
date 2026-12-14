#!/usr/bin/env python3
"""Render 6-panel Reasoning Outcomes & Truncation Diagnostics figure + CSV.

Shows exact outcome decomposition (Correct | Finished-Wrong | Format Miss | Truncated)
and mean completion tokens across key /think benchmarks for the active Prelude 9B v3
lineage (strictly zero post-step_150 cancelled Run 1 numbers) and comparators.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HUB = Path(__file__).resolve().parents[2]
SCRATCH = Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/scratch")
TW_JSON = SCRATCH / "trunc_diagnostics_tw.json"
OUT_PNG = HUB / "figures/prelude-9b-v3-truncation-diagnostics.png"
ARTIFACT_PNG = Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae/final-release-truncation-diagnostics.png")
OUT_CSV = HUB / "results/prelude_9b_v3_truncation_diagnostics.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Canonical display order (active lineage top, then legacy, then external peers)
MODELS = [
    ("rl_act",    "v3 RLVR Active (g150–g380)", True),
    ("trio_safe", "v3 S2-Merge-Trio-Safe",      True),
    ("s1_final",  "v3 Stage-1 Final (23B)",     True),
    ("sftv2",     "Marianna SFT v2 (legacy)",   False),
    ("dpo_ad",    "Prelude DPO-AD (legacy)",    False),
    ("apertus15", "Apertus v1.5 8B",            False),
    ("eu15_9b",   "EuroLLM-1.5-9B-SFT",         False),
    ("qwen35",    "Qwen3.5-9B",                 False),
    ("gemma4",    "Gemma-4-12B-it",             False),
]

TW_KEY_MAP = {
    "s1_final":  ["prelude-s1-23b-fp5-final_think"],
    "trio_safe": ["prelude-s2-merge-trio-safe_think"],
    "rl_act":    ["prelude-rl-trio-32k-run2-s50_think", "prelude-rl-trio-32k-step150_think"],
    "sftv2":     ["marianna-sft-v2_think"],
    "dpo_ad":    ["prelude-dpo-ad_think"],
    "apertus15": ["apertus-v1.5-8b_think"],
    "eu15_9b":   ["eurollm1.5-9b-sft_think"],
    "qwen35":    ["qwen35-9b_think"],
    "gemma4":    ["gemma4-12b-it_think"],
}

# Verified 198-sample GPQA-Diamond (.eval zstd archive) audits (32k cap)
GPQA_AUDITS = {
    "s1_final":  {"score": 35.86, "trunc": 27.8, "loop": 27.3, "fmt_miss": 9.1, "avg_tok": 14263, "max_tokens": 32768, "n": 198},
    "trio_safe": {"score": 40.40, "trunc": 20.2, "loop": 20.2, "fmt_miss": 5.1, "avg_tok": 12189, "max_tokens": 32768, "n": 198},
    "rl_act":    {"score": 45.96, "trunc": 16.7, "loop": 16.7, "fmt_miss": 0.0, "avg_tok": 9293,  "max_tokens": 32768, "n": 198},
}

# Verified Stage-1 Final MMLU-Pro n=2000 (archived prior to full 12k rerun)
S1_MMLU_PRO_FALLBACK = {"score": 50.35, "trunc": 17.35, "extracted": 82.60, "avg_tok": 4934.0, "max_tokens": 16384, "n": 2000}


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


def pick_entry(suite_dict: dict, mkey: str) -> dict | None:
    for tk in TW_KEY_MAP[mkey]:
        if tk in suite_dict:
            return suite_dict[tk]
    return None


def main() -> None:
    tw = json.loads(TW_JSON.read_text())

    # Build unified records for CSV and plotting
    csv_rows: list[dict] = []
    # per_suite[suite][mkey] = {score, trunc, fmt_miss, wrong_fin, avg_tok, max_tokens, n}
    per_suite: dict[str, dict[str, dict]] = {
        "gpqa_diamond": {},
        "mmlu_pro": {},
        "mmlu_prox_lite": {},
        "polymath_eu": {},
        "flores_thk": {},
        "bouquet_para_thk": {},
        "wmt24pp_thk": {},
    }

    for mkey, mlabel, _ in MODELS:
        # 1) GPQA-Diamond (32k)
        if mkey in GPQA_AUDITS:
            g = GPQA_AUDITS[mkey]
            wrong_fin = max(0.0, 100.0 - g["score"] - g["trunc"] - g["fmt_miss"])
            rec = {**g, "wrong_fin": wrong_fin}
            per_suite["gpqa_diamond"][mkey] = rec
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "gpqa_diamond_32k", "score": round(g["score"], 2), "max_tokens": g["max_tokens"], "n": g["n"], "trunc_pct": g["trunc"], "loop_pct": g["loop"], "format_miss_pct": g["fmt_miss"], "avg_tokens": g["avg_tok"]})

        # 2) MMLU-Pro (16k)
        e = pick_entry(tw.get("mmlu_pro", {}), mkey)
        if e is not None:
            sc = float(e["metrics"]["macro_accuracy_pct"])
            ext = float(e["metrics"].get("extracted_pct", 100.0 - e["telemetry"]["truncated_rate_pct"]))
            tr = float(e["telemetry"]["truncated_rate_pct"])
            unext_nt = max(0.0, (100.0 - ext) - tr)
            wrong_fin = max(0.0, 100.0 - sc - tr - unext_nt)
            avg_t = float(e["telemetry"]["avg_completion_tokens"])
            n = int(e["telemetry"]["n"])
            mt = int(e["config"].get("max_tokens", 16384))
            per_suite["mmlu_pro"][mkey] = {"score": sc, "trunc": tr, "fmt_miss": unext_nt, "wrong_fin": wrong_fin, "avg_tok": avg_t, "max_tokens": mt, "n": n}
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "mmlu_pro_16k", "score": round(sc, 2), "max_tokens": mt, "n": n, "trunc_pct": round(tr, 2), "loop_pct": "", "format_miss_pct": round(unext_nt, 2), "avg_tokens": round(avg_t, 1)})
        elif mkey == "s1_final":
            f = S1_MMLU_PRO_FALLBACK
            unext_nt = max(0.0, (100.0 - f["extracted"]) - f["trunc"])
            wrong_fin = max(0.0, 100.0 - f["score"] - f["trunc"] - unext_nt)
            per_suite["mmlu_pro"][mkey] = {"score": f["score"], "trunc": f["trunc"], "fmt_miss": unext_nt, "wrong_fin": wrong_fin, "avg_tok": f["avg_tok"], "max_tokens": f["max_tokens"], "n": f["n"]}
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "mmlu_pro_16k", "score": round(f["score"], 2), "max_tokens": f["max_tokens"], "n": f["n"], "trunc_pct": round(f["trunc"], 2), "loop_pct": "", "format_miss_pct": round(unext_nt, 2), "avg_tokens": round(f["avg_tok"], 1)})

        # 3) MMLU-ProX Lite (10 EU langs, 16k)
        e = pick_entry(tw.get("mmlu_prox_lite", {}), mkey)
        if e is not None:
            sc = float(e["metrics"]["macro_accuracy_pct"])
            ext = float(e["metrics"].get("extracted_pct", 100.0 - e["telemetry"]["truncated_rate_pct"]))
            tr = float(e["telemetry"]["truncated_rate_pct"])
            unext_nt = max(0.0, (100.0 - ext) - tr)
            wrong_fin = max(0.0, 100.0 - sc - tr - unext_nt)
            avg_t = float(e["telemetry"]["avg_completion_tokens"])
            n = int(e["telemetry"]["n"])
            mt = int(e["config"].get("max_tokens", 16384))
            per_suite["mmlu_prox_lite"][mkey] = {"score": sc, "trunc": tr, "fmt_miss": unext_nt, "wrong_fin": wrong_fin, "avg_tok": avg_t, "max_tokens": mt, "n": n}
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "mmlu_prox_10eu_16k", "score": round(sc, 2), "max_tokens": mt, "n": n, "trunc_pct": round(tr, 2), "loop_pct": "", "format_miss_pct": round(unext_nt, 2), "avg_tokens": round(avg_t, 1)})

        # 4) PolyMath EU (6 EU langs, 16k)
        e = pick_entry(tw.get("polymath_eu", {}), mkey)
        if e is not None:
            sc = float(e["metrics"]["eu_macro_accuracy_pct"])
            tr = float(e["telemetry"]["truncated_rate_pct"])
            emp = float(e["telemetry"].get("empty_answer_rate_pct", 0.0))
            unext_nt = max(0.0, emp - tr)
            wrong_fin = max(0.0, 100.0 - sc - tr - unext_nt)
            avg_t = float(e["telemetry"]["avg_completion_tokens"])
            n = int(e["telemetry"]["n"])
            mt = int(e["config"].get("max_tokens", 16384))
            per_suite["polymath_eu"][mkey] = {"score": sc, "trunc": tr, "fmt_miss": unext_nt, "wrong_fin": wrong_fin, "avg_tok": avg_t, "max_tokens": mt, "n": n}
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "polymath_eu_16k", "score": round(sc, 2), "max_tokens": mt, "n": n, "trunc_pct": round(tr, 2), "loop_pct": "", "format_miss_pct": round(unext_nt, 2), "avg_tokens": round(avg_t, 1)})

        # 5a) FLORES+ /think (4k)
        e = pick_entry(tw.get("flores_plus_eu", {}), mkey)
        if e is not None:
            sc = float(e["metrics"]["eu_avg_chrfpp"])
            tr = float(e["telemetry"]["truncated_rate_pct"])
            emp = float(e["telemetry"].get("empty_answer_rate_pct", 0.0))
            avg_t = float(e["telemetry"]["avg_completion_tokens"])
            n = int(e["telemetry"]["n"])
            mt = int(e["config"].get("max_tokens", 4096))
            per_suite["flores_thk"][mkey] = {"score": sc, "trunc": tr, "empty": emp, "avg_tok": avg_t, "max_tokens": mt, "n": n}
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "flores_thk_4k", "score": round(sc, 2), "max_tokens": mt, "n": n, "trunc_pct": round(tr, 2), "loop_pct": "", "format_miss_pct": round(max(0.0, emp - tr), 2), "avg_tokens": round(avg_t, 1)})

        # 5b) Bouquet Para /think (4k)
        e = pick_entry(tw.get("bouquet_eu_para", {}), mkey)
        if e is not None:
            sc = float(e["metrics"]["eu_avg_chrfpp"])
            tr = float(e["telemetry"]["truncated_rate_pct"])
            emp = float(e["telemetry"].get("empty_answer_rate_pct", 0.0))
            avg_t = float(e["telemetry"]["avg_completion_tokens"])
            n = int(e["telemetry"]["n"])
            mt = int(e["config"].get("max_tokens", 4096))
            per_suite["bouquet_para_thk"][mkey] = {"score": sc, "trunc": tr, "empty": emp, "avg_tok": avg_t, "max_tokens": mt, "n": n}
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "bouquet_para_thk_4k", "score": round(sc, 2), "max_tokens": mt, "n": n, "trunc_pct": round(tr, 2), "loop_pct": "", "format_miss_pct": round(max(0.0, emp - tr), 2), "avg_tokens": round(avg_t, 1)})

        # 6) WMT24++ /think (4k)
        e = pick_entry(tw.get("wmt24pp_eu", {}), mkey)
        if e is not None:
            sc = float(e["metrics"]["eu_avg_chrfpp"])
            tr = float(e["telemetry"]["truncated_rate_pct"])
            emp = float(e["telemetry"].get("empty_answer_rate_pct", 0.0))
            avg_t = float(e["telemetry"]["avg_completion_tokens"])
            n = int(e["telemetry"]["n"])
            mt = int(e["config"].get("max_tokens", 4096))
            per_suite["wmt24pp_thk"][mkey] = {"score": sc, "trunc": tr, "empty": emp, "avg_tok": avg_t, "max_tokens": mt, "n": n}
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "wmt24pp_thk_4k", "score": round(sc, 2), "max_tokens": mt, "n": n, "trunc_pct": round(tr, 2), "loop_pct": "", "format_miss_pct": round(max(0.0, emp - tr), 2), "avg_tokens": round(avg_t, 1)})

    # Compute Reasoning Truncation Rollup (mean trunc% across MMLU-Pro + MMLU-ProX + PolyMath EU — shared 16k suites!)
    rollup: list[tuple[str, str, bool, float, float, int]] = []
    for mkey, mlabel, is_v3 in MODELS:
        trs = []
        toks = []
        for sname in ("mmlu_pro", "mmlu_prox_lite", "polymath_eu"):
            if mkey in per_suite[sname]:
                trs.append(per_suite[sname][mkey]["trunc"])
                toks.append(per_suite[sname][mkey]["avg_tok"])
        if trs:
            r_tr = sum(trs) / len(trs)
            r_tk = sum(toks) / len(toks)
            rollup.append((mkey, mlabel, is_v3, r_tr, r_tk, len(trs)))
            csv_rows.append({"model_key": mkey, "model_label": mlabel, "benchmark": "ROLLUP_reasoning_16k_mean", "score": "", "max_tokens": 16384, "n": len(trs), "trunc_pct": round(r_tr, 2), "loop_pct": "", "format_miss_pct": "", "avg_tokens": round(r_tk, 1)})

    # Flag any sub-32k benchmark with >= 5.0% truncation as needing a 32k rerun
    for row in csv_rows:
        mt = row["max_tokens"]
        tr = row["trunc_pct"]
        bm = row["benchmark"]
        if bm.startswith("ROLLUP_"):
            row["needs_32k_rerun"] = ""
        elif isinstance(mt, int) and mt < 32768 and isinstance(tr, (int, float)) and tr >= 5.0:
            row["needs_32k_rerun"] = "YES_HIGH" if tr >= 15.0 else "YES"
        else:
            row["needs_32k_rerun"] = "no"

    # Write CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model_key", "model_label", "benchmark", "score", "max_tokens", "n", "trunc_pct", "loop_pct", "format_miss_pct", "avg_tokens", "needs_32k_rerun"])
        w.writeheader()
        w.writerows(csv_rows)
    flagged = [r for r in csv_rows if r["needs_32k_rerun"].startswith("YES")]
    print(f"Wrote truncation CSV: {OUT_CSV} ({len(csv_rows)} rows, {len(flagged)} flagged for >=32k rerun)")

    # --- Plot 6-panel figure (2 rows x 3 cols) ---
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.6))
    axA, axB, axC, axD, axE, axF = axes.flat

    C_CORR = "#15803D"   # deep green: correct
    C_WRNG = "#CBD5E1"   # cool slate: finished, wrong
    C_FMT  = "#F59E0B"   # amber: finished, format miss / unextracted
    C_TRNC = "#DC2626"   # crimson: truncated at max_tokens

    def plot_stacked(ax, suite_key: str, title: str, show_legend: bool = False):
        items = [(mkey, mlabel, is_v3, per_suite[suite_key][mkey]) for mkey, mlabel, is_v3 in MODELS if mkey in per_suite[suite_key]]
        ys = np.arange(len(items))
        h = 0.64
        for idx, (mkey, mlabel, is_v3, rec) in enumerate(items):
            c = rec["score"]
            w = rec["wrong_fin"]
            fm = rec["fmt_miss"]
            tr = rec["trunc"]
            ax.barh(idx, c, height=h, color=C_CORR, edgecolor="white", linewidth=0.5, label="Correct" if (show_legend and idx == 0) else None)
            ax.barh(idx, w, left=c, height=h, color=C_WRNG, edgecolor="white", linewidth=0.5, label="Finished, Wrong" if (show_legend and idx == 0) else None)
            ax.barh(idx, fm, left=c + w, height=h, color=C_FMT, edgecolor="white", linewidth=0.5, label="Format Miss / Empty" if (show_legend and idx == 0) else None)
            ax.barh(idx, tr, left=c + w + fm, height=h, color=C_TRNC, edgecolor="white", linewidth=0.5, label="Truncated (hit cap)" if (show_legend and idx == 0) else None)

            # Annotate correct % inside green bar
            if c >= 14:
                ax.text(c / 2, idx, f"{c:.1f}%", va="center", ha="center", color="white", fontsize=8.0, fontweight="bold")
            # Annotate trunc % inside red bar if >= 11%
            if tr >= 11:
                ax.text(c + w + fm + tr / 2, idx, f"{tr:.1f}%", va="center", ha="center", color="white", fontsize=7.6, fontweight="bold")
            # Right-edge average tokens + trunc note if small
            tok_k = rec["avg_tok"] / 1000.0
            rtxt = f"{tok_k:.1f}k tok" if tr >= 11 else f"{tr:.1f}%T · {tok_k:.1f}k"
            ax.text(101.2, idx, rtxt, va="center", ha="left", fontsize=7.5, color="#1E293B" if is_v3 else "#475569", fontweight="bold" if is_v3 else "normal")

        ax.set_yticks(ys)
        ax.set_yticklabels([x[1] for x in items], fontsize=8.3)
        for tick, (_, _, is_v3, _) in zip(ax.get_yticklabels(), items):
            if is_v3:
                tick.set_fontweight("bold")
                tick.set_color("#0F172A")
        ax.invert_yaxis()
        ax.set_xlim(0, 138)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.0)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.grid(axis="y", visible=False)

    plot_stacked(axA, "gpqa_diamond", "A. GPQA-Diamond (32k cap, n=198)\n(98–100% of truncations are CoT loops)", show_legend=True)
    plot_stacked(axB, "mmlu_pro", "B. MMLU-Pro EN (/think, 16k cap)")
    plot_stacked(axC, "polymath_eu", "C. PolyMath EU (6 langs, /think, 16k cap)")
    plot_stacked(axD, "mmlu_prox_lite", "D. MMLU-ProX Lite (10 EU langs, /think, 16k cap)")

    # --- Panel E: /think EU Translation (4k cap) Truncation % ---
    mt_models = [(mkey, mlabel, is_v3) for mkey, mlabel, is_v3 in MODELS if any(mkey in per_suite[s] for s in ("flores_thk", "bouquet_para_thk", "wmt24pp_thk"))]
    ys_e = np.arange(len(mt_models))
    bh = 0.25
    fl_vals = [per_suite["flores_thk"].get(k, {}).get("trunc", np.nan) for k, _, _ in mt_models]
    bq_vals = [per_suite["bouquet_para_thk"].get(k, {}).get("trunc", np.nan) for k, _, _ in mt_models]
    wm_vals = [per_suite["wmt24pp_thk"].get(k, {}).get("trunc", np.nan) for k, _, _ in mt_models]
    axE.barh(ys_e - bh, [0 if np.isnan(v) else v for v in fl_vals], height=bh, color="#0D9488", alpha=0.88, label="FLORES+ /think (4k)")
    axE.barh(ys_e,      [0 if np.isnan(v) else v for v in bq_vals], height=bh, color="#B91C1C", alpha=0.88, label="Bouquet Para /think (4k)")
    axE.barh(ys_e + bh, [0 if np.isnan(v) else v for v in wm_vals], height=bh, color="#F97316", alpha=0.88, label="WMT24++ /think (4k)")
    for i, (fv, bv, wv) in enumerate(zip(fl_vals, bq_vals, wm_vals)):
        if not np.isnan(fv):
            axE.text(fv + 1.0, i - bh, f"{fv:.1f}%", va="center", ha="left", fontsize=7.2, color="#0F766E", fontweight="bold")
        if not np.isnan(bv):
            axE.text(bv + 1.0, i, f"{bv:.1f}%", va="center", ha="left", fontsize=7.2, color="#991B1B", fontweight="bold" if bv > 10 else "normal")
        if not np.isnan(wv):
            axE.text(wv + 1.0, i + bh, f"{wv:.1f}%", va="center", ha="left", fontsize=7.2, color="#C2410C")
    axE.set_yticks(ys_e)
    axE.set_yticklabels([x[1] for x in mt_models], fontsize=8.3)
    for tick, (_, _, is_v3) in zip(axE.get_yticklabels(), mt_models):
        if is_v3:
            tick.set_fontweight("bold")
    axE.invert_yaxis()
    axE.set_xlim(0, 90)
    axE.set_xlabel("Truncation Rate at 4,096-token MT Budget (%)", fontsize=8.5)
    axE.set_title("E. /think EU Translation Truncation (4k cap)\n(explains Qwen3.5-9B BqPara /thk = 18.8 chrF++)", fontsize=10.2, fontweight="bold", pad=8)
    axE.legend(loc="lower right", fontsize=7.6, framealpha=0.95)
    axE.grid(axis="y", visible=False)

    # --- Panel F: Reasoning Rollup Truncation % (Mean across 16k suites) ---
    ys_f = np.arange(len(rollup))
    cols_f = ["#0F766E" if is_v3 and k == "rl_act" else ("#2563EB" if is_v3 else "#64748B") for k, _, is_v3, _, _, _ in rollup]
    bars = axF.barh(ys_f, [x[3] for x in rollup], height=0.62, color=cols_f, alpha=0.90)
    for i, (k, lbl, is_v3, r_tr, r_tk, n_s) in enumerate(rollup):
        note = "" if n_s == 3 else f" ({n_s}/3)"
        axF.text(r_tr + 0.8, i, f"{r_tr:.1f}%  ({r_tk/1000:.1f}k tok){note}", va="center", ha="left",
                 fontsize=7.8, fontweight="bold" if is_v3 else "normal", color="#0F172A" if is_v3 else "#334155")
    axF.set_yticks(ys_f)
    axF.set_yticklabels([x[1] for x in rollup], fontsize=8.3)
    for tick, (_, _, is_v3, _, _, _) in zip(axF.get_yticklabels(), rollup):
        if is_v3:
            tick.set_fontweight("bold")
    axF.invert_yaxis()
    axF.set_xlim(0, 48)
    axF.set_xlabel("Mean Truncation Rate Across Core 16k /think Suites (%)", fontsize=8.5)
    axF.set_title("F. Reasoning Truncation Rollup (MMLU-Pro + ProX + PolyMath)\n(RLVR cuts Stage-1/2 truncation rate in half)", fontsize=10.2, fontweight="bold", pad=8)
    axF.grid(axis="y", visible=False)

    # Shared figure-level legend for Panels A-D
    handles, labels = axA.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, fontsize=9.2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    fig.suptitle(
        "Prelude 9B v3 — /think Reasoning Outcomes, Format Adherence & Budget Truncation Diagnostics",
        fontsize=13.5,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935], h_pad=2.6, w_pad=2.8)
    save_opaque_rgb(fig, OUT_PNG)
    shutil.copy2(OUT_PNG, ARTIFACT_PNG)
    print(f"Copied artifact PNG: {ARTIFACT_PNG}")


if __name__ == "__main__":
    main()
