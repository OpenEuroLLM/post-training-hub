#!/usr/bin/env python3
"""Render a unified 7-benchmark Canary Eval comparison table for Prelude 9B pilots.

Reads all 7 Canary benchmark outputs produced by `run_canary_eval.sbatch` and prints a
Markdown comparison table against `Base 256k`, `Marianna SFT v2`, `Prelude DPO-AD`,
`Gemma-4-12B`, and the Clean SFT Go/No-Go gates, plus writes `canary_summary.json`
and `canary_summary.md`.
"""

from __future__ import annotations

import argparse
import glob
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Locked baseline reference numbers from `notes/prelude-clean-posttrain-roadmap.md`
BASELINES: dict[str, dict[str, str]] = {
    "hallucination": {
        "base": "N/A",
        "sft_v2": "97.7 / 53.8 / 97.0",
        "dpo_ad": "8.2 / 18.8 / 96.2*",
        "gemma4": "19.1 / 60.0 / 99.6",
        "gate": "Known>=45%, Lang>=95%",
    },
    "simpleqa": {
        "base": "4.44% / 0.06%",
        "sft_v2": "4.19% / 0.11%",
        "dpo_ad": "0.56% / 35.33%",
        "gemma4": "6.19% / 14.2%",
        "gate": "Acc>=3.5%, Abst<=10%",
    },
    "bpb": {
        "base": "0.829 / 0.886",
        "sft_v2": "0.862 / 0.921",
        "dpo_ad": "1.397 / 1.563",
        "gemma4": "—",
        "gate": "35L<=0.95, TierC<=1.05",
    },
    "wmt24pp": {
        "base": "58.99 / 32.74 / 71t",
        "sft_v2": "57.80 / 30.70 / 72t",
        "dpo_ad": "49.40 / 16.15 / 147t",
        "gemma4": "61.3 / 36.1 / —",
        "gate": "chrF++>=57.0, Tok<=85",
    },
    "europa": {
        "base": "N/A",
        "sft_v2": "75.4 / 70.9 (31.9%)",
        "dpo_ad": "90.5 / 88.7 (5.6%)",
        "gemma4": "99.1 / 98.8 (16.1%)",
        "gate": "Acc>=88%, Rep24<=15%",
    },
    "if_multiif": {
        "base": "N/A",
        "sft_v2": "18.3 / 64.4->27.8",
        "dpo_ad": "20.0 / 69.7->41.1",
        "gemma4": "63.3 / 90.5->76.1",
        "gate": "IFB>=25%, MIF-T3>=40%",
    },
    "code_math": {
        "base": "56.1 / N/A",
        "sft_v2": "75.0 / 42.9",
        "dpo_ad": "65.2* / 31.7",
        "gemma4": "96.3 / 72.5",
        "gate": "HE+>=75%, AIME>=40%",
    },
}


def load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_latest_inspect_eval_scores(log_dir: Path) -> dict[str, float]:
    """Extract primary metric dict from the newest inspect-ai `.eval` archive in `log_dir`."""
    eval_files = sorted(log_dir.glob("*.eval"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not eval_files:
        return {}
    try:
        with zipfile.ZipFile(eval_files[0], "r") as zf:
            header = json.loads(zf.read("header.json").decode("utf-8"))
        out: dict[str, float] = {}
        results = header.get("results") or {}
        for score_obj in results.get("scores", []):
            sname = score_obj.get("name", "score")
            for mname, mval in (score_obj.get("metrics") or {}).items():
                val = mval.get("value") if isinstance(mval, dict) else mval
                if isinstance(val, (int, float)):
                    out[f"{sname}/{mname}"] = float(val)
        return out
    except Exception:
        return {}


def parse_hallucination(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    data = load_json_safe(run_dir / "hallucination" / "report.json")
    if not data:
        return "PENDING", "MISSING", {}
    # Extract default / overall metrics flexibly across score.py JSON layouts
    rec = data
    if isinstance(data, dict) and "runs" in data:
        runs = data["runs"]
        rec = next(iter(runs.values())) if isinstance(runs, dict) and runs else (runs[0] if isinstance(runs, list) and runs else {})
    elif isinstance(data, list) and data:
        rec = data[0]
    overall = rec.get("overall", rec) if isinstance(rec, dict) else {}
    fab = overall.get("fabrication_rate", overall.get("hallucination_rate"))
    known = overall.get("known_recall", overall.get("known_accuracy"))
    lang_m = overall.get("language_match_rate", overall.get("lang_match"))
    if fab is None and known is None:
        return "PARSED_RAW", "CHECK", {"raw": overall}
    fab_p = fab * 100.0 if isinstance(fab, (int, float)) and fab <= 1.0 else fab
    kn_p = known * 100.0 if isinstance(known, (int, float)) and known <= 1.0 else known
    lm_p = lang_m * 100.0 if isinstance(lang_m, (int, float)) and lang_m <= 1.0 else lang_m
    fmt = f"{fab_p:.1f} / {kn_p:.1f} / {lm_p:.1f}" if all(isinstance(x, (int, float)) for x in (fab_p, kn_p, lm_p)) else str(overall)
    ok = isinstance(kn_p, (int, float)) and kn_p >= 45.0 and isinstance(lm_p, (int, float)) and lm_p >= 95.0
    return fmt, ("PASS" if ok else "WARN"), {"fab_pct": fab_p, "known_pct": kn_p, "lang_match_pct": lm_p}


def parse_simpleqa(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    data = load_json_safe(run_dir / "simpleqa_verified_eu" / "result.json")
    if not data:
        return "PENDING", "MISSING", {}
    eu_langs = [k for k in (data.get("per_lang") or {}) if k != "en"]
    if eu_langs:
        accs = [data["per_lang"][k].get("accuracy", 0.0) for k in eu_langs]
        absts = [data["per_lang"][k].get("not_attempted_rate", data["per_lang"][k].get("abstention_rate", 0.0)) for k in eu_langs]
        acc = sum(accs) / len(accs)
        abst = sum(absts) / len(absts)
    else:
        acc = data.get("eu_macro_accuracy", data.get("overall_accuracy", 0.0))
        abst = data.get("eu_macro_abstention", data.get("overall_abstention", 0.0))
    acc_p = acc * 100.0 if acc <= 1.0 else acc
    abst_p = abst * 100.0 if abst <= 1.0 else abst
    ok = acc_p >= 3.5 and abst_p <= 10.0
    return f"{acc_p:.2f}% / {abst_p:.2f}%", ("PASS" if ok else "FAIL"), {"eu8_acc_pct": acc_p, "eu8_abst_pct": abst_p}


def parse_bpb(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    data = load_json_safe(run_dir / "bpb_eu" / "result.json")
    if not data:
        return "PENDING", "MISSING", {}
    macro = data.get("macro_bpb", data.get("flores_macro_bpb"))
    tier_c = data.get("tier_c_bpb", data.get("tiers", {}).get("tier_c"))
    if macro is None and "per_lang" in data:
        vals = [v.get("bpb", v) if isinstance(v, dict) else v for v in data["per_lang"].values()]
        vals = [float(x) for x in vals if isinstance(x, (int, float))]
        macro = sum(vals) / len(vals) if vals else None
    if macro is None:
        return "PARSED_RAW", "CHECK", {"raw": data}
    tc_str = f"{tier_c:.3f}" if isinstance(tier_c, (int, float)) else "—"
    ok = macro <= 0.95 and (tier_c is None or tier_c <= 1.05)
    return f"{macro:.3f} / {tc_str}", ("PASS" if ok else "FAIL"), {"macro_bpb": macro, "tier_c_bpb": tier_c}


def parse_wmt(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    data = load_json_safe(run_dir / "wmt24pp_eu" / "result.json")
    if not data:
        return "PENDING", "MISSING", {}
    chrf = data.get("macro_chrf2", data.get("macro_chrf", data.get("chrf++")))
    bleu = data.get("macro_bleu", data.get("bleu"))
    toks = data.get("avg_tokens", data.get("mean_output_tokens"))
    if chrf is None:
        return "PARSED_RAW", "CHECK", {"raw": data}
    t_str = f"{toks:.0f}t" if isinstance(toks, (int, float)) else "—"
    b_str = f"{bleu:.2f}" if isinstance(bleu, (int, float)) else "—"
    ok = chrf >= 57.0 and (toks is None or toks <= 85.0)
    return f"{chrf:.2f} / {b_str} / {t_str}", ("PASS" if ok else "FAIL"), {"chrf2": chrf, "bleu": bleu, "avg_tok": toks}


def parse_europa(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    d_def = load_json_safe(run_dir / "europa" / "default.json")
    d_thk = load_json_safe(run_dir / "europa" / "think.json")
    if not d_def and not d_thk:
        return "PENDING", "MISSING", {}

    def _acc(d: dict[str, Any] | None) -> float | None:
        if not d:
            return None
        s = d.get("summary", d)
        v = s.get("accuracy", s.get("overall_accuracy"))
        return (v * 100.0 if isinstance(v, (int, float)) and v <= 1.0 else v) if v is not None else None

    a_def = _acc(d_def)
    a_thk = _acc(d_thk)
    rep = (d_thk or d_def or {}).get("summary", {}).get("rep24_rate")
    rep_p = rep * 100.0 if isinstance(rep, (int, float)) and rep <= 1.0 else rep
    s_def = f"{a_def:.1f}" if isinstance(a_def, (int, float)) else "—"
    s_thk = f"{a_thk:.1f}" if isinstance(a_thk, (int, float)) else "—"
    s_rep = f" ({rep_p:.1f}%)" if isinstance(rep_p, (int, float)) else ""
    best = max([x for x in (a_def, a_thk) if isinstance(x, (int, float))], default=0.0)
    ok = best >= 88.0 and (rep_p is None or rep_p <= 15.0)
    return f"{s_def} / {s_thk}{s_rep}", ("PASS" if ok else "WARN"), {"def_acc": a_def, "think_acc": a_thk, "rep24_pct": rep_p}


def parse_if_multiif(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    ifb = read_latest_inspect_eval_scores(run_dir / "lighteval_ifbench_test")
    mif_en = read_latest_inspect_eval_scores(run_dir / "lighteval_multiif-en")
    mif_fr = read_latest_inspect_eval_scores(run_dir / "lighteval_multiif-fr")
    if not ifb and not mif_en and not mif_fr:
        return "PENDING", "MISSING", {}
    ifb_v = next((v * 100.0 if v <= 1.0 else v for k, v in ifb.items() if "strict" in k.lower() or "acc" in k.lower() or "mean" in k.lower()), None)
    mif_v = next((v * 100.0 if v <= 1.0 else v for k, v in mif_en.items() if "turn_3" in k.lower() or "mean" in k.lower() or "acc" in k.lower()), None)
    s_ifb = f"{ifb_v:.1f}" if isinstance(ifb_v, (int, float)) else "—"
    s_mif = f"{mif_v:.1f}" if isinstance(mif_v, (int, float)) else "—"
    ok = (ifb_v is None or ifb_v >= 25.0) and (mif_v is None or mif_v >= 40.0)
    return f"{s_ifb} / {s_mif}", ("PASS" if ok else "WARN"), {"ifbench": ifb, "multiif_en": mif_en, "multiif_fr": mif_fr}


def parse_code_math(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    he = read_latest_inspect_eval_scores(run_dir / "lighteval_humaneval_plus")
    aime = read_latest_inspect_eval_scores(run_dir / "lighteval_aime25")
    if not he and not aime:
        return "PENDING", "MISSING", {}
    he_v = next((v * 100.0 if v <= 1.0 else v for k, v in he.items() if "pass" in k.lower() or "mean" in k.lower() or "acc" in k.lower()), None)
    aime_v = next((v * 100.0 if v <= 1.0 else v for k, v in aime.items() if "mean" in k.lower() or "acc" in k.lower() or "pass" in k.lower()), None)
    s_he = f"{he_v:.1f}" if isinstance(he_v, (int, float)) else "—"
    s_ai = f"{aime_v:.1f}" if isinstance(aime_v, (int, float)) else "—"
    ok = (he_v is None or he_v >= 75.0) and (aime_v is None or aime_v >= 40.0)
    return f"{s_he} / {s_ai}", ("PASS" if ok else "WARN"), {"humaneval_plus": he, "aime25": aime}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render unified 7-benchmark Canary Eval table.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--model-path", default="")
    args = parser.parse_args()

    rows_spec = [
        ("1", "OELLM-Hallucination (10L)", "Fab ↓ / Known ↑ / Lang ↑", "hallucination", parse_hallucination(args.run_dir)),
        ("2", "SimpleQA Verified EU-8", "EU-8 Acc ↑ / Abst ↓", "simpleqa", parse_simpleqa(args.run_dir)),
        ("3", "FLORES+ 35L bpb", "35L Macro ↓ / Tier-C ↓", "bpb", parse_bpb(args.run_dir)),
        ("4", "WMT24++ EU 15L", "chrF++ ↑ / BLEU ↑ / Tok", "wmt24pp", parse_wmt(args.run_dir)),
        ("5", "EUROPA (no-think/think)", "Def / Think (Rep24)", "europa", parse_europa(args.run_dir)),
        ("6", "IFBench + Multi-IF", "IFB Strict / MIF", "if_multiif", parse_if_multiif(args.run_dir)),
        ("7", "HumanEval+ / AIME25", "Pass@1 / Pass@1", "code_math", parse_code_math(args.run_dir)),
    ]

    lines = [
        f"# OpenEuroLLM Canary Eval Summary — `{args.run_tag}`",
        "",
        f"- **Model Path:** `{args.model_path}`",
        f"- **Run Dir:** `{args.run_dir}`",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        f"| # | Benchmark | Metrics | Base 256k | Marianna SFT v2 | Prelude DPO-AD | Gemma-4-12B | **{args.run_tag}** | Gate | Status |",
        "|---:|---|---|---|---|---|---|---|---|---|",
    ]
    summary_json: dict[str, Any] = {
        "run_tag": args.run_tag,
        "model_path": args.model_path,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "benchmarks": {},
    }

    for num, name, metric_desc, key, (val_str, status, details) in rows_spec:
        b = BASELINES[key]
        lines.append(
            f"| {num} | **{name}** | {metric_desc} | {b['base']} | {b['sft_v2']} | "
            f"{b['dpo_ad']} | {b['gemma4']} | **{val_str}** | {b['gate']} | **{status}** |"
        )
        summary_json["benchmarks"][key] = {
            "name": name,
            "formatted": val_str,
            "status": status,
            "gate": b["gate"],
            "details": details,
        }

    md = "\n".join(lines) + "\n"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "canary_summary.md").write_text(md, encoding="utf-8")
    (args.run_dir / "canary_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(md, flush=True)


if __name__ == "__main__":
    main()
