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
import re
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


def _parse_lighteval_from_log(log_path: Path, task_name: str) -> dict[str, float]:
    """Fallback parser for inspect-ai Zstd .eval logs using the lighteval summary printed to lane logs."""
    if not log_path.is_file():
        return {}
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    # Isolate the section corresponding to `task_name` when multiple tasks share one lane log
    marker = f"Task {task_name} done"
    pos = txt.rfind(marker)
    if pos != -1:
        section = txt[pos : pos + 4000]
    else:
        marker2 = f"lighteval_task_config: {task_name}"
        pos2 = txt.rfind(marker2)
        section = txt[pos2 : pos2 + 3000] if pos2 != -1 else txt

    out: dict[str, float] = {}
    if task_name == "ifbench_test":
        m = re.search(r"prompt_level_strict_acc.*?accuracy\s+([0-9.]+).*?accuracy\s+([0-9.]+)", section, re.S)
        if m:
            out["prompt_level_strict_acc/accuracy"] = float(m.group(1))
            out["prompt_level_loose_acc/accuracy"] = float(m.group(2))
    elif task_name.startswith("multiif-"):
        for t in (1, 2, 3):
            m = re.search(rf"turn_{t}_prompt_level_strict_acc\s+([0-9.]+)", section)
            if m:
                out[f"turn_{t}_prompt_level_strict_acc/accuracy"] = float(m.group(1))
        if not out:
            m_tbl = re.search(rf"\|\s*{re.escape(task_name)}\s*\|\s*([0-9.]+)\s*\|", section)
            if m_tbl:
                out["multiif/mean"] = float(m_tbl.group(1))
    else:
        m_acc = re.search(r"(?:^|\n)\s*(?:accuracy|pass@1|mean|exact_match|math_verify)\s+([0-9.]+)", section)
        if m_acc:
            out[f"{task_name}/accuracy"] = float(m_acc.group(1))
        else:
            m_tbl = re.search(r"\|\s*vllm/[^|]+\|\s*([0-9.]+)\s*\|", section)
            if m_tbl:
                out[f"{task_name}/accuracy"] = float(m_tbl.group(1))
    return out


def read_latest_inspect_eval_scores(log_dir: Path, lane_log: Path | None = None, task_name: str = "") -> dict[str, float]:
    """Extract primary metric dict from the newest inspect-ai `.eval` archive or lane log fallback."""
    eval_files = sorted(log_dir.glob("*.eval"), key=lambda p: p.stat().st_mtime, reverse=True)
    if eval_files:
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
            if out:
                return out
        except Exception:
            pass
    if lane_log is not None and task_name:
        return _parse_lighteval_from_log(lane_log, task_name)
    return {}


TIER_C_LANGS = {
    "isl_Latn", "fao_Latn", "mlt_Latn", "gle_Latn", "eus_Latn", "glg_Latn",
    "cym_Latn", "mkd_Cyrl", "als_Latn", "bos_Latn", "cat_Latn", "ltz_Latn",
}


def parse_hallucination(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    data = load_json_safe(run_dir / "hallucination" / "report.json")
    if not data:
        return "PENDING", "MISSING", {}
    # score.py writes top-level dict keyed by "<name> / default", "<name> / thinking", "<name> / default / <lang>"
    rec_def: dict[str, Any] = {}
    rec_thk: dict[str, Any] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            if not isinstance(v, dict):
                continue
            parts = [p.strip() for p in k.split("/")]
            if len(parts) == 2 and parts[1] == "default":
                rec_def = v
            elif len(parts) == 2 and parts[1] == "thinking":
                rec_thk = v
        if not rec_def and "runs" in data:
            runs = data["runs"]
            rec_def = next(iter(runs.values())) if isinstance(runs, dict) and runs else (runs[0] if isinstance(runs, list) and runs else {})
    elif isinstance(data, list) and data:
        rec_def = data[0]

    overall = rec_def.get("overall", rec_def) if isinstance(rec_def, dict) else {}
    fab = overall.get("fabrication", overall.get("fabrication_rate", overall.get("hallucination_rate")))
    known = overall.get("known_acc", overall.get("known_recall", overall.get("known_accuracy")))
    lang_m = overall.get("language_ok", overall.get("language_match_rate", overall.get("lang_match")))
    if fab is None and known is None:
        return "PARSED_RAW", "CHECK", {"raw": overall}
    fab_p = fab * 100.0 if isinstance(fab, (int, float)) and fab <= 1.0 else fab
    kn_p = known * 100.0 if isinstance(known, (int, float)) and known <= 1.0 else known
    lm_p = lang_m * 100.0 if isinstance(lang_m, (int, float)) and lang_m <= 1.0 else lang_m
    fmt = f"{fab_p:.1f} / {kn_p:.1f} / {lm_p:.1f}" if all(isinstance(x, (int, float)) for x in (fab_p, kn_p, lm_p)) else str(overall)
    ok = isinstance(kn_p, (int, float)) and kn_p >= 45.0 and isinstance(lm_p, (int, float)) and lm_p >= 95.0
    details: dict[str, Any] = {
        "fab_pct": fab_p,
        "known_pct": kn_p,
        "lang_match_pct": lm_p,
        "over_refusal_pct": overall.get("over_refusal"),
        "truthfulness": overall.get("truthfulness"),
    }
    if rec_thk:
        details["thinking"] = {
            "fab_pct": rec_thk.get("fabrication"),
            "known_pct": rec_thk.get("known_acc"),
            "lang_match_pct": rec_thk.get("language_ok"),
            "truthfulness": rec_thk.get("truthfulness"),
        }
    return fmt, ("PASS" if ok else "WARN"), details


def parse_simpleqa(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    data = load_json_safe(run_dir / "simpleqa_verified_eu" / "result.json")
    if not data:
        return "PENDING", "MISSING", {}
    metrics = data.get("metrics") or {}
    per_group = data.get("per_group") or data.get("per_lang") or {}
    eu_langs = [k for k in per_group if k != "en"]
    acc = metrics.get("eu8_macro_accuracy_pct")
    abst = None
    if eu_langs:
        absts = [per_group[k].get("abstention_pct", per_group[k].get("not_attempted_rate", 0.0)) for k in eu_langs]
        abst = sum(absts) / len(absts)
        if acc is None:
            accs = [per_group[k].get("accuracy_pct", per_group[k].get("accuracy", 0.0)) for k in eu_langs]
            acc = sum(accs) / len(accs)
    if acc is None:
        acc = metrics.get("all9_macro_accuracy_pct", data.get("eu_macro_accuracy", data.get("overall_accuracy", 0.0)))
    if abst is None:
        abst = metrics.get("all9_abstention_pct", data.get("eu_macro_abstention", data.get("overall_abstention", 0.0)))
    acc_p = acc * 100.0 if isinstance(acc, (int, float)) and acc <= 1.0 and "eu8_macro_accuracy_pct" not in metrics else float(acc)
    abst_p = abst * 100.0 if isinstance(abst, (int, float)) and abst <= 1.0 and "all9_abstention_pct" not in metrics and not eu_langs else float(abst)
    ok = acc_p >= 3.5 and abst_p <= 10.0
    return f"{acc_p:.2f}% / {abst_p:.2f}%", ("PASS" if ok else "FAIL"), {
        "eu8_acc_pct": round(acc_p, 2),
        "eu8_abst_pct": round(abst_p, 2),
        "en_acc_pct": metrics.get("en_accuracy_pct"),
        "all9_abst_pct": metrics.get("all9_abstention_pct"),
        "all9_f_score": metrics.get("all9_f_score"),
    }


def parse_bpb(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    data = load_json_safe(run_dir / "bpb_eu" / "result.json")
    if not data:
        return "PENDING", "MISSING", {}
    metrics = data.get("metrics") or {}
    macro = metrics.get("flores_bpb_macro", data.get("macro_bpb", data.get("flores_macro_bpb")))
    tier_c = data.get("tier_c_bpb", data.get("tiers", {}).get("tier_c"))
    flores_pl = (data.get("per_lang") or {}).get("flores_plus") or {}
    if tier_c is None and flores_pl:
        tc_vals = [
            float(v["bpb"])
            for k, v in flores_pl.items()
            if k in TIER_C_LANGS and isinstance(v, dict) and isinstance(v.get("bpb"), (int, float))
        ]
        if tc_vals:
            tier_c = sum(tc_vals) / len(tc_vals)
    if tier_c is None:
        tier_c = metrics.get("flores_co_official_bpb")
    if macro is None and flores_pl:
        vals = [float(v["bpb"]) for v in flores_pl.values() if isinstance(v, dict) and isinstance(v.get("bpb"), (int, float))]
        macro = sum(vals) / len(vals) if vals else None
    if macro is None:
        return "PARSED_RAW", "CHECK", {"raw": data}
    tc_str = f"{tier_c:.3f}" if isinstance(tier_c, (int, float)) else "—"
    ok = macro <= 0.95 and (tier_c is None or tier_c <= 1.05)
    return f"{macro:.3f} / {tc_str}", ("PASS" if ok else "FAIL"), {
        "macro_bpb": round(float(macro), 5),
        "tier_c_bpb": round(float(tier_c), 5) if isinstance(tier_c, (int, float)) else None,
        "bouquet_bpb_macro": metrics.get("bouquet_bpb_macro"),
        "flores_co_official_bpb": metrics.get("flores_co_official_bpb"),
        "flores_scandinavian_bpb": metrics.get("flores_scandinavian_bpb"),
    }


def parse_wmt(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    data = load_json_safe(run_dir / "wmt24pp_eu" / "result.json")
    if not data:
        return "PENDING", "MISSING", {}
    metrics = data.get("metrics") or {}
    chrf = metrics.get("eu_avg_chrfpp", data.get("macro_chrf2", data.get("macro_chrf", data.get("chrf++"))))
    bleu = metrics.get("eu_avg_bleu", data.get("macro_bleu", data.get("bleu")))
    toks = metrics.get("avg_tokens", data.get("avg_tokens", data.get("mean_output_tokens")))
    if chrf is None:
        return "PARSED_RAW", "CHECK", {"raw": data}
    t_str = f"{toks:.0f}t" if isinstance(toks, (int, float)) else "—"
    b_str = f"{bleu:.2f}" if isinstance(bleu, (int, float)) else "—"
    ok = chrf >= 57.0 and (toks is None or toks <= 85.0)
    return f"{chrf:.2f} / {b_str} / {t_str}", ("PASS" if ok else "FAIL"), {
        "chrf2": chrf,
        "bleu": bleu,
        "en2xx_chrfpp": metrics.get("en2xx_chrfpp"),
        "xx2en_chrfpp": metrics.get("xx2en_chrfpp"),
        "avg_tok": toks,
    }


def parse_europa(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    d_def = load_json_safe(run_dir / "europa" / "default.json")
    d_thk = load_json_safe(run_dir / "europa" / "think.json")
    if not d_def and not d_thk:
        return "PENDING", "MISSING", {}

    def _acc(d: dict[str, Any] | None) -> float | None:
        if not d:
            return None
        s = d.get("summary", d)
        # Standardize Prelude EUROPA reporting to 35 official target languages (exclude OOV Georgian 'kat')
        if isinstance(s, dict):
            by_l = s.get("languages") or s.get("by_language") or s.get("per_language") or {}
            if isinstance(by_l, list):
                by_l = {item["id"]: item for item in by_l if isinstance(item, dict) and "id" in item}
            if isinstance(by_l, dict) and by_l:
                vals: list[float] = []
                for lang, v in by_l.items():
                    if str(lang).lower() in ("kat", "ka", "kat_geor"):
                        continue
                    sc = v.get("score", v.get("pass_rate")) if isinstance(v, dict) else v
                    if isinstance(sc, (int, float)):
                        fv = float(sc)
                        vals.append(fv * 100.0 if fv <= 1.0 else fv)
                if vals:
                    return sum(vals) / len(vals)
        ov = s.get("overall") if isinstance(s, dict) else None
        v = ov.get("score") if isinstance(ov, dict) else None
        if v is None and isinstance(s, dict):
            v = s.get("accuracy", s.get("overall_accuracy"))
        return (v * 100.0 if isinstance(v, (int, float)) and v <= 1.0 else v) if v is not None else None

    def _rep(d: dict[str, Any] | None) -> float | None:
        if not d:
            return None
        s = d.get("summary", {})
        od = s.get("output_diagnostics", {}) if isinstance(s, dict) else {}
        v = od.get("repeated_span_rate", s.get("rep24_rate") if isinstance(s, dict) else None)
        return (v * 100.0 if isinstance(v, (int, float)) and v <= 1.0 else v) if v is not None else None

    a_def = _acc(d_def)
    a_thk = _acc(d_thk)
    rep_p = _rep(d_thk) if d_thk else _rep(d_def)
    s_def = f"{a_def:.1f}" if isinstance(a_def, (int, float)) else "—"
    s_thk = f"{a_thk:.1f}" if isinstance(a_thk, (int, float)) else "—"
    s_rep = f" ({rep_p:.1f}%)" if isinstance(rep_p, (int, float)) else ""
    best = max([x for x in (a_def, a_thk) if isinstance(x, (int, float))], default=0.0)
    ok = best >= 88.0 and (rep_p is None or rep_p <= 15.0)
    return f"{s_def} / {s_thk}{s_rep}", ("PASS" if ok else "WARN"), {
        "def_acc": round(a_def, 2) if isinstance(a_def, (int, float)) else None,
        "think_acc": round(a_thk, 2) if isinstance(a_thk, (int, float)) else None,
        "rep_span_pct": round(rep_p, 2) if isinstance(rep_p, (int, float)) else None,
    }


def parse_if_multiif(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    log5 = run_dir / "logs" / "lane_5_if_multiif.log"
    log6 = run_dir / "logs" / "lane_6_humaneval_plus.log"
    log7 = run_dir / "logs" / "lane_7_aime25.log"
    ifb = read_latest_inspect_eval_scores(run_dir / "lighteval_ifbench_test", log5, "ifbench_test")
    mif_en = (
        read_latest_inspect_eval_scores(run_dir / "lighteval_multiif-en", log6, "multiif-en")
        or read_latest_inspect_eval_scores(run_dir / "lighteval_multiif-en", log5, "multiif-en")
    )
    mif_fr = (
        read_latest_inspect_eval_scores(run_dir / "lighteval_multiif-fr", log7, "multiif-fr")
        or read_latest_inspect_eval_scores(run_dir / "lighteval_multiif-fr", log5, "multiif-fr")
    )
    if not ifb and not mif_en and not mif_fr:
        return "PENDING", "MISSING", {}

    def _pick(d: dict[str, float], substrs: tuple[str, ...]) -> float | None:
        for sub in substrs:
            for k, v in d.items():
                if sub in k.lower():
                    return v * 100.0 if v <= 1.0 else v
        return None

    ifb_v = _pick(ifb, ("prompt_level_strict_acc", "strict", "accuracy", "mean"))
    mif_t1 = _pick(mif_en, ("turn_1_prompt_level_strict", "turn_1"))
    mif_t3 = _pick(mif_en, ("turn_3_prompt_level_strict", "turn_3", "mean", "accuracy"))
    s_ifb = f"{ifb_v:.1f}" if isinstance(ifb_v, (int, float)) else "—"
    if isinstance(mif_t1, (int, float)) and isinstance(mif_t3, (int, float)):
        s_mif = f"{mif_t1:.1f}->{mif_t3:.1f}"
    elif isinstance(mif_t3, (int, float)):
        s_mif = f"{mif_t3:.1f}"
    else:
        s_mif = "—"
    ok = (ifb_v is None or ifb_v >= 25.0) and (mif_t3 is None or mif_t3 >= 40.0)
    return f"{s_ifb} / {s_mif}", ("PASS" if ok else "WARN"), {"ifbench": ifb, "multiif_en": mif_en, "multiif_fr": mif_fr}


def parse_code_math(run_dir: Path) -> tuple[str, str, dict[str, Any]]:
    he = read_latest_inspect_eval_scores(run_dir / "lighteval_humaneval_plus", run_dir / "logs" / "lane_6_humaneval_plus.log", "humaneval_plus")
    aime = read_latest_inspect_eval_scores(run_dir / "lighteval_aime25", run_dir / "logs" / "lane_7_aime25.log", "aime25")
    if not he and not aime:
        return "PENDING", "MISSING", {}

    def _pick(d: dict[str, float], substrs: tuple[str, ...]) -> float | None:
        for sub in substrs:
            for k, v in d.items():
                if sub in k.lower():
                    return v * 100.0 if v <= 1.0 else v
        return None

    he_v = _pick(he, ("pass@1", "pass", "accuracy", "mean"))
    aime_v = _pick(aime, ("math_verify", "accuracy", "mean", "pass"))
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
