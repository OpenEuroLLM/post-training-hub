#!/usr/bin/env python3
"""Pull Canary summary + compact per-language JSONs from TensorWave into results/canary/.

Usage:
    python scripts/eval/pull_canary_from_tw.py exp1b-r03-clean-500m [exp1c-propella-raw-500m ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REMOTE_SCRIPT = r"""
import json, sys
from pathlib import Path

tags = sys.argv[1:]
base = Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/runs/canary")
payload = {}

for tag in tags:
    rd = base / tag
    if not rd.exists():
        continue
    item = {}
    summary_p = rd / "canary_summary.json"
    if summary_p.exists():
        item["summary"] = json.loads(summary_p.read_text())

    per_lang = {"run_tag": tag}

    # 1. FLORES+ 35L bpb
    bpb_p = rd / "bpb_eu" / "result.json"
    if bpb_p.exists():
        d = json.loads(bpb_p.read_text())
        fl = d.get("per_lang", {}).get("flores_plus", {})
        if fl:
            per_lang["flores_35l"] = {k: round(float(v["bpb"]), 4) for k, v in fl.items() if isinstance(v, dict) and "bpb" in v}

    # 2. WMT24++ EU 15L
    wmt_p = rd / "wmt24pp_eu" / "result.json"
    if wmt_p.exists():
        d = json.loads(wmt_p.read_text())
        pg = d.get("per_group", {})
        by_lang = {}
        for k, v in pg.items():
            if not isinstance(v, dict) or "chrfpp" not in v:
                continue
            if k.endswith("->en"):
                lang = k[:-4]
                by_lang.setdefault(lang, {})["xx2en"] = round(float(v["chrfpp"]), 2)
            elif k.startswith("en->"):
                lang = k[4:]
                by_lang.setdefault(lang, {})["en2xx"] = round(float(v["chrfpp"]), 2)
        wmt_out = {}
        for lang, vals in sorted(by_lang.items()):
            if "xx2en" in vals and "en2xx" in vals:
                wmt_out[lang] = {
                    "xx2en": vals["xx2en"],
                    "en2xx": vals["en2xx"],
                    "avg": round((vals["xx2en"] + vals["en2xx"]) / 2.0, 2),
                }
        if wmt_out:
            per_lang["wmt24pp_15l"] = wmt_out

    # 3. OELLM-Hallucination 10L
    hal_p = rd / "hallucination" / "report.json"
    if hal_p.exists():
        d = json.loads(hal_p.read_text())
        hal_out = {}
        for k, v in d.items():
            parts = [p.strip() for p in k.split("/")]
            if len(parts) == 3 and isinstance(v, dict):
                lang = parts[2]
                if "known_acc" in v:
                    hal_out[lang] = {
                        "known_acc": round(float(v["known_acc"]), 1),
                        "fabrication": round(float(v.get("fabrication", 0.0)), 1),
                        "language_ok": round(float(v.get("language_ok", 0.0)), 1),
                    }
        if hal_out:
            per_lang["hallucination_10l"] = dict(sorted(hal_out.items()))

    # 4. SimpleQA Verified EU-8 + EN (9L)
    sqa_p = rd / "simpleqa_verified_eu" / "result.json"
    if sqa_p.exists():
        d = json.loads(sqa_p.read_text())
        pg = d.get("per_group", {})
        sqa_out = {}
        for lang, v in pg.items():
            if isinstance(v, dict) and "accuracy_pct" in v:
                sqa_out[lang] = {
                    "acc": round(float(v["accuracy_pct"]), 2),
                    "abst": round(float(v.get("abstention_pct", 0.0)), 2),
                }
        if sqa_out:
            per_lang["simpleqa_9l"] = sqa_out

    # 5. EUROPA 36L (default and optional think)
    for fname, key_out in [("default.json", "europa_36l_def"), ("think.json", "europa_36l_think")]:
        eu_p = rd / "europa" / fname
        if eu_p.exists():
            d = json.loads(eu_p.read_text())
            by_l = d.get("summary", {}).get("languages") or d.get("summary", {}).get("by_language") or d.get("summary", {}).get("per_language") or {}
            if isinstance(by_l, list):
                by_l = {item["id"]: item for item in by_l if isinstance(item, dict) and "id" in item}
            if not by_l and isinstance(d.get("samples"), list):
                buckets = {}
                for s in d["samples"]:
                    lang = s.get("language") or s.get("lang")
                    if not lang:
                        continue
                    sc = s.get("score")
                    if sc is None and isinstance(s.get("judge"), dict):
                        sc = s["judge"].get("score")
                    if sc is not None:
                        buckets.setdefault(lang, []).append(float(sc))
                by_l = {l: {"score": sum(vs)/len(vs)} for l, vs in buckets.items() if vs}
            eu_out = {}
            for lang, v in sorted(by_l.items()):
                sc = v.get("score", v.get("pass_rate")) if isinstance(v, dict) else v
                if sc is not None:
                    val = float(sc)
                    if val <= 1.0:
                        val *= 100.0
                    eu_out[lang] = round(val, 1)
            if eu_out:
                per_lang[key_out] = eu_out

    item["per_lang"] = per_lang
    payload[tag] = item

print(json.dumps(payload))
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+", help="Canary run tags to pull from tw")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = ap.parse_args()

    cmd = ["ssh", "-o", "ConnectTimeout=15", "tw", "python3", "-", *args.tags]
    proc = subprocess.run(cmd, input=REMOTE_SCRIPT, text=True, capture_output=True, check=True)
    data = json.loads(proc.stdout)

    out_dir = args.repo_root / "results" / "canary"
    per_lang_dir = out_dir / "per_lang"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_lang_dir.mkdir(parents=True, exist_ok=True)

    for tag, item in data.items():
        if "summary" in item:
            p = out_dir / f"{tag}.json"
            p.write_text(json.dumps(item["summary"], indent=2) + "\n")
            print(f"[wrote] {p}")
        if "per_lang" in item and len(item["per_lang"]) > 1:
            p = per_lang_dir / f"{tag}.json"
            p.write_text(json.dumps(item["per_lang"], indent=2) + "\n")
            keys = [f"{k}({len(v)})" for k, v in item["per_lang"].items() if isinstance(v, dict)]
            print(f"[wrote] {p}  ({', '.join(keys)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
