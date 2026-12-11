#!/usr/bin/env python3
"""Audit visible response lengths and <think> trace lengths across Canary eval runs.

Directly tests verbosity / rambling / EOS drift (e.g. FinePDFs vs. 0% FinePDFs and
single-language amplifier `fr` vs. untouched sister languages `es, it, de, nl`)
across EUROPA, OELLM-Hallucination, SimpleQA, and WMT24++.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def summarize(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)
    return {
        "n": n,
        "mean": round(sum(s) / n, 1),
        "p50": s[n // 2],
        "p90": s[int(n * 0.90)],
        "p99": s[min(n - 1, int(n * 0.99))],
    }


def extract_rows(path: Path) -> list[dict[str, Any]]:
    if path.stat().st_size > 40_000_000:
        return []
    if path.suffix == ".jsonl":
        out = []
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.strip():
                    try:
                        r = json.loads(line)
                        if isinstance(r, dict):
                            out.append(r)
                    except Exception:
                        pass
        return out
    try:
        d = json.load(path.open("r", encoding="utf-8", errors="ignore"))
    except Exception:
        return []
    if isinstance(d, list):
        return [r for r in d if isinstance(r, dict)]
    if isinstance(d, dict):
        for k in ("samples", "results", "predictions", "items"):
            if isinstance(d.get(k), list):
                return [r for r in d[k] if isinstance(r, dict)]
    return []


def infer_lang(row: dict[str, Any], fname: str) -> str:
    for k in ("lang", "language", "target_lang", "tgt_lang", "lang_code"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()[:3]
    for code in ("fra", "fr", "spa", "es", "ita", "it", "deu", "de", "nld", "nl", "fin", "fi", "eng", "en"):
        if f"_{code}" in fname or f"-{code}" in fname or fname.startswith(f"{code}_"):
            return code
    return "unk"


def audit_run(run_dir: Path, focus_langs: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bench in ("europa", "hallucination", "simpleqa", "wmt24pp"):
        bd = run_dir / bench
        if not bd.exists():
            continue
        ans_all: list[int] = []
        thk_all: list[int] = []
        trunc = 0
        by_lang_ans: dict[str, list[int]] = defaultdict(list)
        by_lang_thk: dict[str, list[int]] = defaultdict(list)
        for f in sorted(list(bd.rglob("*.jsonl")) + list(bd.rglob("*.json"))):
            if "judge" in f.name or "grade" in f.name or "summary" in f.name:
                continue
            for r in extract_rows(f):
                txt = (
                    r.get("hypothesis")
                    or r.get("translation")
                    or r.get("model_answer")
                    or r.get("answer")
                    or r.get("response")
                    or r.get("prediction")
                    or r.get("generated_text")
                    or ""
                )
                if isinstance(txt, dict):
                    txt = txt.get("content", "")
                if not isinstance(txt, str) or not txt:
                    continue
                lg = infer_lang(r, f.name.lower())
                ans_all.append(len(txt))
                if lg[:2] in focus_langs or lg in focus_langs:
                    by_lang_ans[lg[:2]].append(len(txt))
                if r.get("finish_reason") == "length" or r.get("truncated"):
                    trunc += 1
                rc = r.get("reasoning") or r.get("reasoning_content") or ""
                if isinstance(rc, str) and rc:
                    thk_all.append(len(rc))
                    if lg[:2] in focus_langs or lg in focus_langs:
                        by_lang_thk[lg[:2]].append(len(rc))
        if ans_all:
            out[bench] = {
                "answer_chars": summarize(ans_all),
                "think_chars": summarize(thk_all),
                "trunc_pct": round(100.0 * trunc / len(ans_all), 2),
                "focus_langs_answer_mean": {k: round(sum(v) / len(v), 1) for k, v in sorted(by_lang_ans.items()) if v},
                "focus_langs_think_p90": {
                    k: sorted(v)[int(len(v) * 0.90)] for k, v in sorted(by_lang_thk.items()) if v
                },
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit response & <think> lengths across Canary eval runs.")
    ap.add_argument("--canary-root", required=True, type=Path, help="Directory containing <run_tag>/ subdirs")
    ap.add_argument("--runs", nargs="+", required=True, help="Run tags to compare")
    ap.add_argument("--focus-langs", default="fr,es,it,de,nl,en", help="Comma-separated languages for per-lang breakout")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    focus = {x.strip().lower() for x in args.focus_langs.split(",") if x.strip()}
    results = {}
    for run in args.runs:
        rd = args.canary_root / run
        if not rd.exists():
            print(f"[SKIP] Missing {rd}")
            continue
        rep = audit_run(rd, focus)
        results[run] = rep
        print(f"\n=== {run} ===")
        for bk, stats in rep.items():
            ac = stats["answer_chars"]
            tc = stats["think_chars"]
            thk_str = f" | think mean={tc['mean']:.0f} p90={tc['p90']}" if tc.get("n") else ""
            print(
                f"  {bk:14s}: n={ac['n']:5d}  ans mean={ac['mean']:6.0f}ch p50={ac['p50']:5d} "
                f"p90={ac['p90']:5d} trunc={stats['trunc_pct']:4.2f}%{thk_str}"
            )
            if stats["focus_langs_answer_mean"]:
                print(f"    per-lang ans mean: {stats['focus_langs_answer_mean']}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
