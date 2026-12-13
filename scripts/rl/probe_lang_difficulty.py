#!/usr/bin/env python3
"""n=8 GlotLID-v3 language-consistency difficulty & variance probe for Prelude 9B RLVR.

Runs vLLM generation (`n=8`, `temp=0.7`, matching RL rollouts) in `/no_think` or `/think`
mode over a GlotLID-verified EU prompt JSONL (with optional `--shard-idx / --num-shards`
for embarrassingly parallel DP=8 execution across 8 GPUs on a single node), then scores
every rollout with GlotLID v3 using the exact `_score_language` rule from `prime-rl`'s
`language_reward`.

Answers whether LangOK failures are prompt-concentrated (high value from offline
difficulty filtering) vs. uniform sampling noise, and logs per-language/per-script
(`nob_Latn`, `nno_Latn`, `srp_Cyrl`, `srp_Latn`, etc.) failure histograms and drift targets.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

WS_RE = re.compile(r"\s+")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_MAX_DETECT_CHARS = 500
_MIN_TEXT_LEN = 10
_CONF_THRESHOLD = 0.50


def strip_user_prefix(prompt: str) -> str:
    p = prompt.strip()
    if p.lower().startswith("user:"):
        return p[5:].strip()
    return p


def extract_visible_answer(text: str, mode: str) -> tuple[str, bool]:
    """Return (visible_answer, think_closed_ok)."""
    if mode == "nothink":
        if "</think>" in text:
            return text.split("</think>", 1)[1].strip(), True
        return THINK_RE.sub("", text).strip(), True
    # think mode
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    if "<think>" in text:
        # Hit max_tokens inside <think> before closing
        return "", False
    return text.strip(), True


def generate_shard(args: argparse.Namespace) -> None:
    """Run pure vLLM generation inside container (no fasttext needed)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows: list[dict[str, Any]] = []
    with args.input_jsonl.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx % args.num_shards == args.shard_idx:
                rows.append(json.loads(line))
    if args.max_prompts and len(rows) > args.max_prompts:
        rows = rows[: args.max_prompts]

    tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
    enable_thinking = args.mode == "think"

    prompts_rendered: list[str] = []
    for r in rows:
        user_txt = strip_user_prefix(r["prompt"])
        msgs = [{"role": "user", "content": user_txt}]
        rendered = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompts_rendered.append(rendered)

    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    sp = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed + args.shard_idx,
    )
    outputs = llm.generate(prompts_rendered, sp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"raw_{args.mode}_{args.shard_idx:02d}.jsonl"
    with out_file.open("w", encoding="utf-8") as fout:
        for r, out in zip(rows, outputs):
            rec = {
                "prompt": r["prompt"],
                "lang": r.get("lang", ""),
                "glotlid_label": r.get("glotlid_label", ""),
                "source_pool": r.get("source_pool", ""),
                "mode": args.mode,
                "n": args.n,
                "completions": [comp.text for comp in out.outputs],
                "out_lens": [len(comp.token_ids) for comp in out.outputs],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} raw generation records to {out_file}")


def score_and_merge(args: argparse.Namespace) -> None:
    """Score all raw generation shards with GlotLID v3 on CPU and emit histograms."""
    import fasttext

    fasttext.FastText.eprint = lambda *a, **k: None
    lid = fasttext.load_model(str(args.lid_model))

    def detect(text: str) -> tuple[str, float]:
        s = WS_RE.sub(" ", text[:_MAX_DETECT_CHARS]).strip()
        if len(s) < _MIN_TEXT_LEN or not any(c.isalpha() for c in s):
            return "short", 0.0
        res = lid.f.predict(s, 1, 0.0, "\n")
        if not res:
            return "unknown", 0.0
        prob, label = res[0]
        return label.replace("__label__", ""), float(prob)

    raw_files = sorted(args.out_dir.glob(f"raw_{args.mode}_*.jsonl"))
    rows: list[dict[str, Any]] = []
    for p in raw_files:
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                user_txt = strip_user_prefix(r["prompt"])
                q_lbl, q_conf = detect(user_txt)
                expected_lbl = r.get("glotlid_label") or q_lbl

                scores: list[float] = []
                pred_labels: list[str] = []
                n_pass = 0
                n_fail = 0
                n_neutral = 0
                n_unclosed = 0
                out_lens = r.get("out_lens", [])

                for txt in r["completions"]:
                    vis, closed = extract_visible_answer(txt, args.mode)
                    if not closed:
                        n_unclosed += 1
                        scores.append(0.0)
                        pred_labels.append("unclosed_think")
                        n_fail += 1
                        continue
                    if len(vis.strip()) < _MIN_TEXT_LEN:
                        scores.append(1.0)
                        pred_labels.append("short_neutral")
                        n_neutral += 1
                        n_pass += 1
                        continue
                    a_lbl, a_conf = detect(vis)
                    pred_labels.append(a_lbl)
                    if q_conf < _CONF_THRESHOLD or a_conf < _CONF_THRESHOLD:
                        scores.append(1.0)
                        n_neutral += 1
                        n_pass += 1
                    elif a_lbl == expected_lbl:
                        scores.append(a_conf)
                        n_pass += 1
                    else:
                        scores.append(0.0)
                        n_fail += 1

                mean_s = sum(scores) / max(len(scores), 1)
                var_s = sum((x - mean_s) ** 2 for x in scores) / max(len(scores), 1)
                rows.append({
                    "prompt": r["prompt"],
                    "lang": r.get("lang", ""),
                    "glotlid_label": expected_lbl,
                    "source_pool": r.get("source_pool", ""),
                    "mode": args.mode,
                    "n": r.get("n", len(scores)),
                    "n_pass": n_pass,
                    "n_fail": n_fail,
                    "n_neutral": n_neutral,
                    "n_unclosed": n_unclosed,
                    "mean_lang_score": round(mean_s, 4),
                    "std_lang_score": round(math.sqrt(var_s), 4),
                    "avg_out_tokens": round(sum(out_lens) / max(len(out_lens), 1), 1),
                    "fail_labels": dict(Counter(l for l, s in zip(pred_labels, scores) if s == 0.0)),
                })

    merged_out = args.out_dir / f"probe_{args.mode}_merged.jsonl"
    with merged_out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    active_rows = [r for r in rows if 1 <= r["n_fail"] < r["n"]]
    with (args.out_dir / f"probe_{args.mode}_active_gradient.jsonl").open("w", encoding="utf-8") as f:
        for r in active_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_lbl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_lbl[r["glotlid_label"]].append(r)

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {}
        n_p = len(items)
        n_roll = sum(x["n"] for x in items)
        tot_fail = sum(x["n_fail"] for x in items)
        tot_unclosed = sum(x["n_unclosed"] for x in items)
        zero_fail = sum(1 for x in items if x["n_fail"] == 0)
        mixed = sum(1 for x in items if 1 <= x["n_fail"] < x["n"])
        all_fail = sum(1 for x in items if x["n_fail"] == x["n"])
        fail_from_2plus = sum(x["n_fail"] for x in items if x["n_fail"] >= 2)
        drift = Counter()
        for x in items:
            drift.update(x.get("fail_labels", {}))
        return {
            "n_prompts": n_p,
            "pass_rate_pct": round(100.0 * (n_roll - tot_fail) / max(n_roll, 1), 2),
            "fail_rate_pct": round(100.0 * tot_fail / max(n_roll, 1), 2),
            "unclosed_pct": round(100.0 * tot_unclosed / max(n_roll, 1), 2),
            "zero_fail_8of8_pct": round(100.0 * zero_fail / n_p, 1),
            "mixed_1to7_fail_pct": round(100.0 * mixed / n_p, 1),
            "all_8of8_fail_pct": round(100.0 * all_fail / n_p, 1),
            "prompts_with_any_fail": mixed + all_fail,
            "fails_from_2plus_fail_prompts_pct": round(100.0 * fail_from_2plus / max(tot_fail, 1), 1),
            "avg_out_tokens": round(sum(x["avg_out_tokens"] for x in items) / n_p, 1),
            "top_drift": drift.most_common(5),
        }

    per_label = {lbl: summarize(by_lbl[lbl]) for lbl in sorted(by_lbl.keys())}
    summary = {
        "mode": args.mode,
        "overall": summarize(rows),
        "per_glotlid_label": per_label,
        "worst_12_labels": sorted(
            [(lbl, s["pass_rate_pct"], s["mixed_1to7_fail_pct"], s["all_8of8_fail_pct"], s["n_prompts"])
             for lbl, s in per_label.items()],
            key=lambda x: x[1],
        )[:12],
    }
    sum_out = args.out_dir / f"probe_{args.mode}_summary.json"
    sum_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({
        "mode": args.mode,
        "overall": summary["overall"],
        "worst_12_labels": summary["worst_12_labels"],
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["generate", "score_merge"], required=True)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--input-jsonl", type=Path, default=None)
    ap.add_argument("--lid-model", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["nothink", "think"], required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    if args.action == "generate":
        generate_shard(args)
    else:
        score_and_merge(args)


if __name__ == "__main__":
    main()
