#!/usr/bin/env python3
"""Generate 35-language drift outputs (DP=8 vLLM) and run GlotLID v3 + character-span screening.

Strictly separates:
  - Final-answer language drift (evaluated ONLY on post-</think> answer text in /think mode)
  - <think> language switching (tracked separately, never conflated with answer drift)
  - Length truncation (finish_reason == "length"), empty answers, unclosed <think>, stray tags,
    alien-script spans (CJK/Arabic/etc. outside code blocks), and tokens per usable answer.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fasttext
import httpx

fasttext.FastText.eprint = lambda *args, **kwargs: None

GLOTLID_PATH = "/shared_silo/scratch/models/glotlid/model_v3.bin"
CODE_BLOCK_RE = re.compile(r"```.*?```|`[^`\n]+`|https?://\S+", re.DOTALL)
ALIEN_SCRIPT_RE = re.compile(
    r"[\u4E00-\u9FFF\u3400-\u4DBF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0590-\u05FF"
    r"\u0900-\u097F\u0E00-\u0E7F\u10A0-\u10FF\u0530-\u058F]"
)
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
GREEK_RE = re.compile(r"[\u0370-\u03FF]")
CYRILLIC_ALLOWED = {"bg", "mk", "sr", "uk"}


def detect_alien_script(text: str, lang: str) -> str | None:
    clean = CODE_BLOCK_RE.sub(" ", text or "")
    if ALIEN_SCRIPT_RE.search(clean):
        return "always_alien_script"
    if lang not in CYRILLIC_ALLOWED and len(CYRILLIC_RE.findall(clean)) >= 4:
        return "unexpected_cyrillic"
    if lang != "el" and len(GREEK_RE.findall(clean)) >= 6:
        return "unexpected_greek"
    return None


def predict_lid(model: Any, text: str) -> tuple[str | None, float]:
    clean = " ".join(CODE_BLOCK_RE.sub(" ", text or "").split())
    if len(clean) < 20:
        return None, 0.0
    # Call C++ pybind11 predict directly to avoid fasttext + NumPy 2.0 copy=False ValueError
    preds = model.f.predict(clean[:4000], 1, 0.0, "")
    if not preds:
        return None, 0.0
    prob, lbl = preds[0]
    return lbl.replace("__label__", ""), float(prob)


def split_think(raw: str, reasoning_content: str | None, mode: str) -> tuple[str, str, bool, bool]:
    """Return (think_text, answer_text, unclosed_think, stray_think_tag)."""
    raw = raw or ""
    rc = reasoning_content or ""
    if mode == "nothink":
        stray = ("<think>" in raw) or ("</think>" in raw) or bool(rc.strip())
        ans = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        return rc, ans, False, stray
    # /think mode
    if rc:
        # vLLM reasoning parser already separated reasoning_content & content
        unclosed = (not raw.strip()) and bool(rc.strip())
        return rc.strip(), raw.strip(), unclosed, False
    if "</think>" in raw:
        before, after = raw.split("</think>", 1)
        think = before.replace("<think>", "", 1).strip()
        return think, after.strip(), False, False
    if "<think>" in raw:
        return raw.replace("<think>", "", 1).strip(), "", True, False
    return "", raw.strip(), False, False


async def generate_mode(
    prompts: list[dict[str, Any]],
    urls: list[str],
    model_name: str,
    mode: str,
    out_path: Path,
    concurrency_per_replica: int = 32,
) -> list[dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                r = json.loads(line)
                if not r.get("error"):
                    existing[r["prompt_id"]] = r

    todo = [p for p in prompts if p["prompt_id"] not in existing]
    print(f"[{mode}] {len(existing)} cached, {len(todo)} remaining across {len(urls)} replicas", flush=True)

    max_tokens = 2048 if mode == "nothink" else 8192
    extra_body = {"chat_template_kwargs": {"enable_thinking": (mode == "think")}}
    sem = asyncio.Semaphore(len(urls) * concurrency_per_replica)
    lock = asyncio.Lock()
    done_cnt = 0
    t0 = time.time()

    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
        async def run_one(idx: int, rec: dict[str, Any]) -> dict[str, Any]:
            nonlocal done_cnt
            url = urls[idx % len(urls)]
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": rec["prompt"]}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "extra_body": extra_body,
            }
            last_err = None
            for attempt in range(3):
                try:
                    async with sem:
                        resp = await client.post(f"{url}/chat/completions", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    ch = data["choices"][0]
                    msg = ch.get("message") or {}
                    raw = msg.get("content") or ""
                    rc = msg.get("reasoning_content")
                    usage = data.get("usage") or {}
                    out = {
                        "prompt_id": rec["prompt_id"],
                        "lang": rec["lang"],
                        "lang_group": rec["lang_group"],
                        "allowed_glotlid": rec["allowed_glotlid"],
                        "stratum": rec["stratum"],
                        "cohort": rec["cohort"],
                        "mode": mode,
                        "finish_reason": ch.get("finish_reason"),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "raw_content": raw,
                        "reasoning_content": rc,
                        "error": None,
                    }
                    async with lock:
                        with out_path.open("a", encoding="utf-8") as fw:
                            fw.write(json.dumps(out, ensure_ascii=False) + "\n")
                        done_cnt += 1
                        if done_cnt % 500 == 0 or done_cnt == len(todo):
                            dt = time.time() - t0
                            print(f"  [{mode}] {done_cnt}/{len(todo)} done ({done_cnt/max(dt,1):.1f} req/s)", flush=True)
                    return out
                except Exception as e:
                    last_err = str(e)
                    await asyncio.sleep(2 * (attempt + 1))
            out = {
                "prompt_id": rec["prompt_id"],
                "lang": rec["lang"],
                "lang_group": rec["lang_group"],
                "allowed_glotlid": rec["allowed_glotlid"],
                "stratum": rec["stratum"],
                "cohort": rec["cohort"],
                "mode": mode,
                "finish_reason": "error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "raw_content": "",
                "reasoning_content": None,
                "error": last_err,
            }
            async with lock:
                with out_path.open("a", encoding="utf-8") as fw:
                    fw.write(json.dumps(out, ensure_ascii=False) + "\n")
            return out

        if todo:
            await asyncio.gather(*(run_one(i, r) for i, r in enumerate(todo)))

    # Reload cleanly deduplicated by prompt_id (latest wins)
    final: dict[str, dict[str, Any]] = {}
    with out_path.open() as f:
        for line in f:
            r = json.loads(line)
            final[r["prompt_id"]] = r
    return [final[p["prompt_id"]] for p in prompts if p["prompt_id"] in final]


def screen_mode(records: list[dict[str, Any]], lid_model: Any, screened_path: Path) -> dict[str, Any]:
    by_stratum = defaultdict(lambda: defaultdict(int))
    by_lang = defaultdict(lambda: defaultdict(int))
    by_cohort = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    usable_tokens = 0
    usable_n = 0

    with screened_path.open("w", encoding="utf-8") as fw:
        for r in records:
            mode = r["mode"]
            lang = r["lang"]
            allowed = set(r["allowed_glotlid"])
            think_txt, ans_txt, unclosed, stray = split_think(r.get("raw_content", ""), r.get("reasoning_content"), mode)
            trunc = (r.get("finish_reason") == "length")
            empty = (len(ans_txt.strip()) < 5)
            ans_lid, ans_conf = predict_lid(lid_model, ans_txt)
            ans_drift = (ans_lid is not None) and (ans_lid not in allowed) and (ans_conf >= 0.50)
            think_lid, think_conf = predict_lid(lid_model, think_txt) if think_txt else (None, 0.0)
            think_switched = (think_lid is not None) and (think_lid not in allowed) and (think_conf >= 0.50)
            alien = detect_alien_script(ans_txt, lang)
            usable = (not empty) and (not trunc) and (not unclosed) and (r.get("error") is None)

            enriched = {
                **r,
                "think_text": think_txt,
                "answer_text": ans_txt,
                "unclosed_think": unclosed,
                "stray_think_tag": stray,
                "truncated": trunc,
                "empty_answer": empty,
                "answer_lid": ans_lid,
                "answer_lid_conf": round(ans_conf, 4),
                "answer_drift": ans_drift,
                "think_lid": think_lid,
                "think_lid_conf": round(think_conf, 4),
                "think_switched": think_switched,
                "alien_script": alien,
                "usable_answer": usable,
            }
            fw.write(json.dumps(enriched, ensure_ascii=False) + "\n")

            for bucket in (totals, by_stratum[r["stratum"]], by_lang[lang], by_cohort[r["cohort"]]):
                bucket["n"] += 1
                if r.get("error"):
                    bucket["error"] += 1
                if trunc:
                    bucket["truncated"] += 1
                if empty:
                    bucket["empty_answer"] += 1
                if unclosed:
                    bucket["unclosed_think"] += 1
                if stray:
                    bucket["stray_think_tag"] += 1
                if ans_lid is not None:
                    bucket["lid_scored"] += 1
                    if ans_drift:
                        bucket["answer_drift"] += 1
                if think_lid is not None:
                    bucket["think_lid_scored"] += 1
                    if think_switched:
                        bucket["think_switched"] += 1
                if alien:
                    bucket["alien_script"] += 1
                if usable:
                    bucket["usable"] += 1
            if usable:
                usable_tokens += int(r.get("completion_tokens") or 0)
                usable_n += 1

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den else 0.0

    def summarize_bucket(b: dict[str, int]) -> dict[str, Any]:
        n = b["n"]
        return {
            "n": n,
            "answer_drift_pct": pct(b["answer_drift"], max(1, b["lid_scored"])),
            "answer_drift_count": b["answer_drift"],
            "lid_scored": b["lid_scored"],
            "think_switched_pct": pct(b["think_switched"], max(1, b["think_lid_scored"])),
            "truncated_pct": pct(b["truncated"], n),
            "empty_answer_pct": pct(b["empty_answer"], n),
            "unclosed_think_pct": pct(b["unclosed_think"], n),
            "stray_think_tag_pct": pct(b["stray_think_tag"], n),
            "alien_script_pct": pct(b["alien_script"], n),
            "usable_pct": pct(b["usable"], n),
        }

    return {
        "overall": {
            **summarize_bucket(totals),
            "avg_tokens_per_usable": round(usable_tokens / max(1, usable_n), 1),
        },
        "by_cohort": {k: summarize_bucket(v) for k, v in sorted(by_cohort.items())},
        "by_stratum": {k: summarize_bucket(v) for k, v in sorted(by_stratum.items())},
        "by_lang": {k: summarize_bucket(v) for k, v in sorted(by_lang.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--api-bases", type=str, required=True, help="Comma-separated vLLM /v1 URLs")
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(line) for line in args.prompts.open()]
    urls = [u.strip().rstrip("/") for u in args.api_bases.split(",") if u.strip()]

    nt_recs = asyncio.run(generate_mode(prompts, urls, args.model_name, "nothink", args.out_dir / "raw_nothink.jsonl"))
    th_recs = asyncio.run(generate_mode(prompts, urls, args.model_name, "think", args.out_dir / "raw_think.jsonl"))

    print("Loading GlotLID v3 for automated screening...", flush=True)
    lid_model = fasttext.load_model(GLOTLID_PATH)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "prompts_file": str(args.prompts),
        "n_prompts": len(prompts),
        "nothink": screen_mode(nt_recs, lid_model, args.out_dir / "screened_nothink.jsonl"),
        "think": screen_mode(th_recs, lid_model, args.out_dir / "screened_think.jsonl"),
    }
    (args.out_dir / "screen_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("=== 35L DRIFT SCREENING COMPLETE ===", flush=True)
    print("NOTHINK:", json.dumps(summary["nothink"]["overall"]), flush=True)
    print("THINK:  ", json.dumps(summary["think"]["overall"]), flush=True)


if __name__ == "__main__":
    main()
