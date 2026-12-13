#!/usr/bin/env python3
"""Evaluate OpenEuroLLM Lingsoft Fluency Benchmark (LFBx, 23 EU languages) via exact Cloze Formulation (CF).

Dataset: `openeurollm/multilingual-lingsoft-fluency-benchmark`
Variants evaluated:
  - `shared_manual` (8 human-annotated EU langs: cs, da, de, el, fi, it, sk, sv — 1,633 items)
  - `shared_auto`   (15 auto-labeled EU langs: bg, es, et, fr, ga, hr, hu, lt, lv, mt, nl, pl, pt, ro, sl — 2,962 items)
  -> Combined `shared_23l` = 4,595 items across all 23 European languages (uniform-guess baseline = 1/7 = 14.29%).
  - Optional `--include-broad`: also runs `broad_auto` (23 langs, 14,675 items).

Metric (verbatim from LFBx README):
  CF scores each of the 7 `candidate_texts` as a continuation of `preceding_context`
  using mean log-likelihood per character (`sum_logprob / len(candidate_text)`).
  Accuracy = fraction of items where `gold` has the highest log-likelihood per character.
  Works identically on Base, SFT, and RL checkpoints without chat-template bias.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SHARED_MANUAL_LANGS = ["cs", "da", "de", "el", "fi", "it", "sk", "sv"]
SHARED_AUTO_LANGS = ["bg", "es", "et", "fr", "ga", "hr", "hu", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "sl"]
ALL_23_LANGS = sorted(SHARED_MANUAL_LANGS + SHARED_AUTO_LANGS)


def load_lfbx_split(cache_dir: Path, variant: str, lang: str) -> list[dict[str, Any]]:
    sub = {
        "shared_manual": f"lfbx_shared_test_manuallabel/languages/{lang.upper()}/test.jsonl",
        "shared_auto": f"lfbx_shared_test_autolabel/languages/{lang.upper()}/test.jsonl",
        "broad_auto": f"lfbx_broad_test_autolabel/languages/{lang.upper()}/test.jsonl",
    }[variant]
    p = cache_dir / sub
    if not p.exists():
        raise FileNotFoundError(f"Missing LFBx file: {p}")
    rows = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@torch.inference_mode()
def score_continuations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    pairs: list[tuple[str, str]],
    batch_size: int = 32,
    max_length: int = 1024,
) -> list[float]:
    """Return total log-probability of each continuation given its prefix."""
    bos_id = tokenizer.bos_token_id
    encoded: list[tuple[int, list[int], int]] = []
    for idx, (prefix, cont) in enumerate(pairs):
        # Standard space/newline join matching natural passage flow
        sep = "\n" if prefix and not prefix.endswith(("\n", " ")) else ""
        full_prefix = prefix + sep
        p_ids = tokenizer.encode(full_prefix, add_special_tokens=False)
        f_ids = tokenizer.encode(full_prefix + cont, add_special_tokens=False)
        if bos_id is not None and (not f_ids or f_ids[0] != bos_id):
            p_ids = [bos_id] + p_ids
            f_ids = [bos_id] + f_ids
        if len(f_ids) > max_length:
            overflow = len(f_ids) - max_length
            f_ids = f_ids[overflow:]
            p_len = max(1, len(p_ids) - overflow)
        else:
            p_len = len(p_ids)
        # Ensure at least 1 continuation token is scored
        if p_len >= len(f_ids):
            p_len = max(1, len(f_ids) - 1)
        encoded.append((idx, f_ids, p_len))

    # Sort by length to minimize padding waste
    encoded.sort(key=lambda x: len(x[1]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    device = next(model.parameters()).device
    results = [0.0] * len(pairs)

    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_l = max(len(x[1]) for x in chunk)
        input_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        for bi, (_, ids, _) in enumerate(chunk):
            input_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[bi, : len(ids)] = 1

        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits[:, :-1, :]  # [B, L-1, V]
        targets = input_ids[:, 1:]       # [B, L-1]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, L-1]

        for bi, (orig_idx, ids, p_len) in enumerate(chunk):
            # Tokens at positions [p_len, len(ids)-1] are predicted at logit indices [p_len-1, len(ids)-2]
            c_start = max(0, p_len - 1)
            c_end = len(ids) - 1
            results[orig_idx] = float(tok_lp[bi, c_start:c_end].sum().item())

    return results


def eval_variant(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    cache_dir: Path,
    variant: str,
    langs: list[str],
    batch_size: int,
) -> dict[str, Any]:
    per_lang: dict[str, dict[str, Any]] = {}
    tot_correct = 0
    tot_n = 0
    tot_beats_orig_mt = 0
    tot_mt_pairs = 0

    for lang in langs:
        rows = load_lfbx_split(cache_dir, variant, lang)
        pairs: list[tuple[str, str]] = []
        row_slices: list[tuple[int, int, dict[str, Any]]] = []
        for r in rows:
            ctx = r.get("preceding_context") or ""
            cands = r["candidate_texts"]
            s0 = len(pairs)
            for c in cands:
                pairs.append((ctx, c))
            row_slices.append((s0, len(pairs), r))

        lps = score_continuations(model, tokenizer, pairs, batch_size=batch_size)
        correct = 0
        beats_mt = 0
        mt_cnt = 0
        for s0, s1, r in row_slices:
            cands = r["candidate_texts"]
            gold = int(r["gold"])
            norm_scores = [lps[s0 + i] / max(len(cands[i]), 1) for i in range(len(cands))]
            pred = max(range(len(norm_scores)), key=lambda i: norm_scores[i])
            if pred == gold:
                correct += 1
            # Also track gold vs original_mt pairwise win rate
            meta = r.get("options_metadata") or []
            mt_idxs = [i for i, m in enumerate(meta) if isinstance(m, dict) and m.get("method") == "original_mt"]
            if mt_idxs:
                mt_cnt += 1
                if norm_scores[gold] > norm_scores[mt_idxs[0]]:
                    beats_mt += 1

        n = len(rows)
        acc = 100.0 * correct / max(n, 1)
        mt_win = 100.0 * beats_mt / max(mt_cnt, 1) if mt_cnt else None
        per_lang[lang] = {
            "n": n,
            "cf_acc_pct": round(acc, 2),
            "gold_beats_orig_mt_pct": round(mt_win, 2) if mt_win is not None else None,
        }
        tot_correct += correct
        tot_n += n
        tot_beats_orig_mt += beats_mt
        tot_mt_pairs += mt_cnt

    macro_acc = sum(v["cf_acc_pct"] for v in per_lang.values()) / max(len(per_lang), 1)
    micro_acc = 100.0 * tot_correct / max(tot_n, 1)
    mt_macro = (
        sum(v["gold_beats_orig_mt_pct"] for v in per_lang.values() if v["gold_beats_orig_mt_pct"] is not None)
        / max(sum(1 for v in per_lang.values() if v["gold_beats_orig_mt_pct"] is not None), 1)
    )
    return {
        "n_langs": len(per_lang),
        "n_items": tot_n,
        "macro_cf_acc_pct": round(macro_acc, 2),
        "micro_cf_acc_pct": round(micro_acc, 2),
        "gold_beats_orig_mt_macro_pct": round(mt_macro, 2),
        "per_lang": per_lang,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--include-broad", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    sm = eval_variant(model, tok, args.cache_dir, "shared_manual", SHARED_MANUAL_LANGS, args.batch_size)
    sa = eval_variant(model, tok, args.cache_dir, "shared_auto", SHARED_AUTO_LANGS, args.batch_size)

    # Combined 23-language shared macro/micro
    all_pl = {**sm["per_lang"], **sa["per_lang"]}
    s23_macro = sum(v["cf_acc_pct"] for v in all_pl.values()) / len(all_pl)
    s23_items = sm["n_items"] + sa["n_items"]
    s23_micro = (sm["micro_cf_acc_pct"] * sm["n_items"] + sa["micro_cf_acc_pct"] * sa["n_items"]) / max(s23_items, 1)
    s23_mt = sum(v["gold_beats_orig_mt_pct"] for v in all_pl.values() if v["gold_beats_orig_mt_pct"] is not None) / len(all_pl)

    out: dict[str, Any] = {
        "schema_version": "oellm-lfbx-v1",
        "tag": args.tag,
        "model": args.model,
        "elapsed_s": round(time.time() - t0, 1),
        "shared_23l": {
            "n_langs": len(all_pl),
            "n_items": s23_items,
            "macro_cf_acc_pct": round(s23_macro, 2),
            "micro_cf_acc_pct": round(s23_micro, 2),
            "gold_beats_orig_mt_macro_pct": round(s23_mt, 2),
        },
        "shared_manual_8l": sm,
        "shared_auto_15l": sa,
    }
    if args.include_broad:
        out["broad_auto_23l"] = eval_variant(model, tok, args.cache_dir, "broad_auto", ALL_23_LANGS, args.batch_size)
        out["elapsed_s"] = round(time.time() - t0, 1)

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(
        f"DONE LFBx [{args.tag}] ({out['elapsed_s']}s): "
        f"shared_23l={out['shared_23l']['macro_cf_acc_pct']}% "
        f"(manual_8l={sm['macro_cf_acc_pct']}%, auto_15l={sa['macro_cf_acc_pct']}%, "
        f"gold>MT={out['shared_23l']['gold_beats_orig_mt_macro_pct']}%)"
    )


if __name__ == "__main__":
    main()
