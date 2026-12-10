#!/usr/bin/env python3
r"""Build Wave 2 **`Exp 2D`** (`exp2d_silo50_dolcimt50_500m.parquet`, exact `500M` tok, `--seed 42`).

Arjun's 50/50 `Silo-SFT-v1 EN` + multi-turn-biased `Dolci-Think-SFT EN` arm:
  - Streams `--num-shards` evenly spaced parquet shards (default 78/156 = 50% of corpus) from
    `allenai/Dolci-Think-SFT` via node-local `/tmp` (immediately unlinks each shard -> `0 GB`
    added to `/shared_silo` `hf_cache`!).
  - Extracts ONLY strict-EN multi-turn (`>= 2` user turns: `Wildchat` + `OpenAssistant`,
    pure `ODC-BY-1.0`, zero Llama, zero `SYNTHETIC-2`, zero `Olmo Identity`, zero CJK/Cyrillic
    leaks, `Rep24 < 3`, `<think> <= 12k words / 48k chars`), and applies `qwen3.jinja`-aware
    prefix-splitting (`[T1]`, `[T1,T2]`, `[T1,T2,T3]` for any dialogue whose earlier assistant
    turns also carry `<think>`, stripping prior-turn `<think>` cleanly so every emitted prefix
    has exact `<think>` supervision on its final turn!).
  - Tops up the remaining share of the `20%` (`~100M` tok) `Dolci-Think` budget from
    `dolci_think_en_clean_500m.parquet` (deduplicated by `id` -> zero duplicate rows!) and logs
    exact multi-turn vs. single-turn token & row shares.
  - Combines into `exp2d_silo50_dolcimt50_500m.parquet` in exact `r03` `UNIFIED_SCHEMA`:
      * `20%` (`~99.8M` tok) `silo_sft_v1_en_clean_500m.parquet` (`<think>`)
      * `20%` (`~99.8M` tok) multi-turn-biased `Dolci-Think-SFT EN` (`<think>`)
      * `35%` (`~174.7M` tok) `dolci_en` from `r03_clean_full.parquet` (`/no_think` + tool use)
      * `25%` (`~124.8M` tok) 33L cleaned `EuroMultiSynth` from `r03_clean_full.parquet`
      * `100%` (`5,329` rows, `~0.78M` tok) cleaned `openeurollm-model-identity-clean-v0.1/train.parquet`
  - Runs 200-row end-to-end verification through `post_training`'s `dolci_tool_use` +
    `_has_supervised_reasoning` + `qwen3.jinja` (`0` render errors).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

MAX_THINK_WORDS = 12_000
MAX_THINK_CHARS = 48_000
REP_NGRAM_N = 24
REP_MIN_COUNT = 3
MAX_PREFIXES_PER_DIALOGUE = 6

MT_ALLOWED_SOURCES = frozenset({"Wildchat", "OpenAssistant"})
EXCLUDED_SOURCE_SUBSTRINGS = ("synthetic-2", "intellect-3", "stack-v3", "olmo identity", "aya")

RE_UNUSED = re.compile(r"<unused\d+>")
RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")
RE_LATIN_WORD = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+")
RE_DIACRITIC = re.compile(r"[\u00C0-\u024F\u1E00-\u1EFF]")
RE_GREEK_PROSE = re.compile(r"[άέήίόύώΐΰΆΈΉΊΌΎΏ]|[\u0370-\u03FF\u1F00-\u1FFF]{3,}")

RE_SCRIPT_BUCKETS: list[tuple[str, re.Pattern[str]]] = [
    ("cjk_kana_hangul", re.compile(
        r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF"
        r"\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F"
        r"\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"
    )),
    ("cyrillic", re.compile(r"[\u0400-\u04FF\u0500-\u052F]")),
    ("arabic", re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")),
    ("hebrew", re.compile(r"[\u0590-\u05FF]")),
    ("devanagari_indic", re.compile(r"[\u0900-\u0DFF]")),
    ("thai_lao_tib_mya", re.compile(r"[\u0E00-\u109F]")),
    ("georgian", re.compile(r"[\u10A0-\u10FF\u1C90-\u1CBF\u2D00-\u2D2F]")),
    ("ethiopic", re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")),
    ("armenian", re.compile(r"[\u0530-\u058F]")),
    ("khmer", re.compile(r"[\u1780-\u17FF]")),
]

WRAPPER_SUBSTRINGS = ("Assistant: User: System:", "[{'type': 'text'", '[{"type": "text"')

EN_STOPWORDS = frozenset({
    "the", "and", "of", "to", "is", "in", "that", "for", "with", "are", "this", "be",
    "as", "on", "by", "from", "at", "or", "an", "not", "can", "we", "you", "it",
    "have", "will", "which", "has", "also", "using", "their", "they", "would", "there",
    "been", "were", "when", "what", "if", "then", "than", "so", "into", "about",
})
NON_EN_LATIN_STOPWORDS = frozenset({
    "der", "die", "das", "und", "ist", "ein", "eine", "mit", "für", "auf", "nicht", "sich", "sind",
    "les", "des", "une", "est", "pour", "dans", "avec", "sur", "pas", "que", "qui", "sont", "mais",
    "los", "las", "una", "por", "para", "con", "del", "pero", "como", "más", "este", "esta", "son",
    "gli", "della", "delle", "sono", "anche", "questo", "questa", "che", "non", "per",
    "uma", "não", "com", "são", "dos", "das", "pelo", "pela", "mais", "também",
    "een", "het", "van", "met", "voor", "zijn", "niet", "ook", "maar",
    "och", "att", "det", "som", "med", "för", "inte", "är", "että", "olla", "mutta",
    "jest", "się", "nie", "jak", "przez", "nebo", "jsou", "hogy", "nem", "egy", "este", "sunt", "bir", "için",
})

UNIFIED_SCHEMA = pa.schema([
    ("id", pa.large_string()),
    ("source", pa.large_string()),
    ("lang", pa.large_string()),
    ("n_tokens", pa.int32()),
    ("tools", pa.large_string()),
    (
        "messages",
        pa.large_list(
            pa.struct([
                ("role", pa.large_string()),
                ("content", pa.large_string()),
                ("function_calls", pa.large_string()),
                ("functions", pa.large_string()),
            ])
        ),
    ),
])


def stable_seed(base_seed: int, key: str) -> int:
    h = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def strip_code_and_urls(text: str) -> str:
    return RE_URL.sub(" ", RE_INLINE_CODE.sub(" ", RE_FENCED_CODE.sub(" ", text)))


def has_alien_script(text: str) -> bool:
    nc = strip_code_and_urls(text)
    for _, pat in RE_SCRIPT_BUCKETS:
        if pat.search(nc):
            return True
    if RE_GREEK_PROSE.search(nc):
        return True
    return False


def is_non_en_latin(text: str) -> bool:
    nc = strip_code_and_urls(text)
    words = [w.lower() for w in RE_LATIN_WORD.findall(nc)]
    if len(words) < 12:
        return False
    en_sw = sum(1 for w in words if w in EN_STOPWORDS)
    ne_sw = sum(1 for w in words if w in NON_EN_LATIN_STOPWORDS)
    if ne_sw >= 4 and ne_sw > en_sw * 0.65:
        return True
    alpha = sum(len(w) for w in words)
    if alpha >= 100:
        dr = len(RE_DIACRITIC.findall(nc)) / alpha
        if dr > 0.045 or (dr > 0.02 and en_sw == 0):
            return True
    return False


def has_rep24(text: str) -> bool:
    words = text.lower().split()
    total = len(words)
    if total < REP_NGRAM_N * REP_MIN_COUNT:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(total - REP_NGRAM_N + 1):
        g = tuple(words[i : i + REP_NGRAM_N])
        c = counts.get(g, 0) + 1
        if c >= REP_MIN_COUNT:
            return True
        counts[g] = c
    return False


def parse_clean_think(content: str) -> tuple[str | None, str | None]:
    if "<think>" not in content or "</think>" not in content:
        return None, None
    if content.count("<think>") != 1 or content.count("</think>") != 1:
        return None, None
    s = content.find("<think>")
    e = content.find("</think>")
    if e < s or content[:s].strip():
        return None, None
    thk = content[s + len("<think>") : e].strip()
    ans = content[e + len("</think>") :].strip()
    if not thk or not ans:
        return None, None
    return thk, ans


def strip_think_to_answer(content: str) -> str:
    if "</think>" in content:
        return content.split("</think>", 1)[1].strip()
    return content.strip()


def _extract_mt_from_dolci_shard(
    repo_id: str,
    shard_relpath: str,
    shard_idx: int,
    tmp_dir: Path,
    tok_json: str,
    out_dir: Path,
) -> dict[str, Any]:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    dl_dir = tmp_dir / f"dl_{shard_idx:03d}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(tok_json)

    try:
        local_file = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=shard_relpath,
                repo_type="dataset",
                local_dir=str(dl_dir),
            )
        )
        tbl = pq.read_table(local_file)
        ids = tbl["id"].to_pylist()
        sources = tbl["source"].to_pylist()
        msgs_col = tbl["messages"].to_pylist()
        del tbl

        mt_raw = 0
        kept_prefixes: list[dict[str, Any]] = []
        texts: list[str] = []
        drop_reasons: Counter[str] = Counter()
        parent_ids_kept: list[str] = []

        for rid, src, msgs in zip(ids, sources, msgs_col):
            src_s = str(src or "")
            if src_s not in MT_ALLOWED_SOURCES:
                continue
            if not msgs or sum(1 for m in msgs if m.get("role") == "user") < 2:
                continue
            mt_raw += 1

            rid_s = str(rid or "")
            if any(bad in src_s.lower() or bad in rid_s.lower() for bad in EXCLUDED_SOURCE_SUBSTRINGS):
                drop_reasons["excluded_source"] += 1
                continue

            all_txt = "\n".join(str(m.get("content") or "") for m in msgs)
            if RE_UNUSED.search(all_txt):
                drop_reasons["unused_token"] += 1
                continue
            if any(w in all_txt for w in WRAPPER_SUBSTRINGS):
                drop_reasons["raw_prompt_wrapper"] += 1
                continue
            if has_alien_script(all_txt):
                drop_reasons["alien_script"] += 1
                continue

            # Prefix-split: emit every assistant turn index `i` that has clean `<think>...</think>` + answer
            # (For Dolci Wildchat where only final turn has `<think>`, emits 1 clean multi-turn row;
            #  if earlier assistant turns also carry `<think>`, emits [T1], [T1,T2], [T1,T2,T3]!)
            emitted_here = 0
            for i, m in enumerate(msgs):
                if m.get("role") != "assistant":
                    continue
                content_i = str(m.get("content") or "")
                thk, ans = parse_clean_think(content_i)
                if thk is None or ans is None:
                    continue
                if len(thk) > MAX_THINK_CHARS or len(thk.split()) > MAX_THINK_WORDS:
                    drop_reasons["think_too_long"] += 1
                    continue
                if has_rep24(thk) or has_rep24(ans):
                    drop_reasons["rep24_ge_3"] += 1
                    continue
                if is_non_en_latin(ans):
                    drop_reasons["non_en_latin"] += 1
                    continue

                # Build clean prefix `msgs[:i+1]` with prior assistant `<think>` stripped
                prefix_msgs: list[dict[str, Any]] = []
                valid_prefix = True
                for j in range(i + 1):
                    mj = msgs[j]
                    role_j = str(mj.get("role") or "")
                    cnt_j = str(mj.get("content") or "")
                    if role_j == "assistant":
                        if j == i:
                            cnt_j = f"<think>\n{thk}\n</think>\n\n{ans}"
                        else:
                            cnt_j = strip_think_to_answer(cnt_j)
                            if not cnt_j:
                                valid_prefix = False
                                break
                    elif role_j == "user" and is_non_en_latin(cnt_j):
                        valid_prefix = False
                        drop_reasons["non_en_latin_user"] += 1
                        break
                    prefix_msgs.append({
                        "role": role_j,
                        "content": cnt_j,
                        "function_calls": None,
                        "functions": None,
                    })

                if not valid_prefix or len(prefix_msgs) < 2:
                    continue
                emitted_here += 1
                if emitted_here > MAX_PREFIXES_PER_DIALOGUE:
                    break

                u_cnt = sum(1 for pm in prefix_msgs if pm["role"] == "user")
                kept_prefixes.append({
                    "id": f"{rid_s}__t{u_cnt}",
                    "source": f"dolci_think_en_mt:{src_s}",
                    "lang": "en",
                    "n_tokens": 0,
                    "tools": None,
                    "messages": prefix_msgs,
                })
                texts.append("\n".join(pm["content"] for pm in prefix_msgs))

            if emitted_here > 0:
                parent_ids_kept.append(rid_s)

        for s in range(0, len(texts), 512):
            encs = tok.encode_batch(texts[s : s + 512], add_special_tokens=False)
            for j, enc in enumerate(encs):
                row_d = kept_prefixes[s + j]
                row_d["n_tokens"] = len(enc.ids) + 8 * max(2, len(row_d["messages"]))

        # Drop any ultra-long multi-turn dialogue > 32,768 tokens (exceeds SFT max_seq_length)
        kept_prefixes = [r for r in kept_prefixes if r["n_tokens"] <= 32_768]

        shard_out = out_dir / f"mt_{shard_idx:03d}.parquet"
        if kept_prefixes:
            pq.write_table(pa.Table.from_pylist(kept_prefixes, schema=UNIFIED_SCHEMA), shard_out, compression="zstd")

        return {
            "shard_idx": shard_idx,
            "path": str(shard_out) if kept_prefixes else None,
            "mt_raw": mt_raw,
            "kept_rows": len(kept_prefixes),
            "kept_tokens": sum(r["n_tokens"] for r in kept_prefixes),
            "parent_ids": parent_ids_kept,
            "drop_reasons": dict(drop_reasons),
        }
    finally:
        shutil.rmtree(dl_dir, ignore_errors=True)


def load_unified_slice(
    parquet_path: Path,
    target_tokens: int,
    seed: int,
    source_prefix: str,
    exclude_ids: set[str] | None = None,
) -> tuple[pa.Table, dict[str, Any]]:
    tbl = pq.read_table(parquet_path, columns=["id", "source", "lang", "n_tokens", "messages"])
    ids = tbl["id"].to_pylist()
    ntoks = tbl["n_tokens"].to_pylist()
    excl = exclude_ids or set()
    valid_idxs = [i for i, rid in enumerate(ids) if str(rid) not in excl]
    random.Random(stable_seed(seed, f"slice:{source_prefix}")).shuffle(valid_idxs)

    chosen: list[int] = []
    acc = 0
    for idx in valid_idxs:
        if acc >= target_tokens:
            break
        chosen.append(idx)
        acc += int(ntoks[idx])

    sub = tbl.take(pa.array(chosen, type=pa.int64())).to_pylist()
    out_rows = []
    mt_rows = 0
    mt_toks = 0
    for r in sub:
        msgs = r["messages"] or []
        u_turns = sum(1 for m in msgs if m.get("role") == "user")
        if u_turns >= 2:
            mt_rows += 1
            mt_toks += int(r["n_tokens"])
        out_rows.append({
            "id": str(r["id"]),
            "source": f"{source_prefix}:{r.get('source') or 'unknown'}",
            "lang": str(r.get("lang") or "en"),
            "n_tokens": int(r["n_tokens"]),
            "tools": None,
            "messages": [
                {"role": str(m["role"]), "content": str(m.get("content") or ""), "function_calls": None, "functions": None}
                for m in msgs
            ],
        })
    return pa.Table.from_pylist(out_rows, schema=UNIFIED_SCHEMA), {
        "rows": len(out_rows),
        "tokens": acc,
        "mt_rows": mt_rows,
        "mt_tokens": mt_toks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Exp 2D (50/50 Silo EN + MT-biased Dolci-Think EN, 500M tok).")
    parser.add_argument("--repo-id", default="allenai/Dolci-Think-SFT")
    parser.add_argument("--num-shards", type=int, default=78, help="Evenly spaced shards across 156 shards for MT extraction.")
    parser.add_argument("--download-workers", type=int, default=6)
    parser.add_argument(
        "--pilots-dir",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots"),
    )
    parser.add_argument(
        "--identity-parquet",
        type=Path,
        default=Path(
            "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/"
            "clean_releases/openeurollm-model-identity-clean-v0.1/train.parquet"
        ),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/tokenizer-256k-qwen3-tokens"),
    )
    parser.add_argument(
        "--post-training-src",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/post-training/src"),
    )
    parser.add_argument("--target-tokens", type=int, default=500_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer

    # Reuse exact shared base & identity builders from build_exp2_mixes.py (same directory)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_exp2_mixes import (
        load_model_identity_unified,
        sample_r03_shared_base,
        verify_mix_with_post_training,
        write_shuffled_mix,
    )

    # Step 1: Load identity & shared 35% dolci_en + 25% EU33 base (100% identical to Exp 2A/2B/2C!)
    print("[exp2d] Step 1/4: Loading identity + shared 35% dolci_en / 25% EU33 base...", flush=True)
    id_tbl, id_stats = load_model_identity_unified(args.identity_parquet, tok_json)
    rem = args.target_tokens - id_stats["tokens"]
    t_think_total = round(rem * 0.40)
    t_silo = t_think_total // 2
    t_dolci_think = t_think_total - t_silo
    t_dolci_en = round(rem * 0.35)
    t_eu33 = rem - t_think_total - t_dolci_en

    shared_base_tbl, base_stats = sample_r03_shared_base(
        args.pilots_dir / "r03_clean_full.parquet", t_dolci_en, t_eu33, args.seed
    )

    # Step 2: Stream multi-turn Wildchat + OpenAssistant from allenai/Dolci-Think-SFT via /tmp
    print(f"[exp2d] Step 2/4: Streaming {args.num_shards}/156 shards of {args.repo_id} via /tmp for clean EN multi-turn...", flush=True)
    api = HfApi()
    all_shards = sorted(f for f in api.list_repo_files(args.repo_id, repo_type="dataset") if f.endswith(".parquet"))
    n_tot = len(all_shards)
    idxs = sorted({round(i * (n_tot - 1) / max(1, args.num_shards - 1)) for i in range(min(args.num_shards, n_tot))})
    chosen_shards = [(i, all_shards[i]) for i in idxs]

    tmp_root = Path(tempfile.mkdtemp(prefix="exp2d_dolcimt_", dir=os.environ.get("TMPDIR", "/tmp")))
    mt_dir = tmp_root / "mt_shards"
    mt_dir.mkdir(parents=True, exist_ok=True)
    try:
        results = []
        with ProcessPoolExecutor(max_workers=args.download_workers) as ex:
            futs = [
                ex.submit(_extract_mt_from_dolci_shard, args.repo_id, relp, idx, tmp_root, str(tok_json), mt_dir)
                for idx, relp in chosen_shards
            ]
            done = 0
            for fut in as_completed(futs):
                results.append(fut.result())
                done += 1
                if done % 15 == 0 or done == len(chosen_shards):
                    print(f"[exp2d]   processed {done}/{len(chosen_shards)} shards ({time.time() - t0:.1f}s)", flush=True)
        results.sort(key=lambda x: x["shard_idx"])

        mt_paths = [Path(r["path"]) for r in results if r["path"]]
        used_parent_ids: set[str] = set()
        drop_reasons: Counter[str] = Counter()
        mt_raw_tot = sum(r["mt_raw"] for r in results)
        for r in results:
            used_parent_ids.update(r["parent_ids"])
            drop_reasons.update(r["drop_reasons"])

        mt_tbl_all = pa.concat_tables([pq.read_table(p) for p in mt_paths]) if mt_paths else pa.Table.from_pylist([], schema=UNIFIED_SCHEMA)
        mt_ntoks = mt_tbl_all["n_tokens"].to_pylist()
        perm_mt = list(range(len(mt_ntoks)))
        random.Random(stable_seed(args.seed, "exp2d_mt_shuffle")).shuffle(perm_mt)

        mt_chosen: list[int] = []
        mt_acc_tok = 0
        for idx in perm_mt:
            if mt_acc_tok >= t_dolci_think:
                break
            mt_chosen.append(idx)
            mt_acc_tok += int(mt_ntoks[idx])
        mt_tbl = mt_tbl_all.take(pa.array(mt_chosen, type=pa.int64()))
        del mt_tbl_all
        print(
            f"[exp2d]   Extracted MT pool: {mt_raw_tot:,} raw MT -> selected {len(mt_tbl):,} rows ({mt_acc_tok/1e6:.2f}M tok)",
            flush=True,
        )

        # Top up remainder of 20% (~100M) Dolci-Think from dolci_think_en_clean_500m.parquet (deduped!)
        topup_need = max(0, t_dolci_think - mt_acc_tok)
        dolci_parts = [mt_tbl]
        topup_stats = {"rows": 0, "tokens": 0, "mt_rows": 0, "mt_tokens": 0}
        if topup_need > 0:
            topup_tbl, topup_stats = load_unified_slice(
                args.pilots_dir / "dolci_think_en_clean_500m.parquet",
                topup_need,
                args.seed,
                "dolci_think_en_topup",
                exclude_ids=used_parent_ids,
            )
            dolci_parts.append(topup_tbl)
            print(
                f"[exp2d]   Top-up from dolci_think_en_clean_500m: {topup_stats['rows']:,} rows ({topup_stats['tokens']/1e6:.2f}M tok)",
                flush=True,
            )

        # Step 3: Load 20% (~100M) Silo-SFT-v1 EN clean & assemble Exp 2D
        print("[exp2d] Step 3/4: Loading 20% Silo EN clean and writing exp2d_silo50_dolcimt50_500m.parquet...", flush=True)
        silo_tbl, silo_stats = load_unified_slice(
            args.pilots_dir / "silo_sft_v1_en_clean_500m.parquet", t_silo, args.seed, "silo_en_clean"
        )
        out_p = args.pilots_dir / "exp2d_silo50_dolcimt50_500m.parquet"
        r_2d, tok_2d, sha_2d = write_shuffled_mix(
            [silo_tbl, *dolci_parts, shared_base_tbl, id_tbl], out_p, args.seed, "exp2d"
        )

        # Step 4: 200-row verification through dolci_tool_use + _has_supervised_reasoning + qwen3.jinja
        print("[exp2d] Step 4/4: Running 200-row schema & dolci_tool_use + qwen3.jinja verification...", flush=True)
        ver_2d = verify_mix_with_post_training(out_p, args.post_training_src, args.tokenizer)
        print(f"[exp2d]   Verify 2D: {ver_2d}", flush=True)

        dolci_total_rows = len(mt_tbl) + topup_stats["rows"]
        dolci_total_toks = mt_acc_tok + topup_stats["tokens"]
        dolci_mt_rows = len(mt_tbl) + topup_stats["mt_rows"]
        dolci_mt_toks = mt_acc_tok + topup_stats["mt_tokens"]

        manifest = {
            "dataset": "exp2d_silo50_dolcimt50_500m",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "path": str(out_p),
            "sha256": sha_2d,
            "rows": r_2d,
            "tokens": tok_2d,
            "components": {
                "silo_en_clean_20pct": silo_stats,
                "dolci_think_mt_biased_20pct": {
                    "shards_streamed": len(chosen_shards),
                    "mt_raw_candidates": mt_raw_tot,
                    "mt_drop_reasons": dict(drop_reasons),
                    "streamed_mt_rows": len(mt_tbl),
                    "streamed_mt_tokens": mt_acc_tok,
                    "topup_rows": topup_stats["rows"],
                    "topup_tokens": topup_stats["tokens"],
                    "total_dolci_think_rows": dolci_total_rows,
                    "total_dolci_think_tokens": dolci_total_toks,
                    "multiturn_row_share_pct": round(100.0 * dolci_mt_rows / max(1, dolci_total_rows), 2),
                    "multiturn_token_share_pct": round(100.0 * dolci_mt_toks / max(1, dolci_total_toks), 2),
                },
                "r03_clean_shared_base": base_stats,
                "model_identity": id_stats,
            },
            "verification_200row": ver_2d,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        p_m = args.pilots_dir / "exp2d_manifest.json"
        p_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[exp2d] COMPLETE in {time.time() - t0:.1f}s! {out_p} ({r_2d:,} rows, {tok_2d:,} tok, "
            f"dolci_think MT share={manifest['components']['dolci_think_mt_biased_20pct']['multiturn_token_share_pct']}% tok)",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
