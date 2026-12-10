#!/usr/bin/env python3
r"""Build exact 500M-token Wave 2 hybrid SFT mixes (`Exp 2A`, `Exp 2B`, `Exp 2C`).

Assembles three paired, token-matched `500M`-token hybrid mixes (pinned `--seed 42`)
strictly aligned to `r03`'s exact Arrow schema (`id`, `source`, `lang`, `n_tokens`,
`tools`, `messages: list<struct<role, content, function_calls, functions>>`) so
`OpenEuroLLM/post-training`'s `transform: "dolci_tool_use"` converts `dolci_en` tool
rows cleanly while passing `silo_sft_v1`, `dolci_think`, `euromultisynth`, and
`model_identity` through 100% untouched, and `qwen3.jinja` + `thinking_conditioning=true`
renders both `<think>` and `/no_think` turns cleanly:

  1. `exp2a_silo_en_think_500m.parquet`:
       40% (~200M tok) cleaned `LumiOpen/Silo-SFT-v1 EN` (`<think>`)
     + 35% (~175M tok) `dolci_en` from `r03_clean_full.parquet` (`/no_think`, multi-turn + tools)
     + 25% (~125M tok) 33-lang balanced cleaned `EuroMultiSynth` from `r03_clean_full.parquet`
     + 100% (`5,329` rows, ~1M tok) cleaned `openeurollm-model-identity-clean-v0.1/train.parquet`

  2. `exp2b_dolci_think_en_500m.parquet`:
       40% (~200M tok) cleaned `allenai/Dolci-Think-SFT EN` (`<think>`, pure ODC-BY)
     + IDENTICAL 35% `dolci_en` + 25% 33L cleaned `EuroMultiSynth` + `5,329` `model-identity` rows

  3. `exp2c_silo_en_norep24_500m.parquet` (Before/After Cleaning Ablation for Silo-SFT-v1 EN):
       40% (~200M tok) raw `Silo-SFT-v1 EN` (`language == "en"`) dropping ONLY
       unspecified-license `PrimeIntellect/SYNTHETIC-2-SFT-verified` and structurally
       malformed `<think>`, while KEEPING `Rep24 >= 3` loops, raw prompt wrappers,
       CJK/Cyrillic leaks, and `>12k`-word traces!
     + IDENTICAL 35% `dolci_en` + 25% 33L cleaned `EuroMultiSynth` + `5,329` `model-identity` rows

Includes an end-to-end 200-row verification pass on every output parquet through
`post_training`'s actual `dolci_tool_use` transform, `_has_supervised_reasoning`, and
`qwen3.jinja` template (when `--post-training-src` is present).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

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

EXCLUDED_LICENSE_SOURCES = frozenset({
    "PrimeIntellect/SYNTHETIC-2-SFT-verified",
    "PrimeIntellect/INTELLECT-3-SFT",
    "HuggingFaceCode/stack-v3",
})

RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")
RE_CJK_KANA_HANGUL = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF"
    r"\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"
)
RE_CYRILLIC = re.compile(r"[\u0400-\u04FF\u0500-\u052F]")
WRAPPER_SUBSTRINGS = ("Assistant: User: System:", "[{'type': 'text'", '[{"type": "text"')

# Global state for Linux fork COW workers (Exp 2C raw Silo EN sampling)
_EXCLUDED_PIDS: set[str] = set()
_RAW_SILO_PATH: str = ""
_TOK_JSON_PATH: str = ""
_SAMPLE_RATE: float = 0.08
_SEED: int = 42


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


def make_byte_chunks(path: Path, num_chunks: int) -> list[tuple[int, int, int]]:
    size = path.stat().st_size
    step = max(1, size // num_chunks)
    offsets = [0]
    with path.open("rb") as f:
        for i in range(1, num_chunks):
            pos = i * step
            if pos >= size:
                break
            f.seek(pos)
            f.readline()
            nxt = f.tell()
            if nxt > offsets[-1] and nxt < size:
                offsets.append(nxt)
    offsets.append(size)
    return [(idx, offsets[idx], offsets[idx + 1]) for idx in range(len(offsets) - 1)]


def _find_excluded_pids_chunk(args: tuple[str, int, int]) -> set[str]:
    path_str, start, end = args
    bad: set[str] = set()
    with open(path_str, "rb") as f:
        f.seek(start)
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            # Fast byte pre-check before JSON parse (~10x faster!)
            if b"SYNTHETIC-2" not in line and b"INTELLECT-3" not in line and b"stack-v3" not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("source") in EXCLUDED_LICENSE_SOURCES:
                pid = d.get("prompt_id")
                if pid is not None:
                    bad.add(str(pid))
    return bad


def has_rep24(text: str) -> bool:
    words = text.lower().split()
    total = len(words)
    if total < 72:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(total - 23):
        g = tuple(words[i : i + 24])
        c = counts.get(g, 0) + 1
        if c >= 3:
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


def _sample_raw_silo_en_chunk(chunk_info: tuple[int, int, int]) -> dict[str, Any]:
    """Sample ~8% of raw Silo-SFT-v1 EN rows keeping Rep24/wrappers/leaks, dropping only SYNTHETIC-2 & broken <think>."""
    chunk_id, start, end = chunk_info
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = Tokenizer.from_file(_TOK_JSON_PATH)
    rng = random.Random(stable_seed(_SEED, f"exp2c_raw_silo:{chunk_id}"))

    rows: list[dict[str, Any]] = []
    texts: list[str] = []
    diag: Counter[str] = Counter()

    with open(_RAW_SILO_PATH, "rb") as f:
        f.seek(start)
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            # Quick pre-filter on language == "en"
            if b'"language": "en"' not in line and b'"language":"en"' not in line:
                continue
            if rng.random() >= _SAMPLE_RATE:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("language") != "en":
                continue

            pid = str(d.get("prompt_id") or "")
            if pid in _EXCLUDED_PIDS:
                diag["dropped_synthetic2"] += 1
                continue

            msgs = d.get("messages") or []
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                diag["dropped_malformed_msgs"] += 1
                continue

            thk, ans = parse_clean_think(str(msgs[-1].get("content") or ""))
            if thk is None or ans is None:
                diag["dropped_malformed_think"] += 1
                continue

            # Track diagnostics of intentionally KEPT noise in Exp 2C!
            all_txt = "\n".join(str(m.get("content") or "") for m in msgs)
            is_wrap = any(w in all_txt for w in WRAPPER_SUBSTRINGS)
            nc = RE_URL.sub(" ", RE_INLINE_CODE.sub(" ", RE_FENCED_CODE.sub(" ", thk + "\n" + ans)))
            is_cjk = bool(RE_CJK_KANA_HANGUL.search(nc))
            is_cyr = bool(RE_CYRILLIC.search(nc))
            is_long = len(thk) > 48_000 or len(thk.split()) > 12_000
            is_rep24 = has_rep24(thk) or has_rep24(ans)

            flags = []
            if is_rep24:
                diag["kept_with_rep24"] += 1
                flags.append("rep24")
            if is_wrap:
                diag["kept_with_wrapper"] += 1
                flags.append("wrap")
            if is_cjk:
                diag["kept_with_cjk"] += 1
                flags.append("cjk")
            if is_cyr:
                diag["kept_with_cyrillic"] += 1
                flags.append("cyr")
            if is_long:
                diag["kept_with_think_gt_cap"] += 1
                flags.append("long")

            norm_msgs = []
            for j, m in enumerate(msgs):
                role = str(m.get("role") or "")
                content = str(m.get("content") or "")
                if j == len(msgs) - 1 and role == "assistant":
                    content = f"<think>\n{thk}\n</think>\n\n{ans}"
                norm_msgs.append({
                    "role": role,
                    "content": content,
                    "function_calls": None,
                    "functions": None,
                })

            rows.append({
                "id": pid,
                "source": "silo_sft_v1_en_raw_norep24",
                "lang": "en",
                "n_tokens": 0,
                "tools": None,
                "messages": norm_msgs,
                "_flags": flags,
            })
            texts.append("\n".join(m["content"] for m in norm_msgs))

    # Batch tokenize
    for s in range(0, len(texts), 1024):
        encs = tok.encode_batch(texts[s : s + 1024], add_special_tokens=False)
        for j, enc in enumerate(encs):
            rows[s + j]["n_tokens"] = len(enc.ids) + 16

    return {"rows": rows, "diag": dict(diag)}


def to_unified_table(rows: list[dict[str, Any]]) -> pa.Table:
    clean_rows = [
        {
            "id": str(r["id"]),
            "source": str(r["source"]),
            "lang": str(r["lang"]),
            "n_tokens": int(r["n_tokens"]),
            "tools": None if r.get("tools") is None else str(r["tools"]),
            "messages": [
                {
                    "role": str(m["role"]),
                    "content": str(m.get("content") or ""),
                    "function_calls": None if m.get("function_calls") is None else str(m["function_calls"]),
                    "functions": None if m.get("functions") is None else str(m["functions"]),
                }
                for m in (r["messages"] or [])
            ],
        }
        for r in rows
    ]
    return pa.Table.from_pylist(clean_rows, schema=UNIFIED_SCHEMA)


def load_parquet_to_unified_slice(
    parquet_path: Path,
    target_tokens: int,
    seed: int,
    source_prefix: str,
) -> tuple[pa.Table, dict[str, Any]]:
    """Deterministically sample `target_tokens` from a clean EN `<think>` parquet in UNIFIED_SCHEMA."""
    tbl = pq.read_table(parquet_path, columns=["id", "source", "lang", "n_tokens", "messages"])
    ntoks = tbl["n_tokens"].to_pylist()
    perm = list(range(len(ntoks)))
    random.Random(stable_seed(seed, f"slice:{source_prefix}")).shuffle(perm)

    chosen: list[int] = []
    acc = 0
    for idx in perm:
        if acc >= target_tokens:
            break
        chosen.append(idx)
        acc += int(ntoks[idx])

    sub = tbl.take(pa.array(chosen, type=pa.int64()))
    del tbl
    py_rows = sub.to_pylist()
    del sub
    out_rows = []
    src_counts: Counter[str] = Counter()
    for r in py_rows:
        orig_src = str(r.get("source") or "unknown")
        src_counts[orig_src] += 1
        out_rows.append({
            "id": str(r["id"]),
            "source": f"{source_prefix}:{orig_src}",
            "lang": str(r.get("lang") or "en"),
            "n_tokens": int(r["n_tokens"]),
            "tools": None,
            "messages": [
                {
                    "role": str(m["role"]),
                    "content": str(m.get("content") or ""),
                    "function_calls": None,
                    "functions": None,
                }
                for m in (r["messages"] or [])
            ],
        })
    return to_unified_table(out_rows), {
        "rows": len(out_rows),
        "tokens": acc,
        "top_subsources": dict(src_counts.most_common(15)),
    }


def load_model_identity_unified(identity_parquet: Path, tok_json: Path) -> tuple[pa.Table, dict[str, Any]]:
    """Load all cleaned model-identity rows and compute exact Prelude 256k tokens in UNIFIED_SCHEMA."""
    tbl = pq.read_table(identity_parquet)
    rows_py = tbl.to_pylist()
    tok = Tokenizer.from_file(str(tok_json))
    texts = ["\n".join(str(m.get("content") or "") for m in (r.get("messages") or [])) for r in rows_py]
    encs = tok.encode_batch(texts, add_special_tokens=False)

    out_rows = []
    tot_tok = 0
    for r, enc in zip(rows_py, encs):
        msgs = r.get("messages") or []
        nt = len(enc.ids) + 8 * max(2, len(msgs))
        tot_tok += nt
        out_rows.append({
            "id": str(r.get("id") or ""),
            "source": "model_identity_clean_v0.1",
            "lang": str(r.get("language") or r.get("lang") or "en"),
            "n_tokens": nt,
            "tools": None,
            "messages": [
                {
                    "role": str(m["role"]),
                    "content": str(m.get("content") or ""),
                    "function_calls": None,
                    "functions": None,
                }
                for m in msgs
            ],
        })
    return to_unified_table(out_rows), {"rows": len(out_rows), "tokens": tot_tok}


def sample_r03_shared_base(
    r03_clean_full: Path,
    target_dolci_tokens: int,
    target_eu_tokens: int,
    seed: int,
) -> tuple[pa.Table, dict[str, Any]]:
    """Sample exact 35% dolci_en (preserving function_calls/functions!) + 25% balanced 33L EU from r03_clean_full."""
    pf = pq.ParquetFile(r03_clean_full)
    meta = pf.read(columns=["lang", "n_tokens"])
    langs = meta["lang"].to_pylist()
    ntoks = meta["n_tokens"].to_pylist()

    by_lang: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, (lg, nt) in enumerate(zip(langs, ntoks)):
        by_lang[lg or ""].append((idx, int(nt or 0)))

    eu_langs = sorted(lg for lg in by_lang.keys() if lg != "en")
    per_eu_target = round(target_eu_tokens / len(eu_langs))

    chosen_indices: list[int] = []
    per_lang_stats: dict[str, dict[str, int]] = {}

    # Sample EN (dolci_en)
    en_pool = list(by_lang["en"])
    random.Random(stable_seed(seed, "base_dolci_en")).shuffle(en_pool)
    en_acc_t = 0
    en_acc_r = 0
    for idx, nt in en_pool:
        if en_acc_t >= target_dolci_tokens:
            break
        chosen_indices.append(idx)
        en_acc_t += nt
        en_acc_r += 1
    per_lang_stats["en"] = {"rows": en_acc_r, "tokens": en_acc_t}

    # Sample 33 EU langs uniformly
    eu_tot_t = 0
    eu_tot_r = 0
    for lg in eu_langs:
        pool = list(by_lang[lg])
        random.Random(stable_seed(seed, f"base_eu:{lg}")).shuffle(pool)
        acc_t = 0
        acc_r = 0
        for idx, nt in pool:
            if acc_t >= per_eu_target:
                break
            chosen_indices.append(idx)
            acc_t += nt
            acc_r += 1
        per_lang_stats[lg] = {"rows": acc_r, "tokens": acc_t}
        eu_tot_t += acc_t
        eu_tot_r += acc_r

    chosen_indices.sort()
    # Read row-group-by-row-group for low memory footprint
    num_rgs = pf.metadata.num_row_groups
    rg_offsets = []
    off = 0
    for rg in range(num_rgs):
        rg_offsets.append(off)
        off += pf.metadata.row_group(rg).num_rows

    chosen_by_rg: dict[int, list[int]] = defaultdict(list)
    ptr = 0
    for gidx in chosen_indices:
        while ptr + 1 < num_rgs and gidx >= rg_offsets[ptr + 1]:
            ptr += 1
        chosen_by_rg[ptr].append(gidx - rg_offsets[ptr])

    tables = []
    for rg, local_idxs in sorted(chosen_by_rg.items()):
        sub = pf.read_row_group(rg).take(pa.array(local_idxs, type=pa.int64()))
        tables.append(sub.cast(UNIFIED_SCHEMA))

    base_tbl = pa.concat_tables(tables)
    return base_tbl, {
        "dolci_en_rows": en_acc_r,
        "dolci_en_tokens": en_acc_t,
        "eu_rows": eu_tot_r,
        "eu_tokens": eu_tot_t,
        "eu_languages_count": len(eu_langs),
        "per_lang_eu_min_tok": min(per_lang_stats[lg]["tokens"] for lg in eu_langs),
        "per_lang_eu_max_tok": max(per_lang_stats[lg]["tokens"] for lg in eu_langs),
    }


def write_shuffled_mix(tables: list[pa.Table], out_path: Path, seed: int, tag: str) -> tuple[int, int, str]:
    combined = pa.concat_tables(tables)
    n = len(combined)
    perm = list(range(n))
    random.Random(stable_seed(seed, f"mix_shuffle:{tag}")).shuffle(perm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    tot_toks = 0
    with pq.ParquetWriter(tmp_path, UNIFIED_SCHEMA, compression="zstd") as writer:
        for start in range(0, n, 40_000):
            idx_arr = pa.array(perm[start : start + 40_000], type=pa.int64())
            chunk = combined.take(idx_arr)
            tot_toks += sum(int(x or 0) for x in chunk["n_tokens"].to_pylist())
            writer.write_table(chunk)
    tmp_path.replace(out_path)
    return n, tot_toks, sha256_file(out_path)


def verify_mix_with_post_training(
    parquet_path: Path,
    post_training_src: Path,
    tokenizer_dir: Path,
    sample_size: int = 200,
) -> dict[str, Any]:
    """Run 200 stratified rows through `dolci_tool_use`, `_has_supervised_reasoning`, and `qwen3.jinja`."""
    if str(post_training_src) not in sys.path:
        sys.path.insert(0, str(post_training_src))

    from jinja2 import Environment
    from post_training.data.transforms import get_transform
    from post_training.methods.sft import _has_supervised_reasoning

    dolci_fn = get_transform("dolci_tool_use")
    qwen3_jinja_path = post_training_src / "post_training" / "chat_templates" / "templates" / "qwen3.jinja"
    env = Environment()
    # Replace TRL {% generation %}/{% endgeneration %} tags for standalone Jinja render check
    tpl_src = qwen3_jinja_path.read_text(encoding="utf-8")
    has_gen_markers = "{%- generation %}" in tpl_src or "{% generation %}" in tpl_src
    tpl_clean = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_src)
    tpl = env.from_string(tpl_clean)

    pf = pq.ParquetFile(parquet_path)
    # Collect stratified sample: tool rows + think rows + eu rows + identity rows
    tool_rows: list[dict[str, Any]] = []
    think_rows: list[dict[str, Any]] = []
    eu_rows: list[dict[str, Any]] = []
    id_rows: list[dict[str, Any]] = []
    dolci_plain_rows: list[dict[str, Any]] = []

    for rg in range(min(pf.metadata.num_row_groups, 10)):
        rows = pf.read_row_group(rg).to_pylist()
        for r in rows:
            msgs = r["messages"] or []
            src = r["source"] or ""
            if msgs and msgs[0].get("functions") and len(tool_rows) < 50:
                tool_rows.append(r)
            elif src.startswith("model_identity") and len(id_rows) < 30:
                id_rows.append(r)
            elif r["lang"] != "en" and len(eu_rows) < 40:
                eu_rows.append(r)
            elif msgs and "</think>" in (msgs[-1].get("content") or "") and len(think_rows) < 50:
                think_rows.append(r)
            elif src.startswith("dolci:") and len(dolci_plain_rows) < 30:
                dolci_plain_rows.append(r)
        if len(tool_rows) >= 50 and len(think_rows) >= 50 and len(eu_rows) >= 40 and len(id_rows) >= 30 and len(dolci_plain_rows) >= 30:
            break

    batch = (tool_rows + think_rows + eu_rows + id_rows + dolci_plain_rows)[:sample_size]
    converted_tools = 0
    dropped_bad_tool_calls = 0
    think_detected = 0
    nothink_detected = 0
    render_ok = 0
    render_errors: list[str] = []

    for r in batch:
        out = dolci_fn(r)
        msgs = out["messages"]
        tools_str = out["tools"]
        if not msgs:
            dropped_bad_tool_calls += 1
            continue
        if tools_str:
            converted_tools += 1
            tools_obj = json.loads(tools_str)
        else:
            tools_obj = None
        has_r = _has_supervised_reasoning(msgs)
        if has_r:
            think_detected += 1
        else:
            nothink_detected += 1
        try:
            rendered = tpl.render(
                messages=msgs,
                tools=tools_obj,
                add_generation_prompt=False,
                thinking_instruction="think" if has_r else "no_think",
            )
            if "<|im_start|>assistant" in rendered and "<|im_end|>" in rendered:
                render_ok += 1
            else:
                render_errors.append(f"missing_markers:{r['id']}")
        except Exception as exc:
            render_errors.append(f"{r['id']}:{type(exc).__name__}:{exc}")

    return {
        "checked_rows": len(batch),
        "schema_exact_match": pf.schema_arrow.equals(UNIFIED_SCHEMA),
        "qwen3_has_generation_markers": has_gen_markers,
        "tool_rows_sampled": len(tool_rows),
        "tool_rows_converted_by_dolci_tool_use": converted_tools,
        "tool_rows_dropped_by_dolci_tool_use": dropped_bad_tool_calls,
        "think_rows_detected_by_sft": think_detected,
        "nothink_rows_detected_by_sft": nothink_detected,
        "qwen3_render_ok": render_ok,
        "render_errors_count": len(render_errors),
        "render_errors_sample": render_errors[:5],
    }


def main() -> None:
    global _EXCLUDED_PIDS, _RAW_SILO_PATH, _TOK_JSON_PATH, _SAMPLE_RATE, _SEED

    parser = argparse.ArgumentParser(description="Build Wave 2 exact 500M-token hybrid SFT mixes (Exp 2A, 2B, 2C).")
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
        "--raw-silo-jsonl",
        type=Path,
        default=Path("/shared_silo/scratch/elaizosa/silo_sft_v1/train_sft.jsonl"),
    )
    parser.add_argument(
        "--orig-silo-jsonl",
        type=Path,
        default=Path("/shared_silo/scratch/datasets/SFT/rahul-sft-data/original/train.jsonl"),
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
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 8))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip rebuilding parquets; verify existing Exp 2 parquets (+ Wave 3 pools) and write exp2_mixes_manifest.json.",
    )
    args = parser.parse_args()

    t0 = time.time()
    if args.verify_only:
        print("[exp2] --verify-only: Running 200-row schema & dolci_tool_use + qwen3.jinja verification...", flush=True)
        p_2a = args.pilots_dir / "exp2a_silo_en_think_500m.parquet"
        p_2b = args.pilots_dir / "exp2b_dolci_think_en_500m.parquet"
        p_2c = args.pilots_dir / "exp2c_silo_en_norep24_500m.parquet"
        mixes_out: dict[str, Any] = {}
        for name, p in [
            ("exp2a_silo_en_think_500m", p_2a),
            ("exp2b_dolci_think_en_500m", p_2b),
            ("exp2c_silo_en_norep24_500m", p_2c),
        ]:
            t_meta = pq.read_table(p, columns=["n_tokens", "source", "lang"])
            ntoks = t_meta["n_tokens"].to_pylist()
            srcs = t_meta["source"].to_pylist()
            langs = t_meta["lang"].to_pylist()
            ver = verify_mix_with_post_training(p, args.post_training_src, args.tokenizer)
            src_toks: Counter[str] = Counter()
            for s, nt in zip(srcs, ntoks):
                grp = "dolci_en" if (s or "").startswith("dolci:") else ("eu_synthetic" if s == "synthetic" else (s or "").split(":")[0])
                src_toks[grp] += int(nt or 0)
            mixes_out[name] = {
                "path": str(p),
                "sha256": sha256_file(p),
                "rows": len(ntoks),
                "tokens": sum(int(x or 0) for x in ntoks),
                "distinct_langs": len(set(langs)),
                "group_tokens": dict(src_toks.most_common()),
                "verification_200row": ver,
            }
            print(f"[exp2]   {name}: rows={len(ntoks):,}, tok={sum(int(x or 0) for x in ntoks):,}, ver={ver}", flush=True)
        # Also verify Wave 3 ingredient parquets through the exact same dolci_tool_use + qwen3 pipeline!
        wave3_ver: dict[str, Any] = {}
        for wname in ("synth_lc_clean_no_idk_50m.parquet", "synth_lc_clean_with_idk_50m.parquet", "finepdfs_eu35_replay_30m.parquet"):
            wp = args.pilots_dir / wname
            if wp.exists():
                wave3_ver[wname] = verify_mix_with_post_training(wp, args.post_training_src, args.tokenizer, sample_size=100)
                print(f"[exp2]   Wave3 verify {wname}: {wave3_ver[wname]}", flush=True)
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "target_tokens_per_mix": args.target_tokens,
            "mixes": mixes_out,
            "wave3_ingredients_verification": wave3_ver,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        p_manifest = args.pilots_dir / "exp2_mixes_manifest.json"
        p_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[exp2] VERIFY COMPLETE in {time.time() - t0:.1f}s! Manifest: {p_manifest}", flush=True)
        return
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer

    # Step 1: Load cleaned model-identity (all 5,329 train rows)
    print("[exp2] Step 1/5: Loading & tokenizing cleaned model-identity (5,329 rows)...", flush=True)
    id_tbl, id_stats = load_model_identity_unified(args.identity_parquet, tok_json)
    print(f"[exp2]   model-identity: {id_stats['rows']:,} rows, {id_stats['tokens']:,} tok", flush=True)

    # Subtract model-identity tokens cleanly so each mix hits EXACT 500.0M tokens (40% think / 35% dolci / 25% EU)
    rem_budget = args.target_tokens - id_stats["tokens"]
    t_think = round(rem_budget * 0.40)
    t_dolci = round(rem_budget * 0.35)
    t_eu = rem_budget - t_think - t_dolci
    print(
        f"[exp2] Token budgets: think={t_think:,} (40%), dolci_en={t_dolci:,} (35%), "
        f"eu33={t_eu:,} (25%), identity={id_stats['tokens']:,} -> total={args.target_tokens:,}",
        flush=True,
    )

    # Step 2: Sample shared 35% dolci_en + 25% 33L cleaned EuroMultiSynth base (identical across 2A, 2B, 2C!)
    print("[exp2] Step 2/5: Sampling shared 35% dolci_en + 25% 33L EuroMultiSynth base...", flush=True)
    r03_clean_full = args.pilots_dir / "r03_clean_full.parquet"
    shared_base_tbl, base_stats = sample_r03_shared_base(r03_clean_full, t_dolci, t_eu, args.seed)
    print(
        f"[exp2]   shared base: dolci_en={base_stats['dolci_en_rows']:,} ({base_stats['dolci_en_tokens']/1e6:.2f}M tok), "
        f"eu33={base_stats['eu_rows']:,} ({base_stats['eu_tokens']/1e6:.2f}M tok)",
        flush=True,
    )

    # Step 3: Build Exp 2A (Silo-SFT-v1 EN clean) & Exp 2B (Dolci-Think-SFT EN clean)
    print("[exp2] Step 3/5: Building Exp 2A (Silo EN clean) and Exp 2B (Dolci-Think EN clean)...", flush=True)
    silo_clean_tbl, silo_clean_stats = load_parquet_to_unified_slice(
        args.pilots_dir / "silo_sft_v1_en_clean_500m.parquet", t_think, args.seed, "silo_en_clean"
    )
    p_2a = args.pilots_dir / "exp2a_silo_en_think_500m.parquet"
    r_2a, tok_2a, sha_2a = write_shuffled_mix([silo_clean_tbl, shared_base_tbl, id_tbl], p_2a, args.seed, "exp2a")
    del silo_clean_tbl
    print(f"[exp2]   Wrote {p_2a}: {r_2a:,} rows, {tok_2a:,} tok (sha256={sha_2a[:12]}...)", flush=True)

    dolci_think_tbl, dolci_think_stats = load_parquet_to_unified_slice(
        args.pilots_dir / "dolci_think_en_clean_500m.parquet", t_think, args.seed, "dolci_think_en_clean"
    )
    p_2b = args.pilots_dir / "exp2b_dolci_think_en_500m.parquet"
    r_2b, tok_2b, sha_2b = write_shuffled_mix([dolci_think_tbl, shared_base_tbl, id_tbl], p_2b, args.seed, "exp2b")
    del dolci_think_tbl
    print(f"[exp2]   Wrote {p_2b}: {r_2b:,} rows, {tok_2b:,} tok (sha256={sha_2b[:12]}...)", flush=True)

    # Step 4: Build Exp 2C (Silo-SFT-v1 EN before-cleaning ablation: drop ONLY SYNTHETIC-2 + malformed <think>)
    t4 = time.time()
    print("[exp2] Step 4/5: Sampling raw Silo-SFT-v1 EN for Exp 2C (keeping Rep24/wrappers/leaks, dropping SYNTHETIC-2)...", flush=True)
    orig_chunks = make_byte_chunks(args.orig_silo_jsonl, max(args.workers * 2, 64))
    ctx = mp.get_context("fork")
    bad_pids: set[str] = set()
    with ctx.Pool(processes=args.workers) as pool:
        for s_bad in pool.map(_find_excluded_pids_chunk, [(str(args.orig_silo_jsonl), s, e) for _, s, e in orig_chunks]):
            bad_pids.update(s_bad)
    print(f"[exp2]   Found {len(bad_pids):,} excluded-license prompt_ids in {time.time() - t4:.1f}s.", flush=True)

    _EXCLUDED_PIDS = bad_pids
    _RAW_SILO_PATH = str(args.raw_silo_jsonl)
    _TOK_JSON_PATH = str(tok_json)
    _SAMPLE_RATE = 0.04  # ~4% of 4.18M EN rows = ~167k rows ≈ ~520M tok (> 2.5x 200M needed)
    _SEED = args.seed

    raw_chunks = make_byte_chunks(args.raw_silo_jsonl, max(args.workers * 2, 64))
    with ctx.Pool(processes=args.workers) as pool:
        raw_parts = pool.map(_sample_raw_silo_en_chunk, raw_chunks)

    raw_pool: list[dict[str, Any]] = []
    raw_diag: Counter[str] = Counter()
    for part in raw_parts:
        raw_pool.extend(part["rows"])
        raw_diag.update(part["diag"])

    random.Random(stable_seed(args.seed, "exp2c_raw_silo_trim")).shuffle(raw_pool)
    chosen_raw: list[dict[str, Any]] = []
    acc_2c_t = 0
    slice_noise_counts: Counter[str] = Counter()
    for r in raw_pool:
        if acc_2c_t >= t_think:
            break
        for fl in r.pop("_flags", []):
            slice_noise_counts[fl] += 1
        chosen_raw.append(r)
        acc_2c_t += r["n_tokens"]

    silo_raw_tbl = to_unified_table(chosen_raw)
    del raw_pool, chosen_raw
    p_2c = args.pilots_dir / "exp2c_silo_en_norep24_500m.parquet"
    r_2c, tok_2c, sha_2c = write_shuffled_mix([silo_raw_tbl, shared_base_tbl, id_tbl], p_2c, args.seed, "exp2c")
    del silo_raw_tbl, shared_base_tbl, id_tbl
    print(
        f"[exp2]   Wrote {p_2c}: {r_2c:,} rows, {tok_2c:,} tok (sha256={sha_2c[:12]}...) "
        f"| retained noise in 200M Silo slice: {dict(slice_noise_counts)}",
        flush=True,
    )

    # Step 5: End-to-end 200-row verification with post_training's dolci_tool_use + qwen3.jinja
    print("[exp2] Step 5/5: Running 200-row schema & dolci_tool_use + qwen3.jinja verification...", flush=True)
    ver_2a = verify_mix_with_post_training(p_2a, args.post_training_src, args.tokenizer)
    ver_2b = verify_mix_with_post_training(p_2b, args.post_training_src, args.tokenizer)
    ver_2c = verify_mix_with_post_training(p_2c, args.post_training_src, args.tokenizer)
    print(f"[exp2]   Verify 2A: {ver_2a}", flush=True)
    print(f"[exp2]   Verify 2B: {ver_2b}", flush=True)
    print(f"[exp2]   Verify 2C: {ver_2c}", flush=True)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "target_tokens_per_mix": args.target_tokens,
        "shared_components": {
            "model_identity": id_stats,
            "r03_clean_base": base_stats,
        },
        "mixes": {
            "exp2a_silo_en_think_500m": {
                "path": str(p_2a),
                "sha256": sha_2a,
                "rows": r_2a,
                "tokens": tok_2a,
                "think_component": silo_clean_stats,
                "verification_200row": ver_2a,
            },
            "exp2b_dolci_think_en_500m": {
                "path": str(p_2b),
                "sha256": sha_2b,
                "rows": r_2b,
                "tokens": tok_2b,
                "think_component": dolci_think_stats,
                "verification_200row": ver_2b,
            },
            "exp2c_silo_en_norep24_500m": {
                "path": str(p_2c),
                "sha256": sha_2c,
                "rows": r_2c,
                "tokens": tok_2c,
                "think_component": {
                    "rows": len(pq.read_table(p_2c, columns=["source"]).filter(pa.compute.equal(pq.read_table(p_2c, columns=["source"])["source"], "silo_sft_v1_en_raw_norep24"))),
                    "tokens": acc_2c_t,
                    "excluded_license_pids_indexed": len(bad_pids),
                    "sampling_diagnostics": dict(raw_diag),
                    "retained_noise_in_200m_slice": dict(slice_noise_counts),
                },
                "verification_200row": ver_2c,
            },
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    p_manifest = args.pilots_dir / "exp2_mixes_manifest.json"
    p_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[exp2] COMPLETE in {time.time() - t0:.1f}s! Manifest: {p_manifest}", flush=True)


if __name__ == "__main__":
    main()
