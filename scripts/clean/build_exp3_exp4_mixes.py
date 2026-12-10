#!/usr/bin/env python3
r"""Fast (~30s) Wave 3 mix builder for `Exp 3A/3B/3C/3D` and 4-arm `Exp 4A/4B/4C/4D`.

Parameterized CLI script taking `--winner-think-parquet` (either
`silo_sft_v1_en_clean_500m.parquet` or `dolci_think_en_clean_500m.parquet` once Wave 2
Canary selects the winner!) and assembling all eight exact `500M`-token mixes in `UNIFIED_SCHEMA`
(`id`, `source`, `lang`, `n_tokens`, `tools`, `messages: list<struct<role, content, function_calls, functions>>`),
100% compatible with `dolci_tool_use` + `qwen3.jinja` + `thinking_conditioning=true`:

  1. `exp3a_eu40_500m.parquet`:
       35% winner EN `<think>` + 25% `dolci_en` + 40% (~200M tok) 33L cleaned `EuroMultiSynth`
       + all `5,329` cleaned `model-identity` rows
  2. `exp3b_finepdfs_500m.parquet`:
       38% winner EN `<think>` + 32% `dolci_en` + 25% 33L cleaned `EuroMultiSynth`
       + 5% (~25M tok) `finepdfs_eu35_replay_30m.parquet` + all `5,329` `model-identity` rows
  3. `exp3c_eu_think_bridge_500m.parquet`:
       34% winner EN `<think>` + 6% (~30M tok) 12-lang balanced `Silo-SFT-v1` EU `<think>` bridge
       (`fr,es,pt,de,it,pl,nl,tr,uk,ro,sv,hu`, ~2.5M tok/lang, excluding `bg/sr` bleed & tiny tails)
       + 35% `dolci_en` + 25% 33L cleaned `EuroMultiSynth` + all `5,329` `model-identity` rows
  4. `exp3d_smoltalk2_mt_if_500m.parquet`:
       33% winner EN `<think>` + 7% (~35M tok) `smoltalk2_mt_if_clean_40m.parquet` (Apache-2.0,
       prefix-split `[T1],[T1,T2],[T1,T2,T3]` multi-turn IF `<think>`)
       + 35% `dolci_en` + 25% 33L cleaned `EuroMultiSynth` + all `5,329` `model-identity` rows
  5. `exp4a_lc_clean_500m.parquet` (4A: no RULER, no echoes, no idk):
       95% shared base (38% winner EN `<think>` + 33% `dolci_en` + 24% 33L cleaned `EuroMultiSynth`)
       + 5% (~25M tok) `synth_lc_clean_no_idk_50m.parquet` + all `5,329` `model-identity` rows
  6. `exp4b_lc_plus_flag1_ruler_500m.parquet` (4B: adds back Flag #1 RULER-overlap tasks):
       Same 95% base + 5% (~25M tok) `synth_lc_plus_flag1_ruler_50m.parquet` + identity
  7. `exp4c_lc_plus_flag2_echoes_500m.parquet` (4C: adds back Flag #2 `asst_chars > 8k` echoes):
       Same 95% base + 5% (~25M tok) `synth_lc_plus_flag2_echoes_50m.parquet` + identity
  8. `exp4d_lc_plus_idk_500m.parquet` (4D: adds back `idk` MCQ rows):
       Same 95% base + 5% (~25M tok) `synth_lc_clean_with_idk_50m.parquet` + identity
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

try:
    import sys as _sys
    _HUB_ROOT = Path(__file__).resolve().parent.parent.parent
    if str(_HUB_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_HUB_ROOT))
    from oellm_hub.languages import add_language_validation_args, validate_languages
except Exception:
    add_language_validation_args = None  # type: ignore
    validate_languages = None  # type: ignore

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


def ensure_unified_table(tbl: pa.Table, source_prefix: str | None = None) -> pa.Table:
    """Cast/normalize any clean pilot parquet table to UNIFIED_SCHEMA."""
    if tbl.schema.equals(UNIFIED_SCHEMA) and source_prefix is None:
        return tbl
    rows = tbl.to_pylist()
    out = []
    for r in rows:
        src = str(r.get("source") or "unknown")
        if source_prefix and not src.startswith(source_prefix):
            src = f"{source_prefix}:{src}"
        out.append({
            "id": str(r.get("id") or ""),
            "source": src,
            "lang": str(r.get("lang") or r.get("language") or "en"),
            "n_tokens": int(r.get("n_tokens") or 0),
            "tools": None if r.get("tools") is None else str(r["tools"]),
            "messages": [
                {
                    "role": str(m["role"]),
                    "content": str(m.get("content") or ""),
                    "function_calls": None if m.get("function_calls") is None else str(m["function_calls"]),
                    "functions": None if m.get("functions") is None else str(m["functions"]),
                }
                for m in (r.get("messages") or [])
            ],
        })
    return pa.Table.from_pylist(out, schema=UNIFIED_SCHEMA)


def slice_tokens(tbl: pa.Table, target_tokens: int, seed: int, key: str) -> tuple[pa.Table, int]:
    ntoks = tbl["n_tokens"].to_pylist()
    perm = list(range(len(ntoks)))
    random.Random(stable_seed(seed, key)).shuffle(perm)
    chosen: list[int] = []
    acc = 0
    for idx in perm:
        if acc >= target_tokens:
            break
        chosen.append(idx)
        acc += int(ntoks[idx])
    return tbl.take(pa.array(chosen, type=pa.int64())), acc


def slice_r03_eu_balanced(
    pf: pq.ParquetFile,
    langs: list[str],
    ntoks: list[int],
    target_dolci_tokens: int,
    target_eu_tokens: int,
    seed: int,
    tag: str,
) -> tuple[pa.Table, int, int]:
    by_lang: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, (lg, nt) in enumerate(zip(langs, ntoks)):
        by_lang[lg or ""].append((idx, int(nt or 0)))

    eu_langs = sorted(lg for lg in by_lang.keys() if lg != "en")
    per_eu = round(target_eu_tokens / len(eu_langs))

    chosen: list[int] = []
    # EN dolci
    en_pool = list(by_lang["en"])
    random.Random(stable_seed(seed, f"{tag}:dolci_en")).shuffle(en_pool)
    en_t = 0
    for idx, nt in en_pool:
        if en_t >= target_dolci_tokens:
            break
        chosen.append(idx)
        en_t += nt

    # 33 EU langs balanced
    eu_t = 0
    for lg in eu_langs:
        pool = list(by_lang[lg])
        random.Random(stable_seed(seed, f"{tag}:eu:{lg}")).shuffle(pool)
        acc = 0
        for idx, nt in pool:
            if acc >= per_eu:
                break
            chosen.append(idx)
            acc += nt
        eu_t += acc

    chosen.sort()
    num_rgs = pf.metadata.num_row_groups
    rg_offsets = []
    off = 0
    for rg in range(num_rgs):
        rg_offsets.append(off)
        off += pf.metadata.row_group(rg).num_rows

    chosen_by_rg: dict[int, list[int]] = defaultdict(list)
    ptr = 0
    for gidx in chosen:
        while ptr + 1 < num_rgs and gidx >= rg_offsets[ptr + 1]:
            ptr += 1
        chosen_by_rg[ptr].append(gidx - rg_offsets[ptr])

    parts = [pf.read_row_group(rg).take(pa.array(idxs, type=pa.int64())).cast(UNIFIED_SCHEMA) for rg, idxs in sorted(chosen_by_rg.items())]
    return pa.concat_tables(parts), en_t, eu_t


def load_identity(identity_parquet: Path, tok_json: Path) -> tuple[pa.Table, int]:
    rows_py = pq.read_table(identity_parquet).to_pylist()
    tok = Tokenizer.from_file(str(tok_json))
    encs = tok.encode_batch(
        ["\n".join(str(m.get("content") or "") for m in (r.get("messages") or [])) for r in rows_py],
        add_special_tokens=False,
    )
    out = []
    tot = 0
    for r, enc in zip(rows_py, encs):
        msgs = r.get("messages") or []
        nt = len(enc.ids) + 8 * max(2, len(msgs))
        tot += nt
        out.append({
            "id": str(r.get("id") or ""),
            "source": "model_identity_clean_v0.1",
            "lang": str(r.get("language") or r.get("lang") or "en"),
            "n_tokens": nt,
            "tools": None,
            "messages": [
                {"role": str(m["role"]), "content": str(m.get("content") or ""), "function_calls": None, "functions": None}
                for m in msgs
            ],
        })
    return pa.Table.from_pylist(out, schema=UNIFIED_SCHEMA), tot


EU_BRIDGE_12_LANGS = ("fr", "es", "pt", "de", "it", "pl", "nl", "tr", "uk", "ro", "sv", "hu")


def slice_balanced_eu_bridge(
    bridge_parquet: Path,
    target_tokens: int,
    seed: int,
    langs: tuple[str, ...] = EU_BRIDGE_12_LANGS,
) -> tuple[pa.Table, int, dict[str, int]]:
    """Water-fill exact balanced slice (~2.5M tok/lang across 12 clean EU langs, zero duplication)."""
    tbl = ensure_unified_table(pq.read_table(bridge_parquet))
    lang_col = tbl["lang"].to_pylist()
    ntok_col = tbl["n_tokens"].to_pylist()
    by_lang: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, (lg, nt) in enumerate(zip(lang_col, ntok_col)):
        if lg in langs:
            by_lang[lg].append((idx, int(nt or 0)))

    avail_toks = {lg: sum(nt for _, nt in by_lang[lg]) for lg in langs}
    remaining = set(langs)
    budgets: dict[str, int] = {}
    rem_budget = target_tokens
    while remaining:
        even = rem_budget / len(remaining)
        capped = [lg for lg in sorted(remaining) if avail_toks[lg] < even]
        if not capped:
            for lg in sorted(remaining):
                budgets[lg] = round(even)
            break
        for lg in capped:
            budgets[lg] = avail_toks[lg]
            rem_budget -= avail_toks[lg]
            remaining.remove(lg)

    chosen: list[int] = []
    per_lang_actual: dict[str, int] = {}
    for lg in sorted(langs):
        pool = list(by_lang[lg])
        random.Random(stable_seed(seed, f"exp3c_bridge:{lg}")).shuffle(pool)
        acc = 0
        for idx, nt in pool:
            if acc >= budgets[lg]:
                break
            chosen.append(idx)
            acc += nt
        per_lang_actual[lg] = acc

    sub = tbl.take(pa.array(chosen, type=pa.int64()))
    return sub, sum(per_lang_actual.values()), per_lang_actual


def write_mix(tables: list[pa.Table], out_path: Path, seed: int, tag: str) -> tuple[int, int, str]:
    combined = pa.concat_tables(tables)
    n = len(combined)
    perm = list(range(n))
    random.Random(stable_seed(seed, f"wave3_shuffle:{tag}")).shuffle(perm)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    tot_t = 0
    with pq.ParquetWriter(tmp, UNIFIED_SCHEMA, compression="zstd") as w:
        for s in range(0, n, 40_000):
            chunk = combined.take(pa.array(perm[s : s + 40_000], type=pa.int64()))
            tot_t += sum(int(x or 0) for x in chunk["n_tokens"].to_pylist())
            w.write_table(chunk)
    tmp.replace(out_path)
    return n, tot_t, sha256_file(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wave 3 exact 500M-token mixes (Exp 3A, 3B, 4A, 4B) from Wave 2 winner.")
    parser.add_argument(
        "--winner-think-parquet",
        type=Path,
        required=True,
        help="Path to Wave 2 winning EN <think> parquet (e.g. silo_sft_v1_en_clean_500m.parquet or dolci_think_en_clean_500m.parquet).",
    )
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
    parser.add_argument("--target-tokens", type=int, default=500_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eu-bridge-langs",
        default="fr,es,pt,de,it,pl,nl,tr,uk,ro,sv,hu",
        help="Comma-separated EU bridge language codes for Exp 3C (validated against configs/target-languages.yaml).",
    )
    if add_language_validation_args is not None:
        add_language_validation_args(parser)
    else:
        parser.add_argument("--allow-unsupported-language", action="store_true")
        parser.add_argument("--include-project-extensions", action="store_true")
    args = parser.parse_args()

    # Validate selected EU bridge languages against canonical OpenEuroLLM target-languages.yaml
    bridge_langs = [x.strip() for x in args.eu_bridge_langs.split(",") if x.strip()]
    if validate_languages is not None and bridge_langs:
        validate_languages(
            bridge_langs,
            allow_unsupported_language=args.allow_unsupported_language,
            include_extensions=args.include_project_extensions,
        )

    t0 = time.time()
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    id_tbl, id_toks = load_identity(args.identity_parquet, tok_json)
    rem = args.target_tokens - id_toks

    winner_tag = args.winner_think_parquet.stem
    print(f"[wave3] Winner EN <think>: {args.winner_think_parquet} ({winner_tag})", flush=True)
    winner_tbl = ensure_unified_table(
        pq.read_table(args.winner_think_parquet, columns=["id", "source", "lang", "n_tokens", "messages"]),
        source_prefix=winner_tag,
    )

    pf_r03 = pq.ParquetFile(args.pilots_dir / "r03_clean_full.parquet")
    r03_meta = pf_r03.read(columns=["lang", "n_tokens"])
    r03_langs = r03_meta["lang"].to_pylist()
    r03_ntoks = r03_meta["n_tokens"].to_pylist()

    mixes_report: dict[str, Any] = {}

    # 1. Exp 3A: 35% winner think + 25% dolci_en + 40% EU33 + identity
    t_thk, t_dol, t_eu = round(rem * 0.35), round(rem * 0.25), rem - round(rem * 0.35) - round(rem * 0.25)
    thk_sub, thk_act = slice_tokens(winner_tbl, t_thk, args.seed, "exp3a:think")
    base_sub, dol_act, eu_act = slice_r03_eu_balanced(pf_r03, r03_langs, r03_ntoks, t_dol, t_eu, args.seed, "exp3a")
    p_3a = args.pilots_dir / "exp3a_eu40_500m.parquet"
    r_3a, tok_3a, sha_3a = write_mix([thk_sub, base_sub, id_tbl], p_3a, args.seed, "exp3a")
    mixes_report["exp3a_eu40_500m"] = {
        "path": str(p_3a), "sha256": sha_3a, "rows": r_3a, "tokens": tok_3a,
        "components_tokens": {"think": thk_act, "dolci_en": dol_act, "eu33": eu_act, "identity": id_toks},
    }
    print(f"[wave3] Wrote {p_3a}: {r_3a:,} rows, {tok_3a:,} tok", flush=True)

    # 2. Exp 3B: 38% winner think + 32% dolci_en + 25% EU33 + 5% FinePDFs EU35 + identity
    finepdfs_path = args.pilots_dir / "finepdfs_eu35_replay_30m.parquet"
    if finepdfs_path.exists():
        t_thk, t_dol, t_eu, t_fp = round(rem * 0.38), round(rem * 0.32), round(rem * 0.25), round(rem * 0.05)
        thk_sub, thk_act = slice_tokens(winner_tbl, t_thk, args.seed, "exp3b:think")
        base_sub, dol_act, eu_act = slice_r03_eu_balanced(pf_r03, r03_langs, r03_ntoks, t_dol, t_eu, args.seed, "exp3b")
        fp_tbl = ensure_unified_table(pq.read_table(finepdfs_path))
        fp_sub, fp_act = slice_tokens(fp_tbl, t_fp, args.seed, "exp3b:finepdfs")
        p_3b = args.pilots_dir / "exp3b_finepdfs_500m.parquet"
        r_3b, tok_3b, sha_3b = write_mix([thk_sub, base_sub, fp_sub, id_tbl], p_3b, args.seed, "exp3b")
        mixes_report["exp3b_finepdfs_500m"] = {
            "path": str(p_3b), "sha256": sha_3b, "rows": r_3b, "tokens": tok_3b,
            "components_tokens": {"think": thk_act, "dolci_en": dol_act, "eu33": eu_act, "finepdfs_eu35": fp_act, "identity": id_toks},
        }
        print(f"[wave3] Wrote {p_3b}: {r_3b:,} rows, {tok_3b:,} tok", flush=True)
    else:
        print(f"[wave3] SKIP exp3b: {finepdfs_path} not found.", flush=True)

    # 3. Exp 3C: 34% winner think + 6% (~30M tok) 12-lang balanced Silo EU <think> bridge + 35% dolci_en + 25% EU33 + identity
    bridge_path = args.pilots_dir / "silo_sft_v1_eu_bridge_clean.parquet"
    if bridge_path.exists():
        t_br = round(rem * 0.06)
        t_thk = round(rem * 0.34)
        t_dol = round(rem * 0.35)
        t_eu = rem - t_br - t_thk - t_dol
        thk_sub, thk_act = slice_tokens(winner_tbl, t_thk, args.seed, "exp3c:think")
        br_sub, br_act, br_per_lang = slice_balanced_eu_bridge(bridge_path, t_br, args.seed)
        base_sub, dol_act, eu_act = slice_r03_eu_balanced(pf_r03, r03_langs, r03_ntoks, t_dol, t_eu, args.seed, "exp3c")
        p_3c = args.pilots_dir / "exp3c_eu_think_bridge_500m.parquet"
        r_3c, tok_3c, sha_3c = write_mix([thk_sub, br_sub, base_sub, id_tbl], p_3c, args.seed, "exp3c")
        mixes_report["exp3c_eu_think_bridge_500m"] = {
            "path": str(p_3c), "sha256": sha_3c, "rows": r_3c, "tokens": tok_3c,
            "components_tokens": {"think": thk_act, "eu_think_bridge_12lang": br_act, "dolci_en": dol_act, "eu33": eu_act, "identity": id_toks},
            "eu_bridge_per_lang_tokens": br_per_lang,
        }
        print(f"[wave3] Wrote {p_3c}: {r_3c:,} rows, {tok_3c:,} tok (bridge={br_act/1e6:.2f}M across 12 langs)", flush=True)
    else:
        print(f"[wave3] SKIP exp3c: {bridge_path} not found.", flush=True)

    # 4. Exp 3D: 33% winner think + 7% (~35M tok) smoltalk2_mt_if_clean_40m (Apache-2.0 MT-IF) + 35% dolci_en + 25% EU33 + identity
    mtif_path = args.pilots_dir / "smoltalk2_mt_if_clean_40m.parquet"
    if mtif_path.exists():
        t_mtif = round(rem * 0.07)
        t_thk = round(rem * 0.33)
        t_dol = round(rem * 0.35)
        t_eu = rem - t_mtif - t_thk - t_dol
        thk_sub, thk_act = slice_tokens(winner_tbl, t_thk, args.seed, "exp3d:think")
        mtif_tbl = ensure_unified_table(pq.read_table(mtif_path))
        mtif_sub, mtif_act = slice_tokens(mtif_tbl, t_mtif, args.seed, "exp3d:mtif")
        base_sub, dol_act, eu_act = slice_r03_eu_balanced(pf_r03, r03_langs, r03_ntoks, t_dol, t_eu, args.seed, "exp3d")
        p_3d = args.pilots_dir / "exp3d_smoltalk2_mt_if_500m.parquet"
        r_3d, tok_3d, sha_3d = write_mix([thk_sub, mtif_sub, base_sub, id_tbl], p_3d, args.seed, "exp3d")
        mixes_report["exp3d_smoltalk2_mt_if_500m"] = {
            "path": str(p_3d), "sha256": sha_3d, "rows": r_3d, "tokens": tok_3d,
            "components_tokens": {"think": thk_act, "smoltalk2_mt_if": mtif_act, "dolci_en": dol_act, "eu33": eu_act, "identity": id_toks},
        }
        print(f"[wave3] Wrote {p_3d}: {r_3d:,} rows, {tok_3d:,} tok (smoltalk2_mt_if={mtif_act/1e6:.2f}M)", flush=True)
    else:
        print(f"[wave3] SKIP exp3d: {mtif_path} not found.", flush=True)

    # 3-6. 4-Arm Exp 4 Ablation (4A clean, 4B +Flag#1 RULER, 4C +Flag#2 echoes, 4D +idk MCQ)
    # All 4 share the IDENTICAL 95% base (38% winner EN <think> / 33% dolci_en / 24% EU33 + identity)!
    t_thk, t_dol, t_eu, t_lc = round(rem * 0.38), round(rem * 0.33), round(rem * 0.24), round(rem * 0.05)
    thk_sub4, thk_act4 = slice_tokens(winner_tbl, t_thk, args.seed, "exp4:think")
    base_sub4, dol_act4, eu_act4 = slice_r03_eu_balanced(pf_r03, r03_langs, r03_ntoks, t_dol, t_eu, args.seed, "exp4")

    for tag, lc_fname, out_fname in [
        ("exp4a_lc_clean_500m", "synth_lc_clean_no_idk_50m.parquet", "exp4a_lc_clean_500m.parquet"),
        ("exp4b_lc_plus_flag1_ruler_500m", "synth_lc_plus_flag1_ruler_50m.parquet", "exp4b_lc_plus_flag1_ruler_500m.parquet"),
        ("exp4c_lc_plus_flag2_echoes_500m", "synth_lc_plus_flag2_echoes_50m.parquet", "exp4c_lc_plus_flag2_echoes_500m.parquet"),
        ("exp4d_lc_plus_idk_500m", "synth_lc_clean_with_idk_50m.parquet", "exp4d_lc_plus_idk_500m.parquet"),
    ]:
        lc_path = args.pilots_dir / lc_fname
        if not lc_path.exists():
            print(f"[wave3] SKIP {tag}: {lc_path} not found.", flush=True)
            continue
        lc_tbl = ensure_unified_table(pq.read_table(lc_path))
        lc_sub, lc_act = slice_tokens(lc_tbl, t_lc, args.seed, f"{tag}:lc")
        out_p = args.pilots_dir / out_fname
        r_4, tok_4, sha_4 = write_mix([thk_sub4, base_sub4, lc_sub, id_tbl], out_p, args.seed, tag)
        mixes_report[tag] = {
            "path": str(out_p), "sha256": sha_4, "rows": r_4, "tokens": tok_4,
            "components_tokens": {"think": thk_act4, "dolci_en": dol_act4, "eu33": eu_act4, "synth_lc": lc_act, "identity": id_toks},
        }
        print(f"[wave3] Wrote {out_p}: {r_4:,} rows, {tok_4:,} tok", flush=True)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "winner_think_parquet": str(args.winner_think_parquet),
        "target_tokens_per_mix": args.target_tokens,
        "mixes": mixes_report,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    p_m = args.pilots_dir / "exp3_exp4_mixes_manifest.json"
    p_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[wave3] COMPLETE in {time.time() - t0:.1f}s! Manifest: {p_m}", flush=True)


if __name__ == "__main__":
    main()
