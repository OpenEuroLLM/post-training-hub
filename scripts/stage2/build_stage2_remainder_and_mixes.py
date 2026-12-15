#!/usr/bin/env python3
"""Reproducible Stage-1 Unused Remainder Split & Stage-2 Cooldown Mix Builder.

1) Reads exact (dataset_id, id) counts consumed in Stage-1 (stage1_23b_fp5_shards/*.parquet).
2) Materializes exact unused (count==0) and seen-once (count==1) remainder pools into
   data/full_scale/stage1_unused_remainder/ with a SHA-256 manifest.
3) Builds two clean Stage-2 specialty pools:
   - synth_lc_learnable_unused.parquet: unused synth-long-context rows keeping ONLY learnable
     /no_think retrieval, multi-hop QA, summarization, and 1-hop lookup (mrcr, sum, mh,
     untie-knots-reco, graph-children, graph-parents; filtering out numeric-agg & exact global
     counting/arithmetic/graph-algorithm tasks).
   - silo_eu_bridge_stripped_nothink.parquet: non-STEM European everyday chat/IF rows from
     silo-sft-v1-eu-bridge with short <think> (<= 2000 chars), <think> stripped cleanly to
     /no_think assistant responses.
4) Materializes all 6 Stage-2 cooldown Parquet mixes (S2-0, S2-1, S2-2, S2-2s, S2-3, S2-LC)
   into data/full_scale/stage2_mixes/ with a full accounting manifest.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import random
import re
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(os.environ.get('OELLM_POSTTRAIN_ROOT', '/shared_silo/scratch/jonathan.burdge/oellm-posttrain'))
S1_DIR = ROOT / 'data/full_scale/stage1_23b_fp5_shards'
REM_DIR = ROOT / 'data/full_scale/stage1_unused_remainder'
S2_DIR = ROOT / 'data/full_scale/stage2_mixes'

POOLS = {
    'silo-sft-v1-en': ROOT / 'data/full_scale/silo_en_norep24/silo_sft_v1_en_clean_full.parquet',
    'dolci-think-sft-en': ROOT / 'data/full_scale/dolci_think_full/dolci_think_en_clean_500m.parquet',
    'dolci-instruct-sft-en': ROOT / 'data/clean_pilots/r03_clean_full.parquet',
    'silo-sft-v1-eu-bridge': ROOT / 'data/clean_pilots/silo_sft_v1_eu_bridge_clean.parquet',
    'euromultisynth-instruct-v0.1': ROOT / 'data/clean_pilots/r03_clean_full.parquet',
    'smoltalk2-multiturn-if': ROOT / 'data/full_scale/smoltalk2_full/smoltalk2_mt_if_clean_40m.parquet',
    'synth-long-context-sft': ROOT / 'data/full_scale/synth_lc_40s/synth_lc_clean_no_idk_50m.parquet',
    'finepdfs-eu35-replay': ROOT / 'data/full_scale/finepdfs_eu34_longdoc_1p25b.parquet',
    'openeurollm-model-identity': ROOT / 'data/clean_releases/openeurollm-model-identity-clean-v0.1/train.parquet',
}

LEARNABLE_LC_SOURCES = {
    'synth_lc:mrcr',
    'synth_lc:sum',
    'synth_lc:mh',
    'synth_lc:untie-knots-reco',
    'synth_lc:graph-children',
    'synth_lc:graph-parents',
}

NON_STEM_EU_SOURCES = (
    'allenai/WildChat',
    'allenai/tulu-3-sft',
    'nvidia/Nemotron-Inst',
    'mlabonne/open-perfec',
    'HuggingFaceTB/smolta',
)

MSG_STRUCT = pa.struct([
    ('role', pa.large_string()),
    ('content', pa.large_string()),
    ('function_calls', pa.large_string()),
    ('functions', pa.large_string()),
])
UNIFIED_SCHEMA = pa.schema([
    ('id', pa.large_string()),
    ('source', pa.large_string()),
    ('lang', pa.large_string()),
    ('n_tokens', pa.int32()),
    ('tools', pa.large_string()),
    ('messages', pa.large_list(MSG_STRUCT)),
])

THINK_RE = re.compile(r'<think>(.*?)</think>(.*)', re.S)


def norm_table(tbl: pa.Table, dataset_id: str) -> pa.Table:
    n = len(tbl)
    names = set(tbl.column_names)
    id_col = pc.cast(tbl['id'], pa.large_string()) if 'id' in names else pa.array([f'{dataset_id}:{i}' for i in range(n)], type=pa.large_string())
    if 'source' in names:
        raw_src = tbl['source'].to_pylist()
        pref = f'{dataset_id}::'
        src_col = pa.array([s if (isinstance(s, str) and s.startswith(pref)) else f'{pref}{s or dataset_id}' for s in raw_src], type=pa.large_string())
    else:
        src_col = pa.array([f'{dataset_id}::{dataset_id}'] * n, type=pa.large_string())
    lg_k = 'lang' if 'lang' in names else ('language' if 'language' in names else None)
    lang_col = pc.cast(pc.coalesce(tbl[lg_k], pa.scalar('en', type=pa.large_string())), pa.large_string()) if lg_k else pa.array(['en'] * n, type=pa.large_string())
    if 'tools' in names and not pa.types.is_null(tbl['tools'].type):
        tools_col = pc.cast(tbl['tools'], pa.large_string())
    else:
        tools_col = pa.array([None] * n, type=pa.large_string())
    try:
        msg_col = pc.cast(tbl['messages'], pa.large_list(MSG_STRUCT))
    except Exception:
        rows = []
        for convo in tbl['messages'].to_pylist():
            rows.append([
                {
                    'role': str(m.get('role') or ''),
                    'content': '' if m.get('content') is None else str(m.get('content')),
                    'function_calls': None if m.get('function_calls') is None else str(m.get('function_calls')),
                    'functions': None if m.get('functions') is None else str(m.get('functions')),
                }
                for m in (convo or [])
            ])
        msg_col = pa.array(rows, type=pa.large_list(MSG_STRUCT))
    if 'n_tokens' in names:
        ntok_col = pc.cast(tbl['n_tokens'], pa.int32())
    else:
        ntok_col = pa.array([
            max(1, sum(len(str(m.get('content') or '')) for m in (c or [])) // 4 + 4 * len(c or []))
            for c in msg_col.to_pylist()
        ], type=pa.int32())
    return pa.Table.from_arrays([id_col, src_col, lang_col, ntok_col, tools_col, msg_col], schema=UNIFIED_SCHEMA)


def _write_table_atomic(table: pa.Table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f'.{out_path.name}.tmp.{os.getpid()}'
    pq.write_table(table, tmp_path, compression='zstd')
    os.replace(tmp_path, out_path)


def canonical_dataset(ds: str, src: str | None = None) -> str:
    """Normalize variant dataset labels (e.g. stripped EU bridge) to their base pool."""
    raw = ds
    if isinstance(src, str) and '::' in src:
        raw = src.split('::', 1)[0]
    if raw in ('silo-eu-bridge-stripped', 'silo-eu-bridge-stripped-nothink'):
        return 'silo-sft-v1-eu-bridge'
    return raw


def canonical_row_key(ds: str, rid: str, messages: Any) -> str:
    """Disambiguated canonical source-row identity (fixes R4 LC ID collisions & R5 stripped-variant reuse).

    - Strips Stage-1 `#epN` and Stage-2 `::stripped_nothink` suffixes.
    - Fingerprints non-assistant turns (or full messages if no non-assistant turn exists)
      so distinct LC rows sharing an ID (`mrcr-028249`) remain distinct while transformed
      variants of the same source example (`bridge1` vs `bridge1::stripped_nothink`) share
      one canonical key.
    """
    base_rid = rid if isinstance(rid, str) else str(rid)
    if '#ep' in base_rid:
        base_rid = base_rid.split('#ep', 1)[0]
    if base_rid.endswith('::stripped_nothink'):
        base_rid = base_rid[: -len('::stripped_nothink')]
    convo = messages or []
    non_asst = [
        (str(m.get('role') or ''), str(m.get('content') or ''))
        for m in convo
        if str(m.get('role') or '') != 'assistant'
    ]
    basis = non_asst if non_asst else [(str(m.get('role') or ''), str(m.get('content') or '')) for m in convo]
    digest = hashlib.sha1(json.dumps(basis, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()[:16]
    return f'{canonical_dataset(ds)}|{base_rid}|{digest}'


def scan_stage1_counts(s1_dir: Path | None = None) -> dict[str, collections.Counter]:
    t0 = time.time()
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    shards = sorted((s1_dir or S1_DIR).glob('*.parquet'))
    print(f'[1/4] Scanning {len(shards)} Stage-1 shards for disambiguated canonical usage counts...')
    total_rows = 0
    for sf in shards:
        tbl = pq.read_table(sf, columns=['id', 'source', 'messages'])
        ids = tbl['id'].to_pylist()
        srcs = tbl['source'].to_pylist()
        msgs = tbl['messages'].to_pylist()
        total_rows += len(ids)
        for rid, src, convo in zip(ids, srcs, msgs):
            ds = canonical_dataset('unknown', src)
            ckey = canonical_row_key(ds, rid, convo)
            counts[ds][ckey] += 1
    print(f'      Scanned {total_rows:,} Stage-1 rows across {len(counts)} datasets in {time.time()-t0:.1f}s')
    for ds, c in sorted(counts.items()):
        c1 = sum(1 for v in c.values() if v == 1)
        c2 = sum(1 for v in c.values() if v >= 2)
        print(f'      - {ds:30s}: {len(c):9,d} unique canonical rows (seen 1x: {c1:9,d}, seen >=2x: {c2:9,d})')
    return counts


def extract_remainder(
    ds: str,
    path: Path,
    used_counts: collections.Counter,
    include_langs=None,
    exclude_langs=None,
    max_seq=65536,
    rem_dir: Path | None = None,
) -> tuple[Path, dict]:
    t0 = time.time()
    target_rem_dir = rem_dir or REM_DIR
    pf = pq.ParquetFile(path)
    out_unused = target_rem_dir / f'{ds}_unused.parquet'
    out_once = target_rem_dir / f'{ds}_seen_once.parquet'
    unused_tables, once_tables = [], []
    n_pool, tok_pool, n_un, tok_un, n_once, tok_once = 0, 0, 0, 0, 0, 0
    for rg in range(pf.num_row_groups):
        t = norm_table(pf.read_row_group(rg), ds)
        mask = pc.and_(pc.greater(t['n_tokens'], pa.scalar(0, pa.int32())), pc.less_equal(t['n_tokens'], pa.scalar(max_seq, pa.int32())))
        if include_langs:
            mask = pc.and_(mask, pc.is_in(t['lang'], value_set=pa.array(include_langs, pa.large_string())))
        if exclude_langs:
            mask = pc.and_(mask, pc.invert(pc.is_in(t['lang'], value_set=pa.array(exclude_langs, pa.large_string()))))
        t = t.filter(mask)
        if len(t) == 0:
            continue
        ids = t['id'].to_pylist()
        ntoks = t['n_tokens'].to_pylist()
        msgs = t['messages'].to_pylist()
        n_pool += len(ids)
        tok_pool += sum(ntoks)
        idx_u, idx_1 = [], []
        for i, (rid, convo) in enumerate(zip(ids, msgs)):
            ckey = canonical_row_key(ds, rid, convo)
            c = used_counts.get(ckey, 0)
            if c == 0:
                idx_u.append(i)
                tok_un += ntoks[i]
            elif c == 1:
                idx_1.append(i)
                tok_once += ntoks[i]
        if idx_u:
            unused_tables.append(t.take(idx_u))
            n_un += len(idx_u)
        if idx_1:
            once_tables.append(t.take(idx_1))
            n_once += len(idx_1)

    # Always write schema-correct tables (including empty tables) atomically so stale files can never persist (R6)
    empty_tbl = pa.Table.from_pylist([], schema=UNIFIED_SCHEMA)
    _write_table_atomic(pa.concat_tables(unused_tables) if unused_tables else empty_tbl, out_unused)
    _write_table_atomic(pa.concat_tables(once_tables) if once_tables else empty_tbl, out_once)

    primary_path = out_unused if n_un > 0 else (out_once if n_once > 0 else out_unused)
    info = {
        'dataset_id': ds,
        'source_pool': str(path),
        'pool_rows': n_pool,
        'pool_tokens': tok_pool,
        'unused_rows': n_un,
        'unused_tokens': tok_un,
        'unused_path': str(out_unused),
        'seen_once_rows': n_once,
        'seen_once_tokens': tok_once,
        'seen_once_path': str(out_once),
    }
    print(f'      {ds:30s}: unused={n_un:9,d} rows ({tok_un/1e6:7.1f}M tok) | seen_1x={n_once:9,d} rows ({tok_once/1e6:7.1f}M tok) [{time.time()-t0:.1f}s]')
    return primary_path, info


def build_specialty_pools() -> dict[str, Any]:
    spec_info = {}
    # A. Clean learnable LC (unused Stage-1 rows ONLY + learnable retrieval/QA/sum tasks)
    lc_unused = REM_DIR / 'synth-long-context-sft_unused.parquet'
    tl = pq.read_table(lc_unused)
    srcs = tl['source'].to_pylist()
    keep = [i for i, s in enumerate(srcs) if any(s.endswith(k) or k in s for k in LEARNABLE_LC_SOURCES)]
    tl_clean = tl.take(keep)
    lc_out = REM_DIR / 'synth_lc_learnable_unused.parquet'
    pq.write_table(tl_clean, lc_out, compression='zstd')
    lc_tok = int(pc.sum(tl_clean['n_tokens']).as_py()) if len(tl_clean) else 0
    print(f'      [LC-learnable-unused] {len(tl_clean):,} rows, {lc_tok/1e6:.1f}M tokens -> {lc_out.name}')
    spec_info['synth_lc_learnable_unused'] = {'path': str(lc_out), 'rows': len(tl_clean), 'tokens': lc_tok, 'tasks': sorted(LEARNABLE_LC_SOURCES)}

    # Also build learnable LC from seen_once (if S2-LC ever needs > 415M tokens, still <= 2.0x!)
    lc_once = REM_DIR / 'synth-long-context-sft_seen_once.parquet'
    if lc_once.exists():
        tl1 = pq.read_table(lc_once)
        s1 = tl1['source'].to_pylist()
        k1 = [i for i, s in enumerate(s1) if any(s.endswith(k) or k in s for k in LEARNABLE_LC_SOURCES)]
        tl1_clean = tl1.take(k1)
        lc1_out = REM_DIR / 'synth_lc_learnable_seen_once.parquet'
        pq.write_table(tl1_clean, lc1_out, compression='zstd')
        lc1_tok = int(pc.sum(tl1_clean['n_tokens']).as_py()) if len(tl1_clean) else 0
        print(f'      [LC-learnable-seen1x] {len(tl1_clean):,} rows, {lc1_tok/1e6:.1f}M tokens -> {lc1_out.name}')
        spec_info['synth_lc_learnable_seen_once'] = {'path': str(lc1_out), 'rows': len(tl1_clean), 'tokens': lc1_tok}

    # B. Stripped /no_think non-STEM European everyday chat from silo-sft-v1-eu-bridge
    # Prefer seen_once rows first (so total epochs stay <= 2.0x!); check how many seen_once vs total
    eu_once_p = REM_DIR / 'silo-sft-v1-eu-bridge_seen_once.parquet'
    eu_src_p = eu_once_p if eu_once_p.exists() else POOLS['silo-sft-v1-eu-bridge']
    te = pq.read_table(eu_src_p)
    out_ids, out_srcs, out_langs, out_ntoks, out_tools, out_msgs = [], [], [], [], [], []
    lang_counts = collections.Counter()
    for rid, src, lg, tools, convo in zip(
        te['id'].to_pylist(), te['source'].to_pylist(), te['lang'].to_pylist(), te['tools'].to_pylist(), te['messages'].to_pylist()
    ):
        if not any(ns in str(src) for ns in NON_STEM_EU_SOURCES):
            continue
        new_convo = []
        ok = True
        saw_stripped = False
        for m in (convo or []):
            role = m.get('role', '')
            content = m.get('content', '') or ''
            if role == 'assistant':
                mt = THINK_RE.search(content)
                if mt:
                    thk = mt.group(1).strip()
                    ans = mt.group(2).strip()
                    if len(thk) > 2000 or len(ans) < 40:
                        ok = False
                        break
                    content = ans
                    saw_stripped = True
                elif len(content.strip()) < 40:
                    ok = False
                    break
            new_convo.append({
                'role': role,
                'content': content,
                'function_calls': m.get('function_calls'),
                'functions': m.get('functions'),
            })
        if not ok or not saw_stripped:
            continue
        est_tok = max(1, sum(len(m['content']) for m in new_convo) // 4 + 4 * len(new_convo))
        out_ids.append(f'{rid}::stripped_nothink')
        out_srcs.append(f'silo-eu-bridge-stripped::{src}')
        out_langs.append(lg)
        out_ntoks.append(est_tok)
        out_tools.append(tools)
        out_msgs.append(new_convo)
        lang_counts[lg] += 1

    t_strip = pa.Table.from_arrays([
        pa.array(out_ids, pa.large_string()),
        pa.array(out_srcs, pa.large_string()),
        pa.array(out_langs, pa.large_string()),
        pa.array(out_ntoks, pa.int32()),
        pa.array(out_tools, pa.large_string()),
        pa.array(out_msgs, pa.large_list(MSG_STRUCT)),
    ], schema=UNIFIED_SCHEMA)
    strip_out = REM_DIR / 'silo_eu_bridge_stripped_nothink.parquet'
    pq.write_table(t_strip, strip_out, compression='zstd')
    strip_tok = int(pc.sum(t_strip['n_tokens']).as_py()) if len(t_strip) else 0
    print(f'      [EU-bridge-stripped]  {len(t_strip):,} rows, {strip_tok/1e6:.1f}M tok (top langs: {lang_counts.most_common(10)}) -> {strip_out.name}')
    spec_info['silo_eu_bridge_stripped_nothink'] = {
        'path': str(strip_out),
        'rows': len(t_strip),
        'tokens': strip_tok,
        'source_pool': str(eu_src_p),
        'max_think_chars': 2000,
        'top_langs': dict(lang_counts.most_common(15)),
    }
    return spec_info


def sample_tokens(
    parquet_paths: list[Path],
    target_tokens: int,
    seed: int,
    max_epochs: float = 1.0,
    shared_use_counts: collections.Counter | None = None,
    max_total_uses: int = 2,
    allow_shortfall: bool = False,
) -> tuple[pa.Table, dict]:
    tables = [pq.read_table(p) for p in parquet_paths if p.exists()]
    if not tables:
        if target_tokens > 0 and not allow_shortfall:
            raise ValueError(f'No existing parquet files among {parquet_paths} for target_tokens={target_tokens}')
        return pa.Table.from_pylist([], schema=UNIFIED_SCHEMA), {
            'rows': 0, 'actual_tokens': 0, 'target_tokens': target_tokens, 'pool_tokens': 0, 'effective_epochs_on_rem': 0.0,
        }
    tbl = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    ntoks = tbl['n_tokens'].to_pylist()
    ids = tbl['id'].to_pylist()
    srcs = tbl['source'].to_pylist()
    msgs = tbl['messages'].to_pylist()
    n = len(ntoks)
    pool_tok = sum(ntoks)
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    chosen = []
    acc = 0
    passes = 0
    max_passes = max(1, int(max_epochs) + (1 if max_epochs > int(max_epochs) else 0))
    use_tracker = shared_use_counts if shared_use_counts is not None else collections.Counter()
    while acc < target_tokens and passes < max_passes:
        if passes > 0:
            rng.shuffle(idx)
        progressed = False
        for i in idx:
            ds = canonical_dataset('unknown', srcs[i])
            ckey = canonical_row_key(ds, ids[i], msgs[i])
            if use_tracker[ckey] >= max_total_uses:
                continue
            use_tracker[ckey] += 1
            chosen.append(i)
            acc += ntoks[i]
            progressed = True
            if acc >= target_tokens:
                break
        if not progressed:
            break
        passes += 1
    if acc < target_tokens and not allow_shortfall:
        raise ValueError(
            f'Capacity shortfall sampling {parquet_paths}: obtained {acc:,} tokens < requested {target_tokens:,} '
            f'(pool={pool_tok:,}, max_epochs={max_epochs}, max_total_uses={max_total_uses}). '
            f'Adjust target budget or pass allow_shortfall=True.'
        )
    out = tbl.take(chosen) if chosen else pa.Table.from_pylist([], schema=tbl.schema)
    return out, {
        'rows': len(chosen),
        'actual_tokens': acc,
        'target_tokens': target_tokens,
        'pool_tokens': pool_tok,
        'effective_epochs_on_rem': round(acc / max(1, pool_tok), 4),
    }


def validate_cumulative_exposure(
    table: pa.Table,
    stage1_counts: dict[str, collections.Counter] | None,
    max_total_uses: int = 2,
) -> None:
    """Assert that Stage-1 uses + Stage-2 arm uses <= max_total_uses across all variants (R5)."""
    arm_counts: collections.Counter[str] = collections.Counter()
    for rid, src, convo in zip(
        table['id'].to_pylist(), table['source'].to_pylist(), table['messages'].to_pylist()
    ):
        ds = canonical_dataset('unknown', src)
        ckey = canonical_row_key(ds, rid, convo)
        arm_counts[ckey] += 1
        s1_c = stage1_counts.get(ds, {}).get(ckey, 0) if stage1_counts else 0
        if s1_c + arm_counts[ckey] > max_total_uses:
            raise ValueError(
                f'Cumulative exposure violation for {ckey}: stage1={s1_c} + arm={arm_counts[ckey]} > {max_total_uses}'
            )


def build_mix(
    name: str,
    recipe: list[tuple[str, list[Path], int, float]],
    seed: int,
    stage1_counts: dict[str, collections.Counter] | None = None,
    max_total_uses: int = 2,
    allow_shortfall: bool = False,
    s2_dir: Path | None = None,
) -> dict:
    t0 = time.time()
    parts = []
    comp_stats = []
    # Shared canonical source-use tracker across all components & variants in this arm (R5)
    shared_uses: collections.Counter[str] = collections.Counter()
    if stage1_counts:
        for ds_c in stage1_counts.values():
            shared_uses.update(ds_c)
    for cname, paths, tgt_tok, max_ep in recipe:
        comp_seed = seed + (zlib.crc32(cname.encode('utf-8')) % 10000)
        part, st = sample_tokens(
            paths,
            tgt_tok,
            seed=comp_seed,
            max_epochs=max_ep,
            shared_use_counts=shared_uses,
            max_total_uses=max_total_uses,
            allow_shortfall=allow_shortfall,
        )
        parts.append(part)
        comp_stats.append({'component': cname, 'effective_seed': comp_seed, **st})
    full = pa.concat_tables(parts)
    validate_cumulative_exposure(full, stage1_counts, max_total_uses=max_total_uses)
    # Global shuffle
    rng = random.Random(seed)
    perm = list(range(len(full)))
    rng.shuffle(perm)
    full = full.take(perm)
    out_p = (s2_dir or S2_DIR) / f'{name}.parquet'
    _write_table_atomic(full, out_p)
    tot_tok = int(pc.sum(full['n_tokens']).as_py()) if len(full) else 0
    print(f'      [MIX {name:28s}] {len(full):8,d} rows, {tot_tok/1e6:7.1f}M tok -> {out_p.name} ({time.time()-t0:.1f}s)')
    return {'name': name, 'path': str(out_p), 'rows': len(full), 'tokens': tot_tok, 'seed': seed, 'components': comp_stats}


def main() -> None:
    REM_DIR.mkdir(parents=True, exist_ok=True)
    S2_DIR.mkdir(parents=True, exist_ok=True)
    counts = scan_stage1_counts()
    print('[2/4] Extracting exact Stage-1 unused / seen-once remainder pools...')
    rem_manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'stage1_dir': str(S1_DIR), 'pools': {}}
    pool_specs = [
        ('silo-sft-v1-en', None, None),
        ('dolci-think-sft-en', None, None),
        ('dolci-instruct-sft-en', ['en'], None),
        ('silo-sft-v1-eu-bridge', None, None),
        ('euromultisynth-instruct-v0.1', None, ['en', 'ka', 'ga']),
        ('smoltalk2-multiturn-if', None, None),
        ('synth-long-context-sft', None, None),
        ('finepdfs-eu35-replay', None, None),
        ('openeurollm-model-identity', None, None),
    ]
    for ds, inc, exc in pool_specs:
        _, info = extract_remainder(ds, POOLS[ds], counts[ds], include_langs=inc, exclude_langs=exc)
        rem_manifest['pools'][ds] = info

    print('[3/4] Building Stage-2 specialty pools (learnable LC + stripped EU /no_think)...')
    rem_manifest['specialty_pools'] = build_specialty_pools()
    (REM_DIR / 'manifest.json').write_text(json.dumps(rem_manifest, indent=2) + '\n')

    print('[4/4] Materializing 6 Stage-2 cooldown mixes...')
    p_silo = [REM_DIR / 'silo-sft-v1-en_unused.parquet']
    p_dthk = [REM_DIR / 'dolci-think-sft-en_unused.parquet']
    p_dins = [REM_DIR / 'dolci-instruct-sft-en_seen_once.parquet']
    p_eub  = [REM_DIR / 'silo-sft-v1-eu-bridge_seen_once.parquet']
    p_eums = [REM_DIR / 'euromultisynth-instruct-v0.1_seen_once.parquet']
    p_smt2 = [REM_DIR / 'smoltalk2-multiturn-if_seen_once.parquet']
    p_fp   = [REM_DIR / 'finepdfs-eu35-replay_seen_once.parquet']
    p_id   = [REM_DIR / 'openeurollm-model-identity_seen_once.parquet']
    p_lc_u = [REM_DIR / 'synth_lc_learnable_unused.parquet']
    p_lc_both = [REM_DIR / 'synth_lc_learnable_unused.parquet', REM_DIR / 'synth_lc_learnable_seen_once.parquet']
    p_eustrip = [REM_DIR / 'silo_eu_bridge_stripped_nothink.parquet']

    # Note (R7): Under strict <=2x exposure, identity seen-once capacity is ~515k tok;
    # future builds target 500k tok (historical frozen mixes requested 640k).
    id_target_tok = 500_000
    mix_manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'mixes': []}

    # S2-0: Finish exact Stage-1 mix distribution (1.10B, 5.2% FP, 4.3% clean learnable LC)
    mix_manifest['mixes'].append(build_mix('s2_0_orig_mix_1p1b', [
        ('silo-sft-v1-en', p_silo, 577_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 272_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 64_000_000, 1.0),
        ('finepdfs-eu35-replay', p_fp, 57_000_000, 1.0),
        ('synth-lc-learnable', p_lc_u, 48_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 43_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 28_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 10_500_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=200, stage1_counts=counts))

    # S2-1: Finish Stage-1 mix minus FinePDFs (1.10B, 0% FP, renormalized, 4.5% clean learnable LC)
    mix_manifest['mixes'].append(build_mix('s2_1_orig_nofp_1p1b', [
        ('silo-sft-v1-en', p_silo, 609_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 287_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 68_000_000, 1.0),
        ('synth-lc-learnable', p_lc_u, 50_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 45_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 30_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 11_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=201, stage1_counts=counts))

    # S2-2: EU-Dense Cooldown (1.10B, 0% FP, 0% LC; matches mix-stage2-1p1b-cooldown-nolc)
    mix_manifest['mixes'].append(build_mix('s2_2_eu_dense_nolc_1p1b', [
        ('silo-sft-v1-en', p_silo, 473_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 288_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 150_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 100_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 65_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 25_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=202, stage1_counts=counts))

    # S2-2s: EU-Dense + Stripped Simple EU /no_think (controlled A/B vs S2-2!)
    # Shared canonical source-use budget prevents stripped + original bridge variants from exceeding 2x total (R5).
    # Note (F1): Under strict <=2x exposure with seed=203, 8M stripped tokens consumes 10,859 source rows
    # (14.09M original tokens), leaving 87.23M original tokens in the shared once-used bridge pool.
    # Future builds therefore target 8M stripped + 87M orig (+5M shifted to unused silo-sft-v1-en: 478M);
    # historical frozen mix targeted 40M stripped + 60M orig + 473M silo-en.
    mix_manifest['mixes'].append(build_mix('s2_2s_eu_dense_stripped_1p1b', [
        ('silo-sft-v1-en', p_silo, 478_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 288_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 150_000_000, 1.0),
        ('silo-eu-bridge-stripped-nothink', p_eustrip, 8_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 87_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 65_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 25_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=203, stage1_counts=counts))

    # S2-3: EU-Dense + 200M Clean Learnable 65k LC (1.30B, 0% FP, zero numeric-agg!)
    mix_manifest['mixes'].append(build_mix('s2_3_eu_dense_lc_1p3b', [
        ('silo-sft-v1-en', p_silo, 473_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 288_000_000, 1.0),
        ('synth-lc-learnable', p_lc_u, 200_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 150_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 100_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 65_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 25_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=204, stage1_counts=counts))

    # S2-LC: High-LC Specialist for Weight Merging (1.00B: 50% clean learnable 65k LC + 50% EU/chat/EN anchor)
    mix_manifest['mixes'].append(build_mix('s2_lc_specialist_1p0b', [
        ('synth-lc-learnable', p_lc_both, 500_000_000, 1.0),
        ('silo-sft-v1-en', p_silo, 215_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 130_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 70_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 45_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 30_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 10_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=205, stage1_counts=counts))

    (S2_DIR / 'stage2_mixes_manifest.json').write_text(json.dumps(mix_manifest, indent=2) + '\n')
    print('ALL STAGE-2 REMAINDER POOLS & 6 COOLDOWN MIXES BUILT SUCCESSFULLY.')


if __name__ == '__main__':
    main()
