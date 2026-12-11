#!/usr/bin/env python3
"""Deterministic, governance-checked SFT mix materializer for OpenEuroLLM Prelude.

Reads a declarative mix spec (`configs/mixes/*.yaml`) and a local pool-path
mapping (`--pools-config`), verifies every component against `datasets/registry.yaml`
and the hard `<= max_epochs` (`2.0x`) repetition cap, and writes a UNIFIED_SCHEMA
Parquet file (or sharded Parquet directory for multi-billion-token mixes) plus a
JSON manifest with exact token/row accounting, effective epochs, language mix,
and SHA-256 checksums.

Examples:
  # Dry-run feasibility & epoch audit across full-scale or pilot scale:
  python3 scripts/mixes/materialize_mix.py \\
    --spec configs/mixes/mix-23b-max1x-fp0.yaml \\
    --pools-config local_pools.yaml \\
    --scale 500m --plan-only

  # Materialize a 500M pilot mix to a single Parquet:
  python3 scripts/mixes/materialize_mix.py \\
    --spec configs/mixes/mix-23b-max1x-fp0.yaml \\
    --pools-config local_pools.yaml \\
    --scale 500m \\
    --output /data/mixes/mix_23b_max1x_fp0_500m.parquet

  # Materialize a full-scale sharded mix (500M tokens per shard):
  python3 scripts/mixes/materialize_mix.py \\
    --spec configs/mixes/mix-23b-max1x-fp0.yaml \\
    --pools-config local_pools.yaml \\
    --scale full --shard-tokens 500000000 \\
    --output /data/mixes/mix_23b_max1x_fp0_full/
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    import yaml
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit("PyYAML is required (`pip install pyyaml`).") from exc

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_REGISTRY = REPO_ROOT / "datasets" / "registry.yaml"

MSG_STRUCT = pa.struct(
    [
        ("role", pa.large_string()),
        ("content", pa.large_string()),
        ("function_calls", pa.large_string()),
        ("functions", pa.large_string()),
    ]
)

UNIFIED_SCHEMA = pa.schema(
    [
        ("id", pa.large_string()),
        ("source", pa.large_string()),
        ("lang", pa.large_string()),
        ("n_tokens", pa.int32()),
        ("tools", pa.large_string()),
        ("messages", pa.large_list(MSG_STRUCT)),
    ]
)

DISALLOWED_STATUSES = {"do_not_use", "diagnostic_only"}


def parse_scale(scale_str: str, full_scale_tokens: int) -> int:
    s = scale_str.strip().lower()
    if s == "full":
        return int(full_scale_tokens)
    mult = 1
    if s.endswith("b"):
        mult = 1_000_000_000
        s = s[:-1]
    elif s.endswith("m"):
        mult = 1_000_000
        s = s[:-1]
    elif s.endswith("k"):
        mult = 1_000
        s = s[:-1]
    val = float(s) * mult
    if val <= 0:
        raise ValueError(f"Invalid --scale value: {scale_str!r}")
    return int(round(val))


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_registry(path: Path) -> dict[str, dict[str, Any]]:
    data = load_yaml(path)
    out: dict[str, dict[str, Any]] = {}
    for entry in data.get("datasets", []):
        out[str(entry["id"])] = entry
    return out


def validate_spec_governance(
    spec: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    allow_candidate: bool = True,
) -> list[str]:
    """Check spec schema, registry governance, weight sum, and full-scale <= max_epochs."""
    errors: list[str] = []
    max_epochs = float(spec.get("max_epochs", 2.0))
    if max_epochs > 2.0 + 1e-9:
        errors.append(f"Spec max_epochs={max_epochs} exceeds hard policy limit 2.0.")
    full_tok = int(spec.get("full_scale_tokens", 0))
    if full_tok <= 0:
        errors.append("full_scale_tokens must be > 0.")

    comps = spec.get("components", [])
    if not comps:
        errors.append("Spec has no components.")
        return errors

    share_sum = sum(float(c.get("share", 0.0)) for c in comps)
    if abs(share_sum - 1.0) > 0.002:
        errors.append(f"Component shares sum to {share_sum:.6f}, expected 1.0000 (±0.002).")

    seen_ids: set[str] = set()
    for c in comps:
        did = str(c.get("dataset_id", ""))
        if did in seen_ids:
            errors.append(f"Duplicate dataset_id in spec: {did}")
        seen_ids.add(did)

        if did not in registry:
            errors.append(f"Unknown dataset_id '{did}' not found in datasets/registry.yaml.")
        else:
            reg = registry[did]
            st = str(reg.get("status", ""))
            lic = str(reg.get("license_status", ""))
            if st in DISALLOWED_STATUSES:
                errors.append(f"Dataset '{did}' has disallowed governance status='{st}'.")
            if not allow_candidate and st != "approved":
                errors.append(f"Dataset '{did}' has status='{st}' (strict mode requires 'approved').")
            if lic in {"rejected_unspecified", "rejected_tainted"}:
                errors.append(f"Dataset '{did}' has rejected license_status='{lic}'.")

        pool_tok = int(c.get("unique_pool_tokens", 0))
        if pool_tok <= 0:
            errors.append(f"Component '{did}' must define unique_pool_tokens > 0.")
            continue
        fixed_tok = int(c.get("fixed_tokens", 0))
        target_full = fixed_tok if fixed_tok > 0 else int(round(full_tok * float(c.get("share", 0.0))))
        eff_ep = target_full / pool_tok
        if eff_ep > max_epochs + 1e-3:
            errors.append(
                f"Component '{did}' requires {target_full:,} tok on unique pool {pool_tok:,} "
                f"({eff_ep:.3f}x > max_epochs {max_epochs:.2f}x)."
            )
    return errors


def compute_component_budgets(spec: dict[str, Any], total_target_tokens: int) -> list[dict[str, Any]]:
    """Compute exact per-component target tokens at any requested scale."""
    full_tok = int(spec["full_scale_tokens"])
    is_pilot = total_target_tokens < full_tok
    comps = spec["components"]

    fixed_total = 0
    resolved: list[dict[str, Any]] = []
    for c in comps:
        fixed_full = int(c.get("fixed_tokens", 0))
        fixed_pilot = int(c.get("fixed_pilot_tokens", fixed_full))
        if fixed_full > 0:
            ft = min(fixed_pilot if is_pilot else fixed_full, int(c["unique_pool_tokens"] * float(spec["max_epochs"])))
            fixed_total += ft
            resolved.append({**c, "_target_tokens": ft, "_is_fixed": True})
        else:
            resolved.append({**c, "_target_tokens": 0, "_is_fixed": False})

    rem = max(0, total_target_tokens - fixed_total)
    allocated = 0
    share_items = [r for r in resolved if not r["_is_fixed"]]
    for idx, item in enumerate(share_items):
        if idx < len(share_items) - 1:
            t = int(round(rem * float(item["share"])))
        else:
            t = max(0, rem - allocated)
        item["_target_tokens"] = t
        allocated += t
    return resolved


def resolve_pool_files(pool_entry: str | list[str]) -> list[Path]:
    patterns = [pool_entry] if isinstance(pool_entry, str) else list(pool_entry)
    files: list[Path] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.glob("*.parquet")))
        else:
            matched = sorted(Path(x) for x in glob.glob(pat))
            files.extend(m for m in matched if m.is_file())
    # Deduplicate preserving order
    seen: set[Path] = set()
    uniq: list[Path] = []
    for f in files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            uniq.append(f)
    return uniq


def estimate_row_tokens(convo: list[dict[str, Any]] | None, tok: Any = None) -> int:
    text = "\n".join(str(m.get("content") or "") for m in (convo or []))
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False).ids) + 4 * len(convo or [])
    return max(1, len(text) // 4 + 4 * len(convo or []))


def normalize_table(tbl: pa.Table, dataset_id: str, tok: Any = None) -> pa.Table:
    """Normalize an input Parquet table into UNIFIED_SCHEMA and tag `source` with dataset_id."""
    n = len(tbl)
    names = set(tbl.column_names)

    # id
    if "id" in names:
        id_col = pc.cast(tbl["id"], pa.large_string())
    else:
        id_col = pa.array([f"{dataset_id}:{i}" for i in range(n)], type=pa.large_string())

    # source -> always prefix with "<dataset_id>::" unless already prefixed
    if "source" in names:
        raw_src = tbl["source"].to_pylist()
        pref = f"{dataset_id}::"
        src_vals = [
            s if (isinstance(s, str) and s.startswith(pref)) else f"{pref}{s or dataset_id}"
            for s in raw_src
        ]
        src_col = pa.array(src_vals, type=pa.large_string())
    else:
        src_col = pa.array([f"{dataset_id}::{dataset_id}"] * n, type=pa.large_string())

    # lang (also accept 'language' alias)
    lang_key = "lang" if "lang" in names else ("language" if "language" in names else None)
    if lang_key is not None:
        lang_col = pc.cast(pc.coalesce(tbl[lang_key], pa.scalar("en", type=pa.large_string())), pa.large_string())
    else:
        lang_col = pa.array(["en"] * n, type=pa.large_string())

    # tools
    if "tools" in names:
        t_col = tbl["tools"]
        if pa.types.is_null(t_col.type):
            tools_col = pa.array([None] * n, type=pa.large_string())
        else:
            tools_col = pc.cast(t_col, pa.large_string())
    else:
        tools_col = pa.array([None] * n, type=pa.large_string())

    # messages
    if "messages" not in names:
        raise ValueError(f"Pool for '{dataset_id}' is missing required 'messages' column.")
    msg_col = tbl["messages"]
    try:
        msg_norm = pc.cast(msg_col, pa.large_list(MSG_STRUCT))
    except Exception:
        rows = []
        for convo in msg_col.to_pylist():
            norm_c = []
            for m in convo or []:
                norm_c.append(
                    {
                        "role": str(m.get("role") or ""),
                        "content": "" if m.get("content") is None else str(m.get("content")),
                        "function_calls": None if m.get("function_calls") is None else str(m.get("function_calls")),
                        "functions": None if m.get("functions") is None else str(m.get("functions")),
                    }
                )
            rows.append(norm_c)
        msg_norm = pa.array(rows, type=pa.large_list(MSG_STRUCT))

    # n_tokens (compute if missing, e.g. small identity release)
    if "n_tokens" in names:
        ntok_col = pc.cast(tbl["n_tokens"], pa.int32())
    else:
        ntok_col = pa.array(
            [estimate_row_tokens(c, tok) for c in msg_norm.to_pylist()],
            type=pa.int32(),
        )

    return pa.Table.from_arrays(
        [id_col, src_col, lang_col, ntok_col, tools_col, msg_norm],
        schema=UNIFIED_SCHEMA,
    )


def filter_table(tbl: pa.Table, comp: dict[str, Any], max_seq_length: int) -> pa.Table:
    """Apply per-component language, sequence-length, and non-empty assistant target filters."""
    mask = pc.and_(
        pc.greater(tbl["n_tokens"], pa.scalar(0, type=pa.int32())),
        pc.less_equal(tbl["n_tokens"], pa.scalar(max_seq_length, type=pa.int32())),
    )
    inc = comp.get("include_langs")
    if inc:
        mask = pc.and_(mask, pc.is_in(tbl["lang"], value_set=pa.array(inc, type=pa.large_string())))
    exc = comp.get("exclude_langs")
    if exc:
        mask = pc.and_(mask, pc.invert(pc.is_in(tbl["lang"], value_set=pa.array(exc, type=pa.large_string()))))
    tbl = tbl.filter(mask)
    if len(tbl) == 0:
        return tbl
    # Drop rows with zero non-empty assistant target (neither text content nor function_calls)
    valid_idx = []
    for i, convo in enumerate(tbl["messages"].to_pylist()):
        if any(
            m.get("role") == "assistant"
            and ((m.get("content") or "").strip() or (m.get("function_calls") or "").strip())
            for m in (convo or [])
        ):
            valid_idx.append(i)
    if len(valid_idx) == len(tbl):
        return tbl
    return tbl.take(valid_idx)


def inspect_pool_tokens(files: list[Path], comp: dict[str, Any], max_seq_length: int, tok: Any = None) -> tuple[int, int]:
    """Quickly count eligible rows and tokens across pool Parquet files (metadata-only columns)."""
    total_rows = 0
    total_toks = 0
    inc = set(comp.get("include_langs") or [])
    exc = set(comp.get("exclude_langs") or [])
    for f in files:
        pf = pq.ParquetFile(f)
        names = set(pf.schema_arrow.names)
        lang_key = "lang" if "lang" in names else ("language" if "language" in names else None)
        if "n_tokens" not in names:
            t_full = normalize_table(pf.read(), str(comp["dataset_id"]), tok=tok)
            t_full = filter_table(t_full, comp, max_seq_length)
            total_rows += len(t_full)
            if len(t_full) > 0:
                total_toks += int(pc.sum(t_full["n_tokens"]).as_py())
            continue
        cols = ["n_tokens"] + ([lang_key] if lang_key else [])
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=cols)
            nt = pc.cast(t["n_tokens"], pa.int32())
            mask = pc.and_(
                pc.greater(nt, pa.scalar(0, type=pa.int32())),
                pc.less_equal(nt, pa.scalar(max_seq_length, type=pa.int32())),
            )
            if lang_key and (inc or exc):
                lg = pc.cast(t[lang_key], pa.large_string())
                if inc:
                    mask = pc.and_(mask, pc.is_in(lg, value_set=pa.array(sorted(inc), type=pa.large_string())))
                if exc:
                    mask = pc.and_(mask, pc.invert(pc.is_in(lg, value_set=pa.array(sorted(exc), type=pa.large_string()))))
            nt_f = pc.filter(nt, mask)
            total_rows += len(nt_f)
            if len(nt_f) > 0:
                total_toks += int(pc.sum(nt_f).as_py())
    return total_rows, total_toks


def sample_component(
    files: list[Path],
    comp: dict[str, Any],
    target_tokens: int,
    max_seq_length: int,
    max_epochs: float,
    seed: int,
    tok: Any = None,
) -> tuple[pa.Table, dict[str, Any]]:
    """Deterministically materialize exact target tokens for one component (supports <= max_epochs)."""
    did = str(comp["dataset_id"])
    rng = random.Random(seed)

    # First pass: inspect available eligible tokens across files
    avail_rows, avail_toks = inspect_pool_tokens(files, comp, max_seq_length, tok=tok)
    if avail_toks == 0:
        raise RuntimeError(f"Component '{did}' has 0 eligible tokens across {[str(f) for f in files]}")

    eff_epochs = target_tokens / avail_toks
    if eff_epochs > max_epochs + 1e-3:
        raise RuntimeError(
            f"HARD CAP VIOLATION for '{did}': need {target_tokens:,} tok from {avail_toks:,} eligible pool tok "
            f"({eff_epochs:.3f}x > max_epochs {max_epochs:.2f}x)."
        )

    # Read strategy: if target < 0.65 * avail_toks and multiple row groups, stream shuffled row groups
    # until collecting >= 1.15 * target_tokens (fast & low RAM on 11GB+ pools).
    full_passes = int(math.floor(eff_epochs))
    rem_tokens = max(0, target_tokens - full_passes * avail_toks)
    need_full_load = full_passes >= 1 or target_tokens >= int(0.65 * avail_toks)

    seen_ids: set[str] = set()
    collected_tables: list[pa.Table] = []

    if need_full_load:
        for f in files:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                t = filter_table(normalize_table(pf.read_row_group(rg), did, tok=tok), comp, max_seq_length)
                if len(t) == 0:
                    continue
                ids = t["id"].to_pylist()
                keep = [i for i, rid in enumerate(ids) if rid not in seen_ids and not seen_ids.add(rid)]
                if not keep:
                    continue
                if len(keep) < len(ids):
                    t = t.take(keep)
                collected_tables.append(t)
        base_tbl = pa.concat_tables(collected_tables) if collected_tables else UNIFIED_SCHEMA.empty_table()
    else:
        # Priority order: if user supplied multiple files (e.g. MT-enriched Dolci-Think first),
        # consume earlier files in order before randomly sampling row groups from later huge files.
        acc_tok = 0
        buffer_target = int(target_tokens * 1.15) + 50_000
        for fi, f in enumerate(files):
            if acc_tok >= buffer_target:
                break
            pf = pq.ParquetFile(f)
            rgs = list(range(pf.num_row_groups))
            # Shuffle row groups inside the final / single large file for uniform subsampling
            if fi == len(files) - 1:
                rng.shuffle(rgs)
            for rg in rgs:
                if acc_tok >= buffer_target:
                    break
                t = filter_table(normalize_table(pf.read_row_group(rg), did, tok=tok), comp, max_seq_length)
                if len(t) == 0:
                    continue
                ids = t["id"].to_pylist()
                keep = [i for i, rid in enumerate(ids) if rid not in seen_ids and not seen_ids.add(rid)]
                if not keep:
                    continue
                if len(keep) < len(ids):
                    t = t.take(keep)
                acc_tok += int(pc.sum(t["n_tokens"]).as_py())
                collected_tables.append(t)
        base_tbl = pa.concat_tables(collected_tables) if collected_tables else UNIFIED_SCHEMA.empty_table()

    base_tok = int(pc.sum(base_tbl["n_tokens"]).as_py()) if len(base_tbl) > 0 else 0
    if len(files) > 1 and need_full_load:
        # Recheck effective epochs after cross-file deduplication
        eff_epochs = target_tokens / max(1, base_tok)
        if eff_epochs > max_epochs + 1e-3:
            raise RuntimeError(
                f"HARD CAP VIOLATION after dedup for '{did}': need {target_tokens:,} tok from {base_tok:,} "
                f"unique tok ({eff_epochs:.3f}x > max_epochs {max_epochs:.2f}x)."
            )
        full_passes = int(math.floor(eff_epochs))
        rem_tokens = max(0, target_tokens - full_passes * base_tok)

    out_parts: list[pa.Table] = []
    # Full passes (up to 2)
    for ep in range(full_passes):
        idx = list(range(len(base_tbl)))
        random.Random(seed + 1000 * ep).shuffle(idx)
        part = base_tbl.take(idx)
        if ep > 0:
            new_ids = pa.array([f"{x}#ep{ep + 1}" for x in part["id"].to_pylist()], type=pa.large_string())
            part = part.set_column(0, "id", new_ids)
        out_parts.append(part)

    # Fractional remainder pass
    if rem_tokens > 0 and len(base_tbl) > 0:
        idx = list(range(len(base_tbl)))
        if len(files) == 1 or need_full_load:
            random.Random(seed + 1000 * full_passes).shuffle(idx)
        ntoks = base_tbl["n_tokens"].to_pylist()
        chosen: list[int] = []
        acc = 0
        for i in idx:
            chosen.append(i)
            acc += int(ntoks[i])
            if acc >= rem_tokens:
                break
        part = base_tbl.take(chosen)
        if full_passes > 0:
            new_ids = pa.array([f"{x}#ep{full_passes + 1}" for x in part["id"].to_pylist()], type=pa.large_string())
            part = part.set_column(0, "id", new_ids)
        out_parts.append(part)

    out_tbl = pa.concat_tables(out_parts) if out_parts else UNIFIED_SCHEMA.empty_table()
    actual_tok = int(pc.sum(out_tbl["n_tokens"]).as_py()) if len(out_tbl) > 0 else 0
    stats = {
        "dataset_id": did,
        "mode": comp.get("mode", ""),
        "target_tokens": target_tokens,
        "actual_tokens": actual_tok,
        "rows": len(out_tbl),
        "eligible_pool_tokens": avail_toks,
        "effective_epochs": round(actual_tok / max(1, avail_toks), 4),
        "files": [str(f) for f in files],
    }
    return out_tbl, stats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_shuffled_output(
    tables: list[pa.Table],
    output: Path,
    seed: int,
    shard_tokens: int | None,
) -> tuple[list[dict[str, Any]], int, int, Counter[str], int]:
    """Globally shuffle combined table and write single Parquet or sharded Parquets."""
    comb = pa.concat_tables(tables)
    n = len(comb)
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    comb = comb.take(idx)

    lang_tok: Counter[str] = Counter()
    think_tok = 0
    langs = comb["lang"].to_pylist()
    ntoks = comb["n_tokens"].to_pylist()
    msgs_col = comb["messages"].to_pylist()
    for lg, nt, convo in zip(langs, ntoks, msgs_col):
        nt_i = int(nt)
        lang_tok[str(lg)] += nt_i
        if any(m.get("role") == "assistant" and "<think>" in (m.get("content") or "") for m in (convo or [])):
            think_tok += nt_i

    total_tok = sum(int(x) for x in ntoks)
    written: list[dict[str, Any]] = []

    if shard_tokens and shard_tokens > 0:
        output.mkdir(parents=True, exist_ok=True)
        shard_idx = 0
        start = 0
        acc = 0
        for i, nt in enumerate(ntoks):
            acc += int(nt)
            if acc >= shard_tokens or i == n - 1:
                sub = comb.slice(start, i - start + 1)
                sp = output / f"train-{shard_idx:05d}.parquet"
                pq.write_table(sub, sp, compression="zstd")
                written.append(
                    {
                        "path": str(sp),
                        "rows": len(sub),
                        "tokens": acc,
                        "sha256": sha256_file(sp),
                    }
                )
                shard_idx += 1
                start = i + 1
                acc = 0
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(comb, output, compression="zstd")
        written.append(
            {
                "path": str(output),
                "rows": n,
                "tokens": total_tok,
                "sha256": sha256_file(output),
            }
        )

    return written, n, total_tok, lang_tok, think_tok


def main() -> int:
    ap = argparse.ArgumentParser(description="Materialize a governance-checked Prelude clean SFT mix.")
    ap.add_argument("--spec", required=True, type=Path, help="Mix YAML spec in configs/mixes/")
    ap.add_argument("--pools-config", required=True, type=Path, help="YAML mapping dataset_id -> local parquet path/glob")
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY, help="Path to datasets/registry.yaml")
    ap.add_argument("--scale", default="full", help="Target scale: full | 2b | 500m | <int tokens>")
    ap.add_argument("--output", type=Path, default=None, help="Output .parquet file or directory (when --shard-tokens set)")
    ap.add_argument("--shard-tokens", type=int, default=None, help="If set, write sharded Parquets of ~N tokens each into --output dir")
    ap.add_argument("--seed", type=int, default=None, help="Override spec default_seed")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer.json if any pool omits n_tokens")
    ap.add_argument("--plan-only", action="store_true", help="Validate spec & pool capacities without writing output")
    ap.add_argument("--strict-approved-only", action="store_true", help="Reject datasets with status='candidate'")
    args = ap.parse_args()

    t0 = time.time()
    tok = None
    if args.tokenizer is not None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))
    spec = load_yaml(args.spec)
    registry = load_registry(args.registry)
    gov_errors = validate_spec_governance(spec, registry, allow_candidate=not args.strict_approved_only)
    if gov_errors:
        for e in gov_errors:
            print(f"[ERROR] {e}", file=sys.stderr)
        return 1

    pools_cfg = load_yaml(args.pools_config)
    pools = pools_cfg.get("pools", pools_cfg)
    max_epochs = float(spec.get("max_epochs", 2.0))
    max_seq_length = int(spec.get("max_seq_length", 65536))
    seed = int(args.seed if args.seed is not None else spec.get("default_seed", 42))
    target_total = parse_scale(args.scale, int(spec["full_scale_tokens"]))

    budgets = compute_component_budgets(spec, target_total)

    print(
        f"[mix] Spec={spec['name']} | scale={args.scale} ({target_total:,} tok) | "
        f"max_epochs={max_epochs:.2f}x | max_seq_len={max_seq_length:,} | seed={seed}",
        flush=True,
    )

    if args.plan_only:
        plan_ok = True
        print(f"{'Dataset ID':32s} {'Target Tok':>14s} {'Share':>7s} {'Pool Tok':>14s} {'Eff Ep':>8s} {'Status'}")
        for comp in budgets:
            did = str(comp["dataset_id"])
            tgt = int(comp["_target_tokens"])
            if did not in pools:
                print(f"{did:32s} {tgt:14,d} {100*tgt/target_total:6.2f}% {'MISSING':>14s} {'N/A':>8s} FAIL (not in pools-config)")
                plan_ok = False
                continue
            files = resolve_pool_files(pools[did])
            if not files:
                print(f"{did:32s} {tgt:14,d} {100*tgt/target_total:6.2f}% {'0 files':>14s} {'N/A':>8s} FAIL (no parquet files)")
                plan_ok = False
                continue
            _, avail = inspect_pool_tokens(files, comp, max_seq_length, tok=tok)
            ep = tgt / max(1, avail)
            ok = avail > 0 and ep <= max_epochs + 1e-3
            status = "OK" if ok else f"FAIL ({ep:.2f}x > {max_epochs:.2f}x)"
            if not ok:
                plan_ok = False
            print(f"{did:32s} {tgt:14,d} {100*tgt/target_total:6.2f}% {avail:14,d} {ep:7.3f}x {status}")
        return 0 if plan_ok else 1

    if args.output is None:
        print("[ERROR] --output is required unless --plan-only is set.", file=sys.stderr)
        return 1

    tables: list[pa.Table] = []
    comp_stats: list[dict[str, Any]] = []
    for ci, comp in enumerate(budgets):
        did = str(comp["dataset_id"])
        tgt = int(comp["_target_tokens"])
        if tgt <= 0:
            continue
        if did not in pools:
            print(f"[ERROR] Missing '{did}' in {args.pools_config}", file=sys.stderr)
            return 1
        files = resolve_pool_files(pools[did])
        if not files:
            print(f"[ERROR] No Parquet files resolved for '{did}': {pools[did]}", file=sys.stderr)
            return 1
        tbl, st = sample_component(files, comp, tgt, max_seq_length, max_epochs, seed + ci * 17, tok=tok)
        tables.append(tbl)
        comp_stats.append(st)
        print(
            f"[mix]   {did:30s}: {st['rows']:9,d} rows | {st['actual_tokens']:13,d} tok "
            f"({100*st['actual_tokens']/target_total:5.2f}%) | {st['effective_epochs']:.3f}x of pool",
            flush=True,
        )

    written, total_rows, total_tok, lang_tok, think_tok = write_shuffled_output(
        tables, args.output, seed, args.shard_tokens
    )
    for st in comp_stats:
        st["actual_share"] = round(st["actual_tokens"] / max(1, total_tok), 6)

    en_tok = lang_tok.get("en", 0)
    eu_tok = total_tok - en_tok
    manifest = {
        "schema_version": 1,
        "mix_name": spec["name"],
        "spec_path": str(args.spec),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scale": args.scale,
        "seed": seed,
        "max_epochs_policy": max_epochs,
        "max_seq_length": max_seq_length,
        "target_tokens": target_total,
        "actual_tokens": total_tok,
        "total_rows": total_rows,
        "summary": {
            "en_tokens": en_tok,
            "en_share": round(en_tok / max(1, total_tok), 6),
            "non_en_eu_tokens": eu_tok,
            "non_en_eu_share": round(eu_tok / max(1, total_tok), 6),
            "think_tokens": think_tok,
            "think_share": round(think_tok / max(1, total_tok), 6),
            "max_effective_epochs": max((s["effective_epochs"] for s in comp_stats), default=0.0),
            "languages_present": len(lang_tok),
        },
        "components": comp_stats,
        "top_languages_tokens": dict(lang_tok.most_common(40)),
        "outputs": written,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    manifest_path = (args.output / "manifest.json") if args.shard_tokens else args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[mix] DONE {spec['name']} -> {args.output}: {total_rows:,} rows, {total_tok:,} tok | "
        f"EN={100*en_tok/max(1,total_tok):.1f}% / EU={100*eu_tok/max(1,total_tok):.1f}% | "
        f"<think>={100*think_tok/max(1,total_tok):.1f}% | "
        f"max_ep={manifest['summary']['max_effective_epochs']:.3f}x | "
        f"manifest={manifest_path} ({manifest['elapsed_seconds']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
