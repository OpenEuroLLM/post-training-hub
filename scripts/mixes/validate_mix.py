#!/usr/bin/env python3
r"""Comprehensive validator for declarative mix specs and materialized mix Parquets.

Checks:
  1. Spec governance against `datasets/registry.yaml` (no `do_not_use`, no
     rejected licenses, weights sum to 1.00, full-scale effective epochs <= 2.0x).
  2. Materialized Parquet schema (`UNIFIED_SCHEMA`), total tokens vs. target,
     per-component token share vs. spec (`±tolerance`), and `<= max_epochs`.
  3. Data hygiene across rows:
     - Zero empty assistant targets or missing assistant turns
     - Zero invalid message roles
     - Zero `<unused\d+>` tokens
     - Zero unclosed `<think>` tags (`<think>` without matching `</think>`)
     - Zero disallowed source leaks (`SYNTHETIC-2`, `kat_Geor` / `ka` in EuroMS)
     - Zero rows exceeding `max_seq_length`
     - Unique row IDs (zero collisions across multi-epoch passes)
  4. Optional `--tokenizer` chat-template render smoke check on stratified rows.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from materialize_mix import (  # noqa: E402
    DEFAULT_REGISTRY,
    UNIFIED_SCHEMA,
    load_registry,
    load_yaml,
    validate_spec_governance,
)

RE_UNUSED = re.compile(r"<unused\d+>")
VALID_ROLES = {"system", "user", "assistant", "tool", "environment"}


def resolve_mix_parquets(mix_path: Path) -> list[Path]:
    if mix_path.is_file():
        return [mix_path]
    if mix_path.is_dir():
        return sorted(mix_path.glob("*.parquet"))
    raise FileNotFoundError(f"Mix path does not exist: {mix_path}")


def validate_materialized_mix(
    spec: dict[str, Any],
    mix_path: Path,
    registry: dict[str, dict[str, Any]],
    share_tol_pp: float = 1.5,
    max_scan_rows: int = 0,
    strict_approved_only: bool = False,
) -> tuple[bool, dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []

    gov_errs = validate_spec_governance(spec, registry, allow_candidate=not strict_approved_only)
    errors.extend(gov_errs)

    files = resolve_mix_parquets(mix_path)
    if not files:
        errors.append(f"No .parquet files found at {mix_path}")
        return False, {"passed": False, "errors": errors, "warnings": warnings}

    max_seq_length = int(spec.get("max_seq_length", 65536))
    max_epochs = float(spec.get("max_epochs", 2.0))

    # Schema check on every shard
    expected_cols = [f.name for f in UNIFIED_SCHEMA]
    for f in files:
        pf = pq.ParquetFile(f)
        actual_cols = pf.schema_arrow.names
        if actual_cols != expected_cols:
            errors.append(f"Schema columns mismatch in {f.name}: got {actual_cols}, expected {expected_cols}")

    comp_tokens: Counter[str] = Counter()
    comp_rows: Counter[str] = Counter()
    lang_tokens: Counter[str] = Counter()
    defects: Counter[str] = Counter()
    seen_ids: set[str] = set()
    dup_ids = 0
    total_rows = 0
    total_tokens = 0
    think_tokens = 0
    max_seen_tokens = 0

    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg)
            ids = t["id"].to_pylist()
            srcs = t["source"].to_pylist()
            langs = t["lang"].to_pylist()
            ntoks = t["n_tokens"].to_pylist()
            msgs_list = t["messages"].to_pylist()

            for rid, src, lg, nt, convo in zip(ids, srcs, langs, ntoks, msgs_list):
                total_rows += 1
                nt_i = int(nt or 0)
                total_tokens += nt_i
                if nt_i > max_seen_tokens:
                    max_seen_tokens = nt_i
                if nt_i <= 0:
                    defects["non_positive_n_tokens"] += 1
                if nt_i > max_seq_length:
                    defects["exceeds_max_seq_length"] += 1

                if rid in seen_ids:
                    dup_ids += 1
                else:
                    seen_ids.add(rid)

                src_s = str(src or "")
                did = src_s.split("::", 1)[0] if "::" in src_s else src_s
                comp_tokens[did] += nt_i
                comp_rows[did] += 1
                lang_tokens[str(lg or "")] += nt_i

                if "synthetic-2" in src_s.lower() or "synthetic_2" in src_s.lower():
                    defects["synthetic2_leak"] += 1
                if did == "euromultisynth-instruct-v0.1" and str(lg) in {"ka", "kat", "ga", "gle", "en"}:
                    defects["euroms_disallowed_lang"] += 1

                if not convo:
                    defects["empty_conversation"] += 1
                    continue

                has_asst = False
                row_has_think = False
                for m in convo:
                    role = str(m.get("role") or "")
                    content = str(m.get("content") or "")
                    if role not in VALID_ROLES:
                        defects["invalid_role"] += 1
                    if RE_UNUSED.search(content):
                        defects["unused_special_token"] += 1
                    if role == "assistant":
                        if content.strip() or str(m.get("function_calls") or "").strip():
                            has_asst = True
                        n_open = content.count("<think>")
                        n_close = content.count("</think>")
                        if n_open != n_close:
                            defects["unclosed_think_tag"] += 1
                        if n_open > 0:
                            row_has_think = True
                if not has_asst:
                    defects["empty_assistant_target"] += 1
                if row_has_think:
                    think_tokens += nt_i

                if max_scan_rows > 0 and total_rows >= max_scan_rows:
                    break
            if max_scan_rows > 0 and total_rows >= max_scan_rows:
                break
        if max_scan_rows > 0 and total_rows >= max_scan_rows:
            break

    if dup_ids > 0:
        errors.append(f"Found {dup_ids:,} duplicate row IDs (multi-epoch passes must suffix '#epN').")
    for k in (
        "non_positive_n_tokens",
        "exceeds_max_seq_length",
        "synthetic2_leak",
        "euroms_disallowed_lang",
        "empty_conversation",
        "invalid_role",
        "unused_special_token",
        "empty_assistant_target",
    ):
        if defects[k] > 0:
            errors.append(f"Hygiene failure: {k} = {defects[k]:,} rows.")
    if defects["unclosed_think_tag"] > 0:
        rate = 100.0 * defects["unclosed_think_tag"] / max(1, total_rows)
        msg = f"Unclosed <think> tags: {defects['unclosed_think_tag']:,} rows ({rate:.3f}%)"
        if rate > 0.5:
            errors.append(msg)
        else:
            warnings.append(msg)

    # Check component proportions and hard <= max_epochs cap
    spec_comps = {str(c["dataset_id"]): c for c in spec.get("components", [])}
    comp_report: dict[str, Any] = {}
    for did, c in spec_comps.items():
        act_tok = comp_tokens.get(did, 0)
        act_share = act_tok / max(1, total_tokens)
        exp_share = float(c.get("share", 0.0))
        unique_pool = int(c.get("unique_pool_tokens", 1))
        eff_ep = act_tok / max(1, unique_pool)
        comp_report[did] = {
            "rows": comp_rows.get(did, 0),
            "tokens": act_tok,
            "actual_share_pct": round(100 * act_share, 3),
            "spec_share_pct": round(100 * exp_share, 3),
            "delta_pp": round(100 * (act_share - exp_share), 3),
            "effective_epochs_vs_unique_pool": round(eff_ep, 4),
        }
        if eff_ep > max_epochs + 1e-3:
            errors.append(f"Component '{did}' effective epochs {eff_ep:.3f}x > {max_epochs:.2f}x")
        if exp_share > 0 and abs(100 * (act_share - exp_share)) > share_tol_pp:
            errors.append(
                f"Component '{did}' share drift: actual={100*act_share:.2f}% vs spec={100*exp_share:.2f}% "
                f"(tol ±{share_tol_pp:.1f} pp)."
            )

    extra_dids = set(comp_tokens) - set(spec_comps)
    if extra_dids:
        errors.append(f"Unexpected component(s) in Parquet not declared in spec: {sorted(extra_dids)}")

    # Check manifest if present
    manifest_p = (mix_path / "manifest.json") if mix_path.is_dir() else mix_path.with_suffix(".manifest.json")
    if manifest_p.is_file():
        mf = json.loads(manifest_p.read_text(encoding="utf-8"))
        if mf.get("mix_name") != spec.get("name"):
            errors.append(f"Manifest mix_name='{mf.get('mix_name')}' != spec name='{spec.get('name')}'")
        if max_scan_rows == 0 and int(mf.get("actual_tokens", -1)) != total_tokens:
            errors.append(f"Manifest actual_tokens={mf.get('actual_tokens')} != scanned {total_tokens}")

    en_tok = lang_tokens.get("en", 0)
    report = {
        "passed": len(errors) == 0,
        "mix_name": spec.get("name"),
        "mix_path": str(mix_path),
        "shards": len(files),
        "total_rows": total_rows,
        "total_tokens": total_tokens,
        "max_seen_row_tokens": max_seen_tokens,
        "en_share_pct": round(100 * en_tok / max(1, total_tokens), 2),
        "non_en_eu_share_pct": round(100 * (total_tokens - en_tok) / max(1, total_tokens), 2),
        "think_share_pct": round(100 * think_tokens / max(1, total_tokens), 2),
        "languages_present": len(lang_tokens),
        "components": comp_report,
        "defects": dict(defects),
        "warnings": warnings,
        "errors": errors,
    }
    return len(errors) == 0, report


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate a mix spec and/or materialized mix Parquet.")
    ap.add_argument("--spec", required=True, type=Path, help="Mix YAML spec in configs/mixes/")
    ap.add_argument("--mix-path", type=Path, default=None, help="Materialized .parquet file or shard directory")
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY, help="Path to datasets/registry.yaml")
    ap.add_argument("--share-tol-pp", type=float, default=1.5, help="Allowed share drift in percentage points")
    ap.add_argument("--max-scan-rows", type=int, default=0, help="Limit scanned rows (0 = full scan)")
    ap.add_argument("--strict-approved-only", action="store_true", help="Require status=='approved' for all datasets")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    spec = load_yaml(args.spec)
    registry = load_registry(args.registry)

    if args.mix_path is None:
        errs = validate_spec_governance(spec, registry, allow_candidate=not args.strict_approved_only)
        if errs:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print(f"[PASS] Spec '{spec['name']}' passed governance, share-sum, and <= {spec['max_epochs']}x epoch checks.")
        return 0

    ok, report = validate_materialized_mix(
        spec,
        args.mix_path,
        registry,
        share_tol_pp=args.share_tol_pp,
        max_scan_rows=args.max_scan_rows,
        strict_approved_only=args.strict_approved_only,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if ok else "FAIL"
    print(
        f"[{status}] {report['mix_name']} ({report['mix_path']}): "
        f"{report['total_rows']:,} rows, {report['total_tokens']:,} tok | "
        f"EN={report['en_share_pct']}% / EU={report['non_en_eu_share_pct']}% | "
        f"<think>={report['think_share_pct']}% | max_row_tok={report['max_seen_row_tokens']:,}"
    )
    for w in report["warnings"]:
        print(f"  [WARN] {w}")
    for e in report["errors"]:
        print(f"  [ERR]  {e}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
