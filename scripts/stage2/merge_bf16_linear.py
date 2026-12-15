#!/usr/bin/env python3
"""Fail-closed CPU float32->bfloat16 linear checkpoint merge with safe directory publication.

Guards (Codex audit R8, R9, T7):
  1. Validates exact tensor key sets, tensor shapes, no duplicate keys across shards,
     and finite values in all merged tensors.
  2. Validates semantic `config.json` fields and sidecar hashes (`tokenizer.json`,
     `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`) across
     ALL parent checkpoints before accumulation.
  3. Builds into a unique sibling staging directory and publishes to a fresh destination
     via a single POSIX directory rename. Existing nonempty destinations are rejected by
     default (`replace_existing=False`). When `replace_existing=True` is explicitly passed,
     replacement uses a recoverable two-step rename (`out -> .<name>.prev.<pid>.<ns>`,
     `build -> out`) with automatic rollback on caught exceptions; note that this optional
     replacement path is **not strictly atomic** across an abrupt SIGKILL between the two
     renames—if interrupted mid-swap, the prior checkpoint remains intact at
     `.<name>.prev.*` and can be restored via `mv .<name>.prev.* <name>`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

SEMANTIC_CONFIG_KEYS = (
    "architectures",
    "model_type",
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "max_position_embeddings",
    "rope_theta",
    "rope_scaling",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "tie_word_embeddings",
)

COMPAT_SIDECARS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all(d: Path) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    from safetensors import safe_open

    ts: dict[str, Any] = {}
    meta: dict[str, str] = {}
    hashes: dict[str, str] = {}
    shards = sorted(d.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors found in {d}")
    for p in shards:
        hashes[p.name] = sha256_file(p)
        with safe_open(p, framework="pt", device="cpu") as f:
            if not meta:
                meta = dict(f.metadata() or {})
            for k in f.keys():
                if k in ts:
                    raise ValueError(f"Duplicate tensor key {k} across shards in {d}")
                ts[k] = f.get_tensor(k)
    return ts, meta, hashes


def validate_parent_compatibility(parent_dirs: list[Path]) -> dict[str, Any]:
    """Verify semantic config.json & tokenizer/template sidecars match across all parents."""
    if not parent_dirs:
        raise ValueError("parent_dirs must be non-empty")

    ref_dir = parent_dirs[0]
    ref_cfg_p = ref_dir / "config.json"
    if not ref_cfg_p.exists():
        raise FileNotFoundError(f"Missing config.json in reference parent {ref_dir}")
    ref_cfg = json.loads(ref_cfg_p.read_text(encoding="utf-8"))
    ref_semantic = {k: ref_cfg.get(k) for k in SEMANTIC_CONFIG_KEYS}

    ref_sidecars: dict[str, str] = {}
    for name in COMPAT_SIDECARS:
        p = ref_dir / name
        if p.exists():
            ref_sidecars[name] = sha256_file(p)

    for pdir in parent_dirs[1:]:
        cfg_p = pdir / "config.json"
        if not cfg_p.exists():
            raise FileNotFoundError(f"Missing config.json in parent {pdir}")
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        for k in SEMANTIC_CONFIG_KEYS:
            if cfg.get(k) != ref_semantic[k]:
                raise ValueError(
                    f"Semantic config mismatch for key {k!r} in {pdir}: "
                    f"got {cfg.get(k)!r}, expected {ref_semantic[k]!r}"
                )
        for name in COMPAT_SIDECARS:
            sp = pdir / name
            if name in ref_sidecars:
                if not sp.exists():
                    raise ValueError(f"Missing compatibility sidecar {name!r} in parent {pdir}")
                h = sha256_file(sp)
                if h != ref_sidecars[name]:
                    raise ValueError(
                        f"Sidecar hash mismatch for {name!r} in {pdir}: "
                        f"got {h}, expected {ref_sidecars[name]}"
                    )
            elif sp.exists():
                raise ValueError(f"Unexpected extra sidecar {name!r} in parent {pdir}")

    return {
        "semantic_config": ref_semantic,
        "sidecar_sha256": ref_sidecars,
    }


def publish_directory_atomic(
    tmp_dir: Path,
    out_dir: Path,
    replace_existing: bool = False,
    _rename_fn=os.rename,
) -> None:
    """Publish a complete staged directory to `out_dir`.

    - Fresh destination (`not out_dir.exists()`): single POSIX rename (atomic).
    - Existing nonempty destination: rejected by default (`replace_existing=False`).
    - Optional replacement (`replace_existing=True`): recoverable two-step rename
      (`out -> .<name>.prev.<pid>.<ns>`, then `tmp -> out`). Restores backup on any
      caught exception; if abruptly killed between the two renames, restore manually
      from `.<name>.prev.*` (brief visibility gap, zero data loss).
    """
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        is_empty = out_dir.is_dir() and not any(out_dir.iterdir())
        if not is_empty and not replace_existing:
            raise FileExistsError(
                f"Destination {out_dir} already exists and is non-empty; "
                "pass replace_existing=True (or --replace-existing) for recoverable two-step replacement."
            )
        backup_dir = out_dir.parent / f".{out_dir.name}.prev.{os.getpid()}.{time.time_ns()}"
        _rename_fn(out_dir, backup_dir)
        try:
            _rename_fn(tmp_dir, out_dir)
        except Exception:
            # Restore prior usable checkpoint immediately before propagating error
            if backup_dir.exists() and not out_dir.exists():
                os.rename(backup_dir, out_dir)
            raise
        shutil.rmtree(backup_dir)
    else:
        _rename_fn(tmp_dir, out_dir)


def merge_checkpoints(
    srcs: list[tuple[Path, float]],
    out_dir: Path,
    replace_existing: bool = False,
) -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    if abs(sum(w for _, w in srcs) - 1.0) >= 1e-9:
        raise ValueError(f"Merge weights must sum to 1.0: {srcs}")

    compat = validate_parent_compatibility([d for d, _ in srcs])

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.build.", dir=str(out_dir.parent)))
    try:
        for f in sorted(srcs[0][0].iterdir()):
            if (
                f.is_file()
                and not f.name.endswith(".safetensors")
                and not f.name.endswith(".safetensors.index.json")
            ):
                shutil.copy2(f, tmp_dir / f.name)

        t0, meta, h0 = load_all(srcs[0][0])
        expected_keys = set(t0.keys())
        expected_shapes = {k: tuple(v.shape) for k, v in t0.items()}
        parent_hashes = [
            {"path": str(srcs[0][0]), "weight": srcs[0][1], "n_tensors": len(t0), "shard_sha256": h0}
        ]
        acc = {k: v.to(torch.float32) * srcs[0][1] for k, v in t0.items()}
        del t0

        for d, w in srcs[1:]:
            ti, _, hi = load_all(d)
            keys_i = set(ti.keys())
            if keys_i != expected_keys:
                raise ValueError(
                    f"Tensor key mismatch in {d}: missing={sorted(expected_keys - keys_i)[:5]}, "
                    f"extra={sorted(keys_i - expected_keys)[:5]}"
                )
            for k, v in ti.items():
                if tuple(v.shape) != expected_shapes[k]:
                    raise ValueError(
                        f"Shape mismatch for {k} in {d}: got {tuple(v.shape)}, expected {expected_shapes[k]}"
                    )
                acc[k].add_(v.to(torch.float32), alpha=w)
            parent_hashes.append(
                {"path": str(d), "weight": w, "n_tensors": len(ti), "shard_sha256": hi}
            )
            del ti

        merged: dict[str, torch.Tensor] = {}
        for k in sorted(acc.keys()):
            m = acc[k].to(torch.bfloat16)
            if not torch.isfinite(m).all():
                raise ValueError(f"Non-finite values in merged tensor {k}")
            merged[k] = m
        del acc

        out_st = tmp_dir / "model.safetensors"
        save_file(merged, str(out_st), metadata=meta)
        out_sha = sha256_file(out_st)

        cfg_p = tmp_dir / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg.update(
            {"use_cache": True, "dtype": "bfloat16", "torch_dtype": "bfloat16", "bos_token_id": 1, "eos_token_id": 4}
        )
        cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        gen_p = tmp_dir / "generation_config.json"
        gen = json.loads(gen_p.read_text(encoding="utf-8")) if gen_p.exists() else {"_from_model_config": True}
        gen.update({"bos_token_id": 1, "eos_token_id": [4], "pad_token_id": 262144})
        gen_p.write_text(json.dumps(gen, indent=2) + "\n", encoding="utf-8")

        manifest = {
            "components": parent_hashes,
            "compatibility": compat,
            "output_model_safetensors_sha256": out_sha,
            "n_tensors": len(merged),
        }
        (tmp_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        publish_directory_atomic(tmp_dir, out_dir, replace_existing=replace_existing)
        return manifest
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-fs", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--replace-existing", action="store_true")
    args = ap.parse_args()

    srcs = [
        (args.base_fs / "prelude-sft-v3-s2-2s-safe/final_clean", 0.55),
        (args.base_fs / "prelude-sft-v3-s2-4-short-think/final_clean", 0.25),
        (args.base_fs / "prelude-sft-v3-s2-lc-specialist/final_clean", 0.20),
    ]
    manifest = merge_checkpoints(srcs, args.out_dir, replace_existing=args.replace_existing)
    print(
        f"Saved Trio BF16 merge cleanly (sha256={manifest['output_model_safetensors_sha256'][:16]}...)",
        flush=True,
    )


if __name__ == "__main__":
    main()
