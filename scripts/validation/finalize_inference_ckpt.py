#!/usr/bin/env python3
"""Finalize an FSDP2 exported Hugging Face inference checkpoint.

Performs four hygiene & storage-saving operations cleanly and atomically:
  1. Locates the latest `step-*` directory under `<run_dir>/inference_checkpoints/`.
  2. Casts any FP32 tensors in `model*.safetensors` to `bfloat16` (~34 GiB -> ~17 GiB),
     rewriting atomically via `.tmp` files and verifying every tensor loads cleanly
     with zero NaN/Inf.
  3. Cleans `generation_config.json` (`bos_token_id: 1`, `eos_token_id: [4]`,
     `pad_token_id: 262144` — stripping any stale Qwen3 `151645` id) and sets
     `config.json` (`use_cache: true`, `dtype: "bfloat16"`, `eos_token_id: 4`).
  4. Points `<run_dir>/inference_checkpoints/final` -> `step-<N>` and, ONLY after
     all verification checks pass, optionally deletes transient `<run_dir>/checkpoints/`
     sharded optimizer state (~102 GiB) to conserve shared scratch space.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _find_latest_step_dir(inf_root: Path) -> Path:
    candidates = []
    for p in inf_root.iterdir():
        if p.is_dir() and not p.is_symlink() and p.name.startswith("step-"):
            suffix = p.name[len("step-") :]
            if suffix.isdigit():
                candidates.append((int(suffix), p))
    if not candidates:
        raise FileNotFoundError(f"No step-* directories found under {inf_root}")
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _cast_safetensors_to_bf16(ckpt_dir: Path) -> dict[str, int]:
    st_files = sorted(ckpt_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")

    stats = {"files": len(st_files), "tensors": 0, "cast_from_fp32": 0, "bytes_before": 0, "bytes_after": 0}
    for st_path in st_files:
        stats["bytes_before"] += st_path.stat().st_size
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] = {}
        needs_rewrite = False
        with safe_open(st_path, framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
            for k in f.keys():
                t = f.get_tensor(k)
                stats["tensors"] += 1
                if not torch.isfinite(t).all():
                    raise ValueError(f"Non-finite values detected in {st_path.name}:{k}!")
                if t.dtype == torch.float32:
                    t = t.to(torch.bfloat16)
                    stats["cast_from_fp32"] += 1
                    needs_rewrite = True
                tensors[k] = t.contiguous()
        if needs_rewrite:
            tmp_path = st_path.with_suffix(".safetensors.tmp")
            save_file(tensors, str(tmp_path), metadata=metadata or {"format": "pt"})
            os.replace(tmp_path, st_path)
            os.chmod(st_path, 0o664)
        stats["bytes_after"] += st_path.stat().st_size
        del tensors

    # Verify rewritten safetensors reload cleanly & match expected BF16 dtype
    verified_tensors = 0
    total_tensor_bytes = 0
    for st_path in st_files:
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                assert sl.get_dtype() == "BF16", f"Expected BF16 for {k}, got {sl.get_dtype()}"
                numel = 1
                for dim in sl.get_shape():
                    numel *= dim
                total_tensor_bytes += numel * 2  # BF16 = 2 bytes/elem
                verified_tensors += 1
    assert verified_tensors == stats["tensors"], f"Verified {verified_tensors} != {stats['tensors']}"

    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text())
        idx.setdefault("metadata", {})["total_size"] = total_tensor_bytes
        index_path.write_text(json.dumps(idx, indent=2) + "\n")
    return stats


def _clean_configs(ckpt_dir: Path, eos_id: int, bos_id: int, pad_id: int) -> None:
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text())
    cfg["use_cache"] = True
    cfg["dtype"] = "bfloat16"
    cfg["torch_dtype"] = "bfloat16"
    cfg["bos_token_id"] = bos_id
    cfg["eos_token_id"] = eos_id
    cfg["pad_token_id"] = pad_id
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    gen_path = ckpt_dir / "generation_config.json"
    gen = json.loads(gen_path.read_text()) if gen_path.exists() else {}
    gen["bos_token_id"] = bos_id
    gen["eos_token_id"] = [eos_id]
    gen["pad_token_id"] = pad_id
    gen["use_cache"] = True
    gen_path.write_text(json.dumps(gen, indent=2) + "\n")

    # Sanity verify zero 151645 remains anywhere in metadata JSONs
    for p in (cfg_path, gen_path):
        txt = p.read_text()
        if "151645" in txt:
            raise RuntimeError(f"Stale 151645 still present in {p}!")


def main() -> int:
    parser = argparse.ArgumentParser(description="Finalize exported FSDP2 HF inference checkpoint")
    parser.add_argument("--run-dir", required=True, help="Training run directory containing inference_checkpoints/")
    parser.add_argument("--eos-token-id", type=int, default=4)
    parser.add_argument("--bos-token-id", type=int, default=1)
    parser.add_argument("--pad-token-id", type=int, default=262144)
    parser.add_argument(
        "--prune-optimizer-checkpoints",
        action="store_true",
        help="Delete transient <run_dir>/checkpoints/ sharded optimizer states after verifying BF16 export",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    inf_root = run_dir / "inference_checkpoints"
    step_dir = _find_latest_step_dir(inf_root)
    print(f"Finalizing inference checkpoint: {step_dir}")

    stats = _cast_safetensors_to_bf16(step_dir)
    print(
        f"  Safetensors BF16 verified: {stats['tensors']} tensors across {stats['files']} file(s) "
        f"(cast_from_fp32={stats['cast_from_fp32']}, "
        f"{stats['bytes_before']/(1024**3):.2f} GiB -> {stats['bytes_after']/(1024**3):.2f} GiB)"
    )

    _clean_configs(step_dir, args.eos_token_id, args.bos_token_id, args.pad_token_id)
    print(
        f"  Metadata cleaned: config.json (use_cache=true, dtype=bfloat16, eos={args.eos_token_id}), "
        f"generation_config.json (bos={args.bos_token_id}, eos=[{args.eos_token_id}], zero 151645)"
    )

    # Atomic symlink inference_checkpoints/final -> step-<N>
    final_link = inf_root / "final"
    tmp_link = inf_root / "final.tmp"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    tmp_link.symlink_to(step_dir.name)
    os.replace(tmp_link, final_link)
    print(f"  Symlinked: {final_link} -> {step_dir.name}")

    # Post-export safety gate: validate finalized chat checkpoint metadata & chat_template
    validator = Path(__file__).resolve().parent / "validate_checkpoint_metadata.py"
    if not validator.is_file():
        validator = Path(__file__).resolve().parent / "validation" / "validate_checkpoint_metadata.py"
    if validator.is_file():
        import subprocess
        cmd = [sys.executable, str(validator), "--stage", "chat", "--reasoning-mode", "hybrid", str(final_link)]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        print(cp.stdout.strip())
        if cp.returncode != 0:
            if cp.stderr.strip():
                print(cp.stderr.strip(), file=sys.stderr)
            raise RuntimeError(f"Post-export checkpoint metadata validation FAILED for {final_link}!")

    if args.prune_optimizer_checkpoints:
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
            print(f"  Pruned transient sharded optimizer checkpoints: {ckpt_dir}")

    print("FINALIZE CHECKPOINT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
