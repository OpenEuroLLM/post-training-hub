#!/usr/bin/env bash
#SBATCH --job-name=merge-trio-safe
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=00:30:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.err
set -euo pipefail
IMG_STD="${IMG_STD:-/shared_silo/scratch/containers/vllm-dev_nightly_main_20260514_20260515.sif}"
BASE_FS="${BASE_FS:-/shared_silo/scratch/jonathan.burdge/oellm-posttrain/outputs_sft/full_scale}"
OUT_DIR="${OUT_DIR:-$BASE_FS/prelude-sft-v3-s2-merge-trio-safe/final_clean}"
BRANCH="${BRANCH:-s2-merge-trio-safe-55-25-20}"
UPLOAD_HF="${UPLOAD_HF:-0}"
mkdir -p "$OUT_DIR"

apptainer exec --bind /shared_silo:/shared_silo "$IMG_STD" python3 - "$BASE_FS" "$OUT_DIR" << "PY"
import hashlib, json, shutil, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

base_fs = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
srcs = [
    (base_fs / "prelude-sft-v3-s2-2s-safe/final_clean", 0.55),
    (base_fs / "prelude-sft-v3-s2-4-short-think/final_clean", 0.25),
    (base_fs / "prelude-sft-v3-s2-lc-specialist/final_clean", 0.20),
]
assert abs(sum(w for _, w in srcs) - 1.0) < 1e-9, f"Merge weights must sum to 1.0: {srcs}"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()

def load_all(d: Path):
    ts, meta, hashes = {}, {}, {}
    shards = sorted(d.glob("*.safetensors"))
    assert shards, f"No safetensors found in {d}"
    for p in shards:
        hashes[p.name] = sha256_file(p)
        with safe_open(p, framework="pt", device="cpu") as f:
            if not meta:
                meta = dict(f.metadata() or {})
            for k in f.keys():
                assert k not in ts, f"Duplicate tensor key {k} across shards in {d}"
                ts[k] = f.get_tensor(k)
    return ts, meta, hashes

# Fail closed on stale output files: write to a clean temp directory and move atomically
tmp_dir = out_dir.parent / (out_dir.name + ".tmp_merge")
if tmp_dir.exists():
    shutil.rmtree(tmp_dir)
tmp_dir.mkdir(parents=True, exist_ok=True)

for f in sorted(srcs[0][0].iterdir()):
    if f.is_file() and not f.name.endswith(".safetensors") and not f.name.endswith(".safetensors.index.json"):
        shutil.copy2(f, tmp_dir / f.name)

t0, meta, h0 = load_all(srcs[0][0])
expected_keys = set(t0.keys())
expected_shapes = {k: tuple(v.shape) for k, v in t0.items()}
parent_hashes = [{ "path": str(srcs[0][0]), "weight": srcs[0][1], "n_tensors": len(t0), "shard_sha256": h0 }]
acc = {k: v.to(torch.float32) * srcs[0][1] for k, v in t0.items()}
del t0

for d, w in srcs[1:]:
    ti, _, hi = load_all(d)
    keys_i = set(ti.keys())
    assert keys_i == expected_keys, (
        f"Tensor key mismatch in {d}: missing={sorted(expected_keys - keys_i)[:5]}, "
        f"extra={sorted(keys_i - expected_keys)[:5]}"
    )
    for k, v in ti.items():
        assert tuple(v.shape) == expected_shapes[k], (
            f"Shape mismatch for {k} in {d}: got {tuple(v.shape)}, expected {expected_shapes[k]}"
        )
        acc[k].add_(v.to(torch.float32), alpha=w)
    parent_hashes.append({ "path": str(d), "weight": w, "n_tensors": len(ti), "shard_sha256": hi })
    del ti

merged = {}
for k in sorted(acc.keys()):
    m = acc[k].to(torch.bfloat16)
    assert torch.isfinite(m).all(), f"Non-finite values in merged tensor {k}"
    merged[k] = m
del acc

out_st = tmp_dir / "model.safetensors"
save_file(merged, str(out_st), metadata=meta)
out_sha = sha256_file(out_st)

cfg_p = tmp_dir / "config.json"
cfg = json.loads(cfg_p.read_text())
cfg.update({"use_cache": True, "dtype": "bfloat16", "torch_dtype": "bfloat16", "bos_token_id": 1, "eos_token_id": 4})
cfg_p.write_text(json.dumps(cfg, indent=2) + "\n")
gen_p = tmp_dir / "generation_config.json"
gen = json.loads(gen_p.read_text()) if gen_p.exists() else {"_from_model_config": True}
gen.update({"bos_token_id": 1, "eos_token_id": [4], "pad_token_id": 262144})
gen_p.write_text(json.dumps(gen, indent=2) + "\n")
(tmp_dir / "merge_manifest.json").write_text(json.dumps({
    "components": parent_hashes,
    "output_model_safetensors_sha256": out_sha,
    "n_tensors": len(merged),
}, indent=2) + "\n")

if out_dir.exists():
    for stale in list(out_dir.glob("*.safetensors")) + list(out_dir.glob("*.safetensors.index.json")):
        stale.unlink()
else:
    out_dir.mkdir(parents=True, exist_ok=True)
for item in tmp_dir.iterdir():
    shutil.move(str(item), str(out_dir / item.name))
shutil.rmtree(tmp_dir)
print(f"Saved Trio BF16 merge cleanly (sha256={out_sha[:16]}...)", flush=True)
PY
chmod -R a+rX "$OUT_DIR"
if [ "$UPLOAD_HF" = "1" ]; then
  HF_TOK="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
  apptainer exec --bind /shared_silo:/shared_silo --env HF_TOKEN="$HF_TOK" "$IMG_STD" python3 - "$OUT_DIR" "$BRANCH" << "PY"
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_branch(repo_id="openeurollm/prelude-9b-sft-v3", branch=sys.argv[2], repo_type="model", exist_ok=True)
api.upload_folder(folder_path=sys.argv[1], repo_id="openeurollm/prelude-9b-sft-v3", revision=sys.argv[2], repo_type="model", commit_message=f"Upload 3-way CPU BF16 merge {sys.argv[2]}")
print("Uploaded Trio to HF!", flush=True)
PY
else
  echo "UPLOAD_HF=0: skipping HuggingFace upload (merged model written to $OUT_DIR)."
fi
