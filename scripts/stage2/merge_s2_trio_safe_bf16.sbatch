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
import json, shutil, sys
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
for f in sorted(srcs[0][0].iterdir()):
    if f.is_file() and not f.name.endswith(".safetensors") and not f.name.endswith(".safetensors.index.json"):
        shutil.copy2(f, out_dir / f.name)

def load_all(d):
    ts, meta = {}, {}
    for p in sorted(d.glob("*.safetensors")):
        with safe_open(p, framework="pt", device="cpu") as f:
            if not meta: meta = dict(f.metadata() or {})
            for k in f.keys(): ts[k] = f.get_tensor(k)
    return ts, meta

t0, meta = load_all(srcs[0][0])
acc = {k: v.to(torch.float32) * srcs[0][1] for k, v in t0.items()}
del t0
for d, w in srcs[1:]:
    ti, _ = load_all(d)
    for k, v in ti.items():
        acc[k].add_(v.to(torch.float32), alpha=w)
    del ti

merged = {}
for k in sorted(acc.keys()):
    m = acc[k].to(torch.bfloat16)
    assert torch.isfinite(m).all(), f"Non-finite {k}"
    merged[k] = m
del acc

save_file(merged, str(out_dir / "model.safetensors"), metadata=meta)
cfg_p = out_dir / "config.json"
cfg = json.loads(cfg_p.read_text())
cfg.update({"use_cache": True, "dtype": "bfloat16", "torch_dtype": "bfloat16", "bos_token_id": 1, "eos_token_id": 4})
cfg_p.write_text(json.dumps(cfg, indent=2) + "\n")
gen_p = out_dir / "generation_config.json"
gen = json.loads(gen_p.read_text()) if gen_p.exists() else {"_from_model_config": True}
gen.update({"bos_token_id": 1, "eos_token_id": [4], "pad_token_id": 262144})
gen_p.write_text(json.dumps(gen, indent=2) + "\n")
(out_dir / "merge_manifest.json").write_text(json.dumps({"components": [(str(d), w) for d, w in srcs]}, indent=2) + "\n")
print("Saved Trio BF16 merge cleanly!", flush=True)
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
