"""Tiny real CPU/GPU arithmetic and optimizer smoke; no datasets or model downloads."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import struct
import sys
import time


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(output, image=None):
    checkpoint = output.with_suffix(".pt")
    if output.exists() or checkpoint.exists():
        raise FileExistsError("Use new output and checkpoint paths for every attempt.")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    started = time.monotonic()
    require(torch.version.hip, "This site smoke requires a ROCm PyTorch worker.")
    require(torch.cuda.is_available(), "No GPU is visible; inspect the Slurm step and container binding.")
    require(torch.cuda.device_count() == 1, "The Slurm step must expose exactly one GPU compute die.")
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    left = [[0.1, -0.2, 0.3, 0.4], [1.25, 0.5, -0.75, 2.0]]
    right = [[0.25, -0.5, 0.125], [0.3, 0.7, -0.9], [-0.4, 0.8, 0.2], [1.1, -0.6, 0.05]]
    numeric_probes = []
    for dtype in (torch.float32, torch.bfloat16):
        value = torch.tensor(left, dtype=dtype, device="cuda") @ torch.tensor(right, dtype=dtype, device="cuda")
        torch.cuda.synchronize()
        raw_values = value.float().cpu().tolist()
        flattened = [number for row in raw_values for number in row]
        encoded = struct.pack("<" + "d" * len(flattened), *flattened)
        numeric_probes.append({"name": "fixed-matmul-v1", "dtype": str(dtype).removeprefix("torch."),
            "inputs": {"left": left, "right": right}, "shape": [2, 3], "output": raw_values,
            "output_encoding": "float64-le", "output_bytes_sha256": "sha256:" + hashlib.sha256(encoded).hexdigest()})
    cpu_sum = torch.arange(8, dtype=torch.float32).sum().item()
    require(cpu_sum == 28, "CPU arithmetic probe failed.")
    inputs = torch.arange(32, device="cuda", dtype=torch.float32).reshape(4, 8) / 32
    target = torch.ones((4, 4), device="cuda")
    model = torch.nn.Linear(8, 4, device="cuda")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model.weight.detach().clone()
    losses = []
    for _ in range(2):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(inputs), target)
        require(bool(torch.isfinite(loss)), "Training loss is not finite.")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    weights_changed = not torch.equal(before, model.weight)
    require(weights_changed, "The optimizer did not change the model weights.")
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    recovered = torch.nn.Linear(8, 4, device="cuda")
    recovered.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
    checkpoint_roundtrip_equal = bool(torch.equal(model(inputs), recovered(inputs)))
    require(checkpoint_roundtrip_equal, "Checkpoint reload changed the model output.")
    properties = torch.cuda.get_device_properties(0)
    packages = {}
    for name in ("torch", "transformers", "trl", "accelerate", "datasets"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    image_fact = None
    if image is not None:
        with image.open("rb") as stream:
            image_fact = {"bytes": image.stat().st_size,
                          "sha256": "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()}
    blas_getter = getattr(torch.backends.cuda, "preferred_blas_library", None)
    try:
        blas = str(blas_getter()) if blas_getter else None
    except (RuntimeError, AttributeError):
        blas = None
    driver_path = Path("/sys/module/amdgpu/version")
    try:
        driver_version = driver_path.read_text().strip() or None
    except OSError:
        driver_version = None
    # Known numeric/runtime switches only: never copy arbitrary environment
    # values or credentials into a qualification receipt.
    runtime_names = ("TORCH_BLAS_PREFER_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT",
                     "HIPBLASLT_LOG_LEVEL", "ROCBLAS_LAYER", "MIOPEN_FIND_MODE",
                     "PYTORCH_TUNABLEOP_ENABLED", "PYTORCH_TUNABLEOP_TUNING",
                     "PYTORCH_TUNABLEOP_VERBOSE", "HSA_OVERRIDE_GFX_VERSION", "HSA_ENABLE_SDMA")
    result = {
        "schema_version": 1, "scope": "synthetic_execution_smoke", "real_gpu_execution": True,
        "worker_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numeric_probe_contract": "prelude.environment.numeric@1", "numeric_probes": numeric_probes,
        "determinism": {"seed": torch.initial_seed(), "algorithms": torch.are_deterministic_algorithms_enabled(),
                        "float32_matmul_precision": torch.get_float32_matmul_precision(),
                        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                        "workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
        "python_optimize": sys.flags.optimize, "blas_library": blas,
        "driver_version": driver_version,
        "rocm_environment": {name: os.environ.get(name) for name in runtime_names},
        "model_quality_claim": False, "optimizer_steps": 2, "losses": losses,
        "weights_changed": bool(weights_changed), "checkpoint_roundtrip_equal": checkpoint_roundtrip_equal,
        "cpu_sum": cpu_sum,
        "python": platform.python_version(), "packages": packages, "hip": torch.version.hip,
        "device": {"count": 1, "name": properties.name, "total_memory": properties.total_memory,
                   "architecture": getattr(properties, "gcnArchName", None)},
        "scheduler": {name: os.environ.get(name) for name in
                      ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_STEP_GPUS", "SLURMD_NODENAME")},
        "visibility": {name: os.environ.get(name) for name in
                       ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")},
        "image": image_fact, "cpu_affinity_count": len(os.sched_getaffinity(0)),
        "wall_seconds": time.monotonic() - started,
    }
    with output.open("x") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    run(args.output, args.image)
