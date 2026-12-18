"""Isolate Prelude's MI250X TE wgrad failure without loading or changing a model.

One explicit backend variant per process. This diagnostic never patches TE or
Megatron. A successful kernel is not qualification of distributed training.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
import traceback


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mapped_libraries():
    paths = {
        line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
        if any(name in line for name in ["libamdhip64", "librocblas", "libhipblaslt"])
        and line.split()[-1].startswith("/")
    }
    return [{"path": str(Path(path).resolve()), "sha256": file_hash(path)} for path in sorted(paths)]


def rocblas_version(library):
    lib = ctypes.CDLL(str(library))
    lib.rocblas_get_version_string_size.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
    lib.rocblas_get_version_string_size.restype = ctypes.c_int
    lib.rocblas_get_version_string.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.rocblas_get_version_string.restype = ctypes.c_int
    length = ctypes.c_size_t()
    if lib.rocblas_get_version_string_size(ctypes.byref(length)):
        raise RuntimeError("Cannot query rocBLAS version buffer size")
    buffer = ctypes.create_string_buffer(length.value)
    if lib.rocblas_get_version_string(buffer, length):
        raise RuntimeError("Cannot query rocBLAS version")
    return buffer.value.decode("ascii")


PROJECTIONS = {"fc2": (12288, 4096), "fc1": (4096, 24576), "qkv": (4096, 6144), "attention": (4096, 4096)}


def rocblas_wgrad(torch, library, a, b, out, accumulate):
    """Call the ROCm 6.4 rocblas_gemm_ex ABI, preserving BF16→FP32 computation."""
    lib = ctypes.CDLL(str(library))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.rocblas_create_handle.argtypes = [ctypes.POINTER(ptr)]
    lib.rocblas_destroy_handle.argtypes = [ptr]
    lib.rocblas_set_stream.argtypes = [ptr, ptr]
    lib.rocblas_set_pointer_mode.argtypes = [ptr, integer]
    lib.rocblas_set_atomics_mode.argtypes = [ptr, integer]
    lib.rocblas_gemm_ex.argtypes = [
        ptr, integer, integer, integer, integer, integer, ptr, ptr,
        integer, integer, ptr, integer, integer, ptr, ptr, integer,
        integer, ptr, integer, integer, integer, integer, ctypes.c_int32,
        ctypes.c_uint32,
    ]
    for name in [
        "rocblas_create_handle", "rocblas_destroy_handle", "rocblas_set_stream",
        "rocblas_set_pointer_mode", "rocblas_set_atomics_mode", "rocblas_gemm_ex",
    ]:
        getattr(lib, name).restype = integer

    def check(code, operation):
        if code:
            raise RuntimeError(f"{operation} failed: rocBLAS status {code}")

    handle = ptr()
    check(lib.rocblas_create_handle(ctypes.byref(handle)), "create_handle")
    primary_error = None
    try:
        check(lib.rocblas_set_pointer_mode(handle, 0), "host_pointer_mode")
        check(lib.rocblas_set_atomics_mode(handle, 0), "atomics_not_allowed")
        check(lib.rocblas_set_stream(handle, torch.cuda.current_stream().cuda_stream), "set_stream")
        alpha, beta = ctypes.c_float(1), ctypes.c_float(int(accumulate))
        m, n = a.shape[-1], b.shape[-1]
        k = a.numel() // m
        # Column-major C[m,n] is the same storage as row-major B.T @ A[n,m].
        check(lib.rocblas_gemm_ex(
            handle, 111, 112, m, n, k,
            ctypes.byref(alpha), a.data_ptr(), 168, m,
            b.data_ptr(), 168, n, ctypes.byref(beta),
            out.data_ptr(), 151, m, out.data_ptr(), 151, m,
            151, 0, 0, 0,
        ), "BF16 input / FP32 output and compute GEMM")
        torch.cuda.synchronize()
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        status = lib.rocblas_destroy_handle(handle)
        if status and primary_error is not None:
            primary_error.add_note(f"Additionally, destroy_handle failed: rocBLAS status {status}")
        elif status:
            check(status, "destroy_handle")


def compare(torch, actual, expected):
    """Check every gradient element against a separately computed CPU FP32 GEMM."""
    if actual.dtype != torch.float32 or expected.dtype != torch.float32:
        raise ValueError("The gradient and its reference must both be FP32")
    if actual.shape != expected.shape or actual.numel() == 0:
        raise ValueError("The gradient must match the nonempty reference shape exactly")
    if not bool(torch.isfinite(expected).all()):
        raise ValueError("Non-finite reference cannot qualify a gradient")
    actual = actual.detach().cpu()
    finite = bool(torch.isfinite(actual).all())
    delta = (actual - expected).abs()
    limit = 1e-5 + 1e-4 * expected.abs()
    mismatch = (~torch.isfinite(actual)) | (delta > limit)
    maximum, mean = float(delta.max()), float(delta.mean())
    return {
        "passed": finite and not bool(mismatch.any()),
        "finite": finite,
        "compared_elements": actual.numel(),
        "failing_elements": int(mismatch.sum()),
        "rtol": 1e-4,
        "atol": 1e-5,
        "max_absolute_error": maximum if math.isfinite(maximum) else None,
        "mean_absolute_error": mean if math.isfinite(mean) else None,
        "output_sha256": hashlib.sha256(actual.numpy().tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["te-baseline", "te-split-false", "te-native-opt-in", "rocblas-explicit"], required=True)
    parser.add_argument("--projection", choices=sorted(PROJECTIONS), default="fc2")
    parser.add_argument("--activation-rank", type=int, choices=[2, 3], default=3)
    parser.add_argument("--stream", choices=["default", "non-default"], default="default")
    parser.add_argument("--runtime-pins", type=Path)
    parser.add_argument("--rocblas-library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    m, n = PROJECTIONS[args.projection]
    a_shape = (512, 1, m) if args.activation_rank == 3 else (512, m)
    if args.variant == "rocblas-explicit" and args.rocblas_library is None:
        parser.error("rocblas-explicit requires --rocblas-library with an explicit librocblas.so path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to replace evidence from an earlier attempt.
    with args.output.open("x") as stream:
        stream.write(json.dumps({"status": "started", "variant": args.variant}) + "\n")
    receipt = {
        "schema_version": 1,
        "simulation": False,
        "variant": args.variant,
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "passed": False,
        "outcome": "other_error",
        "training_qualified": False,
        "scope": "synthetic isolated weight-gradient GEMM; no model or optimizer",
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_step": os.environ.get("SLURM_STEP_ID"),
        "projection": args.projection,
        "shape_origin": "observed native failure" if args.projection == "fc2" else "source-derived unqualified projection",
        "shape": {"A": list(a_shape), "B": [512, n], "out": [n, m]},
        "stream_choice": args.stream,
        "atomics_mode": 0 if args.variant in ("rocblas-explicit", "te-native-opt-in") else None,
        "input_dtype": "bfloat16",
        "output_dtype": "float32",
        "compute_dtype": "float32",
        "layout": "NT",
        "workspace_bytes": 33554432 if args.variant.startswith("te-") else None,
        "use_split_accumulator": args.variant != "te-split-false" if args.variant.startswith("te-") else None,
        "reference": "full CPU FP32 B.T @ A from exactly the same quantized BF16 inputs",
        "tolerance_scope": "preregistered isolated synthetic GEMM only; not model forward/gradient parity",
        "seed": 20261218,
        "checks": [],
        "limitations": [
            "Synthetic inputs are not captured training activations; original pointer alignment is unknown",
            "Normal-range inputs do not test BF16 subnormal handling",
            "One shape and device do not qualify other GEMMs, concurrency or distributed training",
            "Output hashes identify evidence; numerical qualification uses declared tolerances",
            "A passing TE baseline means this standalone probe did not reproduce the training failure",
        ],
    }
    native_state = native_close = None
    try:
        enabled = os.environ.get("NVTE_ROCM_BF16_WGRAD", "0")
        if args.variant in ("te-baseline", "te-split-false") and enabled != "0":
            raise ValueError("A baseline must not enable the native rocBLAS alternative")
        if args.variant == "te-native-opt-in" and enabled != "1":
            raise ValueError("te-native-opt-in requires an explicitly configured native source candidate")
        import torch

        if not torch.cuda.is_available() or not torch.version.hip:
            raise RuntimeError("This probe requires an allocated ROCm GPU; no CPU fallback")
        torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        device = torch.cuda.get_device_properties(0)
        try:
            te_version = importlib.metadata.version("transformer_engine")
        except importlib.metadata.PackageNotFoundError:
            te_version = None
        receipt["runtime"] = {
            "torch": torch.__version__, "hip": torch.version.hip,
            "device": device.name, "total_memory": device.total_memory,
            "gcn_architecture": getattr(device, "gcnArchName", None),
            "transformer_engine": te_version,
            "environment": {name: value for name, value in os.environ.items()
                            if name.startswith(("TE_HIPBLASLT_", "HIPBLASLT_", "ROCBLAS_", "NVTE_", "PYTORCH_"))
                            or name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")},
        }
        generator = torch.Generator(device="cpu").manual_seed(receipt["seed"])
        a_cpu = (torch.randn(a_shape, generator=generator) * 0.125).to(torch.bfloat16)
        b_cpu = (torch.randn((512, n), generator=generator) * 0.125).to(torch.bfloat16)
        receipt["input_sha256"] = {
            "A": hashlib.sha256(a_cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "B": hashlib.sha256(b_cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
        }
        reference = b_cpu.float().T @ a_cpu.reshape(512, m).float()
        if not bool(torch.isfinite(reference).all()):
            raise RuntimeError("Non-finite CPU FP32 reference")
        a, b = a_cpu.cuda(), b_cpu.cuda()
        if a.stride() != ((m, m, 1) if args.activation_rank == 3 else (m, 1)) or b.stride() != (n, 1):
            raise ValueError("Input strides differ from the observed failure")
        # NaN overwrite checks beta=0 never reads C; accumulation uses exact 0.25.
        out = torch.full((n, m), float("nan"), device="cuda", dtype=torch.float32)
        allocation_stream = torch.cuda.current_stream()
        work_stream = allocation_stream if args.stream == "default" else torch.cuda.Stream()
        receipt["actual_streams"] = {"allocation": int(allocation_stream.cuda_stream), "compute": int(work_stream.cuda_stream)}
        if args.runtime_pins is not None:
            from transformer_engine.pytorch.cpp_extensions import rocm_bf16_wgrad as runtime_validator
            pins = json.loads(args.runtime_pins.read_text())
            runtime_validator._verify_hip(pins)
            if os.environ.get("ROCBLAS_TENSILE_LIBPATH") != pins["tensile_directory"] or runtime_validator._tree_hash(pins["tensile_directory"]) != pins["tensile_sha256"]:
                raise RuntimeError("Runtime Tensile path/bytes differ from the matrix pins")
            receipt["runtime_pins"] = pins
        receipt["actual_tensors"] = {
            name: {"shape": list(value.shape), "stride": list(value.stride()),
                   "dtype": str(value.dtype), "device": str(value.device),
                   "pointer_modulo_256": value.data_ptr() % 256}
            for name, value in [("A", a), ("B", b), ("out", out)]
        }
        if args.variant.startswith("te-"):
            import inspect
            from transformer_engine.pytorch.cpp_extensions import general_gemm
            import transformer_engine_torch

            receipt["loaded_te"] = {
                "extension_path": transformer_engine_torch.__file__,
                "extension_sha256": file_hash(transformer_engine_torch.__file__),
                "gemm_python_path": inspect.getsourcefile(general_gemm),
                "gemm_python_sha256": file_hash(inspect.getsourcefile(general_gemm)),
            }
            if args.variant == "te-native-opt-in":
                from transformer_engine.pytorch.cpp_extensions import rocm_bf16_wgrad
                native_state = rocm_bf16_wgrad.bf16_wgrad_state
                native_close = rocm_bf16_wgrad.close_bf16_wgrad
                receipt["loaded_te"]["native_helper_sha256"] = file_hash(rocm_bf16_wgrad.__file__)
                if native_state()["initialized"]:
                    raise RuntimeError("Native alternative already initialized before this isolated probe")
            workspace = torch.empty(33554432, device="cuda", dtype=torch.uint8)

            def operation(accumulate):
                general_gemm(
                    a, b, workspace=workspace, out_dtype=torch.float32,
                    quantization_params=None, accumulate=accumulate, layout="NT",
                    out=out, bias=None, use_split_accumulator=args.variant != "te-split-false",
                    grad=True, ub=None, ub_type=None, extra_output=None, bulk_overlap=False,
                )
        else:
            library = args.rocblas_library.resolve(strict=True)
            receipt["rocblas_library"] = {
                "path": str(library), "sha256": file_hash(library),
                "component_version": rocblas_version(library),
                "version_note": "rocBLAS component versions do not equal ROCm release versions",
            }

            def operation(accumulate):
                rocblas_wgrad(torch, library, a, b, out, accumulate)

        for accumulate in [False, True, True]:
            # First reproduces the observed failure; second checks native FP32
            # accumulation separately against a known, exactly represented input.
            if accumulate:
                out.fill_(0.25)
            torch.cuda.synchronize()
            start = time.monotonic()
            work_stream.wait_stream(allocation_stream)
            with torch.cuda.stream(work_stream):
                operation(accumulate)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            check = compare(torch, out, reference + (0.25 if accumulate else 0))
            check.update({"accumulate": accumulate, "elapsed_seconds": elapsed, "timing_scope": "single diagnostic call; initialization included; not throughput"})
            if native_state is not None:
                check["native_dispatch"] = native_state()
                count = sum(entry["successful_enqueues"] for entry in check["native_dispatch"]["calls"])
                if count != len(receipt["checks"]) + 1:
                    raise RuntimeError("The selected native fallback did not execute exactly once")
            receipt["checks"].append(check)
            if not check["passed"]:
                receipt["outcome"] = "numeric_mismatch"
                raise RuntimeError("Gradient GEMM does not match the full CPU FP32 reference")
        receipt["passed"] = True
        receipt["outcome"] = "passed"
    except Exception as exc:
        if "Unable to find any suitable algorithms" in str(exc):
            receipt["outcome"] = "reproduced_no_algorithm"
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    if native_close is not None:
        try:
            native_close()
            receipt["native_dispatch_after_close"] = native_state()
            if receipt["native_dispatch_after_close"].get("open_handles", 0):
                raise RuntimeError("Native rocBLAS handles remain open after close")
        except Exception as exc:
            receipt["passed"] = False
            receipt["outcome"] = "native_cleanup_error"
            receipt["native_cleanup_error"] = str(exc)
    try:
        receipt["mapped_gpu_libraries"] = mapped_libraries()
        serialized = json.dumps(receipt, indent=2, allow_nan=False)
    except Exception as exc:
        receipt["passed"] = False
        receipt["outcome"] = "receipt_error"
        receipt["receipt_error"] = str(exc)
        # Keep full diagnostic repr if strict serialization unexpectedly fails.
        serialized = json.dumps({"passed": False, "outcome": "receipt_error", "receipt_repr": repr(receipt)}, indent=2)
    args.output.write_text(serialized + "\n")
    print(json.dumps({"passed": receipt["passed"], "outcome": receipt["outcome"], "variant": args.variant, "output": str(args.output)}))
    raise SystemExit(0 if receipt["passed"] else 1)


if __name__ == "__main__":
    main()
