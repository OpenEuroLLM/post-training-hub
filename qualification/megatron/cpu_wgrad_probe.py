"""CPU fault tests for the GEMM comparator and direct rocBLAS call contract.

The ABI recorder below observes Python calls only; it never qualifies a GPU ABI.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import te_wgrad_reproducer as probe

    results = {}
    expected = torch.tensor([[0.0, 1.0], [-2.0, 0.25]], dtype=torch.float32)
    assert probe.compare(torch, expected.clone(), expected)["passed"]
    results["exact_gradient"] = True
    for name, value in [
        ("zero_gradient", torch.zeros_like(expected)),
        ("wrong_sign", -expected),
        ("transposed", expected.T),
        ("nan", torch.full_like(expected, float("nan"))),
        ("infinity", torch.full_like(expected, float("inf"))),
        ("wrong_beta", expected + 0.25),
    ]:
        assert not probe.compare(torch, value, expected)["passed"], name
        results[name + "_rejected"] = True
    for name, value, reference in [
        ("reduced_output_dtype", expected.bfloat16(), expected),
        ("reduced_reference_dtype", expected, expected.bfloat16()),
        ("broadcastable_shape", expected[0], expected),
        ("empty", expected[:0], expected[:0]),
        ("nonfinite_reference", expected, expected * float("nan")),
    ]:
        try:
            probe.compare(torch, value, reference)
        except ValueError:
            results[name + "_rejected"] = True
        else:
            raise AssertionError(name)
    overflow = probe.compare(torch, torch.full_like(expected, 3e38), torch.full_like(expected, -3e38))
    assert not overflow["passed"] and overflow["max_absolute_error"] is None
    json.dumps(overflow, allow_nan=False)
    results["overflow_rejected_with_serializable_metrics"] = True

    class Function:
        def __init__(self, callback):
            self.callback = callback

        def __call__(self, *args):
            return self.callback(*args)

    for projection, (m, n) in {"fc2": (12288, 4096), "fc1": (4096, 24576), "qkv": (4096, 6144), "attention": (4096, 4096)}.items():
        for accumulate in [False, True]:
            calls = []

            def gemm(*call):
                calls.append(call)
                assert len(call) == 24
                assert call[1:6] == (111, 112, m, n, 512)
                assert ctypes.cast(call[6], ctypes.POINTER(ctypes.c_float)).contents.value == 1
                assert call[7:13] == (1000, 168, m, 2000, 168, n)
                assert ctypes.cast(call[13], ctypes.POINTER(ctypes.c_float)).contents.value == int(accumulate)
                assert call[14:] == (3000, 151, m, 3000, 151, m, 151, 0, 0, 0)
                return 0

            lifecycle = []
            fake = SimpleNamespace(
                rocblas_create_handle=Function(lambda *_: 0),
                rocblas_destroy_handle=Function(lambda *_: lifecycle.append("destroy") or 0),
                rocblas_set_stream=Function(lambda *_: 0),
                rocblas_set_pointer_mode=Function(lambda *_: 0),
                rocblas_set_atomics_mode=Function(lambda *_: 0),
                rocblas_gemm_ex=Function(gemm),
            )
            def tensor(pointer):
                shape = {1000: (512, 1, m), 2000: (512, n), 3000: (n, m)}[pointer]
                import math
                return SimpleNamespace(data_ptr=lambda: pointer, shape=shape, numel=lambda: math.prod(shape))
            runtime = SimpleNamespace(cuda=SimpleNamespace(
                current_stream=lambda: SimpleNamespace(cuda_stream=4321),
                synchronize=lambda: lifecycle.append("sync"),
            ))
            with patch.object(probe.ctypes, "CDLL", return_value=fake):
                probe.rocblas_wgrad(runtime, "/fake/library", tensor(1000), tensor(2000), tensor(3000), accumulate)
            assert len(calls) == 1 and lifecycle == ["sync", "destroy"]
            results[f"python_abi_arguments_{projection}_accumulate_{accumulate}"] = True
            fake.rocblas_gemm_ex = Function(lambda *_: 9)
            lifecycle.clear()
            with patch.object(probe.ctypes, "CDLL", return_value=fake):
                try:
                    probe.rocblas_wgrad(runtime, "/fake/library", tensor(1000), tensor(2000), tensor(3000), accumulate)
                except RuntimeError as exc:
                    assert "status 9" in str(exc)
                else:
                    raise AssertionError("rocBLAS failure ignored")
            assert lifecycle == ["destroy"]
            results[f"gemm_failure_propagated_and_handle_released_{projection}_{accumulate}"] = True
            fake.rocblas_destroy_handle = Function(lambda *_: 11)
            with patch.object(probe.ctypes, "CDLL", return_value=fake):
                try:
                    probe.rocblas_wgrad(runtime, "/fake/library", tensor(1000), tensor(2000), tensor(3000), accumulate)
                except RuntimeError as exc:
                    assert "status 9" in str(exc) and "status 11" in " ".join(exc.__notes__)
                else:
                    raise AssertionError("Primary GEMM failure masked by cleanup")
            results[f"primary_gemm_failure_preserved_{projection}_{accumulate}"] = True
    receipt = {
        "scope": "CPU comparator faults and Python ABI arguments; no GPU execution or real rocBLAS ABI qualification",
        "passed": all(results.values()),
        "cases": results,
        "torch": torch.__version__,
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reproducer_sha256": hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest(),
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
