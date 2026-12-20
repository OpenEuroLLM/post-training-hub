"""Explicit LUMI fallback evidence checks; no GPU imports or native execution.

The stock auditor remains the default. This module validates serialized evidence,
not producer authenticity, and grants no model-gradient or performance parity.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

from audit_training_logs import number, parse, require, same, subset

MODE = "lumi-bf16-wgrad"
HELPER = "transformer_engine/pytorch/cpp_extensions/rocm_bf16_wgrad.py"
GEMM = "transformer_engine/pytorch/cpp_extensions/gemm.py"


def read_pin(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Expected regular LUMI evidence")
    raw = path.read_bytes()
    return raw, {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def candidate():
    return parse(read_pin(Path(__file__).with_name("native-te-candidate.json"))[0])


def geometry(name, rank, selected):
    m, n, k = selected["matrix"]["projections"][name]
    return {"A": {"shape": [k, 1, m] if rank == 3 else [k, m],
                  "stride": [m, m, 1] if rank == 3 else [m, 1], "dtype": "torch.bfloat16", "pointer_modulo_256": 0},
            "B": {"shape": [k, n], "stride": [n, 1], "dtype": "torch.bfloat16", "pointer_modulo_256": 0},
            "out": {"shape": [n, m], "stride": [m, 1], "dtype": "torch.float32", "pointer_modulo_256": 0}}


def state_checks(state, selected, runtime, library, handles):
    subset(state, {"initialized": True, "library": library,
                   "library_sha256": selected["expected_rocblas_sha256"], "runtime_pins": runtime,
                   "mapped_rocblas_libraries": [library], "atomics_mode": 0, "poisoned": None}, "Native fallback state")
    require(type(state["pid"]) is int and state["pid"] > 0, "Native fallback process identity absent")
    require(type(state["open_handles"]) is int and (state["open_handles"] > 0 if handles else state["open_handles"] == 0),
            "Native fallback handle lifecycle differs")
    require(same(sorted(state["shape_allowlist"]), sorted(selected["matrix"]["projections"].values())),
            "Native fallback allowlist differs")
    require(isinstance(state["calls"], list) and bool(state["calls"]), "Native fallback dispatch absent")
    identities = set()
    for call in state["calls"]:
        subset(call, {"layout": "NT", "compute_datatype_argument": 151, "rocblas_status": 0}, "Native enqueue mode/status")
        require(type(call["accumulate"]) is bool and type(call["successful_enqueues"]) is int
                and call["successful_enqueues"] > 0 and type(call["device"]) is int and call["device"] >= 0
                and type(call["stream"]) is int and call["stream"] >= 0, "Malformed native enqueue identity/count")
        matches = [name for name, shape in selected["matrix"]["projections"].items()
                   if same(shape, [call["m"], call["n"], call["k"]])]
        require(len(matches) == 1, "Native enqueue shape was not qualified")
        tensors = call["tensors"]
        require(set(tensors) == {"A", "B", "out"}, "Native enqueue tensors absent")
        rank = len(tensors["A"]["shape"])
        require(rank in (2, 3), "Native activation rank was not qualified")
        require(same(tensors, geometry(matches[0], rank, selected)), "Native enqueue tensor signature differs")
        identity = (call["device"], call["stream"], call["m"], call["n"], call["k"], call["accumulate"], rank)
        require(identity not in identities, "Duplicate native enqueue signature")
        identities.add(identity)


def qualify_matrix(directory, prepared_file):
    """Recheck every native cell and raw exit, binding all bytes in the result."""
    directory, prepared_file = Path(directory), Path(prepared_file)
    selected = candidate()
    files = {"matrix": directory / "matrix.json", "prepared": prepared_file,
             "probe": Path(__file__).with_name("te_wgrad_reproducer.py"),
             "candidate": Path(__file__).with_name("native-te-candidate.json")}
    evidence, raw = {}, {}
    def read(name, path):
        files[name] = path
        raw[name], evidence[name] = read_pin(path)
        return parse(raw[name])
    matrix = read("matrix", files["matrix"])
    prepared = read("prepared", prepared_file)
    for name in ("probe", "candidate"):
        raw[name], evidence[name] = read_pin(files[name])
    for key in ("source_revision", "patch_sha256", "source_files", "original_extension_sha256", "container_sha256", "matrix", "expected_hip_sha256", "expected_rocblas_sha256"):
        require(same(prepared["candidate"][key], selected[key]), "Prepared candidate differs: " + key)
    subset(matrix, {"phase": "native", "passed": True, "simulation": False,
                    "candidate_source_revision": selected["source_revision"],
                    "candidate_patch_sha256": selected["patch_sha256"],
                    "probe_sha256": evidence["probe"]["sha256"],
                    "prepared_sha256": evidence["prepared"]["sha256"]}, "Native matrix identity")
    require(prepared["simulation"] is False, "Simulated preparation cannot qualify native runtime")
    runtime = prepared["runtime_pins"]
    require(runtime["hip_library_sha256"] == selected["expected_hip_sha256"], "Prepared HIP differs")
    library = prepared["environment"]["NVTE_ROCM_BF16_WGRAD_LIBRARY"]
    expected = {f"{name}-rank{rank}-{stream}.json": (name, rank, stream)
                for name, rank, stream in itertools.product(selected["matrix"]["projections"], (2, 3), ("default", "non-default"))}
    require(len(matrix["cells"]) == 16 and {cell["cell"] for cell in matrix["cells"]} == set(expected), "Exact native matrix cells required")
    inputs_by_projection = {}
    execution = None
    for cell in matrix["cells"]:
        filename = cell["cell"]
        receipt = read(filename, directory / filename)
        exit_name = filename.removesuffix(".json") + ".exit"
        exit_path = directory / exit_name
        raw[exit_name], evidence[exit_name] = read_pin(exit_path); files[exit_name] = exit_path
        require(raw[exit_name] == b"0\n" and cell["receipt_sha256"] == evidence[filename]["sha256"], "Native cell exit/hash differs")
        name, rank, stream = expected[filename]
        subset(receipt, {"schema_version": 1, "simulation": False, "variant": "te-native-opt-in", "passed": True,
                         "outcome": "passed", "training_qualified": False, "probe_sha256": evidence["probe"]["sha256"],
                         "projection": name, "stream_choice": stream, "input_dtype": "bfloat16",
                         "output_dtype": "float32", "compute_dtype": "float32", "layout": "NT", "atomics_mode": 0,
                         "workspace_bytes": 33554432, "use_split_accumulator": True,
                         "runtime_pins": runtime}, "Native cell contract")
        require(not any(key in receipt for key in ("error", "native_cleanup_error", "receipt_error")), "Native cell retained an error")
        subset(receipt["loaded_te"], {"extension_sha256": selected["original_extension_sha256"],
                                    "gemm_python_sha256": selected["source_files"][GEMM],
                                    "native_helper_sha256": selected["source_files"][HELPER]}, "Actually loaded native TE")
        subset(receipt["runtime"], {"torch": "2.9.1+rocm6.4", "hip": "6.4.43484-123eb5128",
                                    "device": "AMD Instinct MI250X", "gcn_architecture": "gfx90a:sramecc+:xnack-",
                                    "transformer_engine": "2.4.0+51e3bf61"}, "Native matrix runtime")
        environment = receipt["runtime"]["environment"]
        subset(environment, {"NVTE_ROCM_BF16_WGRAD": "1", "NVTE_ROCM_BF16_WGRAD_LIBRARY": library,
                             "NVTE_ROCM_BF16_WGRAD_SHA256": selected["expected_rocblas_sha256"],
                             "ROCBLAS_TENSILE_LIBPATH": runtime["tensile_directory"]}, "Native opt-in environment")
        require(same(parse(environment["NVTE_ROCM_BF16_WGRAD_RUNTIME"]), runtime), "Native runtime declaration differs")
        require(same(sorted(parse(environment["NVTE_ROCM_BF16_WGRAD_SHAPES"])),
                     sorted(selected["matrix"]["projections"].values())), "Native declared shape allowlist differs")
        identity = [receipt["slurm_job"], receipt["slurm_step"]]
        require(all(isinstance(value, str) and value.isdecimal() for value in identity), "Native scheduler identity absent")
        require(execution is None or identity == execution, "Native matrix mixes scheduler steps")
        execution = identity
        require(receipt["seed"] == 20261218 and receipt["reference"] == "full CPU FP32 B.T @ A from exactly the same quantized BF16 inputs",
                "Native input/reference recipe differs")
        require(set(receipt["input_sha256"]) == {"A", "B"} and all(isinstance(value, str) and len(value) == 64
                and set(value) <= set("0123456789abcdef") for value in receipt["input_sha256"].values()), "Native input pins absent")
        require(name not in inputs_by_projection or same(inputs_by_projection[name], receipt["input_sha256"]),
                "Native projection input bytes differ across ranks/streams")
        inputs_by_projection[name] = receipt["input_sha256"]
        tensors = geometry(name, rank, selected)
        require(same(receipt["shape"], {key: value["shape"] for key, value in tensors.items()}), "Native matrix shape differs")
        require(set(receipt["actual_tensors"]) == set(tensors), "Actual native tensors absent")
        for key, tensor in tensors.items():
            subset(receipt["actual_tensors"][key], {**tensor, "device": "cuda:0"}, "Actual native tensor")
        streams = receipt["actual_streams"]
        require(streams["allocation"] == 0 and type(streams["compute"]) is int
                and (streams["compute"] == 0 if stream == "default" else streams["compute"] > 0), "Actual native stream differs")
        require(len(receipt["checks"]) == 3, "Native full-check count differs")
        for index, check in enumerate(receipt["checks"]):
            subset(check, {"passed": True, "finite": True, "failing_elements": 0,
                           "compared_elements": tensors["out"]["shape"][0] * tensors["out"]["shape"][1],
                           "accumulate": index > 0, "rtol": 1e-4, "atol": 1e-5}, "Full native numerical check")
            require(number(check["max_absolute_error"]) and number(check["mean_absolute_error"])
                    and 0 <= check["mean_absolute_error"] <= check["max_absolute_error"], "Native numerical errors absent")
            state = check["native_dispatch"]
            state_checks(state, selected, runtime, library, handles=True)
            require(sum(call["successful_enqueues"] for call in state["calls"]) == index + 1, "Native enqueue count differs")
            for call in state["calls"]:
                require(same(call["tensors"], tensors) and call["device"] == 0 and call["stream"] == streams["compute"], "Native dispatch did not use the requested tensors/stream")
                require(call["successful_enqueues"] == (index if call["accumulate"] else 1), "Native accumulation sequence differs")
        final = receipt["native_dispatch_after_close"]
        state_checks(final, selected, runtime, library, handles=False)
        require(same({key: value for key, value in final.items() if key != "open_handles"},
                     {key: value for key, value in state.items() if key != "open_handles"}), "Native close changed dispatch evidence")
        mapped = receipt["mapped_gpu_libraries"]
        rocblas = [item for item in mapped if Path(item["path"]).name.startswith("librocblas")]
        hip = [item for item in mapped if Path(item["path"]).name.startswith("libamdhip64")]
        require(same(rocblas, [{"path": library, "sha256": selected["expected_rocblas_sha256"]}])
                and same(hip, [{"path": runtime["hip_library_path"], "sha256": selected["expected_hip_sha256"]}]), "Mapped native libraries differ")
    for name, path in files.items():
        require(read_pin(path)[1] == evidence[name], "Native qualification bytes changed during validation")
    return {"kind": "lumi_native_wgrad_matrix_qualification", "simulation": False,
            "candidate_revision": selected["source_revision"], "patch_sha256": selected["patch_sha256"],
            "source_files": selected["source_files"], "extension_sha256": selected["original_extension_sha256"],
            "candidate_image_sha256": selected["container_sha256"], "runtime_pins": runtime, "library": library,
            "cells": 16, "full_numerical_checks": 48, "status": "observed_isolated_dispatch",
            "scheduler_identity": {"job_id": execution[0], "step_id": execution[1]},
            "matrix_execution_scope": "Raw cell exits checked; enclosing scheduler termination is a separate receipt",
            "evidence": evidence, "scope": "Isolated native dispatch only; no model-gradient/performance qualification"}


def training_records(traces, completion, qualification):
    selected = candidate()
    require(completion["te_mode"] == MODE, "Explicit LUMI runtime required")
    total = completion["completed_steps"]
    observed = completion["observed_sources"]
    require(observed["lumi_wgrad"]["sha256"] == selected["source_files"][HELPER]
            and observed["te_linear"]["sha256"] == selected["source_files"][GEMM]
            and observed["te_extension"]["sha256"] == selected["original_extension_sha256"], "Training native sources differ from candidate")
    process_ids = set()
    for rank, events in traces.items():
        lifecycle = [event for event in events if event.get("kind", "").startswith("te-wgrad-")]
        require([event["kind"] for event in lifecycle] == ["te-wgrad-initial-state", "te-wgrad-final-state", "te-wgrad-cleanup"], "Exact native lifecycle observations required on each rank")
        initial, final, closed = lifecycle
        require(events[1] is initial and events[-2] is final and events[-1] is closed
                and initial["step"] == 0 and final["step"] == closed["step"] == total, "Native lifecycle ordering differs")
        require(same(initial["native_state"], {"initialized": False, "calls": []})
                and same(initial["helper_source"], observed["lumi_wgrad"]), "Per-rank loaded helper identity/initial state differs")
        require(type(initial["pid"]) is int and initial["pid"] > 0 and initial["pid"] not in process_ids
                and same(initial["local_rank"], rank), "Native rank process/local-device identity differs")
        process_ids.add(initial["pid"])
        require(same(final["native_state"]["pid"], initial["pid"]), "Native final state belongs to another process")
        for event, handles in ((final, True), (closed, False)):
            state_checks(event["native_state"], selected, qualification["runtime_pins"], qualification["library"], handles)
        require(same({key: value for key, value in final["native_state"].items() if key != "open_handles"},
                     {key: value for key, value in closed["native_state"].items() if key != "open_handles"}), "Training close changed native dispatch evidence")
        calls = final["native_state"]["calls"]
        require(all(call["device"] == initial["local_rank"] for call in calls), "Native enqueue used another rank's device")
        # Fixed non-recompute TP1/PP4/DP2 control: 36/4 local layers and
        # global batch8 / DP2 / microbatch1 = four microbatches per update.
        for shape in selected["matrix"]["projections"].values():
            count = sum(call["successful_enqueues"] for call in calls if [call["m"], call["n"], call["k"]] == shape)
            require(count == total * 9 * 4, "Native per-projection enqueue count differs from the fixed control")
        if rank == 0:
            require(same(completion["te_runtime_observations"], lifecycle), "Completion native lifecycle differs from rank zero")


def comparison_scope(report):
    selected = candidate(); qualification = report["lumi_wgrad_qualification"]
    require(report["native_mode"] == MODE, "LUMI comparison requires its explicit runtime mode")
    subset(qualification, {"kind": "lumi_native_wgrad_matrix_qualification", "simulation": False,
                           "candidate_revision": selected["source_revision"], "patch_sha256": selected["patch_sha256"],
                           "source_files": selected["source_files"], "extension_sha256": selected["original_extension_sha256"],
                           "candidate_image_sha256": selected["container_sha256"], "cells": 16, "full_numerical_checks": 48,
                           "status": "observed_isolated_dispatch"}, "LUMI report qualification")
    require(report["runtime"]["image"]["sha256"] == qualification["candidate_image_sha256"]
            and len(qualification["evidence"]) == 36, "LUMI report image/evidence binding differs")
