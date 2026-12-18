"""Independent, CPU-only audit of the fixed eight-rank S512 engineering control.

This does not authenticate producer receipts or establish numerical parity. Raw
logs remain private; the output contains checks, counts and scoped measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


MODEL_SHA = "58b1ea3c382caf88d02f01a3165b65cd01196c6726fc3c486e89b9da207b0847"
ROWS_SHA = "df40da456579c13a15b5987a1aa7405e3d093834f2de74e086a94cc1ec7f97b6"
TRL_PROBE_SHA = "c0a10535913491cc5ff710077ec6fabce4c687ba329be06a323b99e0dcbf7067"
NATIVE_PROBE_SHA = "1bb48376a1bba972b91c403a96d22ce0ef012268d96331c360ffd8708da96ad7"
COMMON_EVENTS = {"launch", "step-complete"}
TRL_EVENTS = COMMON_EVENTS | {
    "actual-deepspeed-runtime",
    "actual-trainer-input",
    "loss",
    "train-complete",
}
NATIVE_EVENTS = COMMON_EVENTS | {
    "actual-native-model-configuration",
    "dataset-indices",
    "actual-model-input",
    "actual-applied-loss-mask",
    "actual-native-loss",
    "actual-gradient-scaling",
    "actual-optimizer-groups",
    "pre-clip-gradient-shards",
    "global-pre-clip-norm",
    "te-wgrad-source-binding",
    "te-wgrad-final-state",
    "te-wgrad-cleanup",
    "te-gemm-failure",
    "te-wgrad-cleanup-error",
}


class EvidenceError(ValueError):
    """A missing or inconsistent evidence field, safe to show without raw tokens."""


def require(condition, label):
    if not condition:
        raise EvidenceError(label)


def number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def same(actual, expected):
    """Exact structures, without Python's True == 1 evidence loophole."""
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(same(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(same(a, b) for a, b in zip(actual, expected))
        )
    if type(expected) is float:
        return number(actual) and actual == expected
    return type(actual) is type(expected) and actual == expected


def subset(actual, expected, label):
    require(isinstance(actual, dict), label)
    for key, value in expected.items():
        require(key in actual and same(actual[key], value), f"{label}.{key}")


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def parse(text):
    # Nonfinite numbers are rejected throughout, including otherwise unused data.
    value = json.loads(text, object_pairs_hook=unique_object)

    def finite(item):
        if isinstance(item, dict):
            return all(finite(v) for v in item.values())
        if isinstance(item, list):
            return all(finite(v) for v in item)
        return type(item) is not float or math.isfinite(item)

    require(finite(value), "nonfinite JSON number")
    return value


def select(events, kind, count=None, step=None):
    found = [e for e in events if e["kind"] == kind and (step is None or e.get("step") == step)]
    if count is not None:
        require(len(found) == count, f"{kind} step={step}: expected {count}, found {len(found)}")
    return found


def trl_checks(events, rank, rows, counts):
    (launch,) = select(events, "launch", 1)
    subset(
        launch,
        {
            "probe_sha256": TRL_PROBE_SHA,
            "rows_sha256": ROWS_SHA,
            "identified_model_sha256": MODEL_SHA,
        },
        "launch",
    )
    config = launch["config"]
    subset(
        config,
        {
            "max_steps": 4,
            "learning_rate": 1e-5,
            "weight_decay": 0.0,
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "adam_epsilon": 1e-8,
            "max_grad_norm": 1.0,
            "warmup_steps": 0,
            "lr_scheduler_type": "constant",
            "bf16": True,
            "fp16": False,
            "packing": False,
            "use_liger_kernel": False,
            "average_tokens_across_devices": True,
            "gradient_accumulation_steps": 1,
            "per_device_train_batch_size": 1,
            "max_length": 512,
            "train_sampling_strategy": "sequential",
        },
        "submitted TRL configuration",
    )
    ds = config["deepspeed"]
    subset(
        ds,
        {
            "train_batch_size": 8,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "gradient_clipping": 1.0,
            "communication_data_type": "fp32",
            "data_types": {"grad_accum_dtype": "fp32"},
            "optimizer": {
                "type": "AdamW",
                "params": {"lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
            },
        },
        "submitted DeepSpeed configuration",
    )
    subset(ds["zero_optimization"], {"stage": 3, "overlap_comm": False}, "submitted ZeRO")
    (runtime,) = select(events, "actual-deepspeed-runtime", 1)
    subset(
        runtime,
        {
            "optimizer": "DeepSpeedZeroOptimizer_Stage3",
            "communication_dtype": "torch.float32",
            "gradient_accumulation_dtype": "torch.float32",
        },
        "actual DeepSpeed",
    )
    select(events, "actual-trainer-input", 2)
    select(events, "loss", 2)
    for step in range(2):
        row = rows[step * 8 + rank]
        labels = [t if m else -100 for t, m in zip(row["tokens"][:-1], row["loss_mask"][:-1])]
        (event,) = select(events, "actual-trainer-input", 1, step)
        subset(
            event,
            {
                "input_ids": [row["tokens"][:-1]],
                "labels": [labels],
                "global_supervised_denominator": counts[step],
            },
            "actual TRL input",
        )
        (loss,) = select(events, "loss", 1, step)
        require(number(loss["value"]) and loss["value"] >= 0, "TRL loss")
    select(events, "train-complete", 1)


def native_checks(events, rank, rows, counts, candidate, checkpoint_receipt_sha, runtime_pins):
    require(
        isinstance(checkpoint_receipt_sha, str)
        and len(checkpoint_receipt_sha) == 64
        and all(c in "0123456789abcdef" for c in checkpoint_receipt_sha),
        "checkpoint receipt pin absent",
    )
    (launch,) = select(events, "launch", 1)
    subset(
        launch,
        {
            "rank": rank,
            "probe_sha256": NATIVE_PROBE_SHA,
            "rows_sha256": ROWS_SHA,
            "checkpoint_receipt_sha256": checkpoint_receipt_sha,
        },
        "launch",
    )
    argv = launch["argv"]
    require(isinstance(argv, list) and all(type(x) is str for x in argv), "native argv")
    for flag, value in {
        "--train-iters": "4",
        "--seq-length": "512",
        "--global-batch-size": "8",
        "--micro-batch-size": "1",
        "--tensor-model-parallel-size": "1",
        "--pipeline-model-parallel-size": "4",
        "--context-parallel-size": "1",
        "--lr": "0.00001",
        "--lr-decay-style": "constant",
        "--weight-decay": "0.0",
        "--adam-beta1": "0.9",
        "--adam-beta2": "0.999",
        "--adam-eps": "1e-8",
        "--clip-grad": "1.0",
        "--norm-epsilon": "1e-6",
        "--num-layers": "36",
        "--hidden-size": "4096",
        "--ffn-hidden-size": "12288",
        "--num-attention-heads": "32",
        "--num-query-groups": "8",
        "--kv-channels": "128",
        "--normalization": "RMSNorm",
        "--position-embedding-type": "rope",
        "--rotary-base": "20000000",
        "--rotary-percent": "1.0",
        "--max-position-embeddings": "262144",
        "--vocab-size": "262145",
        "--make-vocab-size-divisible-by": "1",
        "--hidden-dropout": "0.0",
        "--attention-dropout": "0.0",
        "--seed": "1234",
    }.items():
        require(
            argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value, f"native argv {flag}"
        )
    for flag in [
        "--bf16",
        "--calculate-per-token-loss",
        "--use-distributed-optimizer",
        "--group-query-attention",
        "--qk-layernorm",
        "--swiglu",
        "--disable-bias-linear",
        "--untie-embeddings-and-output-weights",
        "--packed-sft",
        "--reset-position-ids",
        "--reset-attention-mask",
    ]:
        require(argv.count(flag) == 1, f"native argv {flag}")
    (model,) = select(events, "actual-native-model-configuration", 1)
    subset(
        model, {"parameter_dtypes": ["torch.bfloat16"], "layernorm_epsilon": 1e-6}, "native model"
    )
    norms = model["norm_modules"]
    require(isinstance(norms, dict) and bool(norms), "native norms absent")
    for norm in norms.values():
        subset(norm, {"eps": 1e-6}, "native norm")
    indices = select(events, "dataset-indices", 8)
    inputs = select(events, "actual-model-input", 8)
    masks = select(events, "actual-applied-loss-mask", 8 if rank >= 6 else 0)
    losses = select(events, "actual-native-loss", 8 if rank >= 6 else 0)
    for ordinal, (index, actual) in enumerate(zip(indices, inputs)):
        step = ordinal // 4
        row_id = ordinal * 2 + rank % 2
        row = rows[row_id]
        subset(
            index,
            {"ordinal": ordinal, "step": step, "indices": [row_id], "row_indices": [row_id]},
            "sampler",
        )
        expected = {
            "step": step,
            "packed_seq_params_present": True,
            "attention_mask_shape": None,
            "boundaries": [0, 512],
            "input_ids": None,
            "labels": None,
            "position_ids": None,
        }
        if rank in (0, 1, 6, 7):
            expected.update(
                input_ids=[row["tokens"][:-1]],
                labels=[row["tokens"][1:]],
                position_ids=[list(range(512))],
            )
        subset(actual, expected, "actual native model input")
        if rank >= 6:
            mask = [float(x) for x in row["loss_mask"][1:]]
            subset(
                masks[ordinal],
                {"step": step, "mask": [mask], "shape": [1, 512], "dtype": "torch.float32"},
                "applied loss mask",
            )
            subset(
                losses[ordinal],
                {"step": step, "supervised_tokens": int(sum(mask))},
                "native local denominator",
            )
            require(
                number(losses[ordinal]["loss_sum"]) and losses[ordinal]["loss_sum"] >= 0,
                "native loss sum",
            )
    select(events, "actual-gradient-scaling", 2)
    for step in range(2):
        (scale,) = select(events, "actual-gradient-scaling", 1, step)
        factor = struct.unpack("f", struct.pack("f", 1 / counts[step]))[0]
        subset(
            scale,
            {
                "scaling_factor": factor,
                "factor_dtype": "torch.float32",
                "grad_reduce_in_fp32": True,
                "average_in_collective": False,
                "calculate_per_token_loss": True,
            },
            "actual gradient scaling",
        )
        groups = select(events, "actual-optimizer-groups", step=step)
        require(bool(groups), "actual optimizer groups missing")
        for event in groups:
            require(event["base_optimizer"].endswith(".FusedAdam"), "native optimizer class")
            require(bool(event["groups"]), "native optimizer empty groups")
            nonempty = 0
            for group in event["groups"]:
                require(
                    type(group["parameter_count"]) is int and group["parameter_count"] >= 0,
                    "optimizer parameter count",
                )
                nonempty += group["parameter_count"]
                expected_dtypes = ["torch.float32"] if group["parameter_count"] else []
                subset(
                    group,
                    {"parameter_dtypes": expected_dtypes, "gradient_dtypes": expected_dtypes},
                    "optimizer dtypes",
                )
                subset(
                    group["settings"],
                    {"lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
                    "actual optimizer settings",
                )
            require(nonempty > 0, "rank has no optimizer parameters")
        shards = select(events, "pre-clip-gradient-shards", step=step)
        require(bool(shards), "pre-clip shards missing")
        for event in shards:
            require(bool(event["shards"]), "empty gradient shard observation")
            for shard in event["shards"]:
                subset(
                    shard,
                    {"dtype": "torch.float32", "grad_dtype": "torch.float32"},
                    "gradient shard",
                )
                require(
                    bool(shard["first16"]) and all(number(x) for x in shard["first16"]),
                    "gradient shard values",
                )
    for step in range(4):
        norms = select(events, "global-pre-clip-norm", step=step)
        require(bool(norms), "pre-clip norm missing")
        for norm in norms:
            require(number(norm["value"]) and norm["value"] >= 0, "pre-clip norm value")
            if step >= 2:
                require(
                    norm.get("written_after_timer") is True, "norm logging inside measured timer"
                )
    native_runtime(events, candidate, runtime_pins)


def native_runtime(events, candidate, runtime_pins):
    (binding,) = select(events, "te-wgrad-source-binding", 1)
    files = candidate["source_files"]
    subset(
        binding,
        {
            "helper_sha256": files["transformer_engine/pytorch/cpp_extensions/rocm_bf16_wgrad.py"],
            "gemm_source_sha256": files["transformer_engine/pytorch/cpp_extensions/gemm.py"],
            "extension_sha256": candidate["original_extension_sha256"],
        },
        "native source binding",
    )
    subset(
        binding["initial_native_state"], {"initialized": False, "calls": []}, "initial native state"
    )
    require(isinstance(runtime_pins, dict), "prepared runtime pins absent")
    for key in ("hip_library_sha256", "tensile_sha256"):
        value = runtime_pins[key]
        require(
            isinstance(value, str)
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value),
            f"invalid {key}",
        )
    for key in ("hip_library_path", "tensile_directory"):
        require(
            isinstance(runtime_pins[key], str) and Path(runtime_pins[key]).is_absolute(),
            f"invalid {key}",
        )
    environment = binding["requested_environment"]
    subset(
        environment,
        {
            "NVTE_ROCM_BF16_WGRAD": "1",
            "NVTE_ROCM_BF16_WGRAD_SHA256": candidate["expected_rocblas_sha256"],
            "ROCBLAS_TENSILE_LIBPATH": runtime_pins["tensile_directory"],
        },
        "native environment",
    )
    require(
        same(parse(environment["NVTE_ROCM_BF16_WGRAD_RUNTIME"]), runtime_pins),
        "requested runtime pins",
    )
    (final,) = select(events, "te-wgrad-final-state", 1)
    subset(final, {"completed_steps": 4}, "native completion")
    state = final["native_state"]
    subset(
        state,
        {
            "initialized": True,
            "poisoned": None,
            "atomics_mode": 0,
            "library_sha256": candidate["expected_rocblas_sha256"],
        },
        "native final state",
    )
    require(state["mapped_rocblas_libraries"] == [state["library"]], "mixed rocBLAS libraries")
    require(
        environment["NVTE_ROCM_BF16_WGRAD_LIBRARY"] == state["library"], "selected rocBLAS path"
    )
    require(same(state["runtime_pins"], runtime_pins), "actual runtime pins changed")
    subset(
        state["runtime_pins"],
        {"hip_library_sha256": candidate["expected_hip_sha256"]},
        "native HIP",
    )
    require(bool(state["calls"]), "native dispatch absent")
    allowed = list(candidate["matrix"]["projections"].values())
    require(
        same(parse(environment["NVTE_ROCM_BF16_WGRAD_SHAPES"]), allowed),
        "requested shape allowlist",
    )
    require(same(state["shape_allowlist"], allowed), "actual shape allowlist")
    for call in state["calls"]:
        require([call["m"], call["n"], call["k"]] in allowed, "unexpected wgrad shape")
        subset(call, {"layout": "NT", "compute_datatype_argument": 151}, "native GEMM")
        require(
            type(call["rocblas_status"]) is int and call["rocblas_status"] in (0, 7),
            "native GEMM status",
        )
        require(
            type(call["successful_enqueues"]) is int and call["successful_enqueues"] > 0,
            "native GEMM count",
        )
    (cleanup,) = select(events, "te-wgrad-cleanup", 1)
    expected = {**state, "open_handles": 0}
    require(same(cleanup["native_state"], expected), "cleanup changed state or leaked handles")


def audit(
    traces, receipt, rows, framework, candidate=None, checkpoint_receipt_sha=None, runtime_pins=None
):
    """Audit already decoded evidence; the filesystem wrapper additionally binds bytes."""
    issues = []
    measurements = []
    simulation = receipt.get("simulation") is not False or any(
        e.get("simulation") is True
        for events in traces.values()
        for e in events
        if isinstance(e, dict)
    )
    counts = [sum(sum(row["loss_mask"][1:]) for row in rows[start : start + 8]) for start in (0, 8)]
    require(counts == [122, 124] and len(rows) == 16, "wrong frozen row cohort")
    require(framework in ("trl", "native"), "unsupported framework")
    failures = [
        {"rank": rank, "kind": e["kind"]}
        for rank, events in traces.items()
        for e in events
        if isinstance(e, dict) and e.get("kind") in ("te-gemm-failure", "te-wgrad-cleanup-error")
    ]
    failed = bool(failures)
    if type(receipt.get("exit_code")) is int and receipt["exit_code"] != 0:
        failed = True
    if receipt.get("termination_state", "COMPLETED") != "COMPLETED":
        failed = True
        issues.append("process termination state is not COMPLETED")
    if type(receipt.get("exit_code")) is not int or receipt["exit_code"] != 0:
        issues.append("successful process termination absent")
    if type(receipt.get("simulation")) is not bool:
        issues.append("explicit simulation marker absent")
    if framework == "native" and receipt.get("container_sha256") != candidate["container_sha256"]:
        issues.append("native container identity absent or changed")
    if set(traces) != set(range(8)):
        issues.append("exact eight-rank coverage absent")
    for rank, events in sorted(traces.items()):
        try:
            require(type(rank) is int and rank in range(8), "unexpected rank")
            require(
                all(isinstance(e, dict) and type(e.get("kind")) is str for e in events),
                "malformed event",
            )
            for event in events:
                require(
                    event["kind"] in (TRL_EVENTS if framework == "trl" else NATIVE_EVENTS),
                    "unknown event kind",
                )
                if "step" in event:
                    require(
                        type(event["step"]) is int and event["step"] in range(4),
                        "invalid event step",
                    )
            require(events[0]["kind"] == "launch", "launch must be first")
            if framework == "trl":
                trl_checks(events, rank, rows, counts)
            else:
                native_checks(
                    events, rank, rows, counts, candidate, checkpoint_receipt_sha, runtime_pins
                )
            steps = select(events, "step-complete", 4)
            require([e["step"] for e in steps] == [0, 1, 2, 3], "completed steps out of order")
            for step, event in enumerate(steps):
                require(event["measured"] is (step >= 2), "incorrect measurement scope")
                require(
                    number(event["elapsed_seconds"]) and event["elapsed_seconds"] > 0,
                    "invalid duration",
                )
                require(
                    type(event["peak_allocated_bytes"]) is int
                    and event["peak_allocated_bytes"] > 0,
                    "invalid peak memory",
                )
                if framework == "trl":
                    require(
                        number(event["global_grad_norm"]) and event["global_grad_norm"] >= 0,
                        "invalid global norm",
                    )
                else:
                    value = event["native_result"]
                    require(
                        isinstance(value, list) and len(value) == 8,
                        "native train_step return changed",
                    )
                    require(
                        type(value[1]) is int and value[1] == 0, "native optimizer update skipped"
                    )
                    require(
                        value[3] is False and type(value[4]) is int and value[4] == 0,
                        "native early exit",
                    )
                    require(
                        number(value[5]) and value[5] >= 0,
                        "native returned norm nonfinite or absent",
                    )
                if step >= 2:
                    measurements.append({"rank": rank, **event})
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            issues.append(f"rank {rank}: {exc}")
    maxima = []
    if not issues and not failed:
        for step in (2, 3):
            selected = [e for e in measurements if e["step"] == step]
            maxima.append(
                {
                    "step": step,
                    "seconds_max": max(e["elapsed_seconds"] for e in selected),
                    "peak_allocated_bytes_max": max(e["peak_allocated_bytes"] for e in selected),
                }
            )
    status = (
        "failed"
        if failed
        else "incomplete"
        if issues
        else "fixture_pass"
        if simulation
        else "observed_scope_pass"
    )
    return {
        "framework": framework,
        "status": status,
        "simulation": simulation,
        "issues": issues,
        "observed_failures": failures,
        "global_supervised_denominators": counts,
        "measured_step_maxima": maxima,
        "numerical_parity_qualified": False,
        "timing_scope": (
            "After TRL batch retrieval; includes entropy/token accuracy; excludes initialization/export"
            if framework == "trl"
            else "Native train_step includes data retrieval; excludes initialization/export and norm serialization"
        ),
        "limitations": [
            "Receipt consistency is not producer authentication.",
            "Two measured S512 updates are not steady-state throughput or 64K capacity.",
            "Final checkpoint reload and model quality are outside this audit.",
            "Scalar norms/local shard samples do not establish gradient numerical parity.",
            "Native clipping/scheduler controls are submitted arguments; only query packed boundaries are directly observed.",
            "Native update completion is trainer-reported; optimizer counters and individual bucket collectives are unobserved.",
            "Container digest comes from the collection receipt, not an in-process image measurement.",
            "TRL lacks independent dataset IDs, actual positions/boundaries and observed optimizer groups; cross-framework parity remains open.",
        ],
    }


def audit_directory(
    directory, receipt_path, framework, root, checkpoint_receipt_sha=None, runtime_pins_path=None
):
    """Read retained logs and rehash them; never trust producer summary pass flags."""
    receipt = {}
    try:
        receipt = parse(receipt_path.read_text())
        row_bytes = (root / "common-rows-released.jsonl").read_bytes()
        require(hashlib.sha256(row_bytes).hexdigest() == ROWS_SHA, "frozen row bytes changed")
        rows = [parse(line) for line in row_bytes.decode().splitlines()]
        paths = sorted(directory.glob("rank-*.jsonl"))
        require(
            {p.name for p in paths} == {f"rank-{i}.jsonl" for i in range(8)},
            "exact eight-rank files absent",
        )
        traces = {}
        for path in paths:
            raw = path.read_bytes()
            require(
                hashlib.sha256(raw).hexdigest() == receipt["raw_rank_trace_sha256"][path.name],
                f"trace hash mismatch: {path.name}",
            )
            traces[int(path.stem[5:])] = [parse(line) for line in raw.decode().splitlines()]
        candidate = (
            parse((root / "native-te-candidate.json").read_text())
            if framework == "native"
            else None
        )
        runtime_pins = parse(runtime_pins_path.read_text()) if runtime_pins_path else None
        result = audit(
            traces, receipt, rows, framework, candidate, checkpoint_receipt_sha, runtime_pins
        )
        result["raw_rank_trace_sha256"] = receipt["raw_rank_trace_sha256"]
        return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        failed = False
        simulation = None
        if isinstance(receipt, dict):
            failed = (
                type(receipt.get("exit_code")) is int and receipt["exit_code"] != 0
            ) or receipt.get("termination_state", "COMPLETED") != "COMPLETED"
            simulation = (
                receipt.get("simulation") if type(receipt.get("simulation")) is bool else None
            )
        # Corruption must not erase a known failure. These markers are explicitly
        # unverified, and can only make the outcome more conservative.
        markers = []
        for path in directory.glob("rank-*.jsonl"):
            try:
                lines = path.read_text().splitlines()
            except (OSError, UnicodeError):
                continue
            for line in lines:
                try:
                    item = parse(line)
                except ValueError:
                    continue
                if isinstance(item, dict) and item.get("simulation") is True:
                    simulation = True
                if isinstance(item, dict) and item.get("kind") in (
                    "te-gemm-failure",
                    "te-wgrad-cleanup-error",
                ):
                    markers.append({"file": path.name, "kind": item["kind"]})
        return {
            "status": "failed" if failed or markers else "incomplete",
            "simulation": simulation,
            "issues": [str(exc)],
            "unverified_failure_markers": markers,
            "numerical_parity_qualified": False,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=("trl", "native"), required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--checkpoint-receipt-sha256")
    parser.add_argument(
        "--runtime-pins",
        type=Path,
        help="Frozen runtime_pins object from the prepared native overlay",
    )
    args = parser.parse_args(argv)
    result = audit_directory(
        args.traces,
        args.receipt,
        args.framework,
        Path(__file__).parent,
        args.checkpoint_receipt_sha256,
        args.runtime_pins,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "observed_scope_pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
