"""Synthetic future-native evidence; these fixtures are NEVER GPU measurements."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import struct
import sys

import pytest

import audit_training_logs as audit


ROOT = Path(__file__).parent
ROWS = [json.loads(line) for line in (ROOT / "common-rows-released.jsonl").read_text().splitlines()]
CANDIDATE = json.loads((ROOT / "native-te-candidate.json").read_text())
CHECKPOINT = "a" * 64
PINS = {
    "hip_library_path": "/fixture/hip.so",
    "hip_library_sha256": CANDIDATE["expected_hip_sha256"],
    "tensile_directory": "/fixture/tensile",
    "tensile_sha256": "b" * 64,
}


def event(kind, **values):
    return {"kind": kind, "simulation": True, **values}


def fixture(framework="native"):
    """Independent fake observer output, permanently marked at every event."""
    traces = {}
    for rank in range(8):
        if framework == "native":
            argv = json.loads((ROOT / "proposed-control.json").read_text())["megatron_args"]
            argv[argv.index("--train-iters") + 1] = "4"
            events = [
                event(
                    "launch",
                    rank=rank,
                    probe_sha256=audit.NATIVE_PROBE_SHA,
                    rows_sha256=audit.ROWS_SHA,
                    checkpoint_receipt_sha256=CHECKPOINT,
                    argv=argv,
                )
            ]
            events.append(
                event(
                    "actual-native-model-configuration",
                    layernorm_epsilon=1e-6,
                    parameter_dtypes=["torch.bfloat16"],
                    norm_modules={"fixture": {"eps": 1e-6}},
                )
            )
            files = CANDIDATE["source_files"]
            shapes = list(CANDIDATE["matrix"]["projections"].values())
            env = {
                "NVTE_ROCM_BF16_WGRAD": "1",
                "NVTE_ROCM_BF16_WGRAD_SHA256": CANDIDATE["expected_rocblas_sha256"],
                "NVTE_ROCM_BF16_WGRAD_LIBRARY": "/fixture/rocblas.so",
                "ROCBLAS_TENSILE_LIBPATH": PINS["tensile_directory"],
                "NVTE_ROCM_BF16_WGRAD_RUNTIME": json.dumps(PINS),
                "NVTE_ROCM_BF16_WGRAD_SHAPES": json.dumps(shapes),
            }
            events.append(
                event(
                    "te-wgrad-source-binding",
                    helper_sha256=files[
                        "transformer_engine/pytorch/cpp_extensions/rocm_bf16_wgrad.py"
                    ],
                    gemm_source_sha256=files["transformer_engine/pytorch/cpp_extensions/gemm.py"],
                    extension_sha256=CANDIDATE["original_extension_sha256"],
                    requested_environment=env,
                    initial_native_state={"initialized": False, "calls": []},
                )
            )
            for step in range(4):
                if step < 2:
                    for micro in range(4):
                        ordinal = step * 4 + micro
                        row_id = ordinal * 2 + rank % 2
                        row = ROWS[row_id]
                        events.append(
                            event(
                                "dataset-indices",
                                ordinal=ordinal,
                                step=step,
                                indices=[row_id],
                                row_indices=[row_id],
                            )
                        )
                        outer = rank in (0, 1, 6, 7)
                        events.append(
                            event(
                                "actual-model-input",
                                step=step,
                                packed_seq_params_present=True,
                                boundaries=[0, 512],
                                attention_mask_shape=None,
                                input_ids=[row["tokens"][:-1]] if outer else None,
                                labels=[row["tokens"][1:]] if outer else None,
                                position_ids=[list(range(512))] if outer else None,
                            )
                        )
                        if rank >= 6:
                            mask = row["loss_mask"][1:]
                            events.append(
                                event(
                                    "actual-applied-loss-mask",
                                    step=step,
                                    shape=[1, 512],
                                    dtype="torch.float32",
                                    mask=[mask],
                                )
                            )
                            events.append(
                                event(
                                    "actual-native-loss",
                                    step=step,
                                    supervised_tokens=sum(mask),
                                    loss_sum=0.5,
                                )
                            )
                    factor = struct.unpack("f", struct.pack("f", 1 / [122, 124][step]))[0]
                    events.append(
                        event(
                            "actual-gradient-scaling",
                            step=step,
                            scaling_factor=factor,
                            factor_dtype="torch.float32",
                            grad_reduce_in_fp32=True,
                            average_in_collective=False,
                            calculate_per_token_loss=True,
                        )
                    )
                    events.append(
                        event(
                            "actual-optimizer-groups",
                            step=step,
                            base_optimizer="fixture.FusedAdam",
                            groups=[
                                {
                                    "parameter_count": 1,
                                    "parameter_dtypes": ["torch.float32"],
                                    "gradient_dtypes": ["torch.float32"],
                                    "settings": {
                                        "lr": 1e-5,
                                        "betas": [0.9, 0.999],
                                        "eps": 1e-8,
                                        "weight_decay": 0.0,
                                    },
                                }
                            ],
                        )
                    )
                    events.append(
                        event(
                            "pre-clip-gradient-shards",
                            step=step,
                            shards=[
                                {
                                    "dtype": "torch.float32",
                                    "grad_dtype": "torch.float32",
                                    "first16": [0.1],
                                }
                            ],
                        )
                    )
                events.append(
                    event(
                        "global-pre-clip-norm", step=step, value=1.0, written_after_timer=step >= 2
                    )
                )
                events.append(
                    event(
                        "step-complete",
                        step=step,
                        measured=step >= 2,
                        elapsed_seconds=2.0 + rank / 100,
                        peak_allocated_bytes=1024,
                        native_result=[{}, 0, False, False, 0, 1.0, None, 0],
                    )
                )
            state = {
                "initialized": True,
                "poisoned": None,
                "atomics_mode": 0,
                "library": "/fixture/rocblas.so",
                "library_sha256": CANDIDATE["expected_rocblas_sha256"],
                "mapped_rocblas_libraries": ["/fixture/rocblas.so"],
                "runtime_pins": PINS,
                "shape_allowlist": shapes,
                "open_handles": 1,
                "calls": [
                    {
                        "m": 12288,
                        "n": 4096,
                        "k": 512,
                        "layout": "NT",
                        "compute_datatype_argument": 151,
                        "rocblas_status": 0,
                        "successful_enqueues": 8,
                    }
                ],
            }
            events.append(event("te-wgrad-final-state", completed_steps=4, native_state=state))
            events.append(event("te-wgrad-cleanup", native_state={**state, "open_handles": 0}))
        else:
            config = {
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
                "deepspeed": {
                    "train_batch_size": 8,
                    "train_micro_batch_size_per_gpu": 1,
                    "gradient_accumulation_steps": 1,
                    "gradient_clipping": 1.0,
                    "communication_data_type": "fp32",
                    "data_types": {"grad_accum_dtype": "fp32"},
                    "zero_optimization": {"stage": 3, "overlap_comm": False},
                    "optimizer": {
                        "type": "AdamW",
                        "params": {
                            "lr": 1e-5,
                            "betas": [0.9, 0.999],
                            "eps": 1e-8,
                            "weight_decay": 0.0,
                        },
                    },
                },
            }
            events = [
                event(
                    "launch",
                    probe_sha256=audit.TRL_PROBE_SHA,
                    rows_sha256=audit.ROWS_SHA,
                    identified_model_sha256=audit.MODEL_SHA,
                    config=config,
                )
            ]
            events.append(
                event(
                    "actual-deepspeed-runtime",
                    optimizer="DeepSpeedZeroOptimizer_Stage3",
                    communication_dtype="torch.float32",
                    gradient_accumulation_dtype="torch.float32",
                )
            )
            for step in range(4):
                if step < 2:
                    row = ROWS[step * 8 + rank]
                    labels = [
                        t if m else -100 for t, m in zip(row["tokens"][:-1], row["loss_mask"][:-1])
                    ]
                    events.append(
                        event(
                            "actual-trainer-input",
                            step=step,
                            input_ids=[row["tokens"][:-1]],
                            labels=[labels],
                            global_supervised_denominator=[122, 124][step],
                        )
                    )
                    events.append(event("loss", step=step, value=0.5))
                events.append(
                    event(
                        "step-complete",
                        step=step,
                        measured=step >= 2,
                        elapsed_seconds=1.5 + rank / 100,
                        peak_allocated_bytes=2048,
                        global_grad_norm=1.0,
                    )
                )
            events.append(event("train-complete", metrics={}))
        traces[rank] = events
    receipt = {
        "simulation": True,
        "exit_code": 0,
        "container_sha256": CANDIDATE["container_sha256"],
    }
    return deepcopy(traces), receipt


def run(traces, receipt, framework="native", **kwargs):
    return audit.audit(
        traces, receipt, ROWS, framework, CANDIDATE, CHECKPOINT, kwargs.get("pins", PINS)
    )


def get(traces, kind, rank=6):
    return next(e for e in traces[rank] if e["kind"] == kind)


@pytest.mark.parametrize("framework", ["native", "trl"])
def test_valid_synthetic_evidence_never_qualifies_gpu(framework):
    traces, receipt = fixture(framework)
    result = run(traces, receipt, framework)
    assert result["status"] == "fixture_pass", result
    assert result["simulation"] is True and result["numerical_parity_qualified"] is False
    assert result["global_supervised_denominators"] == [122, 124]
    assert result["measured_step_maxima"][0]["seconds_max"] == (
        2.07 if framework == "native" else 1.57
    )
    receipt["simulation"] = False
    assert run(traces, receipt, framework)["status"] == "fixture_pass"


@pytest.mark.parametrize(
    "kind,key,value",
    [
        ("actual-applied-loss-mask", "mask", [[0] * 512]),
        ("actual-applied-loss-mask", "mask", [[True] * 512]),
        ("actual-native-loss", "supervised_tokens", 122),
        ("actual-native-loss", "loss_sum", float("nan")),
        ("actual-model-input", "labels", [[0] * 512]),
        ("actual-model-input", "position_ids", [list(range(1, 513))]),
        ("actual-model-input", "boundaries", [0, 256, 512]),
        ("actual-model-input", "packed_seq_params_present", 1),
        ("dataset-indices", "row_indices", [6]),
        ("dataset-indices", "indices", [16]),
        ("dataset-indices", "ordinal", True),
        ("actual-gradient-scaling", "scaling_factor", 2 / 122),
        ("actual-gradient-scaling", "factor_dtype", "torch.bfloat16"),
        ("actual-gradient-scaling", "average_in_collective", True),
        ("actual-gradient-scaling", "grad_reduce_in_fp32", False),
        ("actual-gradient-scaling", "calculate_per_token_loss", False),
        ("actual-optimizer-groups", "base_optimizer", "fixture.SGD"),
        ("actual-optimizer-groups", "groups", []),
        ("pre-clip-gradient-shards", "shards", []),
        ("global-pre-clip-norm", "value", -1),
        ("step-complete", "elapsed_seconds", float("inf")),
        ("step-complete", "peak_allocated_bytes", True),
        ("step-complete", "measured", True),
        ("step-complete", "native_result", [{}, 1, False, False, 0, 1.0, None, 0]),
        ("step-complete", "native_result", [{}, 0, False, True, 1, 1.0, None, 0]),
        ("step-complete", "native_result", []),
        ("te-wgrad-final-state", "completed_steps", 3),
        ("launch", "probe_sha256", "old"),
        ("launch", "argv", [False]),
        ("actual-native-model-configuration", "norm_modules", {}),
    ],
)
def test_native_faults(kind, key, value):
    traces, receipt = fixture()
    get(traces, kind)[key] = value
    result = run(traces, receipt)
    assert result["status"] == "incomplete", result
    assert not result["measured_step_maxima"]


@pytest.mark.parametrize(
    "kind",
    [
        "actual-applied-loss-mask",
        "actual-gradient-scaling",
        "dataset-indices",
        "step-complete",
        "launch",
    ],
)
def test_duplicate_required_observation(kind):
    traces, receipt = fixture()
    traces[6].append(deepcopy(get(traces, kind)))
    assert run(traces, receipt)["status"] == "incomplete"


@pytest.mark.parametrize(
    "kind",
    [
        "actual-optimizer-groups",
        "pre-clip-gradient-shards",
        "global-pre-clip-norm",
        "te-wgrad-cleanup",
    ],
)
def test_missing_observation(kind):
    traces, receipt = fixture()
    traces[6] = [e for e in traces[6] if e["kind"] != kind]
    assert run(traces, receipt)["status"] == "incomplete"


@pytest.mark.parametrize(
    "key,value", [("lr", 1e-4), ("betas", [0.9, 0.95]), ("eps", 1e-6), ("weight_decay", 0.1)]
)
def test_optimizer_science_changed(key, value):
    traces, receipt = fixture()
    get(traces, "actual-optimizer-groups")["groups"][0]["settings"][key] = value
    assert run(traces, receipt)["status"] == "incomplete"


@pytest.mark.parametrize(
    "key,value",
    [
        ("poisoned", 3),
        ("library_sha256", "wrong"),
        ("atomics_mode", True),
        ("mapped_rocblas_libraries", ["/fixture/rocblas.so", "/system/rocblas.so"]),
        ("calls", []),
        ("shape_allowlist", []),
    ],
)
def test_native_runtime_changed(key, value):
    traces, receipt = fixture()
    get(traces, "te-wgrad-final-state")["native_state"][key] = value
    assert run(traces, receipt)["status"] == "incomplete"


def test_fixture_missing_exit_and_explicit_failure():
    traces, receipt = fixture()
    del receipt["exit_code"]
    assert run(traces, receipt)["status"] == "incomplete"
    receipt["exit_code"] = 1
    assert run(traces, receipt)["status"] == "failed"
    receipt["exit_code"] = 0
    receipt["termination_state"] = "CANCELLED"
    assert run(traces, receipt)["status"] == "failed"
    del receipt["termination_state"]
    traces[6].append(event("te-gemm-failure", error="Unable to find any suitable algorithms"))
    assert run(traces, receipt)["status"] == "failed"


@pytest.mark.parametrize(
    "mutation",
    [
        "simulation",
        "container",
        "rank",
        "malformed",
        "empty",
        "bool-step",
        "scope",
        "order",
        "pins",
        "checkpoint",
    ],
)
def test_incomplete_evidence(mutation):
    traces, receipt = fixture()
    pins = PINS
    if mutation == "simulation":
        del receipt["simulation"]
    elif mutation == "container":
        receipt["container_sha256"] = "changed"
    elif mutation == "rank":
        del traces[7]
    elif mutation == "malformed":
        traces[6].append([])
    elif mutation == "empty":
        traces[6] = []
    elif mutation == "bool-step":
        get(traces, "actual-gradient-scaling")["step"] = False
    elif mutation == "scope":
        next(e for e in traces[6] if e["kind"] == "global-pre-clip-norm" and e["step"] == 2)[
            "written_after_timer"
        ] = False
    elif mutation == "order":
        indices = [i for i, e in enumerate(traces[6]) if e["kind"] == "step-complete"]
        i, j = indices[:2]
        traces[6][i], traces[6][j] = traces[6][j], traces[6][i]
    elif mutation == "pins":
        pins = None
    else:
        get(traces, "launch")["checkpoint_receipt_sha256"] = None
    assert run(traces, receipt, pins=pins)["status"] == "incomplete"


@pytest.mark.parametrize(
    "key,value", [("m", 1), ("rocblas_status", 3), ("successful_enqueues", True)]
)
def test_native_dispatch_fault(key, value):
    traces, receipt = fixture()
    get(traces, "te-wgrad-final-state")["native_state"]["calls"][0][key] = value
    assert run(traces, receipt)["status"] == "incomplete"


@pytest.mark.parametrize(
    "key,value",
    [("labels", [[0] * 512]), ("global_supervised_denominator", 16), ("input_ids", [[0] * 512])],
)
def test_trl_evidence_fault(key, value):
    traces, receipt = fixture("trl")
    get(traces, "actual-trainer-input")[key] = value
    assert run(traces, receipt, "trl")["status"] == "incomplete"


def write_fixture(tmp_path, framework="native"):
    traces, receipt = fixture(framework)
    receipt["raw_rank_trace_sha256"] = {}
    for rank, events in traces.items():
        path = tmp_path / f"rank-{rank}.jsonl"
        raw = "".join(json.dumps(e) + "\n" for e in events).encode()
        path.write_bytes(raw)
        receipt["raw_rank_trace_sha256"][path.name] = hashlib.sha256(raw).hexdigest()
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    pins_path = tmp_path / "pins.json"
    pins_path.write_text(json.dumps(PINS))
    return receipt_path, pins_path


def test_files_cli_and_missing_evidence(tmp_path, capsys, monkeypatch):
    receipt_path, pins_path = write_fixture(tmp_path)
    result = audit.audit_directory(tmp_path, receipt_path, "native", ROOT, CHECKPOINT, pins_path)
    assert result["status"] == "fixture_pass", result
    args = [
        "--framework",
        "native",
        "--traces",
        str(tmp_path),
        "--receipt",
        str(receipt_path),
        "--checkpoint-receipt-sha256",
        CHECKPOINT,
        "--runtime-pins",
        str(pins_path),
    ]
    assert audit.main(args) == 1
    assert json.loads(capsys.readouterr().out)["simulation"] is True
    monkeypatch.setattr(sys, "argv", ["audit_training_logs.py", *args])
    with pytest.raises(SystemExit, match="1"):
        runpy.run_path(str(ROOT / "audit_training_logs.py"), run_name="__main__")
    (tmp_path / "rank-7.jsonl").write_text("{}\n")
    assert (
        "hash mismatch"
        in audit.audit_directory(tmp_path, receipt_path, "native", ROOT)["issues"][0]
    )
    (tmp_path / "rank-7.jsonl").unlink()
    assert (
        "eight-rank" in audit.audit_directory(tmp_path, receipt_path, "native", ROOT)["issues"][0]
    )
    assert (
        audit.audit_directory(tmp_path, tmp_path / "missing", "native", ROOT)["status"]
        == "incomplete"
    )


@pytest.mark.parametrize("text", ['{"x":1,"x":2}', '{"x":[NaN]}', '{"x":Infinity}', "broken"])
def test_malformed_json(text):
    with pytest.raises(ValueError):
        audit.parse(text)


def test_strict_structures_and_nonfinite():
    assert not audit.same({}, {"x": 1})
    assert not audit.same([1], [True])
    assert not audit.same([1, 2], [1])
    assert not audit.same(float("nan"), 1.0)
    assert not audit.same("1", 1.0)
    assert audit.same({"x": [1.0]}, {"x": [1.0]})


@pytest.mark.parametrize("rank", range(8))
def test_every_rank_is_audited(rank):
    traces, receipt = fixture()
    get(traces, "actual-model-input", rank)["boundaries"] = [0, 511]
    assert run(traces, receipt)["status"] == "incomplete"


def test_empty_optimizer_groups_and_nonfinite_result():
    traces, receipt = fixture()
    groups = get(traces, "actual-optimizer-groups")["groups"]
    empty = deepcopy(groups[0])
    empty.update(parameter_count=0, parameter_dtypes=[], gradient_dtypes=[])
    groups.append(empty)
    assert run(traces, receipt)["status"] == "fixture_pass"
    groups.pop(0)
    assert run(traces, receipt)["status"] == "incomplete"
    traces, receipt = fixture()
    get(traces, "step-complete")["native_result"][5] = float("nan")
    assert run(traces, receipt)["status"] == "incomplete"
    traces, receipt = fixture()
    get(traces, "te-wgrad-source-binding")["requested_environment"][
        "NVTE_ROCM_BF16_WGRAD_RUNTIME"
    ] = "broken"
    assert run(traces, receipt)["status"] == "incomplete"


@pytest.mark.parametrize(
    "mutation", ["truncated", "hash", "missing-hash", "missing-file", "nan", "marker"]
)
def test_corruption_preserves_failure(tmp_path, mutation):
    receipt_path, _ = write_fixture(tmp_path)
    receipt = json.loads(receipt_path.read_text())
    receipt["exit_code"] = 1
    path = tmp_path / "rank-6.jsonl"
    if mutation == "truncated":
        path.write_text(path.read_text() + '{"kind":')
    elif mutation == "hash":
        receipt["raw_rank_trace_sha256"][path.name] = "wrong"
    elif mutation == "missing-hash":
        del receipt["raw_rank_trace_sha256"]
    elif mutation == "missing-file":
        path.unlink()
    elif mutation == "nan":
        path.write_text(path.read_text() + '{"kind":"global-pre-clip-norm","value":NaN}\n')
    else:
        receipt["exit_code"] = 0
        # This is the retained native failure kind; receipt hashes deliberately
        # no longer match, so the auditor must identify this as unverified.
        path.write_text(path.read_text() + json.dumps(event("te-gemm-failure")) + '\n{"truncated":')
    receipt_path.write_text(json.dumps(receipt))
    result = audit.audit_directory(tmp_path, receipt_path, "native", ROOT)
    assert result["status"] == "failed", result
    if mutation == "marker":
        assert result["unverified_failure_markers"] == [
            {"file": "rank-6.jsonl", "kind": "te-gemm-failure"}
        ]


def test_invalid_file_content_is_incomplete_and_trl_is_independent(tmp_path):
    receipt_path, _ = write_fixture(tmp_path, "trl")
    root = tmp_path / "sources"
    root.mkdir()
    (root / "common-rows-released.jsonl").write_bytes(
        (ROOT / "common-rows-released.jsonl").read_bytes()
    )
    assert audit.audit_directory(tmp_path, receipt_path, "trl", root)["status"] == "fixture_pass"
    receipt_path.write_text("[]")
    (tmp_path / "rank-7.jsonl").write_bytes(b"\xff")
    assert audit.audit_directory(tmp_path, receipt_path, "trl", root)["status"] == "incomplete"
    receipt_path.write_text("{")
    assert audit.audit_directory(tmp_path, receipt_path, "trl", root)["status"] == "incomplete"


def test_unknown_kind_is_not_silently_ignored():
    traces, receipt = fixture()
    traces[1].append(event("new-observer-semantics"))
    assert run(traces, receipt)["status"] == "incomplete"
