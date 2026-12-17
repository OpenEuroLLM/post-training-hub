"""A different container never becomes parity evidence through exit zero alone."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct

import pytest

from prelude_hub.environment_qualification import compare_environments
from prelude_hub.errors import HubError
from prelude_hub.identity import digest


@pytest.fixture
def evidence():
    policy = json.loads(
        (Path(__file__).parents[1] / "qualification/environment/smoke-policy.json").read_text()
    )
    receipt = {
        "schema_version": 1,
        "scope": "synthetic_execution_smoke",
        "real_gpu_execution": True,
        "numeric_probe_contract": "prelude.environment.numeric@1",
        "worker_sha256": "sha256:" + "a" * 64,
        "image": {"sha256": "sha256:" + "b" * 64, "bytes": 123},
        "packages": {"torch": "2.9.1"},
        "python_optimize": 0,
        "determinism": {"seed": 7, "algorithms": True},
        "device": {"name": "MI250"},
        "numeric_probes": [],
    }
    for dtype in ("float32", "bfloat16"):
        receipt["numeric_probes"].append(
            {
                "name": "fixed-matmul-v1",
                "dtype": dtype,
                "inputs": {"left": [[1, 2]], "right": [[3], [4]]},
                "shape": [1, 1],
                "output": [[11.0]],
                "output_encoding": "float64-le",
                "output_bytes_sha256": pin(11.0),
            }
        )
    for probe in policy["numeric_probes"]:
        probe["inputs_sha256"] = digest(receipt["numeric_probes"][0]["inputs"])
    candidate = deepcopy(receipt)
    candidate["wall_seconds"] = 1.0
    return receipt, candidate, policy


def pin(value):
    return "sha256:" + hashlib.sha256(struct.pack("<d", value)).hexdigest()


def test_different_container_and_gpu_are_visible_not_silently_normalized(evidence):
    baseline, candidate, policy = evidence
    candidate["image"]["sha256"] = "sha256:" + "c" * 64
    candidate["device"]["name"] = "MI325X"
    candidate["packages"]["torch"] = "2.10.0"
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "passed"
    assert set(result["runtime_differences"]) == {"image", "device", "packages"}
    assert all(p["exact_numeric_match"] for p in result["checks"])
    assert result["training_parity_qualified"] is result["release_eligible"] is False
    assert result["comparison_id"] == digest(
        {k: v for k, v in result.items() if k != "comparison_id"}
    )
    assert result["policy_id"] == digest(policy)
    policy["numeric_probes"][0]["atol"] = 1000
    assert result["policy"]["numeric_probes"][0]["atol"] != 1000


@pytest.mark.parametrize("delta,expected", [(0.000001, "passed"), (0.25, "failed")])
def test_small_numeric_drift_requires_declared_tolerance(evidence, delta, expected):
    baseline, candidate, policy = evidence
    probe = candidate["numeric_probes"][0]
    probe["output"] = [[struct.unpack("<f", struct.pack("<f", 11.0 + delta))[0]]]
    probe["output_bytes_sha256"] = pin(struct.unpack("<f", struct.pack("<f", 11.0 + delta))[0])
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == expected and result["checks"][1]["exact_numeric_match"] is False
    assert result["checks"][1]["max_absolute_error"] > 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("scope", "training"),
        ("real_gpu_execution", False),
        ("numeric_probe_contract", "invented"),
        ("image", None),
        ("image", {"sha256": "branch:main", "bytes": 123}),
        ("image", {"sha256": "sha256:" + "b" * 64, "bytes": 0}),
        ("worker_sha256", None),
        ("worker_sha256", "sha256:" + "e" * 64),
        ("packages", None),
        ("packages", {"torch": None}),
        ("packages", {"torch": ""}),
        ("determinism", None),
        ("determinism", {}),
        ("determinism", {"seed": 8}),
        ("numeric_probes", []),
    ],
)
def test_missing_runtime_evidence_or_changed_semantics_blocks(evidence, field, value):
    baseline, candidate, policy = evidence
    candidate[field] = value
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "blocked" and result["blocked"]


def test_inputs_or_shape_changes_block_even_equal_output_numbers(evidence):
    baseline, candidate, policy = evidence
    candidate["numeric_probes"][0]["inputs"]["left"][0][0] = 100
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "blocked" and len(result["checks"]) == 1
    candidate["numeric_probes"][0]["inputs"] = deepcopy(baseline["numeric_probes"][0]["inputs"])
    candidate["numeric_probes"][0].update(
        shape=[2, 1],
        output=[[11.0], [11.0]],
        output_bytes_sha256="sha256:" + hashlib.sha256(struct.pack("<dd", 11, 11)).hexdigest(),
    )
    assert compare_environments(baseline, candidate, policy)["status"] == "blocked"


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 3),
        ("kind", "other"),
        ("scope", "full_training"),
        ("required_packages", []),
        ("required_packages", ["torch", "torch"]),
        ("required_packages", [1]),
        ("numeric_probes", []),
        ("numeric_probes", None),
    ],
)
def test_policy_must_be_explicit_and_bounded_in_scope(evidence, field, value):
    baseline, candidate, policy = evidence
    policy[field] = value
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)


@pytest.mark.parametrize(
    "field,value",
    [("atol", -1), ("rtol", True), ("rtol", float("inf")), ("name", ""), ("dtype", "float16")],
)
def test_bad_tolerances_and_unknown_probe_types(evidence, field, value):
    baseline, candidate, policy = evidence
    policy["numeric_probes"][0][field] = value
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)


def test_duplicate_policy_entries_fail(evidence):
    baseline, candidate, policy = evidence
    policy["numeric_probes"].append(policy["numeric_probes"][0])
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)


@pytest.mark.parametrize(
    "field,value",
    [
        ("shape", [1, 0]),
        ("shape", [1]),
        ("shape", [True, 1]),
        ("shape", None),
        ("output", [[float("nan")]]),
        ("output", [[True]]),
        ("output", [[1, 2]]),
        ("output", None),
        ("output_encoding", "native"),
        ("output_bytes_sha256", "sha256:" + "f" * 64),
        ("inputs", {}),
        ("name", None),
        ("dtype", "float64"),
    ],
)
def test_invalid_or_tampered_numeric_records_fail(evidence, field, value):
    baseline, candidate, policy = evidence
    candidate["numeric_probes"][0][field] = value
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)


def test_missing_duplicate_nonobject_probes_fail(evidence):
    baseline, candidate, policy = evidence
    candidate["numeric_probes"].append(candidate["numeric_probes"][0])
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)
    candidate["numeric_probes"] = None
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)
    candidate["numeric_probes"] = [None]
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)
    with pytest.raises(HubError):
        compare_environments(baseline, [], policy)


def test_self_comparison_blocked_and_repeat_labeled(evidence):
    baseline, candidate, policy = evidence
    assert compare_environments(baseline, baseline, policy)["status"] == "blocked"
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "passed" and result["comparison_type"] == "same_environment_repeat"
    assert result["environment_changed"] is False


@pytest.mark.parametrize("optimized", [None, 1, True])
def test_optimization_state_must_be_observed_and_disabled(evidence, optimized):
    baseline, candidate, policy = evidence
    candidate["python_optimize"] = optimized
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "blocked" and any(
        "optimization" in value for value in result["blocked"]
    )


def test_inputs_pinned_in_policy_and_unknown_reference_blocked(evidence):
    baseline, candidate, policy = evidence
    policy["numeric_probes"][0]["inputs_sha256"] = "sha256:" + "f" * 64
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "blocked" and any(
        "inputs differ from policy" in x for x in result["blocked"]
    )
    for receipt in (baseline, candidate):
        receipt["numeric_probes"][0]["name"] = "unknown-probe"
    policy["numeric_probes"][0]["name"] = "unknown-probe"
    assert compare_environments(baseline, candidate, policy)["status"] == "blocked"


def test_common_mode_wrong_output_fails_reference(evidence):
    baseline, candidate, policy = evidence
    for receipt in (baseline, candidate):
        for probe in receipt["numeric_probes"]:
            probe.update(output=[[0.0]], output_bytes_sha256=pin(0.0))
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "failed" and all(not c["reference_passed"] for c in result["checks"])
    assert all(c["bitwise_match"] for c in result["checks"])


def test_mislabeled_dtype_and_huge_integer_cannot_pass(evidence):
    baseline, candidate, policy = evidence
    for value in (0.285, 10**400):
        candidate["numeric_probes"][1]["output"] = [[value]]
        with pytest.raises(HubError):
            compare_environments(baseline, candidate, policy)


@pytest.mark.parametrize(
    "inputs",
    [
        {"x": [[1]]},
        {"left": None, "right": [[1]]},
        {"left": [[True]], "right": [[1]]},
        {"left": [[1, 2], [1]], "right": [[1], [1]]},
        {"left": [[1, 2]], "right": [[1]]},
        {"left": [[1], [2]], "right": [[1]]},
    ],
)
def test_malformed_matrix_reference_cannot_be_accepted(evidence, inputs):
    baseline, candidate, policy = evidence
    for receipt in (baseline, candidate):
        receipt["numeric_probes"][0]["inputs"] = inputs
    policy["numeric_probes"][0]["inputs_sha256"] = digest(inputs)
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)


def test_reference_tolerance_and_pair_tolerance_are_independent(evidence):
    baseline, candidate, policy = evidence
    policy["numeric_probes"][0].update(reference_atol=1, reference_rtol=0, atol=0.25, rtol=0)
    candidate["numeric_probes"][0].update(output=[[11.25]], output_bytes_sha256=pin(11.25))
    assert compare_environments(baseline, candidate, policy)["status"] == "passed"
    assert compare_environments(candidate, baseline, policy)["status"] == "passed"
    candidate["numeric_probes"][0].update(output=[[11.5]], output_bytes_sha256=pin(11.5))
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "failed" and all(c["reference_passed"] for c in result["checks"])


def test_nonfinite_runtime_metadata_rejected(evidence):
    baseline, candidate, policy = evidence
    candidate["driver"] = {"version": float("nan")}
    with pytest.raises(HubError):
        compare_environments(baseline, candidate, policy)


@pytest.fixture
def bound_files(evidence, tmp_path):
    from prelude_hub.identity import bytes_digest

    baseline, candidate, policy = evidence
    journal = {
        "allocation_id": "42",
        "worker_sha256": baseline["worker_sha256"],
        "image": baseline["image"],
        "stages": [],
    }
    for name, receipt, step in [("baseline", baseline, "1"), ("candidate", candidate, "2")]:
        directory = tmp_path / name
        directory.mkdir()
        receipt["scheduler"] = {"SLURM_JOB_ID": "42", "SLURM_STEP_ID": step}
        raw = json.dumps(receipt).encode()
        (directory / "gpu-smoke.json").write_bytes(raw)
        execution = {
            "state": "completed",
            "exit_code": 0,
            "simulation": False,
            "scheduler": {"allocation_id": "42", "step": {"step_id": step}},
        }
        execution_raw = json.dumps(execution).encode()
        (directory / "execution.json").write_bytes(execution_raw)
        journal["stages"].append(
            {
                "name": name,
                "passed": True,
                "state": "completed",
                "execution_sha256": bytes_digest(execution_raw),
                "outputs": {"gpu-smoke.json": bytes_digest(raw)},
            }
        )
    (tmp_path / "qualification.json").write_text(json.dumps(journal))
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    return tmp_path, journal


def test_file_comparison_with_complete_partial_or_missing_controller_binding(bound_files):
    from prelude_hub.environment_qualification import compare_environment_files

    root, _ = bound_files
    args = (
        root / "baseline/gpu-smoke.json",
        root / "candidate/gpu-smoke.json",
        root / "policy.json",
    )
    assert compare_environment_files(*args)["controller_binding"] == "absent"
    assert (
        compare_environment_files(*args, baseline_journal=root / "qualification.json")[
            "controller_binding"
        ]
        == "partial"
    )
    result = compare_environment_files(
        *args,
        baseline_journal=root / "qualification.json",
        candidate_journal=root / "qualification.json",
    )
    assert result["controller_binding"] == "verified" and result["status"] == "passed"
    assert "controller receipt linkage" not in result["unverified"]


@pytest.mark.parametrize(
    "fault",
    [
        "missing_stage",
        "duplicate_stage",
        "receipt_digest",
        "execution_digest",
        "image",
        "worker",
        "job",
        "step",
        "failed",
        "simulation",
        "bad_execution",
        "bad_journal",
    ],
)
def test_journal_mismatch_cannot_establish_linkage(bound_files, fault):
    from prelude_hub.environment_qualification import compare_environment_files
    from prelude_hub.identity import bytes_digest

    root, journal = bound_files
    execution = json.loads((root / "baseline/execution.json").read_text())
    if fault == "missing_stage":
        journal["stages"] = []
    elif fault == "duplicate_stage":
        journal["stages"].append(journal["stages"][0])
    elif fault == "receipt_digest":
        journal["stages"][0]["outputs"]["gpu-smoke.json"] = "sha256:" + "f" * 64
    elif fault == "execution_digest":
        journal["stages"][0]["execution_sha256"] = "sha256:" + "f" * 64
    elif fault == "image":
        journal["image"]["bytes"] += 1
    elif fault == "worker":
        journal["worker_sha256"] = "sha256:" + "f" * 64
    elif fault == "job":
        journal["allocation_id"] = "wrong"
    elif fault == "step":
        execution["scheduler"]["step"]["step_id"] = "wrong"
    elif fault == "failed":
        execution["state"] = "failed"
    elif fault == "simulation":
        execution["simulation"] = True
    elif fault == "bad_execution":
        execution = {}
    else:
        journal = {}
    raw = json.dumps(execution).encode()
    (root / "baseline/execution.json").write_bytes(raw)
    if fault in {"step", "failed", "simulation", "bad_execution"}:
        journal["stages"][0]["execution_sha256"] = bytes_digest(raw)
    (root / "qualification.json").write_text(json.dumps(journal))
    with pytest.raises(HubError):
        compare_environment_files(
            root / "baseline/gpu-smoke.json",
            root / "candidate/gpu-smoke.json",
            root / "policy.json",
            baseline_journal=root / "qualification.json",
        )


def test_reading_malformed_or_oversized_evidence_is_bounded(tmp_path, monkeypatch):
    from prelude_hub import environment_qualification as env

    target = tmp_path / "bad.json"
    target.write_bytes(b"not json")
    with pytest.raises(HubError):
        env._read_json(target)
    monkeypatch.setattr(env, "MAX_EVIDENCE_BYTES", 1)
    with pytest.raises(HubError, match="16 MiB"):
        env._read_json(target)


def test_environment_cli_exit_codes_and_exclusive_output(bound_files):
    import subprocess
    import sys

    root, _ = bound_files
    script = Path(__file__).parents[1] / "qualification/environment/compare.py"
    args = [
        sys.executable,
        str(script),
        str(root / "baseline/gpu-smoke.json"),
        str(root / "candidate/gpu-smoke.json"),
        "--policy",
        str(root / "policy.json"),
        "--output",
        str(root / "comparison.json"),
    ]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 0 and "passed" in result.stdout
    before = (root / "comparison.json").read_bytes()
    assert subprocess.run(args, capture_output=True).returncode != 0
    assert (root / "comparison.json").read_bytes() == before
    args[3] = args[2]
    args[-1] = str(root / "blocked.json")
    assert subprocess.run(args, capture_output=True).returncode == 1


def test_retained_lumi_numeric_probe_matches_shipped_reference_policy():
    root = Path(__file__).parents[1] / "qualification/environment"
    baseline = json.loads((root / "fixtures/lumi-smoke.json").read_text())
    policy = json.loads((root / "smoke-policy.json").read_text())
    assert compare_environments(baseline, baseline, policy)["status"] == "blocked"
    # This is a synthetic unit-test duplicate of the real retained output,
    # never an additional measured environment or scheduler receipt.
    candidate = deepcopy(baseline)
    candidate["fixture_repeat"] = True
    candidate["scheduler"]["SLURM_STEP_ID"] = "simulated-unit-test-repeat"
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "passed" and all(c["reference_passed"] for c in result["checks"])


def test_same_scheduler_step_cannot_be_relabelled_as_repeat(evidence):
    baseline, candidate, policy = evidence
    for receipt in (baseline, candidate):
        receipt["scheduler"] = {"SLURM_JOB_ID": "42", "SLURM_STEP_ID": "1"}
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "blocked" and any(
        "same scheduler step" in reason for reason in result["blocked"]
    )


@pytest.mark.parametrize(
    "field,expected",
    [("device", "same_stack_different_hardware"), ("visibility", "same_stack_different_placement")],
)
def test_placement_changes_do_not_claim_a_second_software_stack(evidence, field, expected):
    baseline, candidate, policy = evidence
    candidate[field] = {"changed": "fixture"}
    result = compare_environments(baseline, candidate, policy)
    assert result["status"] == "passed" and result["comparison_type"] == expected
    assert result["environment_changed"] is (field == "device")
    assert result["worker_sha256"] == baseline["worker_sha256"]
    assert result["determinism"] == baseline["determinism"]


def test_duplicate_json_keys_are_rejected(tmp_path):
    from prelude_hub.environment_qualification import _read_json

    path = tmp_path / "duplicate.json"
    path.write_text('{"a":1,"a":2}')
    with pytest.raises(HubError, match="duplicate keys"):
        _read_json(path)


@pytest.mark.parametrize("part", ["scheduler", "outputs", "step"])
def test_malformed_nested_binding_fields_fail_structurally(bound_files, part):
    from prelude_hub.environment_qualification import _journal_binding
    from prelude_hub.identity import bytes_digest

    root, journal = bound_files
    path = root / "baseline/gpu-smoke.json"
    raw = path.read_bytes()
    receipt = json.loads(raw)
    if part == "scheduler":
        receipt["scheduler"] = None
    elif part == "outputs":
        journal["stages"][0]["outputs"] = None
        (root / "qualification.json").write_text(json.dumps(journal))
    else:
        execution = json.loads((root / "baseline/execution.json").read_text())
        execution["scheduler"]["step"] = None
        (root / "baseline/execution.json").write_text(json.dumps(execution))
    with pytest.raises(HubError, match="Malformed nested"):
        _journal_binding(path, receipt, bytes_digest(raw), root / "qualification.json")
