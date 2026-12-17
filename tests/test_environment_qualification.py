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
    return receipt, deepcopy(receipt), policy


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
    probe["output"] = [[11.0 + delta]]
    probe["output_bytes_sha256"] = pin(11.0 + delta)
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
        ("schema_version", 2),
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
