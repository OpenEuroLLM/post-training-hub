"""Compare bounded runtime probes with an explicit, retained numerical policy.

Passing this comparison qualifies the named probes only. It cannot establish
training convergence, evaluation validity, or interchangeability of checkpoints.
"""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct

from .config import fields
from .errors import HubError
from .identity import bytes_digest, digest
from .store import _regular_descriptor

CONTRACT = "prelude.environment.numeric@1"
POLICY_FIELDS = {"schema_version", "kind", "scope", "required_packages", "numeric_probes"}
MAX_EVIDENCE_BYTES = 16 * 1024 * 1024


def _need(condition, message):
    if not condition:
        raise HubError("ENVIRONMENT_EVIDENCE", message)


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value)


def _number(value):
    # Probes use float32/bfloat16 arithmetic. This bound also avoids overflow
    # when malformed JSON supplies an arbitrarily large Python integer.
    return type(value) in (int, float) and -3.4028234663852886e38 <= value <= 3.4028234663852886e38


def _reference(inputs):
    _need(set(inputs) == {"left", "right"}, "Retain left and right matrix inputs.")
    left, right = inputs["left"], inputs["right"]
    for matrix in (left, right):
        _need(
            isinstance(matrix, list)
            and matrix
            and isinstance(matrix[0], list)
            and matrix[0]
            and all(
                isinstance(row, list)
                and len(row) == len(matrix[0])
                and all(_number(x) for x in row)
                for row in matrix
            ),
            "Probe inputs must be rectangular matrices of finite numbers.",
        )
    _need(len(left[0]) == len(right), "Matrix input dimensions are incompatible.")
    return [
        [
            math.fsum(x * y for x, y in zip(row, column, strict=True))
            for column in zip(*right, strict=True)
        ]
        for row in left
    ]


def _key(probe):
    _need(
        isinstance(probe, dict)
        and isinstance(probe.get("name"), str)
        and bool(probe["name"])
        and probe.get("dtype") in ("float32", "bfloat16"),
        "Each numeric probe needs a name and float32/bfloat16 arithmetic dtype.",
    )
    return probe["name"], probe["dtype"]


def _probes(receipt):
    values = receipt.get("numeric_probes")
    _need(isinstance(values, list), "Retain the numeric_probes list from the worker.")
    result = {}
    for probe in values:
        key = _key(probe)
        _need(key not in result, "Duplicate numeric probe name/dtype.")
        shape, output = probe.get("shape"), probe.get("output")
        _need(
            isinstance(shape, list)
            and len(shape) == 2
            and all(type(n) is int and n > 0 for n in shape),
            "Use a positive two-dimensional output shape.",
        )
        _need(
            isinstance(output, list)
            and len(output) == shape[0]
            and all(
                isinstance(row, list) and len(row) == shape[1] and all(_number(x) for x in row)
                for row in output
            ),
            "Probe output must contain finite numeric values matching its shape.",
        )
        _need(
            probe.get("output_encoding") == "float64-le",
            "Hash reported scalar values using explicit float64-le encoding.",
        )
        bits = [struct.unpack("<I", struct.pack("<f", value))[0] for row in output for value in row]
        _need(
            all(
                struct.unpack("<f", struct.pack("<I", bits_value))[0] == value
                and (key[1] == "float32" or bits_value & 0xFFFF == 0)
                for bits_value, value in zip(bits, (x for row in output for x in row), strict=True)
            ),
            "Output values are not representable in the declared arithmetic dtype.",
        )
        raw = b"".join(struct.pack("<d", value) for row in output for value in row)
        _need(
            probe.get("output_bytes_sha256") == "sha256:" + hashlib.sha256(raw).hexdigest(),
            "Numeric output bytes differ from the retained digest.",
        )
        _need(
            isinstance(probe.get("inputs"), dict) and bool(probe["inputs"]),
            "Retain explicit numeric probe inputs.",
        )
        result[key] = probe
    return result


def compare_environments(baseline: dict, candidate: dict, policy: dict) -> dict:
    """Return a new comparison; runtime differences remain visible even on pass."""
    fields(policy, POLICY_FIELDS, POLICY_FIELDS, "environment comparison policy")
    _need(
        type(policy["schema_version"]) is int
        and policy["schema_version"] == 2
        and policy["kind"] == "environment_comparison_policy"
        and policy["scope"] == "synthetic_execution_smoke",
        "Use version 2 synthetic_execution_smoke policy; training parity is a separate qualification.",
    )
    packages = policy["required_packages"]
    _need(
        isinstance(packages, list)
        and packages
        and all(isinstance(x, str) and x for x in packages)
        and len(packages) == len(set(packages)),
        "List unique required runtime package names.",
    )
    _need(
        isinstance(policy["numeric_probes"], list) and policy["numeric_probes"],
        "Declare a numerical tolerance for each required probe.",
    )
    limits = {}
    for entry in policy["numeric_probes"]:
        fields(
            entry,
            {"name", "dtype", "atol", "rtol", "reference_atol", "reference_rtol", "inputs_sha256"},
            {"name", "dtype", "atol", "rtol", "reference_atol", "reference_rtol", "inputs_sha256"},
            "numeric policy",
        )
        key = _key(entry)
        _need(
            key not in limits
            and all(
                _number(entry[k]) and entry[k] >= 0
                for k in ("atol", "rtol", "reference_atol", "reference_rtol")
            )
            and _hash(entry["inputs_sha256"]),
            "Use unique probes and finite nonnegative atol/rtol tolerances.",
        )
        limits[key] = entry
    # Digest the full producer records: uninspected fields are retained, not
    # normalized away. canonical JSON also rejects NaN in runtime metadata.
    baseline_id, candidate_id, policy_id = digest(baseline), digest(candidate), digest(policy)
    blocked = []
    if baseline_id == candidate_id:
        blocked.append("identical receipts cannot establish repeatability or environment parity")
    for label, receipt in (("baseline", baseline), ("candidate", candidate)):
        _need(isinstance(receipt, dict), "Supply worker receipt objects.")
        if not (
            type(receipt.get("schema_version")) is int
            and receipt["schema_version"] == 1
            and receipt.get("scope") == policy["scope"]
            and receipt.get("real_gpu_execution") is True
            and receipt.get("numeric_probe_contract") == CONTRACT
        ):
            blocked.append(label + ": missing compatible real GPU probe contract")
        image = receipt.get("image")
        if not (
            isinstance(image, dict)
            and _hash(image.get("sha256"))
            and type(image.get("bytes")) is int
            and image["bytes"] > 0
        ):
            blocked.append(label + ": missing immutable container identity")
        if not _hash(receipt.get("worker_sha256")):
            blocked.append(label + ": missing probe source identity")
        runtime = receipt.get("packages")
        if not (
            isinstance(runtime, dict)
            and all(isinstance(runtime.get(p), str) and runtime[p] for p in packages)
        ):
            blocked.append(label + ": missing required package inventory")
        if not isinstance(receipt.get("determinism"), dict) or not receipt["determinism"]:
            blocked.append(label + ": missing effective determinism settings")
        if type(receipt.get("python_optimize")) is not int or receipt["python_optimize"] != 0:
            blocked.append(label + ": Python optimization state missing or enabled")
    for field in ("worker_sha256", "numeric_probe_contract", "determinism"):
        if digest(baseline.get(field)) != digest(candidate.get(field)):
            blocked.append(field + ": probe identity/settings changed")
    left_scheduler, right_scheduler = baseline.get("scheduler"), candidate.get("scheduler")
    if isinstance(left_scheduler, dict) and isinstance(right_scheduler, dict):
        step = tuple(left_scheduler.get(k) for k in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
        if all(isinstance(value, str) and value for value in step) and step == tuple(
            right_scheduler.get(k) for k in ("SLURM_JOB_ID", "SLURM_STEP_ID")
        ):
            blocked.append("same scheduler step cannot establish an independent repeat")
    left, right = _probes(baseline), _probes(candidate)
    if set(left) != set(limits) or set(right) != set(limits):
        blocked.append("probe population differs from the explicit comparison policy")
    checks = []
    for key in sorted(set(left) & set(right) & set(limits)):
        a, b, bound = left[key], right[key], limits[key]
        if digest(a["inputs"]) != digest(b["inputs"]) or a["shape"] != b["shape"]:
            blocked.append("/".join(key) + ": scientific probe inputs or shape changed")
            continue
        if key[0] != "fixed-matmul-v1" or digest(a["inputs"]) != bound["inputs_sha256"]:
            blocked.append("/".join(key) + ": unknown reference probe or inputs differ from policy")
            continue
        reference = _reference(a["inputs"])
        _need(
            [len(reference), len(reference[0])] == a["shape"],
            "Reference and reported matrix shapes differ.",
        )
        pairs = list(
            zip(
                (x for row in a["output"] for x in row),
                (x for row in b["output"] for x in row),
                strict=True,
            )
        )
        errors = [abs(x - y) for x, y in pairs]
        reference_values = [x for row in reference for x in row]
        reference_passed = all(
            abs(value - expected)
            <= bound["reference_atol"] + bound["reference_rtol"] * abs(expected)
            for pair, expected in zip(pairs, reference_values, strict=True)
            for value in pair
        )
        checks.append(
            {
                "name": key[0],
                "dtype": key[1],
                "atol": bound["atol"],
                "rtol": bound["rtol"],
                "max_absolute_error": max(errors),
                "exact_numeric_match": all(x == y for x, y in pairs),
                "bitwise_match": a["output_bytes_sha256"] == b["output_bytes_sha256"],
                "reference_passed": reference_passed,
                "passed": reference_passed
                and all(
                    error <= bound["atol"] + bound["rtol"] * max(abs(x), abs(y))
                    for error, (x, y) in zip(errors, pairs, strict=True)
                ),
            }
        )
    status = "blocked" if blocked else ("passed" if all(c["passed"] for c in checks) else "failed")
    differences = {
        k: {"baseline": baseline.get(k), "candidate": candidate.get(k)}
        for k in (
            "image",
            "packages",
            "python",
            "hip",
            "device",
            "visibility",
            "blas_library",
            "driver_version",
            "rocm_environment",
            "cpu_affinity_count",
        )
        if baseline.get(k) != candidate.get(k)
    }
    stack_changed = any(
        k in differences
        for k in (
            "image",
            "packages",
            "python",
            "hip",
            "blas_library",
            "driver_version",
            "rocm_environment",
        )
    )
    hardware_changed = "device" in differences
    comparison_type = (
        "different_software_stacks"
        if stack_changed
        else "same_stack_different_hardware"
        if hardware_changed
        else "same_stack_different_placement"
        if differences
        else "same_environment_repeat"
    )
    body = {
        "schema_version": 1,
        "kind": "environment_comparison",
        "scope": policy["scope"],
        "baseline_id": baseline_id,
        "candidate_id": candidate_id,
        "policy_id": policy_id,
        "policy": deepcopy(policy),
        "status": status,
        "blocked": blocked,
        "checks": checks,
        "runtime_differences": differences,
        "environment_changed": stack_changed or hardware_changed,
        "comparison_type": comparison_type,
        "worker_sha256": baseline.get("worker_sha256"),
        "determinism": deepcopy(baseline.get("determinism")),
        "comparator_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "controller_binding": "absent",
        "unverified": [
            "producer authenticity",
            "controller receipt linkage",
            "full model/training/evaluation parity",
        ],
        "training_parity_qualified": False,
        "release_eligible": False,
        "claim": "Only the named synthetic probes are compared. Runtime provenance is recorded, not authenticated; no model-quality, full-training or evaluation-equivalence claim.",
    }
    return {**body, "comparison_id": digest(body)}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, "JSON evidence must not contain duplicate keys.")
        result[key] = value
    return result


def _read_json(path):
    with _regular_descriptor(Path(path)) as descriptor:
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read(MAX_EVIDENCE_BYTES + 1)
    _need(len(raw) <= MAX_EVIDENCE_BYTES, "Environment evidence exceeds the 16 MiB limit.")
    try:
        value = json.loads(raw, object_pairs_hook=_unique_pairs)
    except (UnicodeDecodeError, ValueError) as exc:
        raise HubError("ENVIRONMENT_EVIDENCE", "Expected complete UTF-8 JSON evidence.") from exc
    return value, bytes_digest(raw)


def _journal_binding(path, receipt, raw_digest, journal_path):
    journal, journal_digest = _read_json(journal_path)
    _need(
        isinstance(journal, dict) and isinstance(journal.get("stages"), list),
        "Invalid controller journal.",
    )
    entries = [
        entry
        for entry in journal["stages"]
        if isinstance(entry, dict) and entry.get("name") == Path(path).parent.name
    ]
    _need(
        len(entries) == 1
        and Path(path).resolve().parent.parent == Path(journal_path).resolve().parent,
        "The worker receipt must belong to exactly one stage in this controller journal.",
    )
    entry = entries[0]
    execution, execution_digest = _read_json(Path(path).parent / "execution.json")
    _need(
        isinstance(execution, dict) and isinstance(execution.get("scheduler"), dict),
        "Missing execution scheduler evidence.",
    )
    scheduler = execution["scheduler"]
    worker_scheduler = receipt.get("scheduler", {})
    _need(
        isinstance(worker_scheduler, dict)
        and isinstance(entry.get("outputs"), dict)
        and isinstance(scheduler.get("step"), dict),
        "Malformed nested scheduler/output evidence.",
    )
    _need(
        entry.get("passed") is True
        and entry.get("state") == "completed"
        and entry.get("outputs", {}).get(Path(path).name) == raw_digest
        and entry.get("execution_sha256") == execution_digest
        and journal.get("worker_sha256") == receipt.get("worker_sha256")
        and journal.get("image") == receipt.get("image")
        and execution.get("state") == "completed"
        and execution.get("exit_code") == 0
        and execution.get("simulation") is False
        and worker_scheduler.get("SLURM_JOB_ID") is not None
        and worker_scheduler["SLURM_JOB_ID"]
        == journal.get("allocation_id")
        == scheduler.get("allocation_id")
        and worker_scheduler.get("SLURM_STEP_ID") is not None
        and worker_scheduler["SLURM_STEP_ID"] == scheduler.get("step", {}).get("step_id"),
        "Worker bytes, image, source or scheduler evidence differs from the controller binding.",
    )
    return {
        "journal_sha256": journal_digest,
        "execution_sha256": execution_digest,
        "receipt_sha256": raw_digest,
        "source_commit": journal.get("source_commit"),
        "site_sha256": journal.get("site_sha256"),
    }


def compare_environment_files(
    baseline, candidate, policy, *, baseline_journal=None, candidate_journal=None
):
    """Bind on-disk receipts to optional controller journals before comparison."""
    left, left_digest = _read_json(baseline)
    right, right_digest = _read_json(candidate)
    rules, policy_raw_digest = _read_json(policy)
    result = compare_environments(left, right, rules)
    bindings = {}
    for name, path, receipt, raw_digest, journal in (
        ("baseline", baseline, left, left_digest, baseline_journal),
        ("candidate", candidate, right, right_digest, candidate_journal),
    ):
        if journal is not None:
            bindings[name] = _journal_binding(path, receipt, raw_digest, journal)
    result.pop("comparison_id")
    result["controller_bindings"] = bindings
    result["policy_file_sha256"] = policy_raw_digest
    result["controller_binding"] = (
        "verified" if len(bindings) == 2 else "partial" if bindings else "absent"
    )
    if len(bindings) == 2:
        result["unverified"].remove("controller receipt linkage")
    result["comparison_id"] = digest(result)
    return result
