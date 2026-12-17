"""Compare bounded runtime probes with an explicit, retained numerical policy.

Passing this comparison qualifies the named probes only. It cannot establish
training convergence, evaluation validity, or interchangeability of checkpoints.
"""

from copy import deepcopy
import hashlib
import math
import re
import struct

from .config import fields
from .errors import HubError
from .identity import digest

CONTRACT = "prelude.environment.numeric@1"
POLICY_FIELDS = {"schema_version", "kind", "scope", "required_packages", "numeric_probes"}


def _need(condition, message):
    if not condition:
        raise HubError("ENVIRONMENT_EVIDENCE", message)


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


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
        and policy["schema_version"] == 1
        and policy["kind"] == "environment_comparison_policy"
        and policy["scope"] == "synthetic_execution_smoke",
        "Use version 1 synthetic_execution_smoke policy; training parity is a separate qualification.",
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
            {"name", "dtype", "atol", "rtol"},
            {"name", "dtype", "atol", "rtol"},
            "numeric policy",
        )
        key = _key(entry)
        _need(
            key not in limits
            and all(_number(entry[k]) and entry[k] >= 0 for k in ("atol", "rtol")),
            "Use unique probes and finite nonnegative atol/rtol tolerances.",
        )
        limits[key] = entry
    # Digest the full producer records: uninspected fields are retained, not
    # normalized away. canonical JSON also rejects NaN in runtime metadata.
    baseline_id, candidate_id, policy_id = digest(baseline), digest(candidate), digest(policy)
    blocked = []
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
    for field in ("worker_sha256", "numeric_probe_contract", "determinism"):
        if baseline.get(field) != candidate.get(field):
            blocked.append(field + ": probe identity/settings changed")
    left, right = _probes(baseline), _probes(candidate)
    if set(left) != set(limits) or set(right) != set(limits):
        blocked.append("probe population differs from the explicit comparison policy")
    checks = []
    for key in sorted(set(left) & set(right) & set(limits)):
        a, b, bound = left[key], right[key], limits[key]
        if a["inputs"] != b["inputs"] or a["shape"] != b["shape"]:
            blocked.append("/".join(key) + ": scientific probe inputs or shape changed")
            continue
        pairs = list(
            zip(
                (x for row in a["output"] for x in row),
                (x for row in b["output"] for x in row),
                strict=True,
            )
        )
        errors = [abs(x - y) for x, y in pairs]
        checks.append(
            {
                "name": key[0],
                "dtype": key[1],
                "atol": bound["atol"],
                "rtol": bound["rtol"],
                "max_absolute_error": max(errors),
                "exact_numeric_match": all(x == y for x, y in pairs),
                "passed": all(
                    error <= bound["atol"] + bound["rtol"] * abs(x)
                    for error, (x, y) in zip(errors, pairs, strict=True)
                ),
            }
        )
    status = "blocked" if blocked else ("passed" if all(c["passed"] for c in checks) else "failed")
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
        "runtime_differences": {
            k: {"baseline": baseline.get(k), "candidate": candidate.get(k)}
            for k in ("image", "packages", "python", "hip", "device", "visibility")
            if baseline.get(k) != candidate.get(k)
        },
        "training_parity_qualified": False,
        "release_eligible": False,
        "claim": "Only the named synthetic probes are compared. Runtime provenance is recorded, not authenticated; no model-quality, full-training or evaluation-equivalence claim.",
    }
    return {**body, "comparison_id": digest(body)}
