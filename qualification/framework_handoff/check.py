"""Check scoped native framework observations against a frozen handoff request."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


class ContractError(ValueError):
    """The evidence is malformed, rather than evidence of equivalence."""


def need(condition, message):
    if not condition:
        raise ContractError(message)


def digest(value):
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    )


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"sha256:[a-f0-9]{64}", value) is not None


def fields(value, expected, where):
    need(
        isinstance(value, dict) and set(value) == set(expected),
        f"{where}: require {sorted(expected)}",
    )


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


IDENTITY = (
    "checkpoint",
    "runtime",
    "producer_revision",
    "capture_code",
    "anchor_kind",
    "origin_record",
)
SEMANTICS = (
    "architecture",
    "vocab_size",
    "rope",
    "norm_eps",
    "precision",
    "tie_embeddings",
    "attention",
)
BATCH = (
    "token_ids",
    "target_ids",
    "position_ids",
    "loss_mask",
    "attention_allowed",
    "loss_denominator",
)
METRICS = ("target_logprobs", "loss", "gradients")


def identity(value):
    fields(value, IDENTITY, "identity")
    need(
        all(sha(value[k]) for k in ("checkpoint", "runtime", "capture_code")),
        "identity: content pins required",
    )
    need(
        isinstance(value["producer_revision"], str)
        and re.fullmatch(r"[a-f0-9]{40}", value["producer_revision"]),
        "identity: immutable producer revision required",
    )
    need(
        value["anchor_kind"] in ("historical_pretraining", "current_checkpoint_control", "unknown"),
        "identity: unsupported ancestry",
    )
    need(
        value["origin_record"] is None or sha(value["origin_record"]),
        "identity: invalid origin record",
    )


def tensors(value):
    need(isinstance(value, dict) and value, "tensors: full logical inventory required")
    for name, item in value.items():
        need(isinstance(name, str) and name, "tensors: logical name required")
        fields(item, ("shape", "dtype", "sha256"), "tensor")
        need(
            isinstance(item["shape"], list)
            and all(type(x) is int and x >= 0 for x in item["shape"]),
            "tensor: invalid shape",
        )
        need(
            isinstance(item["dtype"], str) and bool(item["dtype"]) and sha(item["sha256"]),
            "tensor: dtype and byte hash required",
        )


def known(value):
    if isinstance(value, dict):
        return bool(value) and all(known(item) for item in value.values())
    if isinstance(value, list):
        return bool(value) and all(known(item) for item in value)
    return (
        type(value) is bool
        or number(value)
        or (
            isinstance(value, str)
            and bool(value.strip())
            and value.strip().casefold()
            not in (
                "unknown",
                "unobserved",
                "not_observed",
                "not_assessed",
                "unsupported",
                "unavailable",
                "n/a",
            )
        )
    )


def semantics(value):
    fields(value, SEMANTICS, "semantics")
    need(
        type(value["vocab_size"]) is int
        and value["vocab_size"] > 0
        and type(value["tie_embeddings"]) is bool,
        "semantics: vocabulary/tying invalid",
    )
    need(
        all(
            isinstance(value[k], dict) and value[k]
            for k in ("rope", "norm_eps", "precision", "attention")
        ),
        "semantics: observed conventions required",
    )
    need(
        isinstance(value["architecture"], str) and value["architecture"],
        "semantics: architecture required",
    )
    need(
        all(number(eps) and eps > 0 for eps in value["norm_eps"].values()),
        "semantics: actual module epsilons required",
    )
    need(known(value), "semantics: unknown/empty conventions cannot qualify")


def batch(value):
    fields(value, BATCH, "batch")
    ids = value["token_ids"]
    need(isinstance(ids, list) and ids, "batch: actual token IDs required")
    size = len(ids)
    for key in ("token_ids", "target_ids", "position_ids"):
        need(
            isinstance(value[key], list)
            and len(value[key]) == size
            and all(type(x) is int and x >= 0 for x in value[key]),
            f"batch: invalid {key}",
        )
    mask = value["loss_mask"]
    need(
        isinstance(mask, list) and len(mask) == size and all(type(x) is bool for x in mask),
        "batch: explicit boolean loss mask required",
    )
    attention = value["attention_allowed"]
    need(
        isinstance(attention, list)
        and len(attention) == size
        and all(
            isinstance(row, list) and len(row) == size and all(type(x) is bool for x in row)
            for row in attention
        ),
        "batch: explicit actual attention matrix required",
    )
    need(
        number(value["loss_denominator"]) and value["loss_denominator"] > 0,
        "batch: observed loss denominator required",
    )


def coordinates(value):
    need(
        isinstance(value, list)
        and value
        and all(isinstance(x, str) and x for x in value)
        and len(set(value)) == len(value),
        "numerics: unique logical coordinates required",
    )


def validate_request(request):
    fields(
        request,
        (
            "schema_version",
            "kind",
            "scope",
            "comparison_basis",
            "execution_scopes",
            "source",
            "destination",
            "conversion",
            "conversion_transform",
            "tensors",
            "semantics",
            "cases",
            "numerics",
            "rationale",
        ),
        "request",
    )
    need(
        type(request["schema_version"]) is int
        and request["schema_version"] == 1
        and request["kind"] == "framework_handoff_request",
        "request: unsupported version/kind",
    )
    need(
        request["scope"] in ("historical_pretraining", "current_checkpoint_control"),
        "request: unsupported scope",
    )
    fields(request["execution_scopes"], ("source", "destination"), "request.execution_scopes")
    for role in ("source", "destination"):
        identity(request[role])
        need(
            request["execution_scopes"][role] in ("native_training", "native_model_diagnostic"),
            "request: pin each native execution boundary",
        )
    need(
        request["comparison_basis"] == "controlled_forward_and_backward_probe",
        "request: compare a controlled probe, not different stages' training policies",
    )
    need(
        sha(request["conversion"]), "request: pin conversion code/config/source-destination receipt"
    )
    tensors(request["tensors"])
    semantics(request["semantics"])
    transform = request["conversion_transform"]
    if transform is not None:
        fields(
            transform,
            ("kind", "receipt", "affected_tensors", "description"),
            "conversion_transform",
        )
        need(
            transform["kind"] == "vocabulary_row_selection"
            and sha(transform["receipt"])
            and isinstance(transform["description"], str)
            and transform["description"].strip(),
            "conversion_transform: describe and pin the explicit vocabulary mapping",
        )
        coordinates(transform["affected_tensors"])
        need(
            set(transform["affected_tensors"]) <= request["tensors"].keys(),
            "conversion_transform: name source logical tensors",
        )
    need(
        isinstance(request["cases"], dict)
        and request["cases"]
        and all(isinstance(k, str) and k for k in request["cases"]),
        "request: named cases required",
    )
    for value in request["cases"].values():
        batch(value)
    fields(request["numerics"], METRICS, "request.numerics")
    for spec in request["numerics"].values():
        fields(spec, ("coordinates", "atol", "rtol"), "numerical spec")
        coordinates(spec["coordinates"])
        observed_cases = {
            max(
                (case for case in request["cases"] if coordinate.startswith(case + "/")),
                key=len,
                default=None,
            )
            for coordinate in spec["coordinates"]
        }
        need(
            observed_cases == set(request["cases"]),
            "numerics: every case needs named coverage in each metric",
        )
        need(
            all(number(spec[k]) and spec[k] >= 0 for k in ("atol", "rtol")),
            "numerics: finite nonnegative tolerances required",
        )
    need(
        isinstance(request["rationale"], str) and request["rationale"].strip(),
        "request: tolerance rationale required",
    )


def validate_capture(capture, role):
    fields(
        capture,
        (
            "schema_version",
            "kind",
            "role",
            "request",
            "capture_id",
            "simulation",
            "identity",
            "conversion",
            "loaded_checkpoint",
            "final_checkpoint",
            "updates_during_probe",
            "tensors",
            "semantics",
            "cases",
            "numerics",
            "gradient_scope",
            "execution_scope",
        ),
        role,
    )
    need(
        type(capture["schema_version"]) is int
        and capture["schema_version"] == 1
        and capture["kind"] == "framework_handoff_capture"
        and capture["role"] == role,
        "capture: unsupported version/kind/role",
    )
    need(
        sha(capture["request"])
        and sha(capture["conversion"])
        and isinstance(capture["capture_id"], str)
        and capture["capture_id"],
        "capture: request/conversion and independent capture identity required",
    )
    need(type(capture["simulation"]) is bool, "capture: simulation must be explicit")
    identity(capture["identity"])
    need(
        all(sha(capture[k]) for k in ("loaded_checkpoint", "final_checkpoint"))
        and type(capture["updates_during_probe"]) is int
        and capture["updates_during_probe"] >= 0,
        "capture: loaded/final weights and step required",
    )
    need(
        capture["execution_scope"] in ("native_training", "native_model_diagnostic"),
        "capture: declare executed boundary",
    )
    need(
        capture["gradient_scope"] in (None, "full_logical_pre_clip_unscaled"),
        "capture: local/sharded/scaled gradients cannot establish logical gradient agreement",
    )
    for key, validator in (("tensors", tensors), ("semantics", semantics)):
        if capture[key] is not None:
            validator(capture[key])
    if capture["cases"] is not None:
        need(isinstance(capture["cases"], dict), "capture: named cases required")
        for value in capture["cases"].values():
            batch(value)
    if capture["numerics"] is not None:
        fields(capture["numerics"], METRICS, "capture.numerics")
        for value in capture["numerics"].values():
            fields(value, ("coordinates", "values"), "captured metric")
            coordinates(value["coordinates"])
            need(
                isinstance(value["values"], list)
                and len(value["values"]) == len(value["coordinates"])
                and all(number(x) for x in value["values"]),
                "numerics: missing/nonfinite values",
            )


def compare(request, source, destination):
    """A passed report qualifies only named coordinates and captured execution scopes."""
    validate_request(request)
    report = {
        "schema_version": 1,
        "kind": "framework_handoff_report",
        "request": digest(request),
        "scope": request["scope"],
        "comparison_basis": request["comparison_basis"],
        "training_policy_alignment": "not_assessed",
        "simulation": False,
        "findings": [],
        "metrics": {},
        "capture_hashes": {},
        "execution_scopes": {},
        "tolerance_preregistration": "not_verified",
    }

    def finding(status, field, expected, observed):
        report["findings"].append(
            {"status": status, "field": field, "expected": expected, "observed": observed}
        )

    def exact(field, expected, observed, status="failed"):
        if digest(expected) != digest(observed):
            finding(status, field, expected, observed)

    transform = request["conversion_transform"]
    if transform is not None:
        finding(
            "changed",
            "conversion_transform",
            "identity logical transformation",
            {**transform, "mapping_and_numerical_effect": "not_qualified"},
        )

    for role, capture in (("source", source), ("destination", destination)):
        if capture is None:
            finding("incomplete", role, "native capture", None)
            continue
        validate_capture(capture, role)
        report["capture_hashes"][role] = digest(capture)
        report["execution_scopes"][role] = capture["execution_scope"]
        exact(
            role + ".execution_scope",
            request["execution_scopes"][role],
            capture["execution_scope"],
            "changed",
        )
        report["simulation"] |= capture["simulation"]
        if capture["simulation"]:
            finding("incomplete", role + ".simulation", False, True)
        exact(role + ".request", report["request"], capture["request"], "changed")
        exact(role + ".identity", request[role], capture["identity"], "changed")
        exact(role + ".conversion", request["conversion"], capture["conversion"], "changed")
        for key in ("loaded_checkpoint", "final_checkpoint"):
            exact(role + "." + key, request[role]["checkpoint"], capture[key])
        exact(role + ".updates_during_probe", 0, capture["updates_during_probe"])
        for key in ("tensors", "semantics", "cases"):
            if capture[key] is None:
                finding("incomplete", role + "." + key, "observed", None)
            else:
                expected, observed = request[key], capture[key]
                for name in sorted(expected.keys() | observed.keys()):
                    declared_change = (
                        role == "destination"
                        and transform is not None
                        and (
                            (key == "tensors" and name in transform["affected_tensors"])
                            or (key == "semantics" and name == "vocab_size")
                        )
                    )
                    exact(
                        f"{role}.{key}.{name}",
                        expected.get(name),
                        observed.get(name),
                        "changed" if declared_change else "failed",
                    )
        if capture["numerics"] is None or capture["gradient_scope"] is None:
            finding(
                "incomplete",
                role + ".numerics",
                "forward/loss/logical gradients",
                capture["gradient_scope"],
            )
        if role == "source" and request["scope"] == "historical_pretraining":
            if (
                capture["identity"]["anchor_kind"] != "historical_pretraining"
                or capture["identity"]["origin_record"] is None
            ):
                finding(
                    "incomplete",
                    "historical_source",
                    "original pretraining checkpoint/runtime evidence",
                    capture["identity"],
                )
    if source is not None and destination is not None:
        exact("independent_capture", False, source["capture_id"] == destination["capture_id"])
        if source["numerics"] is not None and destination["numerics"] is not None:
            for name, spec in request["numerics"].items():
                left, right = source["numerics"][name], destination["numerics"][name]

                def changed_coordinate(coordinate):
                    if transform is None:
                        return False
                    if name != "gradients":
                        return True
                    return any(
                        coordinate.startswith(f"{case}/{tensor}[")
                        for case in request["cases"]
                        for tensor in transform["affected_tensors"]
                    )

                expected_coordinates = set(spec["coordinates"])
                values = {}
                for role, value in (("source", left), ("destination", right)):
                    actual_coordinates = set(value["coordinates"])
                    for coordinate in sorted(expected_coordinates ^ actual_coordinates):
                        finding(
                            "changed" if changed_coordinate(coordinate) else "failed",
                            f"{role}.{name}.coordinate",
                            coordinate,
                            coordinate in actual_coordinates,
                        )
                    values[role] = dict(zip(value["coordinates"], value["values"], strict=True))
                common = sorted(
                    expected_coordinates & values["source"].keys() & values["destination"].keys()
                )
                differences, bad, changed = [], [], []
                for coordinate in common:
                    original = values["source"][coordinate]
                    delta = abs(original - values["destination"][coordinate])
                    limit = spec["atol"] + spec["rtol"] * abs(original)
                    need(number(limit), "numerics: effective tolerance overflow")
                    differences.append(delta if number(delta) else None)
                    if not number(delta) or delta > limit:
                        (changed if changed_coordinate(coordinate) else bad).append(coordinate)
                report["metrics"][name] = {
                    "count": len(common),
                    "requested_count": len(expected_coordinates),
                    "max_abs_delta": max(differences)
                    if differences and None not in differences
                    else None,
                    "failed_coordinates": bad,
                    "changed_coordinates": changed,
                }
                for status, coordinates_failed in (("failed", bad), ("changed", changed)):
                    if coordinates_failed:
                        finding(status, "numerics." + name, spec, coordinates_failed)
    statuses = {row["status"] for row in report["findings"]}
    report["status"] = next(
        (status for status in ("failed", "changed", "incomplete") if status in statuses), "passed"
    )
    report["statuses"] = sorted(statuses)
    report["qualified"] = report["status"] == "passed"
    return report


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        values = [
            json.loads(path.read_text(), object_pairs_hook=unique_json_object)
            if path is not None
            else None
            for path in (args.request, args.source, args.destination)
        ]
        report = compare(*values)
        rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with args.output.open("x") as stream:
            stream.write(rendered)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"framework handoff: {error}\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "qualified": report["qualified"],
                "scope": report["scope"],
                "simulation": report["simulation"],
                "execution_scopes": report["execution_scopes"],
                "issues": [
                    {"status": finding["status"], "field": finding["field"]}
                    for finding in report["findings"]
                ],
                "output": str(args.output),
            }
        )
    )
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
