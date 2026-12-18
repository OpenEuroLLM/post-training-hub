"""CPU fault campaign: malformed, incomplete, changed and failed are not success."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import pytest

from qualification.framework_handoff import check


def fixture(simulation=True):
    h = check.digest
    identities = {
        role: {
            "checkpoint": h(role + " checkpoint"),
            "runtime": h(role + " runtime"),
            "producer_revision": ("a" if role == "source" else "b") * 40,
            "capture_code": h(role + " observer"),
            "anchor_kind": "historical_pretraining",
            "origin_record": h("retained pretraining origin"),
        }
        for role in ("source", "destination")
    }
    batch = {
        "token_ids": [1, 2],
        "target_ids": [2, 3],
        "position_ids": [0, 1],
        "loss_mask": [False, True],
        "attention_allowed": [[True, False], [True, True]],
        "loss_denominator": 1,
    }
    request = {
        "schema_version": 1,
        "kind": "framework_handoff_request",
        "scope": "historical_pretraining",
        "comparison_basis": "controlled_forward_and_backward_probe",
        "execution_scopes": {role: "native_model_diagnostic" for role in ("source", "destination")},
        "conversion_transform": None,
        **identities,
        "conversion": h("source destination conversion receipt"),
        "tensors": {
            "embedding.weight": {
                "shape": [4, 2],
                "dtype": "torch.bfloat16",
                "sha256": h("weight bytes"),
            },
            "norm.weight": {"shape": [2], "dtype": "torch.bfloat16", "sha256": h("norm bytes")},
        },
        "semantics": {
            "architecture": "synthetic",
            "vocab_size": 4,
            "rope": {"theta": 20000000, "interleaved": False},
            "norm_eps": {"norm": 1e-5},
            "precision": {"weights": "bfloat16", "norm_accum": "float32"},
            "tie_embeddings": False,
            "attention": {"causal": True, "window": "full"},
        },
        "cases": {"single": batch},
        "numerics": {
            key: {"coordinates": [coord], "atol": 0.01, "rtol": 0.001}
            for key, coord in (
                ("target_logprobs", "single/output[1]"),
                ("loss", "single/native_loss"),
                ("gradients", "single/norm.weight[0]"),
            )
        },
        "rationale": "Synthetic fault-test limits; no production numerical tolerance recommendation.",
    }
    captures = []
    for role in ("source", "destination"):
        captures.append(
            {
                "schema_version": 1,
                "kind": "framework_handoff_capture",
                "role": role,
                "request": h(request),
                "capture_id": role + "-independent-capture",
                "simulation": simulation,
                "identity": deepcopy(identities[role]),
                "conversion": request["conversion"],
                "loaded_checkpoint": identities[role]["checkpoint"],
                "final_checkpoint": identities[role]["checkpoint"],
                "updates_during_probe": 0,
                "tensors": deepcopy(request["tensors"]),
                "semantics": deepcopy(request["semantics"]),
                "cases": deepcopy(request["cases"]),
                "gradient_scope": "full_logical_pre_clip_unscaled",
                "execution_scope": "native_model_diagnostic",
                "numerics": {
                    key: {"coordinates": spec["coordinates"].copy(), "values": [value]}
                    for (key, spec), value in zip(
                        request["numerics"].items(), [-0.5, 0.5, 0.1], strict=True
                    )
                },
            }
        )
    return request, *captures


def test_simulations_never_qualify_and_scoped_real_records_can_pass():
    assert check.compare(*fixture())["status"] == "incomplete"
    result = check.compare(*fixture(False))
    assert result["status"] == "passed" and result["qualified"]
    assert result["metrics"]["gradients"]["max_abs_delta"] == 0
    assert result["tolerance_preregistration"] == "not_verified"
    assert set(result["execution_scopes"].values()) == {"native_model_diagnostic"}


def test_norm_epsilon_remains_failed_with_original_values():
    request, source, dest = fixture()
    dest["semantics"]["norm_eps"]["norm"] = 1e-6
    report = check.compare(request, source, dest)
    failure = next(
        row for row in report["findings"] if row["field"] == "destination.semantics.norm_eps"
    )
    assert failure["expected"] == {"norm": 1e-5} and failure["observed"] == {"norm": 1e-6}
    assert report["status"] == "failed"
    assert dest["semantics"]["norm_eps"]["norm"] == 1e-6


@pytest.mark.parametrize(
    "fault",
    [
        "tensor_missing",
        "tensor_extra",
        "shape",
        "dtype",
        "weight",
        "vocab",
        "rope",
        "target",
        "position",
        "attention",
        "mask",
        "denominator",
        "missing_case",
        "same_capture",
        "loaded",
        "final",
        "step",
        "coordinates",
        "numerics",
    ],
)
def test_meaningful_corruption_is_failed(fault):
    request, source, dest = fixture(False)
    if fault == "tensor_missing":
        del dest["tensors"]["norm.weight"]
    elif fault == "tensor_extra":
        dest["tensors"]["extra"] = deepcopy(dest["tensors"]["norm.weight"])
    elif fault in ("shape", "dtype", "weight"):
        key, value = {
            "shape": ("shape", [3]),
            "dtype": ("dtype", "torch.float32"),
            "weight": ("sha256", check.digest("corrupt")),
        }[fault]
        dest["tensors"]["norm.weight"][key] = value
    elif fault == "vocab":
        dest["semantics"]["vocab_size"] = 3
    elif fault == "rope":
        dest["semantics"]["rope"]["theta"] = 10000
    elif fault == "target":
        dest["cases"]["single"]["target_ids"][0] = 1
    elif fault == "position":
        dest["cases"]["single"]["position_ids"][1] = 0
    elif fault == "attention":
        dest["cases"]["single"]["attention_allowed"][1][0] = False
    elif fault == "mask":
        dest["cases"]["single"]["loss_mask"][0] = True
    elif fault == "denominator":
        dest["cases"]["single"]["loss_denominator"] = 2
    elif fault == "missing_case":
        dest["cases"] = {}
    elif fault == "same_capture":
        dest["capture_id"] = source["capture_id"]
    elif fault in ("loaded", "final"):
        dest[fault + "_checkpoint"] = check.digest("stale")
    elif fault == "step":
        dest["updates_during_probe"] = 1
    elif fault == "coordinates":
        dest["numerics"]["gradients"]["coordinates"][0] = "single/local_shard[0]"
    else:
        dest["numerics"]["gradients"]["values"][0] = 1.0
    assert check.compare(request, source, dest)["status"] == "failed"


@pytest.mark.parametrize("fault", ["request", "identity", "conversion", "relaxed_tolerance"])
def test_changed_baseline_or_postchanged_tolerance_is_changed(fault):
    request, source, dest = fixture(False)
    if fault == "request":
        dest["request"] = check.digest("other request")
    elif fault == "identity":
        dest["identity"]["runtime"] = check.digest("other runtime")
    elif fault == "conversion":
        dest["conversion"] = check.digest("other conversion")
    else:
        request["numerics"]["gradients"]["atol"] = 100
    assert check.compare(request, source, dest)["status"] == "changed"


@pytest.mark.parametrize(
    "missing",
    [
        "tensors",
        "semantics",
        "cases",
        "numerics",
        "gradient_scope",
        "historical_origin",
        "released_control",
        "source_capture",
        "destination_capture",
    ],
)
def test_missing_evidence_remains_incomplete(missing):
    request, source, dest = fixture(False)
    if missing == "historical_origin":
        request["source"]["origin_record"] = source["identity"]["origin_record"] = None
    elif missing == "released_control":
        request["source"]["anchor_kind"] = source["identity"]["anchor_kind"] = (
            "current_checkpoint_control"
        )
    elif missing == "source_capture":
        source = None
    elif missing == "destination_capture":
        dest = None
    else:
        dest[missing] = None
    for capture in (source, dest):
        if capture is not None:
            capture["request"] = check.digest(request)
    assert check.compare(request, source, dest)["status"] == "incomplete"


def test_current_control_is_not_historical_validation():
    request, source, dest = fixture(False)
    request["scope"] = "current_checkpoint_control"
    request["source"]["anchor_kind"] = source["identity"]["anchor_kind"] = (
        "current_checkpoint_control"
    )
    request["source"]["origin_record"] = source["identity"]["origin_record"] = None
    for capture in (source, dest):
        capture["request"] = check.digest(request)
    report = check.compare(request, source, dest)
    assert report["qualified"] and report["scope"] == "current_checkpoint_control"


@pytest.mark.parametrize(
    "path,value",
    [
        (("schema_version",), True),
        (("kind",), "bad"),
        (("scope",), "all"),
        (("conversion",), None),
        (("source", "checkpoint"), "bad"),
        (("source", "producer_revision"), "main"),
        (("source", "anchor_kind"), "claimed"),
        (("source", "origin_record"), "path"),
        (("tensors",), {}),
        (("tensors", "norm.weight", "shape"), [True]),
        (("tensors", "norm.weight", "dtype"), ""),
        (("tensors", "norm.weight", "sha256"), None),
        (("semantics", "vocab_size"), True),
        (("semantics", "tie_embeddings"), 1),
        (("semantics", "architecture"), ""),
        (("semantics", "precision"), {}),
        (("semantics", "norm_eps"), {"norm": float("nan")}),
        (("semantics", "rope"), {"theta": float("inf")}),
        (("semantics", "precision"), {"accumulation": None}),
        (("semantics", "attention"), {"boundaries": []}),
        (("cases",), {}),
        (("cases", "single", "token_ids"), []),
        (("cases", "single", "target_ids"), [1]),
        (("cases", "single", "position_ids"), [0, True]),
        (("cases", "single", "loss_mask"), [0, 1]),
        (("cases", "single", "attention_allowed"), [[True]]),
        (("cases", "single", "loss_denominator"), 0),
        (("numerics", "loss", "coordinates"), []),
        (("numerics", "loss", "atol"), None),
        (("numerics", "loss", "rtol"), -1),
        (("rationale",), ""),
    ],
)
def test_request_structural_faults(path, value):
    request, source, dest = fixture()
    obj = request
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    with pytest.raises(check.ContractError):
        check.compare(request, source, dest)


@pytest.mark.parametrize(
    "path,value",
    [
        (("role",), "source"),
        (("schema_version",), True),
        (("kind",), "bad"),
        (("capture_id",), ""),
        (("request",), None),
        (("simulation",), 1),
        (("updates_during_probe",), True),
        (("loaded_checkpoint",), None),
        (("execution_scope",), "configured"),
        (("gradient_scope",), "local_shard"),
        (("cases",), []),
        (("numerics", "loss", "coordinates"), ["same", "same"]),
        (("numerics", "loss", "values"), []),
        (("numerics", "loss", "values"), [float("inf")]),
        (("numerics", "loss", "values"), [True]),
    ],
)
def test_capture_structural_faults(path, value):
    request, source, dest = fixture()
    obj = dest
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    with pytest.raises(check.ContractError):
        check.compare(request, source, dest)


def test_cli(tmp_path, capsys, monkeypatch):
    request, source, dest = fixture(False)
    paths = []
    for name, value in zip(
        ("request", "source", "destination"), (request, source, dest), strict=True
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value))
        paths.extend(["--" + name, str(path)])
    output = tmp_path / "report.json"
    assert check.main([*paths, "--output", str(output)]) == 0
    assert json.loads(output.read_text())["qualified"]
    assert json.loads(capsys.readouterr().out)["status"] == "passed"
    output.unlink()
    dest["semantics"]["norm_eps"]["norm"] = 1e-6
    (tmp_path / "destination.json").write_text(json.dumps(dest))
    monkeypatch.setattr(sys, "argv", ["check", *paths, "--output", str(output)])
    with pytest.raises(SystemExit) as exit_result:
        runpy.run_path(str(Path(check.__file__)), run_name="__main__")
    assert exit_result.value.code == 1
    with pytest.raises(SystemExit) as exit_result:
        check.main([*paths, "--output", str(output)])
    assert exit_result.value.code == 2
    with pytest.raises(SystemExit) as exit_result:
        check.main(["--request", str(tmp_path / "missing"), "--output", str(output)])
    assert exit_result.value.code == 2
    output.unlink()
    assert check.main(["--request", str(tmp_path / "request.json"), "--output", str(output)]) == 1


def test_nested_observed_conventions():
    assert check.known({"scales": [1, 2], "enabled": False})
    assert not check.known({"settings": {}})


def test_exact_conventions_distinguish_boolean_from_numeric():
    request, source, destination = fixture(False)
    destination["semantics"]["rope"]["interleaved"] = 0
    assert check.compare(request, source, destination)["status"] == "failed"


def test_numeric_difference_overflow_rejects_evidence():
    request, source, destination = fixture(False)
    source["numerics"]["gradients"]["values"] = [1e308]
    destination["numerics"]["gradients"]["values"] = [-1e308]
    report = check.compare(request, source, destination)
    assert report["status"] == "failed"
    assert report["metrics"]["gradients"]["max_abs_delta"] is None


def test_declared_vocabulary_removal_stays_unqualified_without_being_assumed_a_bug():
    request, source, destination = fixture(False)
    request["conversion_transform"] = {
        "kind": "vocabulary_row_selection",
        "receipt": check.digest("explicit row mapping"),
        "affected_tensors": ["embedding.weight"],
        "description": "Remove checkpoint padding rows; softmax effect requires qualification.",
    }
    for capture in (source, destination):
        capture["request"] = check.digest(request)
    destination["tensors"]["embedding.weight"]["shape"] = [3, 2]
    destination["semantics"]["vocab_size"] = 3
    report = check.compare(request, source, destination)
    assert report["status"] == "changed" and not report["qualified"]
    assert report["training_policy_alignment"] == "not_assessed"
    destination["semantics"]["norm_eps"]["norm"] = 1e-6
    assert check.compare(request, source, destination)["status"] == "failed"


@pytest.mark.parametrize("fault", ["basis", "kind", "receipt", "empty", "unknown_tensor"])
def test_invalid_declared_transform(fault):
    request, source, destination = fixture()
    request["conversion_transform"] = {
        "kind": "vocabulary_row_selection",
        "receipt": check.digest("row mapping"),
        "affected_tensors": ["embedding.weight"],
        "description": "Retain rows",
    }
    if fault == "basis":
        request["comparison_basis"] = "original_training_masks_equal"
    elif fault == "kind":
        request["conversion_transform"]["kind"] = "silent_repair"
    elif fault == "receipt":
        request["conversion_transform"]["receipt"] = None
    elif fault == "empty":
        request["conversion_transform"]["affected_tensors"] = []
    else:
        request["conversion_transform"]["affected_tensors"] = ["unknown"]
    with pytest.raises(check.ContractError):
        check.compare(request, source, destination)


def test_review_execution_boundary_is_frozen():
    request, source, destination = fixture(False)
    request["execution_scopes"]["destination"] = "native_training"
    for capture in (source, destination):
        capture["request"] = check.digest(request)
    assert check.compare(request, source, destination)["status"] == "changed"
    request["execution_scopes"]["destination"] = "configured"
    with pytest.raises(check.ContractError):
        check.compare(request, source, destination)


def test_review_each_case_requires_numerical_coverage():
    request, source, destination = fixture(False)
    request["cases"]["single/nested"] = deepcopy(request["cases"]["single"])
    with pytest.raises(check.ContractError, match="every case"):
        check.compare(request, source, destination)


@pytest.mark.parametrize("placeholder", ["unknown", " N/A ", "not_assessed", "unavailable"])
def test_review_unknown_precision_is_not_known(placeholder):
    request, source, destination = fixture(False)
    request["semantics"]["precision"] = {"weights": placeholder}
    with pytest.raises(check.ContractError):
        check.compare(request, source, destination)


def test_review_effective_tolerance_overflow_is_rejected():
    request, source, destination = fixture(False)
    request["numerics"]["gradients"]["rtol"] = 1e200
    source["numerics"]["gradients"]["values"] = [1e200]
    destination["numerics"]["gradients"]["values"] = [-1e200]
    for capture in (source, destination):
        capture["request"] = check.digest(request)
    with pytest.raises(check.ContractError, match="effective tolerance overflow"):
        check.compare(request, source, destination)


def test_review_vocabulary_removal_keeps_unaffected_gradient_checks():
    request, source, destination = fixture(False)
    request["conversion_transform"] = {
        "kind": "vocabulary_row_selection",
        "receipt": check.digest("row mapping"),
        "affected_tensors": ["embedding.weight"],
        "description": "Remove last source row",
    }
    source["numerics"]["gradients"]["coordinates"].append("single/embedding.weight[3,0]")
    source["numerics"]["gradients"]["values"].append(0.1)
    request["numerics"]["gradients"]["coordinates"] = source["numerics"]["gradients"][
        "coordinates"
    ].copy()
    destination["numerics"]["target_logprobs"]["values"] = [-0.8]
    for capture in (source, destination):
        capture["request"] = check.digest(request)
    report = check.compare(request, source, destination)
    assert report["status"] == "changed"
    assert report["metrics"]["gradients"]["count"] == 1
    destination["numerics"]["gradients"]["values"] = [4.0]
    report = check.compare(request, source, destination)
    assert report["status"] == "failed" and report["statuses"] == ["changed", "failed"]


def test_review_duplicate_json_keys_rejected():
    with pytest.raises(check.ContractError, match="duplicate JSON key"):
        json.loads('{"epsilon":1e-5,"epsilon":1e-6}', object_pairs_hook=check.unique_json_object)


@pytest.mark.parametrize(
    "scenario", ["epsilon_change", "historical_unknown", "current_source_missing"]
)
def test_user_cli_names_scope_simulation_and_actionable_issue(scenario, tmp_path, capsys):
    request, source, destination = fixture()
    if scenario == "epsilon_change":
        destination["semantics"]["norm_eps"]["norm"] = 1e-6
        expected_issue = {"status": "failed", "field": "destination.semantics.norm_eps"}
    elif scenario == "historical_unknown":
        request["source"]["anchor_kind"] = source["identity"]["anchor_kind"] = "unknown"
        request["source"]["origin_record"] = source["identity"]["origin_record"] = None
        expected_issue = {"status": "incomplete", "field": "historical_source"}
    else:
        request["scope"] = "current_checkpoint_control"
        expected_issue = {"status": "incomplete", "field": "source"}
    source["request"] = destination["request"] = check.digest(request)
    argv = []
    for label, value in (("request", request), ("source", source), ("destination", destination)):
        if label == "source" and scenario == "current_source_missing":
            continue
        path = tmp_path / (label + ".json")
        path.write_text(json.dumps(value))
        argv.extend(["--" + label, str(path)])
    assert check.main([*argv, "--output", str(tmp_path / "report.json")]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["scope"] == request["scope"] and summary["simulation"] is True
    assert expected_issue in summary["issues"]
