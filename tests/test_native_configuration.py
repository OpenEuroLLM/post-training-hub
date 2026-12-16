"""Read settings back from actual native bytes; never infer runtime use from input."""
from copy import deepcopy
import json
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, canonical_json, digest
from prelude_hub.settings import DEFAULTS, configuration_receipt, parameters, validate_configuration
from prelude_hub.shim_settings import capture_configuration, native_config, read_back
from prelude_hub.training import CommandTrainer, _request, validate_training_result, validate_prepared
from prelude_hub.worker import train


def prepared():
    examples = [{"record_id": "row", "input_ids": [1, 2], "labels": [-100, 2]}]
    return {"examples": examples, "receipt": {"schema_version": 1, "examples_digest": digest(examples)}}


@pytest.mark.parametrize("style", ["flat", "nested"])
def test_native_file_readback_and_actual_clamping_fault(tmp_path, style):
    settings = {**DEFAULTS, "learning_rate": 0.0008, "packing": True}
    path = tmp_path / "framework-config.json"
    receipt = capture_configuration(settings, style, path=path)
    assert receipt["native_bytes"].encode() == path.read_bytes()
    assert receipt["native_digest"] == bytes_digest(path.read_bytes())
    assert receipt["effective"] == settings
    validate_configuration(settings, receipt)
    clamped = capture_configuration(settings, style, path=path, fault="clamp")
    assert clamped["effective"]["learning_rate"] == 0.0004
    assert json.loads(path.read_bytes()) == clamped["native"]
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH.*learning_rate"):
        validate_configuration(settings, clamped)


def test_third_framework_native_layout_requires_no_core_registration(tmp_path):
    native = {"third_party": {"optimizer": {"rate": 0.0001}, "batch": 1, "acc": 1, "limit": 8192, "pack": False}}
    path = tmp_path / "actual-foreign-config.json"
    path.write_bytes(canonical_json(native))
    retained = path.read_bytes()
    observed = json.loads(retained)
    receipt = {"schema_version": 2, "simulation": True, "native_style": "third-framework@7",
               "submitted": DEFAULTS, "resolved": DEFAULTS, "effective": {
                   "learning_rate": observed["third_party"]["optimizer"]["rate"],
                   "micro_batch_size": observed["third_party"]["batch"], "gradient_accumulation": observed["third_party"]["acc"],
                   "sequence_length": observed["third_party"]["limit"], "packing": observed["third_party"]["pack"]},
               "native": observed, "native_bytes": retained.decode(), "native_digest": bytes_digest(retained),
               "bindings": {"learning_rate": ["third_party", "optimizer", "rate"], "micro_batch_size": ["third_party", "batch"],
                            "gradient_accumulation": ["third_party", "acc"], "sequence_length": ["third_party", "limit"],
                            "packing": ["third_party", "pack"]}, "qualification": "Synthetic third-party bridge contract"}
    validate_configuration(DEFAULTS, receipt)
    request = _request({"steps": 1, "training_config": DEFAULTS}, prepared(), "id", "row", None, "fresh", None, True)
    result = train(request)
    result["configuration_receipt"] = receipt
    validate_training_result(request, result)
    result["configuration_receipt"]["simulation"] = False
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH"):
        validate_training_result(request, result)


def test_native_clamp_subprocess_retains_failed_attempt_and_native_bytes(tmp_path):
    trainer = CommandTrainer((sys.executable, "-m", "prelude_hub.worker", "train", "--native-fault", "clamp"), simulation=True)
    assert trainer.descriptor()["configuration"]["command"][-2:] == ["--native-fault", "clamp"]
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH"):
        trainer.run({"steps": 2, "training_config": DEFAULTS}, prepared(), tmp_path)
    attempt, = tmp_path.glob("attempt-*")
    result = json.loads((attempt / "result.json").read_bytes())
    assert result["configuration_receipt"]["native_bytes"].encode() == (attempt / "native-training.json").read_bytes()
    assert result["configuration_receipt"]["effective"]["learning_rate"] == DEFAULTS["learning_rate"] / 2
    assert result["telemetry"]["series"][0]["learning_rate"] == DEFAULTS["learning_rate"] / 4
    assert (attempt / "failure.json").is_file()


@pytest.mark.parametrize("mutation", [
    {"schema_version": 3}, {"schema_version": True}, {"simulation": 1}, {"native_style": ""},
    {"qualification": None}, {"native_bytes": 1}, {"native": []}, {"bindings": []}, {"bindings": {}},
    {"native_bytes": "{"}, {"native_digest": "sha256:wrong"}, {"native": {"lr": 1}},
    {"effective": DEFAULTS | {"packing": True}}, {"submitted": {}}, {"resolved": {}},
])
def test_invalid_native_receipt_cannot_establish_effective_configuration(mutation):
    receipt = capture_configuration(DEFAULTS, "flat")
    receipt.update(deepcopy(mutation))
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH"):
        validate_configuration(DEFAULTS, receipt)


@pytest.mark.parametrize("path", [[], "lr", [""], [1], ["missing"], ["lr", "nested"]])
def test_native_binding_must_be_a_resolvable_json_path(path):
    receipt = capture_configuration(DEFAULTS, "flat")
    receipt["bindings"]["learning_rate"] = path
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH"):
        validate_configuration(DEFAULTS, receipt)


def test_noncanonical_or_invalid_native_values_rejected():
    receipt = capture_configuration(DEFAULTS, "flat")
    receipt["native_bytes"] += " "
    receipt["native_digest"] = bytes_digest(receipt["native_bytes"].encode())
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH"):
        validate_configuration(DEFAULTS, receipt)
    receipt = capture_configuration(DEFAULTS, "flat")
    receipt["native"]["pack"] = 0
    receipt["effective"]["packing"] = 0
    receipt["native_bytes"] = canonical_json(receipt["native"]).decode()
    receipt["native_digest"] = bytes_digest(receipt["native_bytes"].encode())
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH.*TRAINING_PARAMETERS"):
        validate_configuration(DEFAULTS, receipt)


def test_original_receipt_remains_readable_but_cannot_claim_native_capture():
    receipt = configuration_receipt(DEFAULTS, "nested")
    assert receipt["schema_version"] == 1 and "native_bytes" not in receipt
    validate_configuration(DEFAULTS, receipt)
    request = _request({"schema_version": 2, "steps": 1, "training_config": DEFAULTS}, prepared(), "id", "row", None, "fresh", None, True)
    result = train(request)
    result["configuration_receipt"] = receipt
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH"):
        validate_training_result(request, result)
    receipt["native"]["tokens"]["limit"] = 8
    with pytest.raises(HubError, match="effective_config_mismatch"):
        validate_configuration(DEFAULTS, receipt)
    with pytest.raises(HubError, match="effective_config_mismatch"):
        validate_configuration(DEFAULTS, None)


def test_shim_native_contract_rejects_unsupported_adapter_or_fault(tmp_path):
    with pytest.raises(HubError, match="NATIVE_CONFIG"):
        native_config(DEFAULTS, "unknown")
    path = tmp_path / "native.json"
    path.write_text("{}")
    with pytest.raises(HubError, match="NATIVE_CONFIG"):
        read_back(path, "unknown")
    with pytest.raises(HubError, match="NATIVE_CONFIG"):
        capture_configuration(DEFAULTS, "flat", fault="unknown")
    assert parameters() == DEFAULTS


def test_native_sequence_budget_and_resume_identity_are_not_silently_ignored():
    with pytest.raises(HubError, match="TRAINING_SEQUENCE_LENGTH"):
        _request({"steps": 1, "training_config": {"sequence_length": 1}}, prepared(), "id", "row", None, "fresh", None, True)
    request = _request({"steps": 2, "training_config": DEFAULTS}, prepared(), "id", "row", None, "fresh", "uncommitted", True)
    result = train(request)
    parent = result["checkpoint"]
    parent["lock_id"] = "another-frozen-lock"
    with pytest.raises(HubError, match="resume_lock_mismatch"):
        _request(request["lock"], prepared(), "resume", "row", parent, "resume", None, True)
    with pytest.raises(HubError, match="adapter_simulation"):
        CommandTrainer(("python",), simulation=1)


def test_new_preparation_is_independently_checked_and_old_receipt_can_omit_telemetry():
    from prelude_hub.data import canonicalize
    from prelude_hub.preparation import prepare
    actual = prepare(canonicalize([{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]}]))
    validate_prepared(actual)
    request = _request({"steps": 1}, prepared(), "id", "row", None, "fresh", None, True)
    result = train(request)
    del result["telemetry"]
    validate_training_result(request, result)


@pytest.mark.parametrize("mutation", ["missing_series", "counter_drift", "negative_lr"])
def test_training_telemetry_must_describe_actual_committed_steps(mutation):
    request = _request({"steps": 1}, prepared(), "id", "row", None, "fresh", None, True)
    result = train(request)
    if mutation == "missing_series":
        result["telemetry"]["series"] = []
    elif mutation == "counter_drift":
        result["telemetry"]["series"][0]["optimizer_step"] = 2
    else:
        result["telemetry"]["series"][0]["learning_rate"] = -1
    with pytest.raises(HubError, match="training_telemetry"):
        validate_training_result(request, result)
