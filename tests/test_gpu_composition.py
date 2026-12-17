"""Authored GPU/CPU producer bindings, with no worker launch or downloaded models."""
from copy import deepcopy
import json
import shutil

import pytest
import yaml

from prelude_hub.cli import main
from prelude_hub.composition import load_adapters
from prelude_hub.errors import HubError
from prelude_hub.gpu_adapters import GpuEvaluator, GpuTrainer
from prelude_hub.gpu_evaluation import ADAPTER as EVALUATOR
from prelude_hub.gpu_training import ADAPTER as TRAINER, file_entry, runtime_identity
from prelude_hub.identity import canonical_json
from prelude_hub.preparation_adapters import PreludePreparer, ReferenceGpuPreparer
from prelude_hub.registration import SCHEMAS, registered_payload
from test_gpu_training import runtime


@pytest.fixture
def authored(tmp_path):
    root = tmp_path / "authored"
    root.mkdir()
    tokenizer = root / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text('{"fixture":"not a model tokenizer"}')
    manifest = {"tokenizer.json": file_entry(tokenizer / "tokenizer.json")}
    (root / "tokenizer-files.yaml").write_text(yaml.safe_dump(manifest))
    (root / "template.jinja").write_text("a synthetic template")
    (root / "runtime.yaml").write_text(yaml.safe_dump(runtime()))
    spec = {
        "schema_version": 1,
        "training": {"implementation": TRAINER, "simulation": False,
                     "command": ["python", "-m", "prelude_hub.gpu_worker", "train"], "runtime": "runtime.yaml"},
        "evaluation": {"implementation": EVALUATOR, "simulation": False,
                       "command": ["python3", "-m", "prelude_hub.gpu_worker", "evaluate"],
                       "tokenizer": "tokenizer", "tokenizer_manifest": "tokenizer-files.yaml"},
        "preparation": {"implementation": "prelude-consumer-preparation@1", "tokenizer": "tokenizer",
                        "tokenizer_manifest": "tokenizer-files.yaml", "template": "template.jinja"},
        "packaging": {"command": ["explicit-fake-packer", "-m", "training_data_packer.package"],
                      "runtime_identity": "synthetic-packer-runtime@1"},
    }
    path = root / "adapters.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path, spec


def write_load(path, spec):
    path.write_text(yaml.safe_dump(spec))
    return load_adapters(path)


def test_authored_producers_resolve_locators_without_executing_and_relocate(authored, tmp_path):
    path, spec = authored
    chosen = load_adapters(path)
    assert isinstance(chosen["trainer"], GpuTrainer)
    assert isinstance(chosen["evaluator"], GpuEvaluator)
    assert isinstance(chosen["preparer"], PreludePreparer)
    assert chosen["trainer"].argv[0] == "python"
    assert chosen["evaluator"].argv[0] == "python3"
    assert chosen["evaluator"].tokenizer == path.parent / "tokenizer"
    assert chosen["evaluator"].template is None
    assert chosen["preparer"].max_tokens == 8192
    descriptors = {key: adapter.descriptor() for key, adapter in chosen.items()}
    moved = tmp_path / "another-site"
    shutil.copytree(path.parent, moved)
    relocated = load_adapters(moved / path.name)
    assert descriptors == {key: adapter.descriptor() for key, adapter in relocated.items()}
    assert str(path.parent) not in canonical_json(descriptors).decode()
    assert path.read_text() == yaml.safe_dump(spec)


def test_local_model_locator_is_relative_to_runtime_file_and_excluded_from_identity(authored):
    path, spec = authored
    runtime_dir = path.parent / "runtime-configs"
    runtime_dir.mkdir()
    config = {"schema_version": 1, "dtype": "bfloat16", "model": {
        "kind": "local_pretrained", "path": "../model-files", "revision": "a" * 40,
        "files": {"config.json": {"sha256": "sha256:" + "b" * 64, "bytes": 12},
                  "model.safetensors": {"sha256": "sha256:" + "c" * 64, "bytes": 20}}}}
    (runtime_dir / "local.yaml").write_text(yaml.safe_dump(config))
    spec["training"]["runtime"] = "runtime-configs/local.yaml"
    adapter = write_load(path, spec)["trainer"]
    assert adapter.runtime["model"]["path"] == str(path.parent / "model-files")
    assert adapter.identity == runtime_identity(config)
    assert "path" not in adapter.descriptor()["configuration"]["gpu_runtime"]["model"]


def test_changed_runtime_template_and_preparation_budget_change_descriptors(authored):
    path, spec = authored
    spec["evaluation"]["template"] = "template.jinja"
    before = write_load(path, spec)
    old = {key: adapter.descriptor() for key, adapter in before.items()}
    assert before["evaluator"].template == path.parent / "template.jinja"
    config = runtime() | {"dtype": "bfloat16"}
    (path.parent / "runtime.yaml").write_text(yaml.safe_dump(config))
    (path.parent / "template.jinja").write_text("changed template")
    spec["preparation"]["max_tokens"] = 256
    after = write_load(path, spec)
    for key in ("trainer", "evaluator", "preparer"):
        assert old[key] != after[key].descriptor()
    assert after["preparer"].max_tokens == 256
    with pytest.raises(HubError, match="PREPARATION_TEMPLATE"):
        before["preparer"].descriptor()
    (path.parent / "tokenizer" / "tokenizer.json").write_text("changed tokenizer")
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        load_adapters(path)


def test_preparation_and_packaging_can_be_configured_independently(authored):
    path, _ = authored
    reference = write_load(path, {"schema_version": 1, "preparation": {"implementation": "reference-gpu-preparation@1"}})
    assert isinstance(reference["preparer"], ReferenceGpuPreparer)
    executable = path.parent / "packer-python"
    executable.write_text("an explicit synthetic executable identity")
    packaged = write_load(path, {"schema_version": 1, "packaging": {
        "command": ["./packer-python", "-m", "training_data_packer.package"], "runtime_identity": "fixture-runtime@1"}})
    assert packaged["packager"].argv[0] == str(executable)
    assert packaged["trainer"].simulation is True


@pytest.mark.parametrize("role,updates,code", [
    ("training", {"simulation": True}, "ADAPTER_CONFIG"),
    ("training", {"implementation": "other-trainer@1"}, "ADAPTER_CONFIG"),
    ("training", {"runtime": ""}, "ADAPTER_PATH"),
    ("training", {"runtime": []}, "ADAPTER_PATH"),
    ("evaluation", {"simulation": True}, "ADAPTER_CONFIG"),
    ("evaluation", {"implementation": "other-evaluator@1"}, "ADAPTER_CONFIG"),
    ("evaluation", {"tokenizer": None}, "ADAPTER_PATH"),
    ("preparation", {"implementation": "unknown@1"}, "ADAPTER_CONFIG"),
    ("preparation", {"implementation": "reference-gpu-preparation@1"}, "INVALID_FIELDS"),
    ("preparation", {"max_tokens": False}, "PREPARATION_POLICY"),
    ("preparation", {"ignored_setting": 1}, "INVALID_FIELDS"),
    ("packaging", {"ignored_setting": 1}, "INVALID_FIELDS"),
    ("packaging", {"command": "packer"}, "ADAPTER_CONFIG"),
    ("packaging", {"command": []}, "ADAPTER_CONFIG"),
    ("packaging", {"command": [None]}, "ADAPTER_CONFIG"),
    ("packaging", {"command": [""]}, "ADAPTER_CONFIG"),
    ("packaging", {"runtime_identity": ""}, "WP3_RUNTIME"),
])
def test_unsupported_or_malformed_bindings_fail_before_execution(authored, role, updates, code):
    path, spec = authored
    spec[role].update(updates)
    with pytest.raises(HubError, match=code):
        write_load(path, spec)


@pytest.mark.parametrize("role,missing,code", [
    ("evaluation", "tokenizer", "ADAPTER_CONFIG"),
    ("evaluation", "tokenizer_manifest", "ADAPTER_CONFIG"),
    ("preparation", "template", "INVALID_FIELDS"),
    ("preparation", "tokenizer_manifest", "INVALID_FIELDS"),
    ("packaging", "runtime_identity", "INVALID_FIELDS"),
])
def test_incomplete_producer_bindings_do_not_fall_back(authored, role, missing, code):
    path, spec = authored
    del spec[role][missing]
    with pytest.raises(HubError, match=code):
        write_load(path, spec)


@pytest.mark.parametrize("model", [None, [], {"kind": "local_pretrained"}])
def test_malformed_runtime_is_an_actionable_hub_error(authored, model):
    path, spec = authored
    config = runtime() | {"model": model}
    (path.parent / "runtime.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(HubError, match="GPU_RUNTIME"):
        write_load(path, spec)


def test_gpu_registration_preserves_authored_runtime_but_pins_scientific_identity():
    spec = deepcopy(SCHEMAS["model"])
    spec.update(checkpoint_fixture="gpu-runtime@1", gpu_runtime=runtime())
    original = deepcopy(spec)
    payload = registered_payload("model", spec)
    assert payload["gpu_runtime"] == runtime_identity(runtime())
    assert payload["authored_config"] == original == spec
    assert payload["simulation"] is True
    spec["gpu_runtime"]["dtype"] = "bfloat16"
    assert payload["gpu_runtime"]["dtype"] == "float32"
    assert registered_payload("model", spec)["config_digest"] != payload["config_digest"]


@pytest.mark.parametrize("with_path", [False, True])
def test_local_registration_accepts_unbound_locator_without_inventing_model_provenance(with_path):
    spec = deepcopy(SCHEMAS["model"])
    model = {"kind": "local_pretrained", "revision": "d" * 40,
             "files": {"config.json": {"sha256": "sha256:" + "b" * 64, "bytes": 12},
                       "weights.safetensors": {"sha256": "sha256:" + "c" * 64, "bytes": 20}}}
    if with_path:
        model["path"] = "/operational/model/locator"
    spec.update(checkpoint_fixture="gpu-runtime@1", gpu_runtime={"schema_version": 1, "dtype": "float32", "model": model})
    original = deepcopy(spec)
    result = registered_payload("model", spec)
    assert "path" not in result["gpu_runtime"]["model"]
    assert result["gpu_runtime"]["model"]["files"] == model["files"]
    assert original == spec
    scientific = deepcopy(original)
    scientific["gpu_runtime"]["model"].pop("path", None)
    assert result["authored_config"] == scientific
    relocated = deepcopy(original)
    relocated["gpu_runtime"]["model"]["path"] = "/another/operational/locator"
    assert registered_payload("model", relocated) == result


@pytest.mark.parametrize("value", [None, [], {"schema_version": 1, "dtype": "float32", "model": []}])
def test_gpu_registration_rejects_malformed_runtime(value):
    spec = deepcopy(SCHEMAS["model"])
    spec.update(checkpoint_fixture="gpu-runtime@1", gpu_runtime=value)
    with pytest.raises(HubError, match="GPU_RUNTIME"):
        registered_payload("model", spec)


def test_gpu_registration_requires_explicit_base_ancestry():
    spec = deepcopy(SCHEMAS["model"])
    spec["gpu_runtime"] = runtime()
    with pytest.raises(HubError, match="MODEL_ANCESTRY"):
        registered_payload("model", spec)
    del spec["gpu_runtime"]
    spec["checkpoint_fixture"] = "gpu-runtime@1"
    with pytest.raises(HubError, match="MODEL_ANCESTRY"):
        registered_payload("model", spec)


def test_legacy_recipe_without_parameters_remains_version_one():
    spec = deepcopy(SCHEMAS["recipe"])
    del spec["parameters"]
    payload = registered_payload("recipe", spec)
    assert payload["schema_version"] == 1
    assert "parameters" not in payload


def test_cli_binds_owned_allocation_and_partial_limit_to_run_without_launching(tmp_path, monkeypatch, capsys):
    captured = []
    def fake_run(hub, reference, **options):
        captured.append((hub.allocation_id, reference, options))
        return {"state": "explicit test double; no execution"}
    monkeypatch.setattr("prelude_hub.service.Hub.run", fake_run)
    assert main(["run", "lock:fixture", "--stop-after-steps", "2", "--allocation", "12345",
                 "--workspace", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    allocation, reference, options = captured.pop()
    assert allocation == "12345" and reference == "lock:fixture"
    assert options["stop_after_steps"] == 2
    assert main(["status", "--json", "--allocation"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "USAGE" and "--allocation" in error["message"]
