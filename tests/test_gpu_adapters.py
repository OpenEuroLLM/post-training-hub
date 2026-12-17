"""GPU command-bindings with fabricated native files; no accelerator evidence."""
from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

import pytest

from prelude_hub.errors import HubError
from prelude_hub.evaluation import _seal, make_protocol
from prelude_hub.gpu_adapters import GpuEvaluator, GpuTrainer, checkpoint_paths, retained_checkpoint
from prelude_hub import gpu_evaluation
from prelude_hub.gpu_training import file_entry, train
from prelude_hub.identity import digest
from prelude_hub.preparation import build_tokenizer
from prelude_hub.store import ArtifactStore
from test_gpu_training import fake_runner, request, runtime


@pytest.fixture
def native(tmp_path):
    directory = tmp_path / "fabricated-native-attempt"
    result = train(request(), runtime(), directory, runner=fake_runner, stop_after_steps=1)
    return {**result, "attempt_directory": str(directory)}


@pytest.fixture
def tokenizer(tmp_path):
    path = tmp_path / "tokenizer"
    build_tokenizer().save_pretrained(path)
    return path, {file.name: file_entry(file) for file in path.iterdir() if file.is_file()}


def gpu_protocol(tokenizer, *, template="raw-prompt@1"):
    original = make_protocol()
    return make_protocol({"adapter": gpu_evaluation.ADAPTER, "code_revision": gpu_evaluation.code_revision(),
        "runtime_revision": "explicit-cpu-test-runtime", "tokenizer": digest(tokenizer.backend_tokenizer.to_str()),
        "template": template, "context_tokens": 1024, "max_input_tokens": 512, "max_output_tokens": 512,
        "extractor": "literal-final-with-terminal-eos-removed@1", "scorer": "exact-match@1", "judge": "none",
        "sandbox": "no-tools", "uncertainty": "none-bounded-screen", "stops": [tokenizer.eos_token],
        "metrics": {task: {"name": "exact_match", "units": "fraction"} for task in original["metrics"]}})


def captured_bundle(checkpoint, checkpoint_dir, directory, tokenizer, lock, execution=None, *, generate=None):
    attempt = Path(directory) / ("explicit-cpu-evaluation-" + uuid4().hex)
    attempt.mkdir(parents=True)
    request = {"protocol": lock["eval_protocol"], "checkpoint_id": checkpoint["checkpoint_id"],
               "lock_id": lock["lock_id"], "data_build": lock["data_build"], "simulation": False, "fault": None}
    result = gpu_evaluation.evaluate(request, checkpoint, checkpoint_dir, tokenizer,
        generator=generate or (lambda *args, **kwargs: tokenizer("fabricated output", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]),
        observed_runtime="explicit-cpu-test-runtime", evidence_path=attempt / "generation.json")
    return _seal({**result, "attempt_directory": str(attempt), **({"execution": execution} if execution else {})})


def test_training_binding_writes_runtime_and_forwards_native_options(tmp_path, monkeypatch, native):
    calls = []
    def command_run(command, lock, prepared, directory, **options):
        calls.append((command, options))
        supplied = json.loads(Path(command.argv[command.argv.index("--runtime") + 1]).read_text())
        assert supplied == runtime()
        assert command.simulation is False
        return native
    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandTrainer.run", command_run)
    source = runtime()
    adapter = GpuTrainer(("fake-native-training",), source)
    source["dtype"] = "bfloat16"
    assert adapter.runtime["dtype"] == "float32"
    descriptor = adapter.descriptor()
    assert descriptor["simulation"] is False
    assert descriptor["configuration"]["gpu_runtime"] == runtime()
    req = request()
    result = adapter.run(req["lock"], req["prepared"], tmp_path / "first")
    assert result is native and calls[-1][1]["timeout_seconds"] == 3600
    parent = native["checkpoint"]
    parent_dir = Path(native["attempt_directory"]) / parent["runtime"]["checkpoint_directory"]
    adapter.run(req["lock"], req["prepared"], tmp_path / "second", parent=parent,
                parent_directory=parent_dir, stop_after_steps=2, timeout_seconds=11)
    command, options = calls[-1]
    assert command.argv[command.argv.index("--parent-directory") + 1] == str(parent_dir)
    assert command.argv[command.argv.index("--stop-after-steps") + 1] == "2"
    assert options["timeout_seconds"] == 11 and options["parent"] == parent
    assert calls[0][0].argv != command.argv


def test_training_rejects_binding_parent_and_corrupt_returned_files(tmp_path, monkeypatch, native):
    adapter = GpuTrainer(("unused",), runtime())
    req = request()
    with pytest.raises(HubError, match="GPU_RUNTIME_BINDING"):
        adapter.run({}, req["prepared"], tmp_path)
    with pytest.raises(HubError, match="GPU_PARENT"):
        adapter.run(req["lock"], req["prepared"], tmp_path, parent=native["checkpoint"])
    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandTrainer.run", lambda *a, **k: native)
    retained = Path(native["attempt_directory"]) / native["checkpoint"]["runtime"]["checkpoint_directory"]
    (retained / "model.safetensors").write_bytes(b"different fabricated bytes")
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        adapter.run(req["lock"], req["prepared"], tmp_path / "after")


@pytest.mark.parametrize("field,value", [("runtime_id", "other-runtime"), ("model", {"kind": "other-model"}), ("dtype", "bfloat16")])
def test_training_rejects_a_returned_checkpoint_from_another_runtime(tmp_path, monkeypatch, native, field, value):
    changed = deepcopy(native)
    changed["checkpoint"]["runtime"][field] = value
    changed["checkpoint"]["checkpoint_id"] = digest({k: v for k, v in changed["checkpoint"].items() if k != "checkpoint_id"})
    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandTrainer.run", lambda *a, **k: changed)
    req = request()
    with pytest.raises(HubError, match="GPU_RUNTIME_BINDING"):
        GpuTrainer(("explicit-fake-native-training",), runtime()).run(req["lock"], req["prepared"], tmp_path)


@pytest.mark.parametrize("template_enabled", [False, True])
def test_evaluation_verifies_and_stages_inputs(tmp_path, monkeypatch, native, tokenizer, template_enabled):
    root, files = tokenizer
    template = tmp_path / "template.jinja"
    actual_tokenizer = build_tokenizer()
    template.write_text(actual_tokenizer.chat_template)
    adapter = GpuEvaluator(("fake-native-eval",), tokenizer=root, files=files,
                           template=template if template_enabled else None)
    descriptor = adapter.descriptor()
    assert descriptor["configuration"]["tokenizer_files"] == files
    assert bool(descriptor["configuration"]["template_sha256"]) == template_enabled
    calls = []
    def command_run(command, lock, checkpoint, directory, **options):
        calls.append(command.argv)
        assert command.simulation is False and options["timeout_seconds"] == 3600
        staged = json.loads(Path(command.argv[command.argv.index("--checkpoint") + 1]).read_text())
        assert staged == checkpoint
        manifest = json.loads(Path(command.argv[command.argv.index("--tokenizer-manifest") + 1]).read_text())
        assert manifest == files
        assert ("--template" in command.argv) is template_enabled
        checkpoint_dir = Path(command.argv[command.argv.index("--checkpoint-directory") + 1])
        return captured_bundle(checkpoint, checkpoint_dir, directory, actual_tokenizer, lock)
    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandEvaluationAdapter.run", command_run)
    checkpoint = native["checkpoint"]
    directory = Path(native["attempt_directory"]) / checkpoint["runtime"]["checkpoint_directory"]
    lock = {"lock_id": "fixture-lock", "data_build": "fixture-build", "eval_protocol": gpu_protocol(actual_tokenizer)}
    result = adapter.run(lock, checkpoint, tmp_path / "eval", checkpoint_directory=directory)
    assert result["simulation"] is False
    assert (Path(result["attempt_directory"]) / "trace-binding.json").is_file()
    assert len(calls) == 1
    with pytest.raises(HubError, match="GPU_CHECKPOINT"):
        adapter.run({}, checkpoint, tmp_path)
    (root / "tokenizer.json").write_text("modified")
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        adapter.run({}, checkpoint, tmp_path, checkpoint_directory=directory)
    assert len(calls) == 1


def test_checkpoint_publication_uses_verified_files(native, tmp_path):
    paths = checkpoint_paths(native)
    assert set(paths) == {"native/" + name for name in native["checkpoint"]["files"]}
    store = ArtifactStore(tmp_path / "store")
    artifact = store.put_paths("checkpoint", {"checkpoint": native["checkpoint"], "simulation": True}, paths)
    retained = retained_checkpoint(store, artifact)
    assert retained == store.path(artifact) / "native"
    assert (retained / "model.safetensors").read_bytes().startswith(b"Explicitly fabricated")
    incomplete = store.put("checkpoint", {"checkpoint": native["checkpoint"], "simulation": True})
    with pytest.raises(HubError, match="GPU_CHECKPOINT_FILES"):
        retained_checkpoint(store, incomplete)


@pytest.mark.parametrize("kind,payload", [("model", {}), ("checkpoint", {"model_state": {"kind": "merged"}}),
    ("checkpoint", {"checkpoint": None}), ("checkpoint", {"checkpoint": {"simulation": True}})])
def test_cpu_or_merged_parent_state_is_an_actionable_gpu_refusal(tmp_path, kind, payload):
    store = ArtifactStore(tmp_path / "store")
    artifact = store.put(kind, {**payload, "simulation": True})
    with pytest.raises(HubError, match="GPU_PARENT"):
        retained_checkpoint(store, artifact)


def test_checkpoint_directory_must_remain_inside_attempt(native, tmp_path):
    outside = Path(native["attempt_directory"]) / native["checkpoint"]["runtime"]["checkpoint_directory"]
    changed = deepcopy(native)
    changed["attempt_directory"] = str(tmp_path / "another-attempt")
    changed["checkpoint"]["runtime"]["checkpoint_directory"] = str(outside)
    changed["checkpoint"]["checkpoint_id"] = digest({k: v for k, v in changed["checkpoint"].items() if k != "checkpoint_id"})
    with pytest.raises(HubError, match="GPU_CHECKPOINT"):
        checkpoint_paths(changed)


@pytest.mark.parametrize("name", [None, "", ".", "../native", "native/../native", "native\\weights", "./native", "native//weights"])
def test_native_checkpoint_locator_requires_a_normalized_relative_directory(native, name):
    changed = deepcopy(native)
    changed["checkpoint"]["runtime"]["checkpoint_directory"] = name
    with pytest.raises(HubError, match="GPU_CHECKPOINT_FILES"):
        checkpoint_paths(changed)


@pytest.mark.parametrize("alias", ["attempt", "native", "ancestor"])
def test_native_checkpoint_rejects_symlink_escape(native, tmp_path, alias):
    changed = deepcopy(native)
    original = Path(native["attempt_directory"])
    name = native["checkpoint"]["runtime"]["checkpoint_directory"]
    if alias == "attempt":
        linked = tmp_path / "linked-attempt"
        linked.symlink_to(original, target_is_directory=True)
        changed["attempt_directory"] = str(linked)
    else:
        other = tmp_path / "other-attempt"
        other.mkdir()
        if alias == "native":
            (other / name).symlink_to(original / name, target_is_directory=True)
        else:
            (other / "linked-parent").symlink_to(original, target_is_directory=True)
            changed["checkpoint"]["runtime"]["checkpoint_directory"] = "linked-parent/" + name
        changed["attempt_directory"] = str(other)
    with pytest.raises(HubError, match="GPU_CHECKPOINT_FILES"):
        checkpoint_paths(changed)
