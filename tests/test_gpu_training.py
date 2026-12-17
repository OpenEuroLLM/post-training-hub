"""Protocol tests use an explicitly fake runtime; no GPU qualification claim."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prelude_hub.errors import HubError
from prelude_hub.gpu_training import (ADAPTER, STATE_FILES, file_entry, runtime_identity, train,
                                      validate_request, verify_checkpoint_files, verify_files)
from prelude_hub.identity import canonical_json, digest
from prelude_hub.settings import parameters
from prelude_hub.training import _request, training_schedule, validate_training_result
from prelude_hub import gpu_worker


def runtime():
    return {"schema_version": 1, "dtype": "float32", "model": {"kind": "synthetic_gpt2",
        "vocab_size": 32, "hidden_size": 8, "layers": 1, "heads": 2}}


def request(*, parent=None, continuation="fresh", settings=None, **overrides):
    rows = [{"record_id": "a", "variant_id": "a0", "input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"record_id": "b", "variant_id": "b0", "input_ids": [1, 4], "labels": [-100, 4]}]
    lock = {"steps": 3, "seed": 7, "gpu_runtime": digest(runtime_identity(runtime())),
            "training_config": parameters(settings), "schema_version": 2}
    lock.update(overrides)
    prepared = {"examples": rows, "receipt": {"schema_version": 1, "examples_digest": digest(rows)}}
    return _request(lock, prepared, "fixture-attempt", "row", parent, continuation, None, False)


def fake_runner(req, config, directory, *, parent_directory, stop_after_steps):
    """Fabricated model bytes test boundary verification only; never GPU evidence."""
    drawn, _, _, prior = training_schedule(req)
    rows = drawn if stop_after_steps is None else drawn[:stop_after_steps]
    points = []
    for index, row in enumerate(rows, start=1):
        denominator = sum(label != -100 for label in row["labels"])
        points.append({"optimizer_step": prior + index, "attempt_input_tokens": sum(len(x["input_ids"]) for x in rows[:index]),
            "attempt_supervised_tokens": sum(sum(label != -100 for label in x["labels"]) for x in rows[:index]),
            "loss": 2.0, "loss_numerator": 2.0 * denominator, "loss_denominator": denominator,
            "learning_rate": parameters(req["lock"].get("training_config"))["learning_rate"],
            "observed_at": (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index)).isoformat()})
    checkpoint = directory / f"checkpoint-{prior + len(rows)}"
    checkpoint.mkdir()
    for name in STATE_FILES | {"model.safetensors"}:
        (checkpoint / name).write_bytes(b"Explicitly fabricated CPU protocol fixture; not model weights.")
    (checkpoint / "trainer_state.json").write_bytes(canonical_json({"global_step": prior + len(rows)}))
    (directory / "native-training.json").write_bytes(canonical_json({"effective": parameters(req["lock"].get("training_config"))}))
    return {"series": points, "rows": [digest({key: row[key] for key in ("input_ids", "labels")}) for row in rows],
        "initial_parameter_sample": "fake-before", "final_parameter_sample": "fake-after",
        "checkpoint_directory": str(checkpoint), "device": {"type": "cuda", "count": 1, "name": "FAKE UNIT TEST DEVICE"},
        "versions": config.get("packages", {"fixture": "CPU protocol only"})}


def test_actual_contract_and_checkpoint_bytes(tmp_path):
    req = request()
    result = train(req, runtime(), tmp_path, runner=fake_runner)
    validate_training_result(req, result)
    checkpoint = result["checkpoint"]
    retained = tmp_path / checkpoint["runtime"]["checkpoint_directory"]
    verify_checkpoint_files(checkpoint, retained)
    assert checkpoint["runtime"]["adapter"] == ADAPTER
    assert checkpoint["runtime"]["synthetic_model"] is True
    assert result["consumption"]["input_tokens"] == 8
    assert result["consumption"]["supervised_tokens"] == 5
    assert result["telemetry"]["loss_definition"].startswith("causal-next-token")
    (retained / "optimizer.pt").write_bytes(b"corruption")
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        verify_checkpoint_files(checkpoint, retained)


def test_partial_resume_fork_and_coarse_consumption(tmp_path):
    initial = train(request(), runtime(), tmp_path / "initial", runner=fake_runner, stop_after_steps=1)
    parent = initial["checkpoint"]
    parent_dir = tmp_path / "initial" / parent["runtime"]["checkpoint_directory"]
    resumed_req = request(parent=parent, continuation="resume")
    resumed = train(resumed_req, runtime(), tmp_path / "resume", runner=fake_runner, parent_directory=parent_dir)
    assert resumed["consumption"]["committed_steps"] == 2
    assert resumed["consumption"]["committed_occurrences"][0]["record_id"] == "b"
    assert resumed["checkpoint"]["full_state"]["optimizer"]["steps"] == 3
    fork_req = request(parent=parent, continuation="fork", steps=1)
    fork_req["granularity"] = "checkpoint"
    fork = train(fork_req, runtime(), tmp_path / "fork", runner=fake_runner, parent_directory=parent_dir)
    assert fork["consumption"]["committed_occurrences"] is None
    assert fork["checkpoint"]["full_state"]["optimizer"]["steps"] == 1
    assert fork["checkpoint"]["parents"] == [parent["checkpoint_id"]]


def test_legacy_request_still_verifies_native_configuration(tmp_path):
    req = request()
    req["lock"].pop("training_config")
    req["lock"].pop("schema_version")
    req = _request(req["lock"], req["prepared"], req["attempt_id"], "row", None, "fresh", None, False)
    result = train(req, runtime(), tmp_path, runner=fake_runner)
    assert result["schema_version"] == 1
    assert "configuration_receipt" not in result
    assert (tmp_path / "native-training.json").is_file()


@pytest.mark.parametrize("bad", [None, {}, {"schema_version": True}, {"schema_version": 1, "dtype": [], "model": {}}])
def test_runtime_schema_rejects_malformed(bad):
    with pytest.raises(HubError, match="GPU_RUNTIME"):
        runtime_identity(bad)


@pytest.mark.parametrize("change", [{"heads": 3}, {"layers": 0}, {"vocab_size": True}, {"unknown": 1}, {"kind": "online"}])
def test_synthetic_runtime_constraints(change):
    config = runtime()
    config["model"].update(change)
    with pytest.raises(HubError, match="GPU_RUNTIME"):
        runtime_identity(config)


def test_pretrained_identity_excludes_locator_only(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"pinned fixture")
    files = {name: file_entry(tmp_path / name) for name in ("config.json", "model.safetensors")}
    config = {"schema_version": 1, "dtype": "bfloat16", "model": {"kind": "local_pretrained",
        "path": str(tmp_path), "revision": "a" * 40, "files": files}}
    identity = runtime_identity(config)
    moved = deepcopy(config)
    moved["model"]["path"] = "/another/site"
    assert runtime_identity(moved) == identity
    assert "path" not in identity["model"] and "path" in config["model"]
    verify_files(tmp_path, files)
    config["model"]["revision"] = "main"
    with pytest.raises(HubError, match="GPU_RUNTIME"):
        runtime_identity(config)


@pytest.mark.parametrize("change,code", [({"simulation": True}, "GPU_REQUEST"), ({"fault": "exit"}, "GPU_REQUEST")])
def test_only_real_unchanged_requests(change, code):
    req = request()
    req.update(change)
    with pytest.raises(HubError, match=code):
        validate_request(req, runtime())


@pytest.mark.parametrize("overrides,code", [({"gpu_runtime": "wrong"}, "GPU_RUNTIME_BINDING"),
    ({"seed": True}, "GPU_SEED"), ({"seed": -1}, "GPU_SEED")])
def test_locked_runtime_and_seed(overrides, code):
    with pytest.raises(HubError, match=code):
        validate_request(request(**overrides), runtime())


@pytest.mark.parametrize("settings", [{"packing": True}, {"micro_batch_size": 2}, {"gradient_accumulation": 2}])
def test_unsupported_framework_semantics(settings):
    with pytest.raises(HubError, match="GPU_UNSUPPORTED"):
        validate_request(request(settings=settings), runtime())


@pytest.mark.parametrize("update,code", [({"labels": [1, 2, 3]}, "GPU_CAUSAL_MASK"),
    ({"attention_mask": [1, 0, 1]}, "GPU_CAUSAL_MASK"),
    ({"input_ids": [1], "labels": [1]}, "GPU_CAUSAL_MASK"),
    ({"input_ids": [1, 32, 3], "labels": [-100, 32, 3]}, "GPU_VOCABULARY")])
def test_causal_loss_labels_and_vocabulary(update, code):
    req = request()
    req["prepared"]["examples"][0].update(update)
    req["prepared"]["receipt"]["examples_digest"] = digest(req["prepared"]["examples"])
    req = _request(req["lock"], req["prepared"], req["attempt_id"], "row", None, "fresh", None, False)
    with pytest.raises(HubError, match=code):
        validate_request(req, runtime())


@pytest.mark.parametrize("limit", [True, 0, 4, 1.5])
def test_invalid_partial_limit(tmp_path, limit):
    with pytest.raises(HubError, match="GPU_STOP_LIMIT"):
        train(request(), runtime(), tmp_path, runner=fake_runner, stop_after_steps=limit)


def test_parent_directory_and_runtime_binding(tmp_path):
    with pytest.raises(HubError, match="GPU_PARENT"):
        train(request(), runtime(), tmp_path, runner=fake_runner, parent_directory=tmp_path)
    result = train(request(), runtime(), tmp_path / "first", runner=fake_runner, stop_after_steps=1)
    parent = result["checkpoint"]
    with pytest.raises(HubError, match="GPU_PARENT"):
        train(request(parent=parent, continuation="resume"), runtime(), tmp_path, runner=fake_runner)
    parent["runtime"]["runtime_id"] = "different"
    parent["checkpoint_id"] = digest({k: v for k, v in parent.items() if k != "checkpoint_id"})
    with pytest.raises(HubError, match="GPU_PARENT"):
        train(request(parent=parent, continuation="fork"), runtime(), tmp_path, runner=fake_runner,
              parent_directory=tmp_path / "first" / parent["runtime"]["checkpoint_directory"])


@pytest.mark.parametrize("mutation,code", [
    (lambda observed: observed.update(rows=[]), "GPU_EXECUTION_EVIDENCE"),
    (lambda observed: observed.update(series=[]), "GPU_EXECUTION_EVIDENCE"),
    (lambda observed: observed.update(final_parameter_sample=observed["initial_parameter_sample"]), "GPU_EXECUTION_EVIDENCE"),
    (lambda observed: observed["device"].update(type="cpu"), "GPU_EXECUTION_EVIDENCE"),
    (lambda observed: observed["device"].update(count=2), "GPU_EXECUTION_EVIDENCE"),
    (lambda observed: observed.update(checkpoint_directory="/tmp"), "GPU_CHECKPOINT"),
])
def test_runtime_observations_are_independently_checked(tmp_path, mutation, code):
    def changed(*args, **kwargs):
        observed = fake_runner(*args, **kwargs)
        mutation(observed)
        return observed
    with pytest.raises(HubError, match=code):
        train(request(), runtime(), tmp_path, runner=changed)


def test_native_configuration_not_echoed_from_request(tmp_path):
    def changed(req, config, directory, **kwargs):
        observed = fake_runner(req, config, directory, **kwargs)
        native = json.loads((directory / "native-training.json").read_text())
        native["effective"]["learning_rate"] *= 2
        (directory / "native-training.json").write_bytes(canonical_json(native))
        return observed
    with pytest.raises(HubError, match="CONFIG_EFFECTIVE_MISMATCH"):
        train(request(), runtime(), tmp_path, runner=changed)


def test_native_checkpoint_requires_safetensors_even_when_producer_succeeds(tmp_path):
    def pickle_only(req, config, directory, **kwargs):
        observed = fake_runner(req, config, directory, **kwargs)
        checkpoint = Path(observed["checkpoint_directory"])
        (checkpoint / "model.safetensors").rename(checkpoint / "pytorch_model.bin")
        return observed
    with pytest.raises(HubError, match="GPU_CHECKPOINT"):
        train(request(), runtime(), tmp_path, runner=pickle_only)


@pytest.mark.parametrize("name", ["../escape", "a/../escape", "/absolute", "a\\b", "", ".", "a//b"])
def test_retained_manifest_rejects_path_escape(tmp_path, name):
    with pytest.raises(HubError, match="GPU_CHECKPOINT_FILES"):
        verify_files(tmp_path, {name: {"sha256": "sha256:" + "a" * 64, "bytes": 1}})


def test_retained_file_inventory_symlinks_and_state(tmp_path):
    with pytest.raises(HubError, match="GPU_CHECKPOINT_FILES"):
        verify_files(tmp_path / "absent", {})
    path = tmp_path / "file"
    path.write_bytes(b"content")
    manifest = {"file": file_entry(path)}
    (tmp_path / "extra").write_bytes(b"extra")
    with pytest.raises(HubError, match="GPU_CHECKPOINT_FILES"):
        verify_files(tmp_path, manifest)
    verify_files(tmp_path, manifest, exact=False)
    path.unlink()
    path.symlink_to(tmp_path / "extra")
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        verify_files(tmp_path, manifest)
    with pytest.raises(HubError, match="GPU_CHECKPOINT"):
        verify_checkpoint_files({"simulation": True}, tmp_path)
    bad = {"simulation": False}
    bad["checkpoint_id"] = digest(bad)
    with pytest.raises(HubError, match="GPU_CHECKPOINT"):
        verify_checkpoint_files(bad, tmp_path)


def test_native_state_cannot_claim_different_step(tmp_path):
    result = train(request(), runtime(), tmp_path, runner=fake_runner)
    checkpoint = result["checkpoint"]
    retained = tmp_path / checkpoint["runtime"]["checkpoint_directory"]
    (retained / "trainer_state.json").write_bytes(canonical_json({"global_step": 9}))
    checkpoint["files"]["trainer_state.json"] = file_entry(retained / "trainer_state.json")
    checkpoint["checkpoint_id"] = digest({k: v for k, v in checkpoint.items() if k != "checkpoint_id"})
    with pytest.raises(HubError, match="GPU_CHECKPOINT"):
        verify_checkpoint_files(checkpoint, retained)


def test_worker_publishes_validated_receipt_and_preserves_failures(tmp_path, monkeypatch, capsys):
    config_path, request_path, output = (tmp_path / name for name in ("runtime.json", "request.json", "result.json"))
    config_path.write_bytes(canonical_json(runtime()))
    request_path.write_bytes(canonical_json(request()))
    monkeypatch.setattr(gpu_worker, "run_transformers", fake_runner)
    argv = ["--runtime", str(config_path), "--request", str(request_path), "--output", str(output), "--stop-after-steps", "1"]
    assert gpu_worker.main(argv) == 0
    assert json.loads(output.read_text())["consumption"]["committed_steps"] == 1
    output.unlink()
    assert gpu_worker.main([*argv[:-2], "--stop-after-steps", "0"]) == 2
    assert not output.exists()
    assert json.loads((tmp_path / "gpu-failure.json").read_text())["code"] == "GPU_STOP_LIMIT"
    assert "GPU_STOP_LIMIT" in capsys.readouterr().out


def test_native_model_configuration_uses_framework_json_serializer():
    from transformers import GPT2Config
    config = GPT2Config(vocab_size=32, n_embd=8, n_head=2, n_layer=1)
    assert set(config.to_dict()["id2label"]) == {0, 1}
    args = SimpleNamespace(to_dict=lambda: {"learning_rate": 0.001}, learning_rate=0.001,
                           per_device_train_batch_size=1, gradient_accumulation_steps=1)
    native = gpu_worker.native_configuration(args, config, {"sequence_length": 128})
    assert native["model_config"]["id2label"] == {"0": "LABEL_0", "1": "LABEL_1"}
    assert json.loads(canonical_json(native)) == native


@pytest.mark.parametrize("packages", [None, {}, {"torch": "2.9.0"},
    {"torch": "2.9.0", "transformers": "4.57.3", "accelerate": "1.12.0", "other": "1"},
    {"torch": ">=2.9.0", "transformers": "4.57.3", "accelerate": "1.12.0"},
    {"torch": "2.9.0", "transformers": "", "accelerate": "1.12.0"},
    {"torch": "2.9.0", "transformers": "4.57.3", "accelerate": True}])
def test_software_pins_require_complete_exact_versions(packages):
    config = {**runtime(), "packages": packages}
    with pytest.raises(HubError, match="GPU_PACKAGES"):
        runtime_identity(config)


def test_software_pins_affect_lock_identity_and_verified_receipt(tmp_path):
    config = {**runtime(), "packages": {"torch": "2.9.0+rocm7", "transformers": "4.57.3", "accelerate": "1.12.0"}}
    assert digest(runtime_identity(config)) != digest(runtime_identity(runtime()))
    req = request(gpu_runtime=digest(runtime_identity(config)))
    result = train(req, config, tmp_path / "pinned", runner=fake_runner)
    assert result["checkpoint"]["runtime"]["versions"] == config["packages"]
    def changed(*args, **kwargs):
        observed = fake_runner(*args, **kwargs)
        observed["versions"] = {**observed["versions"], "torch": "changed"}
        return observed
    with pytest.raises(HubError, match="GPU_PACKAGES"):
        train(req, config, tmp_path / "changed", runner=changed)
    with pytest.raises(HubError, match="GPU_RUNTIME_BINDING"):
        validate_request(request(), config)
