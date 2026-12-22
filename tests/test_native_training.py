"""Native output collection against the pinned upstream's directory convention."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import tracemalloc

import pytest
import yaml

from prelude_hub import campaign, native_training as native
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from test_campaign import inputs as inputs
from test_consumer import tokenizer as tokenizer
from test_native_handoff import native as native_handoff_fixture

native_inputs = native_handoff_fixture


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))


@pytest.fixture
def prepared(inputs):
    path, binding, handoff = inputs
    campaign.prepare_campaign(path, binding, handoff)
    manifest = json.loads((handoff / "manifest.json").read_text())
    run = Path(manifest["run_directory"])
    output = handoff.parent / "collection"
    return handoff, run, output


@pytest.fixture
def streamed_prepared(native_inputs):
    path, binding, handoff = native_inputs
    campaign.prepare_campaign(path, binding, handoff)
    manifest = native._json(handoff / "manifest.json")
    return handoff, Path(manifest["run_directory"]), handoff.parent / "collection"


def test_collection_retains_streamed_examples_without_original_handoff(streamed_prepared):
    handoff, _, output = streamed_prepared
    reference = native._json(handoff / "preparation.json")
    expected = (handoff / reference["examples_file"]).read_bytes()
    result = native.collect_training(handoff, output)
    shutil.rmtree(handoff)

    reference = native._json(output / "handoff/preparation.json")
    retained = output / "handoff" / reference["examples_file"]
    assert retained.read_bytes() == expected
    examples = [json.loads(line) for line in retained.read_bytes().splitlines()]
    assert len(examples) == reference["example_count"] == 3
    assert digest(examples) == reference["receipt"]["examples_digest"]
    assert all(example["input_ids"] and any(example["assistant_masks"]) for example in examples)
    assert native.file_entry(retained) == reference["examples_pin"]
    assert result["retained_files"]["handoff/" + reference["examples_file"]] == reference["examples_pin"]
    report = native._json(output / "report.json")
    assert report["collection_id"] == digest({k: v for k, v in report.items() if k != "collection_id"})
    assert native._inventory(output) == {**report["retained_files"], "report.json": native.file_entry(output / "report.json")}


def test_collection_keeps_legacy_inline_examples_without_sidecar(prepared):
    handoff, _, output = prepared
    original = native._json(handoff / "preparation.json")
    assert "examples" in original and "examples_file" not in original
    result = native.collect_training(handoff, output)
    shutil.rmtree(handoff)
    assert native._json(output / "handoff/preparation.json") == original
    assert "handoff/preparation-examples.jsonl" not in result["retained_files"]


@pytest.mark.parametrize("change", ["missing", "mutated"])
def test_collection_rejects_missing_or_mutated_streamed_examples(streamed_prepared, change):
    handoff, _, output = streamed_prepared
    sidecar = handoff / native._json(handoff / "preparation.json")["examples_file"]
    if change == "missing":
        sidecar.unlink()
    else:
        with sidecar.open("ab") as stream:
            stream.write(b"\n")
    with pytest.raises(HubError):
        native.collect_training(handoff, output)
    assert not output.exists()


@pytest.mark.parametrize("change", ["pin", "no_pin", "missing_name", "unsafe_name", "kind", "version"])
def test_streamed_reference_must_match_handoff_pins(streamed_prepared, change):
    handoff, _, output = streamed_prepared
    reference = native._json(handoff / "preparation.json")
    if change == "pin":
        reference["examples_pin"]["sha256"] = "sha256:" + "0" * 64
    elif change == "no_pin":
        reference.pop("examples_pin")
    elif change == "missing_name":
        reference["examples_file"] = "missing.jsonl"
    elif change == "unsafe_name":
        reference["examples_file"] = "../outside.jsonl"
    elif change == "kind":
        reference["kind"] = "different_reference"
    else:
        reference["schema_version"] = 2.0
    write_json(handoff / "preparation.json", reference)
    manifest = native._json(handoff / "manifest.json")
    manifest["files"]["preparation.json"] = native.file_entry(handoff / "preparation.json")
    manifest["handoff_id"] = digest({k: v for k, v in manifest.items() if k != "handoff_id"})
    write_json(handoff / "manifest.json", manifest)
    with pytest.raises(HubError, match="examples file matching its handoff content pin"):
        native.collect_training(handoff, output)
    assert not output.exists()
    assert not list(output.parent.glob(".pending-native-*"))


def test_streamed_examples_copy_mutation_cannot_survive_reversion(streamed_prepared, monkeypatch):
    handoff, _, output = streamed_prepared
    sidecar = handoff / native._json(handoff / "preparation.json")["examples_file"]
    before = sidecar.read_bytes()
    original = native._file_metadata

    def changed_copy(path, destination=None):
        if path == sidecar:
            path.write_bytes(before + b"\n")
            try:
                return original(path, destination)
            finally:
                path.write_bytes(before)
        return original(path, destination)

    monkeypatch.setattr(native, "_file_metadata", changed_copy)
    with pytest.raises(HubError, match="Copied preparation examples differ"):
        native.collect_training(handoff, output)
    assert sidecar.read_bytes() == before and not output.exists()
    assert not list(output.parent.glob(".pending-native-*"))


def write_run(handoff, run, *, step=2, metrics=True, receipt=True, exit_code=0):
    run.mkdir()
    config = yaml.safe_load((handoff / "config.yaml").read_text())
    # Native PostTrainingConfig.save expands defaults in its frozen config.
    config["debug"] = {"enabled": False}
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    checkpoint = run / f"checkpoints/checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    write_json(checkpoint / "config.json", {"model_type": "fixture", "vocab_size": 32})
    write_json(checkpoint / "tokenizer_config.json", {"tokenizer_class": "PreTrainedTokenizerFast"})
    write_json(checkpoint / "tokenizer.json", {"version": "1.0", "model": {"type": "WordLevel"}})
    write_json(
        checkpoint / "trainer_state.json",
        {
            "global_step": step,
            "max_steps": 2,
            "log_history": [{"loss": 1.5, "step": step}],
            "is_world_process_zero": True,
        },
    )
    # These are opaque synthetic bytes. Collection inventories them and must
    # never pretend that this proves loadability, optimization or resume safety.
    for name in ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (checkpoint / name).write_bytes(b"synthetic checkpoint fixture")
    (run / "logs").mkdir()
    (run / "logs/train.log").write_text("Training complete.\n")
    if metrics:
        write_json(
            run / "checkpoints/train_results.json", {"train_loss": 1.5, "train_runtime": 0.25}
        )
    if receipt:
        manifest = json.loads((handoff / "manifest.json").read_text())
        write_json(
            run / "process-result.json",
            {
                "schema_version": 1,
                "kind": "native_process_result",
                "handoff_id": manifest["handoff_id"],
                "run_directory": str(run),
                "exit_code": exit_code,
                "simulation": True,
            },
        )
    return checkpoint


def test_collect_retains_native_details_without_promoting_rows_or_runtime(prepared):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    result = native.collect_training(handoff, output)
    assert result["status"] == "completed" and result["simulation"] is True
    assert result["runtime"] is result["model_provenance"] is None
    assert result["release_eligible"] is result["runtime_qualified"] is False
    assert result["consumption"] == {
        "granularity": "checkpoint_step_only",
        "rows": None,
        "tokens": None,
        "max_observed_global_step": 2,
    }
    saved = result["checkpoints"][0]
    assert result["schema_version"] == 2
    assert "log_history" not in saved["trainer_state"]
    assert saved["trainer_history"] == {"entries": 1, "last_entry": {"loss": 1.5, "step": 2}}
    assert saved["trainer_state_file"] == {
        "path": "native/checkpoints/checkpoint-2/trainer_state.json",
        **native.file_entry(checkpoint / "trainer_state.json"),
    }
    assert saved["required_files_observed"] is True and saved["resume_qualified"] is False
    assert "optimizer.pt" in saved["files"] and "tokenizer.json" in saved["tokenizer_files"]
    assert (output / "native/checkpoints/checkpoint-2/trainer_state.json").is_file()
    assert not (output / "native/checkpoints/checkpoint-2/model.safetensors").exists()
    assert (checkpoint / "model.safetensors").read_bytes() == b"synthetic checkpoint fixture"
    report = json.loads((output / "report.json").read_text())
    assert report["collection_id"] == digest(
        {key: value for key, value in report.items() if key != "collection_id"}
    )
    before = (output / "report.json").read_bytes()
    with pytest.raises(HubError, match="never overwritten"):
        native.collect_training(handoff, output)
    assert (output / "report.json").read_bytes() == before


def test_native_dataset_defaults_preserve_submitted_configuration(prepared):
    handoff, run, output = prepared
    write_run(handoff, run)
    path = run / 'config.yaml'
    config = yaml.safe_load(path.read_text())
    config['data']['datasets'][0].update(data_dir=None, subset=None)
    path.write_text(yaml.safe_dump(config))
    result = native.collect_training(handoff, output)
    assert result['status'] == 'completed'
    assert result['native_frozen_configuration']['data']['datasets'][0]['subset'] is None
    assert 'subset' not in result['submitted_configuration']['data']['datasets'][0]


@pytest.mark.parametrize("exit_code, status", [(0, "completed"), (73, "not_started")])
def test_version_two_source_inventory_accepts_empty_python_packages(prepared, exit_code, status):
    from prelude_hub.pinned_files import file_entry
    handoff, run, output = prepared
    source = handoff / "producer/src/post_training/callbacks/__init__.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"")
    manifest = json.loads((handoff / "manifest.json").read_text())
    manifest["schema_version"] = 2
    manifest["files"][source.relative_to(handoff).as_posix()] = file_entry(source)
    manifest["handoff_id"] = digest({key: value for key, value in manifest.items() if key != "handoff_id"})
    write_json(handoff / "manifest.json", manifest)
    write_run(handoff, run, exit_code=exit_code)
    report = native.collect_training(handoff, output, execution_receipt=run / "process-result.json")
    assert report["status"] == status
    assert report["checkpoints"][0]["required_files_observed"]


@pytest.mark.parametrize('actual', [None, [], [{'a': 2}], [{'a': True}], [{'a': 1}, {'a': 1}]])
def test_native_default_expansion_cannot_change_list_length_values_or_types(actual):
    assert not native._contains([{'a': 1}], actual)


def test_native_dataset_order_must_still_match():
    assert not native._contains([{'name': 'a'}, {'name': 'b'}], [{'name': 'b'}, {'name': 'a'}])


@pytest.mark.parametrize(
    "mode,status",
    [
        ("missing", "missing"),
        ("empty", "missing"),
        ("partial", "partial"),
        ("no_exit", "partial"),
        ("nonzero", "failed"),
        ("failed_before_config", "failed"),
    ],
)
def test_collection_preserves_observed_lifecycle_without_inventing_exit(prepared, mode, status):
    handoff, run, output = prepared
    if mode == "empty":
        run.mkdir()
    elif mode not in {"missing"}:
        write_run(
            handoff,
            run,
            step=1 if mode == "partial" else 2,
            receipt=mode != "no_exit",
            exit_code=7 if mode in {"nonzero", "failed_before_config"} else 0,
        )
        if mode == "failed_before_config":
            (run / "config.yaml").unlink()
    result = native.collect_training(handoff, output)
    assert result["status"] == status
    if mode in {"missing", "empty", "no_exit"}:
        assert result["execution"] is result["simulation"] is None
    if mode == "no_exit":
        assert result["native_training_returned"] is True


def test_inference_and_sharded_checkpoints_bind_index_and_shards(prepared):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    (checkpoint / "model.safetensors").unlink()
    for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        (checkpoint / name).write_bytes(b"fixture shard")
    write_json(
        checkpoint / "model.safetensors.index.json",
        {
            "metadata": {"total_size": 26},
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            },
        },
    )
    inference = run / "inference_checkpoints/step-2"
    inference.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (inference / name).write_bytes((checkpoint / name).read_bytes())
    (inference / "pytorch_model.bin").write_bytes(b"opaque legacy weights")
    result = native.collect_training(handoff, output)
    assert len(result["checkpoints"]) == 2
    assert result["checkpoints"][0]["indexes"] == ["model.safetensors.index.json"]
    assert result["checkpoints"][1]["kind"] == "inference"
    assert result["checkpoints"][1]["trainer_global_step"] is None


@pytest.mark.parametrize(
    "missing", ["model.safetensors", "config.json", "trainer_state.json", "tokenizer.json"]
)
def test_partial_checkpoint_never_becomes_completed(prepared, missing):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    (checkpoint / missing).unlink()
    result = native.collect_training(handoff, output)
    assert result["status"] == "partial"
    assert result["checkpoints"][0]["required_files_observed"] is False


def test_missing_index_shard_is_explicit_partial_evidence(prepared):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    write_json(
        checkpoint / "model.safetensors.index.json", {"weight_map": {"a": "missing.safetensors"}}
    )
    result = native.collect_training(handoff, output)
    assert result["status"] == "partial"
    assert result["checkpoints"][0]["missing_shards"] == ["missing.safetensors"]


@pytest.mark.parametrize(
    "change",
    ["config", "step", "boolean_step", "index", "escape", "receipt", "nan", "broken", "list"],
)
def test_invalid_native_controls_remain_evidence_but_bindings_stay_strict(prepared, change):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    if change == "config":
        config = yaml.safe_load((run / "config.yaml").read_text())
        config["training"]["learning_rate"] = 0.5
        (run / "config.yaml").write_text(yaml.safe_dump(config))
    elif change in {"step", "boolean_step"}:
        write_json(
            checkpoint / "trainer_state.json", {"global_step": 1 if change == "step" else True}
        )
    elif change in {"index", "escape"}:
        write_json(
            checkpoint / "model.safetensors.index.json",
            {"weight_map": {} if change == "index" else {"a": "../../foreign.safetensors"}},
        )
    elif change == "receipt":
        receipt = json.loads((run / "process-result.json").read_text())
        receipt["run_directory"] = str(run.parent)
        write_json(run / "process-result.json", receipt)
    else:
        raw = {"nan": b'{"train_loss":NaN}', "broken": b"{broken", "list": b"[]"}[change]
        (run / "checkpoints/train_results.json").write_bytes(raw)
    if change in {"config", "receipt"}:
        with pytest.raises(HubError):
            native.collect_training(handoff, output)
        assert not output.exists()
    else:
        result = native.collect_training(handoff, output)
        assert result["status"] == "partial"
        assert result["parse_issues"] or result["checkpoints"][0]["parse_issues"]


@pytest.mark.parametrize(
    "change", ["identity", "owner", "config_bytes", "extra_file", "run_path", "name", "output_root"]
)
def test_invalid_handoff_or_run_ownership_is_rejected(prepared, change):
    handoff, run, output = prepared
    manifest = json.loads((handoff / "manifest.json").read_text())
    if change == "identity":
        manifest["handoff_id"] = "sha256:" + "f" * 64
    elif change == "owner":
        manifest["training_owner"]["revision"] = "f" * 40
    elif change == "config_bytes":
        (handoff / "config.yaml").write_text("changed")
    elif change == "extra_file":
        (handoff / "surprise.txt").write_text("not prepared")
    elif change == "run_path":
        manifest["run_directory"] = str(run.parent / "other-run")
    elif change == "output_root":
        manifest["local_paths"]["output_root"] = str(run.parent / "other")
    else:
        config = yaml.safe_load((handoff / "config.yaml").read_text())
        config["run_name"] = "../escape"
        (handoff / "config.yaml").write_text(yaml.safe_dump(config))
        manifest["files"]["config.yaml"] = native.file_entry(handoff / "config.yaml")
    if change != "identity":
        manifest["handoff_id"] = digest(
            {key: value for key, value in manifest.items() if key != "handoff_id"}
        )
    write_json(handoff / "manifest.json", manifest)
    with pytest.raises(HubError):
        native.collect_training(handoff, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "change", ["handoff", "run", "file", "directory", "overlap", "not_directory"]
)
def test_collection_rejects_symlinks_and_source_output_overlap(prepared, change):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    if change in {"handoff", "run"}:
        root = handoff if change == "handoff" else run
        moved = root.with_name(root.name + "-real")
        root.rename(moved)
        root.symlink_to(moved, target_is_directory=True)
    elif change in {"file", "directory"}:
        (checkpoint / "foreign").symlink_to(
            handoff if change == "directory" else handoff / "config.yaml"
        )
    elif change == "overlap":
        output = run / "collection"
    else:
        import shutil

        shutil.rmtree(run)
        run.write_text("not a directory")
    with pytest.raises(HubError):
        native.collect_training(handoff, output)


def test_active_native_launcher_prevents_collection(prepared):
    handoff, run, output = prepared
    lock_path = run.parent / ("." + run.name + ".handoff.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(HubError, match="owns this run"):
            native.collect_training(handoff, output)
    assert not output.exists()


def test_publication_race_preserves_other_winner(prepared, monkeypatch):
    handoff, _, output = prepared

    @contextmanager
    def winner(_):
        output.mkdir()
        (output / "winner").write_text("keep")
        yield

    monkeypatch.setattr(native, "_publication_lock", winner)
    with pytest.raises(HubError, match="Another publisher"):
        native.collect_training(handoff, output)
    assert (output / "winner").read_text() == "keep"
    assert not list(output.parent.glob(".pending-native-*"))


def test_file_changing_during_copy_is_rejected(prepared, monkeypatch):
    handoff, run, output = prepared
    write_run(handoff, run)
    original = native._file_metadata

    def changing(path, destination=None):
        result = original(path, destination)
        if path.name == "train_results.json":
            result["size"] += 1
        return result

    monkeypatch.setattr(native, "_file_metadata", changing)
    with pytest.raises(HubError, match="changed during collection"):
        native.collect_training(handoff, output)
    assert not output.exists() and not list(output.parent.glob(".pending-native-*"))


def test_file_added_during_collection_is_rejected(prepared, monkeypatch):
    handoff, run, output = prepared
    write_run(handoff, run)
    original = native._inventory
    calls = 0

    def changing(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            (run / "late.txt").write_text("writer still active")
        return original(path)

    monkeypatch.setattr(native, "_inventory", changing)
    with pytest.raises(HubError, match="outputs changed"):
        native.collect_training(handoff, output)
    assert not output.exists()


def test_large_control_and_many_files_are_retained(prepared):
    handoff, run, output = prepared
    write_run(handoff, run)
    for number in range(4100):
        (run / f"opaque-{number}.bin").write_bytes(b"fixture")
    target = run / "logs/train.log"
    with target.open("wb") as stream:
        for _ in range(17):
            stream.write(b"x" * 1024 * 1024)
    result = native.collect_training(handoff, output)
    assert result["status"] == "completed" and len(result["files"]) > 4096
    assert native.file_entry(output / "native/logs/train.log") == native.file_entry(target)


def test_large_trainer_history_is_streamed_and_fully_retained(prepared):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    target = checkpoint / "trainer_state.json"
    last = {"step": 2, "loss": 1.25, "diagnostic": "x" * 1024}
    entry = json.dumps(last).encode()
    with target.open("wb") as stream:
        stream.write(b'{"global_step":2,"log_history":[')
        for index in range(17000):
            stream.write((b"," if index else b"") + entry)
        stream.write(b'],"max_steps":2}')
    assert target.stat().st_size > 16 * 1024 * 1024
    tracemalloc.start()
    try:
        state, history = native._trainer_state(target)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024 * 1024
    assert state == {"global_step": 2, "max_steps": 2}
    assert history == {"entries": 17000, "last_entry": last}
    result = native.collect_training(handoff, output)
    assert result["status"] == "completed"
    saved = result["checkpoints"][0]
    assert saved["trainer_history"] == history
    assert native.file_entry(output / saved["trainer_state_file"]["path"]) == native.file_entry(target)
    assert (output / "report.json").stat().st_size < 100_000


@pytest.mark.parametrize("history", [[], [None, 3, True, "text"], [[1, {"inner": [2]}]], [{"nested": {"a": 1}}, {"last": []}]])
def test_streamed_history_preserves_last_entry_and_other_state(tmp_path, history):
    path = tmp_path / "state.json"
    original = {"global_step": 2, "log_history": history, "callback": {"log_history": [1]}, "epoch": 1.5}
    write_json(path, original)
    state, summary = native._trainer_state(path)
    assert state == {key: value for key, value in original.items() if key != "log_history"}
    assert summary == {"entries": len(history), "last_entry": history[-1] if history else None}


@pytest.mark.parametrize("raw", [
    b'{"global_step":2,"log_history":[{"loss":1,"loss":2}]}',
    b'{"global_step":2,"log_history":[{"nested":{"x":1,"x":2}}]}',
    b'{"global_step":2,"log_history":[],"log_history":[]}',
    b'{"global_step":2,"log_history":[{"loss":NaN}]}',
    b'{"global_step":2,"log_history":[{"loss":1e999}]}',
    b'{"global_step":2,"log_history":{}}',
    b'{"global_step":2,"log_history":[{"text":"\xff"}]}',
    b'{"global_step":2,"log_history":[',
    b'[]',
])
def test_invalid_streamed_state_is_retained_without_completion(prepared, raw):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    (checkpoint / "trainer_state.json").write_bytes(raw)
    result = native.collect_training(handoff, output)
    saved = result["checkpoints"][0]
    assert result["status"] == "partial" and saved["parse_issues"]
    assert saved["trainer_state"] is None
    assert (output / saved["trainer_state_file"]["path"]).read_bytes() == raw


@pytest.mark.parametrize("streaming", [False, True])
def test_json_mutation_during_parsing_is_rejected(tmp_path, monkeypatch, streaming):
    import ijson

    path = tmp_path / "state.json"
    path.write_text('{"global_step":2}')
    if streaming:
        original = ijson.parse

        def changed(*args, **kwargs):
            yield from original(*args, **kwargs)
            path.write_text('{"global_step":3}')

        monkeypatch.setattr(ijson, "parse", changed)
    else:
        original = json.load

        def changed(*args, **kwargs):
            value = original(*args, **kwargs)
            path.write_text('{"global_step":3}')
            return value

        monkeypatch.setattr(json, "load", changed)
    with pytest.raises(HubError, match="changed while"):
        (native._trainer_state if streaming else native._json)(path)


@pytest.mark.parametrize("raw", [b'{"x":NaN}', b'{"x":1e999}'])
def test_control_nonfinite_numbers_are_rejected(tmp_path, raw):
    path = tmp_path / "control.json"
    path.write_bytes(raw)
    with pytest.raises(HubError, match="finite"):
        native._json(path)


def test_valid_large_json_control_has_no_file_size_ceiling(tmp_path):
    path = tmp_path / "control.json"
    with path.open("wb") as stream:
        for _ in range(17):
            stream.write(b" " * 1024 * 1024)
        stream.write(b'{"control":true}')
    assert native._json(path) == {"control": True}


@pytest.mark.parametrize("encoding", ["utf-16", "utf-32"])
def test_native_control_requires_utf8(tmp_path, encoding):
    path = tmp_path / "control.json"
    path.write_bytes('{"global_step":2}'.encode(encoding))
    with pytest.raises(HubError, match="UTF-8"):
        native._json(path)


def test_staged_history_mutation_cannot_be_published(prepared, monkeypatch):
    handoff, run, output = prepared
    write_run(handoff, run)
    original = native._trainer_state

    def changed(path):
        result = original(path)
        path.write_text('{"global_step":2,"log_history":[]}')
        return result

    monkeypatch.setattr(native, "_trainer_state", changed)
    with pytest.raises(HubError):
        native.collect_training(handoff, output)
    assert not output.exists() and not list(output.parent.glob(".pending-native-*"))


def test_empty_native_log_is_retained(prepared):
    handoff, run, output = prepared
    write_run(handoff, run)
    (run / "logs/worker-stderr.log").write_bytes(b"")
    result = native.collect_training(handoff, output)
    assert result["status"] == "completed"
    assert result["retained_files"]["native/logs/worker-stderr.log"]["bytes"] == 0
    assert (output / "native/logs/worker-stderr.log").read_bytes() == b""


def test_training_to_evaluation_preserves_empty_native_logs(prepared):
    from prelude_hub import native_evaluation
    from test_native_evaluation import write_csv

    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    (run / "logs/stderr.log").write_bytes(b"")
    training = native.collect_training(handoff, output)
    attempt = output.parent / "evaluation-attempt"
    (attempt / "results").mkdir(parents=True)
    job = {"model_path": str(checkpoint), "task_path": "tiny", "n_shot": 0, "eval_suite": "lm_eval"}
    write_csv(attempt / "jobs.csv", [job])
    write_csv(attempt / "report.csv", [{"model_name": str(checkpoint), "task": "tiny", "n_shot": 0, "metric_name": "acc", "performance": 1.0}])
    write_json(attempt / "results/run_1.json", {
        "model_name": str(checkpoint), "results": {"tiny": {"acc,none": 1.0}},
        "n-shot": {"tiny": 0}, "n-samples": {"tiny": {"original": 1, "effective": 1}},
    })
    (attempt / "results/samples_tiny_1.jsonl").write_text('{"doc_id":0}\n')
    request = output.parent / "eval-request.json"
    write_json(request, {"schema_version": 1, "kind": "native_evaluation_request",
                        "owner": native_evaluation.OWNER, "training_collection_id": training["collection_id"],
                        "checkpoint": "checkpoints/checkpoint-2", "jobs": [job], "declared_simulation": True})
    retained = output.parent / "evaluation-evidence"
    evaluation = native_evaluation.collect_evaluation(output, "checkpoints/checkpoint-2", attempt, retained, request=request)
    name = "training/native/logs/stderr.log"
    assert evaluation["status"] == "reports_complete"
    assert evaluation["retained_files"][name]["bytes"] == 0
    assert (retained / name).read_bytes() == b""


def test_missing_handoff_and_unsafe_lock_fail_clearly(prepared):
    handoff, run, output = prepared
    with pytest.raises(HubError, match="existing prepared"):
        native.collect_training(handoff.parent / "absent", output)
    lock = run.parent / ("." + run.name + ".handoff.lock")
    os.mkfifo(lock)
    with pytest.raises(HubError, match="regular file"):
        native.collect_training(handoff, output)


def test_external_preflight_failure_receipt_without_native_run(prepared):
    handoff, run, output = prepared
    manifest = json.loads((handoff / "manifest.json").read_text())
    receipt = handoff.parent / "failed-process.json"
    write_json(
        receipt,
        {
            "schema_version": 1,
            "kind": "native_process_result",
            "handoff_id": manifest["handoff_id"],
            "run_directory": str(run),
            "exit_code": -9,
            "simulation": False,
        },
    )
    result = native.collect_training(handoff, output, execution_receipt=receipt)
    assert result["status"] == "failed" and result["simulation"] is False
    assert result["files"] == {} and not run.exists()
    assert result["consumption"]["max_observed_global_step"] is None
    assert (output / "execution/process-result.json").read_bytes() == receipt.read_bytes()


def test_conflicting_process_receipts_are_rejected(prepared):
    handoff, run, output = prepared
    write_run(handoff, run)
    value = json.loads((run / "process-result.json").read_text())
    value["exit_code"] = 7
    receipt = handoff.parent / "different-process.json"
    write_json(receipt, value)
    with pytest.raises(HubError, match="process results disagree"):
        native.collect_training(handoff, output, execution_receipt=receipt)
    assert not output.exists()


def test_handoff_simulation_marker_cannot_be_overridden_by_process(prepared):
    handoff, run, output = prepared
    manifest = json.loads((handoff / "manifest.json").read_text())
    manifest["simulation"] = True
    manifest["handoff_id"] = digest(
        {key: value for key, value in manifest.items() if key != "handoff_id"}
    )
    write_json(handoff / "manifest.json", manifest)
    write_run(handoff, run)
    value = json.loads((run / "process-result.json").read_text())
    value["simulation"] = False
    write_json(run / "process-result.json", value)
    assert native.collect_training(handoff, output)["simulation"] is True


def test_legacy_tokenizer_vocabulary_pair_is_bound(prepared):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    (checkpoint / "tokenizer.json").unlink()
    write_json(checkpoint / "vocab.json", {"hello": 0})
    (checkpoint / "merges.txt").write_text("# version: 0.2\n")
    assert (
        native.collect_training(handoff, output)["checkpoints"][0]["required_files_observed"]
        is True
    )


def test_duplicate_native_control_keys_are_retained_as_incomplete(prepared):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    (checkpoint / "trainer_state.json").write_bytes(b'{"global_step":1,"global_step":2}')
    result = native.collect_training(handoff, output)
    assert result["status"] == "partial"
    assert "keys must be unique" in result["checkpoints"][0]["parse_issues"][0]["reason"]
    assert (output / "native/checkpoints/checkpoint-2/trainer_state.json").read_bytes() == (
        checkpoint / "trainer_state.json"
    ).read_bytes()


@pytest.mark.parametrize(
    "mode",
    ["no_index", "missing_second", "gap", "different_totals", "unreferenced", "noncanonical"],
)
def test_incomplete_shard_layout_cannot_complete(prepared, mode):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    (checkpoint / "model.safetensors").unlink()
    names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    if mode == "gap":
        names = ["model-00001-of-00003.safetensors", "model-00003-of-00003.safetensors"]
    elif mode == "different_totals":
        names[1] = "model-00002-of-00003.safetensors"
    elif mode == "noncanonical":
        names = ["random.safetensors"]
    for name in names[:1] if mode == "missing_second" else names:
        (checkpoint / name).write_bytes(b"shard")
    if mode not in {"no_index", "noncanonical"}:
        write_json(
            checkpoint / "model.safetensors.index.json",
            {
                "weight_map": {
                    str(i): name
                    for i, name in enumerate(names[:1] if mode == "unreferenced" else names)
                }
            },
        )
    result = native.collect_training(handoff, output)
    assert result["status"] == "partial"
    assert result["checkpoints"][0]["required_files_observed"] is False
    assert result["checkpoints"][0]["parse_issues"]


@pytest.mark.parametrize(
    "name", ["manifest.json", "config.yaml", "command.json", "preparation.json"]
)
def test_handoff_copy_time_mutation_cannot_survive_reversion(prepared, monkeypatch, name):
    handoff, _, output = prepared
    original = native._file_metadata
    before = (handoff / name).read_bytes()

    def changed_copy(path, destination=None):
        if path == handoff / name:
            path.write_bytes(before + b"\n")
            try:
                return original(path, destination)
            finally:
                path.write_bytes(before)
        return original(path, destination)

    monkeypatch.setattr(native, "_file_metadata", changed_copy)
    with pytest.raises(HubError, match="Copied handoff bytes differ"):
        native.collect_training(handoff, output)
    assert (handoff / name).read_bytes() == before and not output.exists()


@pytest.mark.parametrize("mode", ["nan", "infinity", "oversized", "yaml"])
def test_divergent_and_oversized_native_controls_remain_failed_evidence(prepared, mode):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run, exit_code=7)
    target = checkpoint / "trainer_state.json"
    if mode == "oversized":
        target.write_bytes(b" " * (17 * 1024 * 1024))
    elif mode == "yaml":
        target = run / "config.yaml"
        target.write_text("training: [unterminated")
    else:
        value = b"NaN" if mode == "nan" else b"Infinity"
        target.write_bytes(b'{"global_step":2,"log_history":[{"grad_norm":' + value + b"}]}")
    raw = target.read_bytes()
    result = native.collect_training(handoff, output)
    assert result["status"] == "failed" and result["execution"]["exit_code"] == 7
    issues = result["parse_issues"] if mode == "yaml" else result["checkpoints"][0]["parse_issues"]
    assert issues and issues[0]["parsed"] is False
    relative = target.relative_to(run).as_posix()
    assert result["files"][relative] == native.file_entry(target)
    assert issues[0]["retained"] is True
    assert (output / "native" / relative).read_bytes() == raw


def test_fifo_native_output_fails_without_blocking(prepared):
    handoff, run, output = prepared
    write_run(handoff, run)
    os.mkfifo(run / "fifo.log")
    with pytest.raises(HubError, match="regular file"):
        native.collect_training(handoff, output)
    assert not output.exists()


@pytest.mark.parametrize("origin", ["run_directory", "explicit_path", "fallback", "none"])
def test_execution_receipt_origin_is_retained(prepared, origin):
    handoff, run, output = prepared
    write_run(handoff, run, receipt=origin != "none")
    explicit = None
    if origin in {"explicit_path", "fallback"}:
        target = (
            handoff.parent / "external.json"
            if origin == "explicit_path"
            else run.parent / ("." + run.name + ".process-result.json")
        )
        (run / "process-result.json").rename(target)
        explicit = target if origin == "explicit_path" else None
    result = native.collect_training(handoff, output, execution_receipt=explicit)
    assert result["execution_source"] == (None if origin == "none" else origin)
    assert result["execution_receipt_path"] == (
        None
        if origin == "none"
        else str(
            explicit
            or (
                run.parent / ("." + run.name + ".process-result.json")
                if origin == "fallback"
                else run / "process-result.json"
            )
        )
    )


@pytest.mark.parametrize(
    "version,simulation,accepted",
    [(1, True, True), (1, None, False), (2, None, True), (2, False, True), (3, False, False)],
)
def test_nullable_process_simulation_has_distinct_schema_version(
    prepared, version, simulation, accepted
):
    handoff, run, output = prepared
    write_run(handoff, run)
    value = json.loads((run / "process-result.json").read_text())
    value.update(schema_version=version, simulation=simulation)
    write_json(run / "process-result.json", value)
    if accepted:
        assert native.collect_training(handoff, output)["simulation"] is simulation
    else:
        with pytest.raises(HubError, match="v1"):
            native.collect_training(handoff, output)


def test_malformed_checkpoint_index_is_retained_without_completion(prepared):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    (checkpoint / "model.safetensors.index.json").write_text("{interrupted")
    result = native.collect_training(handoff, output)
    assert result["status"] == "partial"
    assert result["checkpoints"][0]["parse_issues"][0]["file"] == "model.safetensors.index.json"
    assert (
        output / "native/checkpoints/checkpoint-2/model.safetensors.index.json"
    ).read_text() == "{interrupted"


@pytest.mark.parametrize("change,completed", [
    (None, True), ("fractional", True), ("missing-target", False),
    ("bool-target", False), ("early-checkpoint", False), ("early-epoch", False),
    ("excess-epoch", False), ("bool-epoch", False), ("missing-request", False),
    ("zero-request", False), ("nan-request", False), ("bool-request", False),
    ("negative-steps", False), ("missing-state-epochs", False),
    ("different-state-epochs", False), ("missing-metric-epoch", False),
    ("different-metric-epoch", False), ("bool-metric-epoch", False),
    ("inference-only", False), ("incomplete-checkpoint", False),
])
def test_epoch_completion_joins_actual_trainer_horizon_and_terminal_epoch(prepared, change, completed):
    handoff, run, output = prepared
    checkpoint = write_run(handoff, run)
    submitted = yaml.safe_load((run / "config.yaml").read_text())
    submitted["training"].update(max_steps=None, num_train_epochs=1)
    state = {"global_step": 2, "max_steps": 2, "epoch": 1.0, "num_train_epochs": 1}
    metrics = {"train_loss": 1.5, "epoch": 1.0}
    if change == "fractional":
        submitted["training"]["num_train_epochs"] = 0.5
        state["epoch"] = metrics["epoch"] = 0.6  # Native rounds to whole updates.
    elif change == "missing-target":
        state.pop("max_steps")
    elif change == "bool-target":
        state["max_steps"] = True
    elif change == "early-checkpoint":
        state["max_steps"] = 3
    elif change == "early-epoch":
        state["epoch"] = metrics["epoch"] = 0.5
    elif change == "excess-epoch":
        state["epoch"] = metrics["epoch"] = 2.0
    elif change == "bool-epoch":
        state["epoch"] = True
    elif change == "missing-request":
        submitted["training"].pop("num_train_epochs")
    elif change in {"zero-request", "nan-request", "bool-request"}:
        submitted["training"]["num_train_epochs"] = {"zero-request": 0, "nan-request": float("nan"), "bool-request": True}[change]
    elif change == "negative-steps":
        submitted["training"]["max_steps"] = -1
    elif change == "missing-state-epochs":
        state.pop("num_train_epochs")
    elif change == "different-state-epochs":
        state["num_train_epochs"] = 2
    elif change == "missing-metric-epoch":
        metrics.pop("epoch")
    elif change == "different-metric-epoch":
        metrics["epoch"] = 0.9
    elif change == "bool-metric-epoch":
        metrics["epoch"] = True
    elif change == "inference-only":
        destination = run / "inference_checkpoints/step-2"
        destination.parent.mkdir()
        checkpoint.rename(destination)
        checkpoint = destination
    elif change == "incomplete-checkpoint":
        (checkpoint / "model.safetensors").unlink()
    write_json(checkpoint / "trainer_state.json", state)
    write_json(run / "checkpoints/train_results.json", metrics)
    (run / "config.yaml").write_text(yaml.safe_dump(submitted))
    manifest = native._json(handoff / "manifest.json")
    result = native._report(handoff, manifest, run, submitted, native._inventory(run), run,
                            native._json(run / "process-result.json"))
    assert result["status"] == ("completed" if completed else "partial")
    assert result["requested_steps"] is None or change == "negative-steps"
    assert result["runtime_qualified"] is result["release_eligible"] is False


def test_native_final_checkpoint_completes_epoch_between_periodic_saves(prepared):
    from types import SimpleNamespace
    from transformers.trainer_callback import DefaultFlowCallback, TrainerControl, TrainerState
    from transformers.trainer_utils import IntervalStrategy, SaveStrategy

    # Exercise the real native Trainer callback rather than assume that an
    # authored interval divides an epoch's data-dependent update horizon.
    state = TrainerState(global_step=123, max_steps=123, num_train_epochs=1, epoch=1.0,
                         save_steps=50)
    args = SimpleNamespace(logging_first_step=False, logging_strategy=IntervalStrategy.NO,
                           eval_strategy=IntervalStrategy.NO, save_strategy=SaveStrategy.STEPS)
    control = DefaultFlowCallback().on_step_end(args, state, TrainerControl())
    assert 123 % 50 != 0 and control.should_save and control.should_training_stop
    handoff, run, _ = prepared
    checkpoint = write_run(handoff, run, step=123)
    write_json(checkpoint / "trainer_state.json", {
        "global_step": state.global_step, "max_steps": state.max_steps,
        "epoch": state.epoch, "num_train_epochs": state.num_train_epochs})
    write_json(run / "checkpoints/train_results.json", {"epoch": 1.0, "train_loss": 0.5})
    submitted = yaml.safe_load((run / "config.yaml").read_text())
    submitted["training"].update(max_steps=None, num_train_epochs=1)
    submitted["checkpointing"].update(save_strategy="steps", save_steps=50)
    (run / "config.yaml").write_text(yaml.safe_dump(submitted))
    manifest = native._json(handoff / "manifest.json")
    result = native._report(handoff, manifest, run, submitted, native._inventory(run), run,
                            native._json(run / "process-result.json"))
    assert result["status"] == "completed"
    assert result["requested_steps"] is None and result["requested_epochs"] == 1
    assert result["consumption"]["max_observed_global_step"] == 123
