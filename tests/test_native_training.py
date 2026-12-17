"""Native output collection against the pinned upstream's directory convention."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

import pytest
import yaml

from prelude_hub import campaign, native_training as native
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from test_campaign import inputs as inputs
from test_consumer import tokenizer as tokenizer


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
    assert saved["trainer_state"]["log_history"] == [{"loss": 1.5, "step": 2}]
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


def test_control_limit_and_file_count_are_bounded(prepared, monkeypatch):
    handoff, run, output = prepared
    write_run(handoff, run)
    monkeypatch.setattr(native, "MAX_FILES", 1)
    with pytest.raises(HubError, match="4096-file"):
        native.collect_training(handoff, output)
    monkeypatch.setattr(native, "MAX_FILES", 4096)
    monkeypatch.setattr(native, "MAX_CONTROL_BYTES", 1)
    with pytest.raises(HubError, match="16 MiB"):
        native.collect_training(handoff, output)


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
        target.write_bytes(b" " * (native.MAX_CONTROL_BYTES + 1))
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
    if mode == "oversized":
        assert issues[0]["retained"] is False and not (output / "native" / relative).exists()
    else:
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
