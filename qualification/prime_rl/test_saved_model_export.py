"""Real CPU DCP/HF controls for the optional saved-artifact diagnostic."""

import copy
import json
import os
from pathlib import Path
import pickle
import runpy
import subprocess
import sys

import pytest
from safetensors.torch import save_file
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import CheckpointException, FileSystemReader, save
from torch.distributed.checkpoint.metadata import MetadataIndex
from torch.distributed.checkpoint.state_dict import get_state_dict

import compare_saved_model_export as audit


def fixture(root, *, state_change=lambda app: None, export_change=lambda values: None,
            sharded=False, distributed=False):
    torch.manual_seed(7)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-7)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1, total_iters=4)
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    scheduler.step()
    weights, optimizer_state = get_state_dict(model, [optimizer])
    exported = {name: value.bfloat16().clone() for name, value in weights.items()}
    app = {"model": weights, "optimizers": optimizer_state,
           "scheduler": scheduler.state_dict(), "progress": {"step": 4}}
    state_change(app)
    export_change(exported)
    if distributed:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (dist.get_world_size(),))
        app["model"] = {name: distribute_tensor(value, mesh, [Shard(0)])
                        for name, value in weights.items()}
    checkpoint, export = root / "copied-checkpoint", root / "copied-export"
    save({"app": app}, checkpoint_id=checkpoint)
    if distributed and dist.get_rank() != 0:
        return checkpoint, export
    export.mkdir()
    if sharded:
        mapping = {}
        for index, (name, value) in enumerate(exported.items()):
            filename = f"model-{index}.safetensors"
            save_file({name: value}, export / filename)
            mapping[name] = filename
        (export / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    else:
        save_file(exported, export / "model.safetensors")
    (export / "config.json").write_text(json.dumps({"tie_word_embeddings": False,
                                                   "dtype": "float32"}))
    return checkpoint, export


def compare(paths, emit=lambda row: None, **kwargs):
    return audit.audit(*paths, emit, profile=audit.PROFILE, **kwargs)


def cli_args(paths, output):
    return ["--checkpoint", str(paths[0]), "--export", str(paths[1]), "--profile", audit.PROFILE,
            "--expected-tensors", "2", "--output", str(output)]


@pytest.mark.parametrize("sharded", [False, True])
def test_real_dcp_exact_export_and_only_model_reads(tmp_path, monkeypatch, sharded):
    paths = fixture(tmp_path, sharded=sharded)
    notes = paths[1] / "notes"
    notes.mkdir()
    (notes / "provenance.txt").write_text("Synthetic CPU control\n")
    read_keys, rows = [], []
    original = audit.load_one

    def observed(*args):
        read_keys.append(args[2])
        return original(*args)

    monkeypatch.setattr(audit, "load_one", observed)
    monkeypatch.setattr(audit, "CHUNK_ELEMENTS", 2)  # Exercise block boundaries with real values.
    report = compare(paths, rows.append, expected_tensors=2)
    assert report["status"] == "passed" and report["inputs_unchanged"]
    assert read_keys == ["app.model.bias", "app.model.weight"]
    assert report["counts"]["model_tensors"] == 2
    assert report["counts"]["model_elements"] == 8
    assert report["counts"]["unselected_dcp_entries"] > 6
    assert len(rows) == 2 and all(row["passed"] for row in rows)
    assert report["hf_config"]["dtype"] == "float32"  # Actual serialized tensors are BF16.
    assert all(row["hf"]["dtype"] == "torch.bfloat16" for row in rows)


@pytest.mark.parametrize("fault", ["model_nan", "model_inf", "cast_overflow", "signed_zero",
                                    "wrong_value", "hf_nan", "hf_inf"])
def test_nonfinite_and_exact_byte_mismatches_fail(tmp_path, fault):
    def state(app):
        if fault.startswith("model_"):
            app["model"]["weight"][0, 0] = float(fault.removeprefix("model_"))
        elif fault == "cast_overflow":
            app["model"]["weight"][0, 0] = torch.finfo(torch.float32).max
        elif fault == "signed_zero":
            app["model"]["weight"][0, 0] = -0.0

    def exported(values):
        if fault in {"hf_nan", "hf_inf"}:
            values["weight"][0, 0] = float(fault.removeprefix("hf_"))
        elif fault == "wrong_value":
            values["weight"][0, 0] += 1
        elif fault == "signed_zero":
            values["weight"][0, 0] = 0.0

    rows = []
    report = compare(fixture(tmp_path, state_change=state, export_change=exported), rows.append)
    assert report["status"] == "failed" and report["failed_tensors"] == ["app.model.weight"]
    assert len(rows) == 2
    if fault == "signed_zero":
        assert rows[-1]["different_bytes"] == 1
    if fault == "cast_overflow":
        assert rows[-1]["dcp"]["nonfinite_elements"] == 0
        assert rows[-1]["cast_nonfinite_elements"] == 1


def test_fp32_difference_that_rounds_to_same_bf16_passes(tmp_path):
    paths = fixture(tmp_path, state_change=lambda app: app["model"]["weight"].fill_(1.0001),
                    export_change=lambda values: values["weight"].fill_(1.0))
    assert compare(paths)["status"] == "passed"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), torch.finfo(torch.float32).max])
def test_equal_nonfinite_cast_bytes_still_fail(tmp_path, value):
    def exported(values):
        values["weight"] = torch.full((2, 3), value, dtype=torch.float32).bfloat16()

    paths = fixture(tmp_path, state_change=lambda app: app["model"]["weight"].fill_(value),
                    export_change=exported)
    rows = []
    assert compare(paths, rows.append)["status"] == "failed"
    assert rows[-1]["equal"] is True
    assert rows[-1]["cast_nonfinite_elements"] == 6


@pytest.mark.parametrize("fault", ["missing", "extra", "shape", "dtype"])
def test_unsupported_hf_tensors_refused(tmp_path, fault):
    def change(values):
        if fault == "missing":
            del values["bias"]
        elif fault == "extra":
            values["extra"] = torch.ones(1, dtype=torch.bfloat16)
        elif fault == "shape":
            values["weight"] = values["weight"].flatten()
        else:
            values["weight"] = values["weight"].float()

    with pytest.raises(ValueError):
        compare(fixture(tmp_path, export_change=change))


def test_omitting_both_keys_requires_explicit_count_to_detect(tmp_path):
    paths = fixture(tmp_path, state_change=lambda app: app["model"].pop("bias"),
                    export_change=lambda values: values.pop("bias"))
    assert compare(paths)["status"] == "passed"
    with pytest.raises(ValueError, match="count differs"):
        compare(paths, expected_tensors=2)


@pytest.mark.parametrize("fault", ["tied", "unknown_tied", "duplicate_json", "wrong_index",
                                    "missing_shard", "duplicate_tensor", "unindexed",
                                    "no_shards", "empty_index", "escape", "extra_shard"])
def test_hf_layout_failures(tmp_path, fault):
    paths = fixture(tmp_path, sharded=True)
    export = paths[1]
    index = export / "model.safetensors.index.json"
    if fault in {"tied", "unknown_tied"}:
        (export / "config.json").write_text('{"tie_word_embeddings":true}' if fault == "tied" else '{}')
    elif fault == "duplicate_json":
        index.write_text('{"weight_map":{},"weight_map":{}}')
    elif fault in {"wrong_index", "empty_index", "escape"}:
        mapping = {"foreign": "model-0.safetensors", "bias": "model-1.safetensors"}
        if fault == "empty_index":
            mapping = {}
        elif fault == "escape":
            mapping["foreign"] = "../model-0.safetensors"
        index.write_text(json.dumps({"weight_map": mapping}))
    elif fault == "missing_shard":
        (export / "model-0.safetensors").unlink()
    elif fault == "no_shards":
        for path in export.glob("*.safetensors"):
            path.unlink()
    elif fault == "unindexed":
        index.unlink()
    elif fault == "extra_shard":
        save_file({"extra": torch.ones(1)}, export / "extra.safetensors")
    else:
        save_file({"weight": torch.zeros(2, 3, dtype=torch.bfloat16)}, export / "model-1.safetensors")
    with pytest.raises(ValueError):
        compare(paths)


@pytest.mark.parametrize("fault", ["source_dtype", "source_bytes", "no_models", "empty_name",
                                    "no_chunks", "hole", "overlap", "duplicate", "bounds",
                                    "offsets", "missing_storage", "foreign_storage",
                                    "empty_shape", "storage_overlap", "path_escape", "range"])
def test_dcp_structure_failures(tmp_path, fault):
    paths = fixture(tmp_path)
    metadata = FileSystemReader(paths[0]).read_metadata()
    key = "app.model.weight"
    spec = metadata.state_dict_metadata[key]
    index = next(index for index in metadata.storage_data if index.fqn == key)
    storage = metadata.storage_data[index]
    if fault == "source_dtype":
        spec.properties.dtype = torch.bfloat16
    elif fault == "source_bytes":
        from torch.distributed.checkpoint.metadata import BytesStorageMetadata
        metadata.state_dict_metadata[key] = BytesStorageMetadata()
    elif fault == "no_models":
        metadata.state_dict_metadata = {}
    elif fault == "empty_name":
        metadata.state_dict_metadata[audit.MODEL] = metadata.state_dict_metadata.pop(key)
        metadata.storage_data[MetadataIndex(audit.MODEL, index.offset)] = metadata.storage_data.pop(index)
    elif fault == "no_chunks":
        spec.chunks.clear()
    elif fault == "hole":
        spec.chunks[0].sizes = torch.Size([1, 3])
    elif fault in {"overlap", "duplicate"}:
        spec.chunks.append(copy.deepcopy(spec.chunks[0]))
        if fault == "overlap":
            spec.chunks[-1].offsets = torch.Size([1, 0])
            spec.chunks[-1].sizes = torch.Size([1, 3])
    elif fault == "bounds":
        spec.chunks[0].offsets = torch.Size([9, 0])
    elif fault == "offsets":
        metadata.storage_data[MetadataIndex(key, [1, 0])] = metadata.storage_data.pop(index)
    elif fault == "missing_storage":
        del metadata.storage_data[index]
    elif fault == "foreign_storage":
        metadata.storage_data[MetadataIndex("app.model.foreign", [0, 0])] = storage
    elif fault == "empty_shape":
        spec.size = torch.Size([0, 3])
    elif fault == "storage_overlap":
        other = next(index for index in metadata.storage_data if index.fqn == "app.model.bias")
        metadata.storage_data[other] = storage
    elif fault == "path_escape":
        storage.relative_path = "../escape.distcp"
    else:
        storage.length = -1
    (paths[0] / ".metadata").write_bytes(pickle.dumps(metadata))
    with pytest.raises(ValueError):
        compare(paths)


@pytest.mark.parametrize("fault", ["missing", "truncated", "corrupt"])
def test_real_dcp_storage_failures_preserve_report(tmp_path, fault):
    paths = fixture(tmp_path)
    metadata = FileSystemReader(paths[0]).read_metadata()
    storage = next(info for index, info in metadata.storage_data.items()
                   if index.fqn == "app.model.weight")
    path = paths[0] / storage.relative_path
    if fault == "missing":
        path.unlink()
    elif fault == "truncated":
        with path.open("r+b") as stream:
            stream.truncate(storage.offset + storage.length - 1)
    else:
        with path.open("r+b") as stream:
            stream.seek(storage.offset)
            stream.write(b"\x00" * storage.length)
    output = tmp_path / "failed"
    assert audit.main(cli_args(paths, output)) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed" and report["checkpoint_files"]
    assert report["error_type"] == ("CheckpointException" if fault == "corrupt" else "ValueError")
    assert "inputs_unchanged" not in report


def test_corrupt_optimizer_is_uninterpreted_and_not_claimed_valid(tmp_path):
    paths = fixture(tmp_path)
    metadata = FileSystemReader(paths[0]).read_metadata()
    key = "app.optimizers.state.weight.exp_avg"
    storage = next(info for index, info in metadata.storage_data.items() if index.fqn == key)
    with (paths[0] / storage.relative_path).open("r+b") as stream:
        stream.seek(storage.offset)
        stream.write(b"\x00" * storage.length)
    report = compare(paths)
    assert report["status"] == "passed"
    assert any("not interpreted or validated" in limit for limit in report["limits"])
    with pytest.raises(CheckpointException):
        audit.load_one(paths[0], metadata, key)


@pytest.mark.parametrize("fault", ["dtype", "shape"])
def test_metadata_cannot_hide_different_serialized_chunks(tmp_path, fault):
    def change(app):
        if fault == "dtype":
            app["model"] = {key: value.bfloat16() for key, value in app["model"].items()}
        else:
            app["model"]["weight"] = torch.cat((app["model"]["weight"], torch.ones(1, 3)))

    paths = fixture(tmp_path, state_change=change)
    metadata = FileSystemReader(paths[0]).read_metadata()
    if fault == "dtype":
        for key, spec in metadata.state_dict_metadata.items():
            if key.startswith(audit.MODEL):
                spec.properties.dtype = torch.float32
    else:
        spec = metadata.state_dict_metadata["app.model.weight"]
        spec.size = torch.Size([2, 3])
        spec.chunks[0].sizes = torch.Size([2, 3])
    (paths[0] / ".metadata").write_bytes(pickle.dumps(metadata))
    with pytest.raises(CheckpointException, match="Serialized DCP model chunk " + fault):
        compare(paths)


def test_stock_profile_refuses_transformed_chunk_streams(tmp_path):
    paths = fixture(tmp_path)
    metadata = FileSystemReader(paths[0]).read_metadata()
    for index, storage in metadata.storage_data.items():
        if index.fqn.startswith(audit.MODEL):
            storage.transform_descriptors = ("unsupported-test-transform",)
    (paths[0] / ".metadata").write_bytes(pickle.dumps(metadata))
    with pytest.raises(CheckpointException, match="stream transforms unsupported"):
        compare(paths)


def test_repeated_plan_request_checks_unique_raw_chunk_once(tmp_path, monkeypatch):
    paths = fixture(tmp_path)
    read_data, load = audit.ModelTensorReader.read_data, torch.load
    decoded = []

    def repeated(reader, plan, planner):
        plan.items.append(plan.items[0])
        return read_data(reader, plan, planner)

    def observed(*args, **kwargs):
        value = load(*args, **kwargs)
        decoded.append(tuple(value.shape))
        return value

    monkeypatch.setattr(audit.ModelTensorReader, "read_data", repeated)
    monkeypatch.setattr(torch, "load", observed)
    assert compare(paths)["status"] == "passed"
    # Per model tensor: one raw check, then two native copies for the two requests.
    assert decoded == [(2,), (2,), (2,), (2, 3), (2, 3), (2, 3)]


@pytest.mark.parametrize("fault", ["rewrite", "add", "remove", "late_symlink"])
def test_changed_inputs_refused_after_tensor_read(tmp_path, fault):
    paths = fixture(tmp_path)
    changed = False

    def emit(row):
        nonlocal changed
        if changed:
            return
        changed = True
        config = paths[1] / "config.json"
        if fault == "rewrite":
            config.write_text(config.read_text() + "\n")
        elif fault == "add":
            (paths[0] / "late").touch()
        elif fault == "remove":
            config.unlink()
        else:
            (paths[0] / "late").symlink_to(paths[1], target_is_directory=True)

    with pytest.raises(ValueError, match="changed during audit|Symlink added"):
        compare(paths, emit)


def test_no_write_reader_cannot_pass(tmp_path, monkeypatch):
    paths = fixture(tmp_path)
    monkeypatch.setattr(audit, "load", lambda *args, **kwargs: None)
    rows = []
    assert compare(paths, rows.append)["status"] == "failed"
    assert all(row["dcp"]["nonfinite_elements"] == row["dcp"]["elements"] for row in rows)


def test_standalone_cli_pass_fail_and_existing_output(tmp_path):
    paths = fixture(tmp_path)
    output = tmp_path / "audit"
    result = subprocess.run([sys.executable, "-B", audit.__file__, *cli_args(paths, output)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    before = (output / "report.json").read_bytes()
    with pytest.raises(FileExistsError):
        audit.main(cli_args(paths, output))
    assert (output / "report.json").read_bytes() == before
    (paths[1] / "config.json").write_text('{"tie_word_embeddings":true}')
    assert audit.main(cli_args(paths, tmp_path / "failure")) == 1


def test_script_entrypoint_returns_failure_and_retains_count_mismatch(tmp_path, monkeypatch):
    paths = fixture(tmp_path, state_change=lambda app: app["model"].pop("bias"),
                    export_change=lambda values: values.pop("bias"))
    output = tmp_path / "wrong-count"
    monkeypatch.setattr(sys, "argv", [audit.__file__, *cli_args(paths, output)])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(audit.__file__, run_name="__main__")
    assert error.value.code == 1
    assert "count differs" in json.loads((output / "report.json").read_text())["error"]


def test_failed_value_cli_retains_all_records(tmp_path):
    paths = fixture(tmp_path, export_change=lambda values: values["weight"].add_(1))
    output = tmp_path / "failed-value"
    assert audit.main(cli_args(paths, output)) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["failed_tensors"] == ["app.model.weight"]
    assert len((output / "tensor-records.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("which", ["checkpoint", "export", "ancestor"])
def test_output_confinement(tmp_path, which):
    paths = fixture(tmp_path)
    output = paths[0] / "audit" if which == "checkpoint" else paths[1] / "audit"
    if which == "ancestor":
        output = tmp_path
    with pytest.raises(ValueError, match="disjoint"):
        audit.main(cli_args(paths, output))
    assert not (output / "report.json").exists()


def test_initial_symlink_and_nonregular_and_empty_inputs(tmp_path):
    paths = fixture(tmp_path)
    link = paths[0] / "link"
    link.symlink_to(paths[1] / "config.json")
    with pytest.raises(ValueError, match="Symlinked"):
        compare(paths)
    link.unlink()
    os.mkfifo(link)
    with pytest.raises(ValueError, match="Non-regular"):
        compare(paths)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="Empty"):
        audit.inventory(empty)


def test_input_changes_while_hashing_fail(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_bytes(b"before")
    digest = audit.hashlib.file_digest

    def changed(stream, name):
        value = digest(stream, name)
        path.write_bytes(b"after!")  # Same size, changed timestamp/ctime.
        return value

    monkeypatch.setattr(audit.hashlib, "file_digest", changed)
    with pytest.raises(ValueError, match="changed while hashing"):
        audit.inventory(tmp_path)


def test_symlink_input_root_refused(tmp_path):
    paths = fixture(tmp_path)
    link = tmp_path / "linked-checkpoint"
    link.symlink_to(paths[0], target_is_directory=True)
    with pytest.raises(ValueError, match="Symlinked input roots"):
        compare((link, paths[1]))


def test_profile_and_count_validation(tmp_path):
    paths = fixture(tmp_path)
    with pytest.raises(ValueError, match="Unsupported comparison profile"):
        audit.audit(*paths, lambda row: None, profile="infer")
    for count in (0, -1, True):
        with pytest.raises(ValueError, match="positive integer"):
            compare(paths, expected_tensors=count)


def test_actual_two_rank_cpu_sharded_dcp(tmp_path):
    result = subprocess.run([sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
                             "--nproc_per_node=2", __file__, "--distributed-fixture", str(tmp_path)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    paths = tmp_path / "copied-checkpoint", tmp_path / "copied-export"
    metadata = FileSystemReader(paths[0]).read_metadata()
    assert len(metadata.state_dict_metadata["app.model.weight"].chunks) == 2
    assert compare(paths)["status"] == "passed"


if __name__ == "__main__":
    assert sys.argv[1] == "--distributed-fixture"
    dist.init_process_group("gloo")
    try:
        fixture(Path(sys.argv[2]), distributed=True, sharded=True)
    finally:
        dist.destroy_process_group()
