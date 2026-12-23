"""Compare trusted Prime-RL saved model DCP tensors with an untied HF export.

Standalone CPU diagnostic; use the checkpoint writer's pinned PyTorch runtime.
The explicit prime-rl-fp32-to-bf16 profile compares every app.model.* tensor
against the same HF name after FP32 -> BF16 casting, with exact bytes and finite
checks. It does not restore a trainer or interpret optimizer/scheduler payloads.

Selective reading, inventory and chunk checks adapted from LumiOpen/prime-rl
8a86a3c028124283ff096e79b0009f63b7c1f64d,
scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py. Export semantics:
499fb3ddf18a64432724b13cfafdc3db3f83d589, src/prime_rl/trainer/ckpt.py
(save_weights explicitly requests bfloat16) and trainer/weights.py (cast before
gather). No native package imports, model construction or distributed launch.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import warnings

import safetensors
from safetensors import safe_open
import torch
from torch.distributed.checkpoint import (
    CheckpointException, DefaultLoadPlanner, FileSystemReader, load,
)
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.checkpoint.planner import LoadItemType


PROFILE = "prime-rl-fp32-to-bf16"
MODEL = "app.model."
CHUNK_ELEMENTS = 4 * 1024 * 1024
LIMITS = [
    "Saved artifact correspondence only; no resident restoration, forward parity or release qualification.",
    "Only untied same-name FP32 app.model.* tensors and BF16 safetensors are supported.",
    "Optimizer, scheduler, RNG and progress payloads are not interpreted or validated.",
    "All input files are hashed, including optimizer bytes; a file hash is not payload validation.",
    "Immutability checks compare file identity, size, mtime/ctime and directory membership after reading.",
    "One logical FP32 tensor and one HF tensor are held at a time, plus DCP shard and comparison temporaries.",
    "Selected serialized model chunks are decoded once for dtype/shape checks, then again by the native loader.",
    "PyTorch DCP metadata is trusted pickle input; run in the writer's pinned runtime.",
]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, "Duplicate JSON key: " + key)
            result[key] = value
        return result

    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def stamp(path):
    value = path.stat()
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def inventory(root):
    entries = sorted(root.rglob("*"))
    need(all(not path.is_symlink() for path in entries), "Symlinked audit inputs unsupported")
    files, stamps = {}, {}
    for path in entries:
        if path.is_dir():
            continue
        need(path.is_file(), "Non-regular audit input: " + str(path))
        before = stamp(path)
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        need(stamp(path) == before, "Input changed while hashing: " + str(path))
        files[path.relative_to(root).as_posix()] = {"sha256": sha, "bytes": before[3]}
        stamps[path] = before
    need(bool(files), "Empty audit input directory")
    return files, stamps


def check_stamps(root, files, stamps):
    need(root.is_dir() and not root.is_symlink(), "Input directory replaced during audit")
    entries = list(root.rglob("*"))
    need(all(not path.is_symlink() for path in entries), "Symlink added during audit")
    current = sorted(path.relative_to(root).as_posix() for path in entries if not path.is_dir())
    need(current == sorted(files), "Input directory membership changed during audit")
    need(all(stamp(path) == value for path, value in stamps.items()), "Input changed during audit")


def hf_keys(export):
    shards = sorted(export.glob("*.safetensors"))
    need(bool(shards), "No HF safetensors export")
    index_path = export / "model.safetensors.index.json"
    if index_path.exists():
        expected = read_json(index_path)["weight_map"]
        need(isinstance(expected, dict) and bool(expected), "Empty/invalid HF index")
        need(all(isinstance(name, str) and isinstance(path, str) and Path(path).name == path
                 for name, path in expected.items()), "HF shard path unsupported")
        need(set(expected.values()) == {path.name for path in shards},
             "HF shard population differs from index")
    else:
        need([path.name for path in shards] == ["model.safetensors"], "Unindexed HF shards")
        expected = None
    observed = {}
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as source:
            for name in source.keys():
                need(name not in observed, "Duplicate HF tensor: " + name)
                observed[name] = path.name
    need(expected is None or expected == observed, "HF index does not exactly describe tensors")
    return observed


def validate_model_metadata(metadata, files):
    """Prove complete selected chunk coverage before asking DCP to fill tensors."""
    selected = {key: spec for key, spec in metadata.state_dict_metadata.items()
                if key.startswith(MODEL)}
    need(bool(selected), "No DCP model tensors")
    stored = {}
    ranges = {}
    for index, storage in metadata.storage_data.items():
        if not index.fqn.startswith(MODEL):
            continue
        stored.setdefault(index.fqn, []).append(index)
        relative = Path(storage.relative_path)
        need(not relative.is_absolute() and ".." not in relative.parts,
             "Checkpoint storage path escapes directory")
        name = relative.as_posix()
        need(name in files, "Missing selected DCP storage file: " + name)
        need(type(storage.offset) is int and type(storage.length) is int
             and storage.offset >= 0 and storage.length > 0
             and storage.offset + storage.length <= files[name]["bytes"],
             "Invalid/truncated selected DCP storage range: " + index.fqn)
        ranges.setdefault(name, []).append((storage.offset, storage.offset + storage.length))
    need(set(stored) == set(selected), "DCP model metadata/storage key population differs")
    for spans in ranges.values():
        spans.sort()
        need(all(left[1] <= right[0] for left, right in zip(spans, spans[1:])),
             "Overlapping selected DCP storage ranges")
    for key, spec in selected.items():
        need(key != MODEL and isinstance(spec, TensorStorageMetadata),
             "Expected a named DCP model tensor: " + key)
        need(spec.properties.dtype == torch.float32, "Profile requires FP32 DCP model: " + key)
        shape = tuple(spec.size)
        need(all(type(size) is int and size > 0 for size in shape),
             "Empty/invalid tensor shape: " + key)
        need(bool(spec.chunks), "Tensor has no saved chunks: " + key)
        offsets = []
        for chunk in spec.chunks:
            start, size = tuple(chunk.offsets), tuple(chunk.sizes)
            need(len(start) == len(size) == len(shape)
                 and all(type(value) is int and value >= 0 for value in start)
                 and all(type(value) is int and value > 0 for value in size)
                 and all(a + b <= c for a, b, c in zip(start, size, shape)),
                 "Invalid/out-of-bounds saved chunk: " + key)
            offsets.append(start)
        need(len(set(offsets)) == len(offsets), "Duplicate saved chunk: " + key)
        for position, left in enumerate(spec.chunks):
            for right in spec.chunks[position + 1:]:
                overlaps = all(max(a, b) < min(a + x, b + y)
                               for a, b, x, y in zip(left.offsets, right.offsets,
                                                     left.sizes, right.sizes))
                need(not overlaps, "Overlapping saved chunks: " + key)
        need(sum(math.prod(chunk.sizes) for chunk in spec.chunks) == math.prod(shape),
             "Saved chunks do not cover full tensor: " + key)
        need(len(stored[key]) == len(spec.chunks)
             and all(index.offset is not None for index in stored[key])
             and {tuple(index.offset) for index in stored[key]} == set(offsets),
             "Saved chunks/storage offsets differ: " + key)
    return selected


class ModelTensorReader(FileSystemReader):
    """Check serialized chunks before native reconstruction can cast or crop them.

    FileSystemReader.read_data uses copy_ into the destination, which may silently
    cast dtype, and narrows saved chunks to declared sizes. Preserve its standard
    reconstruction and prevalidate only the selected model's raw torch payloads.
    The stock profile has no stream transforms. _slice_file is the native bounded
    file-view helper; its compatibility must be checked in the writer runtime.
    """

    def __init__(self, checkpoint, metadata, key):
        super().__init__(checkpoint)
        self.selected_key = key
        self.selected_spec = metadata.state_dict_metadata[key]

    def read_data(self, plan, planner):
        checked = set()
        chunks = {tuple(chunk.offsets): chunk for chunk in self.selected_spec.chunks}
        for request in plan.items:
            index = request.storage_index
            need(request.type == LoadItemType.TENSOR and index.fqn == self.selected_key,
                 "Selective DCP plan requests unselected state")
            if index in checked:
                continue
            storage = self.storage_data[index]
            need(not getattr(storage, "transform_descriptors", None),
                 "DCP stream transforms unsupported by this profile")
            chunk = chunks[tuple(index.offset)]
            path = self.fs.concat_path(self.path, storage.relative_path)
            with self.fs.create_stream(path, "rb") as stream:
                value = torch.load(self._slice_file(stream, storage), map_location="cpu",
                                   weights_only=True)
            need(isinstance(value, torch.Tensor), "Serialized DCP model chunk is not a tensor")
            need(value.dtype == self.selected_spec.properties.dtype,
                 "Serialized DCP model chunk dtype differs from metadata: " + index.fqn)
            need(tuple(value.shape) == tuple(chunk.sizes),
                 "Serialized DCP model chunk shape differs from metadata: " + index.fqn)
            del value
            checked.add(index)
        return super().read_data(plan, planner)


def load_one(checkpoint, metadata, key):
    spec = metadata.state_dict_metadata[key]
    state = {key: torch.full(spec.size, float("nan"), dtype=spec.properties.dtype, device="cpu")}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="torch.distributed is disabled, unavailable.*")
        load(state, storage_reader=ModelTensorReader(checkpoint, metadata, key), no_dist=True,
             planner=DefaultLoadPlanner(flatten_state_dict=False))
    need(set(state) == {key}, "Selective DCP load returned extra state")
    value = state[key]
    need(isinstance(value, torch.Tensor), "DCP value is not a tensor: " + key)
    need(value.device.type == "cpu" and value.is_contiguous()
         and tuple(value.shape) == tuple(spec.size) and value.dtype == spec.properties.dtype,
         "DCP tensor differs from saved metadata: " + key)
    return value


def tensor_blocks(value):
    flat = value.reshape(-1)
    for start in range(0, flat.numel(), CHUNK_ELEMENTS):
        yield flat[start:start + CHUNK_ELEMENTS]


def bytes_view(value):
    return memoryview(value.reshape(-1).view(torch.uint8).numpy())


def tensor_summary(value):
    digest, nonfinite = hashlib.sha256(), 0
    for block in tensor_blocks(value):
        digest.update(bytes_view(block))
        nonfinite += int((~torch.isfinite(block)).sum().item())
    return {"shape": list(value.shape), "dtype": str(value.dtype), "elements": value.numel(),
            "nonfinite_elements": nonfinite, "contiguous_tensor_bytes_sha256": digest.hexdigest()}


def compare_export(trainer, exported):
    need(exported.dtype == torch.bfloat16, "Profile requires BF16 HF tensors")
    need(trainer.shape == exported.shape, "HF tensor shape differs from DCP")
    digest, different_bytes, nonfinite = hashlib.sha256(), 0, 0
    for source, target in zip(tensor_blocks(trainer), tensor_blocks(exported), strict=True):
        cast = source.to(torch.bfloat16)
        digest.update(bytes_view(cast))
        nonfinite += int((~torch.isfinite(cast)).sum().item())
        different_bytes += int((cast.view(torch.uint8) != target.view(torch.uint8)).sum().item())
    return {"comparison": "exact_contiguous_bytes_after_native_bfloat16_cast",
            "equal": different_bytes == 0, "different_bytes": different_bytes,
            "cast_nonfinite_elements": nonfinite, "cast_tensor_bytes_sha256": digest.hexdigest()}


def separate_paths(left, right):
    need(not left.is_relative_to(right) and not right.is_relative_to(left),
         "Input/output directories must be disjoint: " + str(left) + " and " + str(right))


def audit(checkpoint, export, emit, *, profile, expected_tensors=None, report=None):
    """Update report in place so the CLI retains input pins even on a partial failure."""
    report = {} if report is None else report
    report.update(status="failed", profile=profile, expected_tensors=expected_tensors,
                  completed_tensor_records=0, limits=LIMITS,
                  runtime={"python": platform.python_version(), "torch": torch.__version__,
                           "safetensors": safetensors.__version__, "device": "cpu"})
    report["method"] = {
        "mapping": 'HF[name] bytes == DCP["app.model." + name].to(torch.bfloat16) bytes',
        "source_dtype": "torch.float32", "export_dtype": "torch.bfloat16",
        "native_export_reference": {
            "repository": "LumiOpen/prime-rl",
            "commit": "499fb3ddf18a64432724b13cfafdc3db3f83d589",
            "files": ["src/prime_rl/trainer/ckpt.py", "src/prime_rl/trainer/weights.py"],
        },
        "helper_origin": {
            "repository": "LumiOpen/prime-rl",
            "commit": "8a86a3c028124283ff096e79b0009f63b7c1f64d",
            "file": "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py",
        },
    }
    need(profile == PROFILE, "Unsupported comparison profile")
    need(expected_tensors is None or (type(expected_tensors) is int and expected_tensors > 0),
         "Expected tensor count must be a positive integer")
    checkpoint, export = Path(checkpoint), Path(export)
    need(not checkpoint.is_symlink() and not export.is_symlink(), "Symlinked input roots unsupported")
    checkpoint, export = checkpoint.resolve(), export.resolve()
    report.update(checkpoint=str(checkpoint), export=str(export))
    separate_paths(checkpoint, export)
    need(checkpoint.is_dir() and export.is_dir(), "Both inputs must be existing directories")
    report["checkpoint_files"], checkpoint_stamps = inventory(checkpoint)
    report["export_files"], export_stamps = inventory(export)
    config = read_json(export / "config.json")
    report["hf_config"] = config
    need(config.get("tie_word_embeddings") is False,
         "Tied/unknown embeddings require a separate conversion audit")
    # Config dtype is recorded, never used to select or repair serialized dtype.
    metadata = FileSystemReader(checkpoint).read_metadata()
    selected = validate_model_metadata(metadata, report["checkpoint_files"])
    hf = hf_keys(export)
    need({key.removeprefix(MODEL) for key in selected} == set(hf),
         "DCP/HF model key population differs")
    need(expected_tensors is None or len(selected) == expected_tensors,
         "Model tensor count differs from expected count")
    report["counts"] = {
        "model_tensors": len(selected),
        "model_elements": sum(math.prod(spec.size) for spec in selected.values()),
        "model_chunks": sum(len(spec.chunks) for spec in selected.values()),
        "unselected_dcp_entries": len(metadata.state_dict_metadata) - len(selected),
    }
    report["memory"] = {
        "largest_model_tensor_elements": max(math.prod(spec.size) for spec in selected.values()),
        "comparison_block_elements": CHUNK_ELEMENTS,
        "policy": "One logical FP32 model tensor + one BF16 HF tensor + DCP and block temporaries",
    }
    report["failed_tensors"] = []
    for key in sorted(selected):
        trainer = load_one(checkpoint, metadata, key)
        name = key.removeprefix(MODEL)
        with safe_open(export / hf[name], framework="pt", device="cpu") as source:
            exported = source.get_tensor(name)
            comparison = compare_export(trainer, exported)
            row = {"key": key, "hf_key": name, "hf_shard": hf[name],
                   "dcp": tensor_summary(trainer), "hf": tensor_summary(exported), **comparison}
            row["passed"] = (comparison["equal"] and comparison["cast_nonfinite_elements"] == 0
                             and row["dcp"]["nonfinite_elements"] == 0
                             and row["hf"]["nonfinite_elements"] == 0)
            if not row["passed"]:
                report["failed_tensors"].append(key)
            emit(row)
            report["completed_tensor_records"] += 1
            del exported
        del trainer
    check_stamps(checkpoint, report["checkpoint_files"], checkpoint_stamps)
    check_stamps(export, report["export_files"], export_stamps)
    report["inputs_unchanged"] = True
    report["status"] = "failed" if report["failed_tensors"] else "passed"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--profile", choices=[PROFILE], required=True)
    parser.add_argument("--expected-tensors", type=int)
    parser.add_argument("--output", type=Path, required=True, help="Fresh, disjoint output directory")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    for source in (args.checkpoint, args.export):
        separate_paths(output, source.resolve())
    output.mkdir(parents=True, exist_ok=False)
    report = {"diagnostic": "saved-model-export-comparison",
              "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (output / "tensor-records.jsonl").open("x") as records:
        def emit(row):
            records.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            records.flush()

        try:
            audit(args.checkpoint, args.export, emit, profile=args.profile,
                  expected_tensors=args.expected_tensors, report=report)
        except (Exception, CheckpointException) as error:
            report.update(status="failed", error_type=type(error).__name__, error=str(error))
    with (output / "report.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "output": str(output),
                      "completed_tensor_records": report.get("completed_tensor_records", 0)}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
