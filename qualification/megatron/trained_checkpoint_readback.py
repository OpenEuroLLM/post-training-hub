"""Check two fresh HF exports of one completed native Prelude training checkpoint.

This verifies serialized readback, not numerical forward equivalence, optimizer
resume, quality, or release readiness. Original-parent roundtrip checks stay in
gpu_checkpoint_probe.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from verify_hf_roundtrip import compare, weight_map


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def inventory(root, *, source=False):
    """Hash every retained checkpoint file, or Python source in a framework tree."""
    records = {}
    for path in sorted(root.rglob("*")):
        if source and (".git" in path.parts or "__pycache__" in path.parts or path.suffix != ".py"):
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink in identified input: {path}")
        if path.is_file() and (not source or path.suffix == ".py"):
            records[str(path.relative_to(root))] = {
                "sha256": file_hash(path),
                "bytes": path.stat().st_size,
            }
    if not records:
        raise ValueError(f"Empty identified input: {root}")
    return records


def safe_weights(root):
    from safetensors import safe_open

    mapping = weight_map(root)
    if not mapping:
        raise ValueError("HF weights must contain tensors.")
    for shard in mapping.values():
        path = root / shard
        if (
            Path(shard).is_absolute()
            or not path.resolve().is_relative_to(root.resolve())
            or path.is_symlink()
            or path.suffix != ".safetensors"
        ):
            raise ValueError(f"Unsafe HF shard reference: {shard}")
    for shard in set(mapping.values()):
        with safe_open(root / shard, framework="pt", device="cpu") as stream:
            if set(stream.keys()) != {name for name, value in mapping.items() if value == shard}:
                raise ValueError(f"HF index does not match shard tensors: {shard}")
    return mapping


def verify_exports(parent, first, second, *, expected_keys=399, expected_vocab=262145):
    import torch
    from safetensors import safe_open

    torch.set_num_threads(4)
    maps = [safe_weights(path) for path in (parent, first, second)]
    pair = compare(first, second)
    full_config_equal = json.loads((first / "config.json").read_text()) == json.loads(
        (second / "config.json").read_text()
    )
    artifacts = [
        {
            name: info
            for name, info in inventory(root).items()
            if not name.endswith(".safetensors") and name != "native-export.json"
        }
        for root in (first, second)
    ]
    ancestry = compare(parent, first)
    finite = []
    for root, mapping in zip((parent, first, second), maps):
        for name, shard in sorted(mapping.items()):
            with safe_open(root / shard, framework="pt", device="cpu") as stream:
                tensor = stream.get_tensor(name)
                finite.append(
                    {
                        "export": str(root),
                        "name": name,
                        "finite": bool(torch.isfinite(tensor).all()),
                    }
                )
    physical_vocab = []
    for root, mapping in zip((parent, first, second), maps):
        shapes = {}
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            if name in mapping:
                with safe_open(root / mapping[name], framework="pt", device="cpu") as stream:
                    shapes[name] = list(stream.get_slice(name).get_shape())
        physical_vocab.append({"export": str(root), "shapes": shapes})
    changed = [row["name"] for row in ancestry["tensors"] if not row["exact"]]
    same_layout = all(
        row["source_shape"] == row["exported_shape"]
        and row["source_dtype"] == row["exported_dtype"]
        for row in ancestry["tensors"]
    )
    valid_vocab = all(
        json.loads((root / "config.json").read_text()).get("vocab_size") == expected_vocab
        for root in (parent, first, second)
    ) and all(
        len(row["shapes"]) == 2
        and all(shape and shape[0] == expected_vocab for shape in row["shapes"].values())
        for row in physical_vocab
    )
    passed = (
        pair["passed"]
        and full_config_equal
        and artifacts[0] == artifacts[1]
        and len(maps[0]) == expected_keys
        and not ancestry["config_differences"]
        and not ancestry["missing_keys"]
        and not ancestry["unexpected_keys"]
        and same_layout
        and bool(changed)
        and valid_vocab
        and all(row["finite"] for row in finite)
    )
    return {
        "passed": passed,
        "trained_exports": pair,
        "full_export_config_equal": full_config_equal,
        "export_artifacts": artifacts,
        "parent_comparison": ancestry,
        "changed_from_parent": changed,
        "finite_tensors": finite,
        "physical_vocab": physical_vocab,
        "expected_tensor_count": expected_keys,
        "expected_vocab_size": expected_vocab,
    }


def launch_export(argv, directory):
    env = os.environ.copy()
    # The child owns a new single-rank context, independent of a previous launcher.
    for name in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
    ):
        env.pop(name, None)
    with (directory / "stdout.log").open("wb") as stdout:
        with (directory / "stderr.log").open("wb") as stderr:
            return subprocess.run(
                argv, stdout=stdout, stderr=stderr, env=env, check=False
            ).returncode


def export_record(path, args, iteration, simulation):
    record = json.loads(path.read_text())
    if (
        record.get("schema_version") != 1
        or record.get("simulation") is not simulation
        or record.get("checkpoint") != str(iteration)
    ):
        raise ValueError("Native export record disagrees on checkpoint or simulation.")
    for name, root in (("megatron_core", args.megatron), ("bridge_loader", args.bridge)):
        origin = Path(record["module_origins"][name])
        if not origin.is_absolute() or not origin.resolve().is_relative_to(root.resolve()):
            raise ValueError("Native export record has an unexpected module origin.")
    runtime = record["runtime"]
    torch_origin = Path(runtime["torch_origin"])
    shadowed = any(
        torch_origin.resolve().is_relative_to(root.resolve())
        for root in (args.megatron, args.bridge)
    )
    if (
        not torch_origin.is_absolute()
        or not runtime["torch_version"]
        or not runtime["device_name"]
        or runtime["source_shadowed_torch"] is not shadowed
        or (not simulation and (shadowed or not (runtime["hip"] or runtime["cuda"])))
    ):
        raise ValueError("Native export runtime evidence is missing or inconsistent.")
    if not record["tokenizer"]["config"] or not record["tokenizer"]["inputs"]:
        raise ValueError("Native export tokenizer evidence is missing.")
    return record


def validate_completion(args, completion=None):
    if completion is None:
        completion = json.loads(args.training_complete.read_text())
    checkpoint = args.checkpoint.resolve()
    if (
        completion.get("schema_version") != 1
        or completion.get("kind") != "megatron_comparison_training"
        or completion.get("status") != "completed"
        or type(args.steps) is not int
        or args.steps <= 0
        or type(completion.get("completed_steps")) is not int
        or completion.get("completed_steps") != args.steps
        or completion.get("checkpoint") != {"path": str(checkpoint), "iteration": args.steps}
        or completion.get("source_model", {}).get("path") != str(args.hf_model.resolve())
        or completion.get("source_model", {}).get("weight_sha256")
        != file_hash(args.hf_model / "model.safetensors")
        or completion.get("source_revisions")
        != json.loads(Path(__file__).with_name("provenance.json").read_text())[
            "source_repositories"
        ]
        or type(completion.get("simulation")) is not bool
    ):
        raise ValueError(
            "Training completion must identify the expected updates, checkpoint and parent/source pins."
        )
    marker = (checkpoint / "latest_checkpointed_iteration.txt").read_bytes()
    if marker.decode().strip() != str(args.steps):
        raise ValueError("Checkpoint latest marker does not identify the expected iteration.")
    iteration = checkpoint / f"iter_{args.steps:07d}"
    if not iteration.is_dir() or iteration.is_symlink():
        raise ValueError("Explicit native checkpoint iteration is missing or is a symlink.")
    observed = completion.get("observed_sources")
    if not isinstance(observed, dict) or not observed:
        raise ValueError("Training completion must retain observed source files.")
    for record in observed.values():
        path = Path(record["path"])
        if (
            not path.is_absolute()
            or path.is_symlink()
            or file_hash(path) != record["sha256"]
            or path.stat().st_size != record["bytes"]
        ):
            raise ValueError("Training source changed since completion.")
    return completion, iteration, hashlib.sha256(marker).hexdigest()


def training_evidence(args, completion):
    """Bind producer lineage and traces; the separate auditor owns their contents."""
    if (
        type(completion.get("world_size")) is not int
        or completion["world_size"] != 8
        or completion.get("layout") != {"TP": 1, "PP": 4, "DP": 2, "CP": 1}
        or any(type(value) is not int for value in completion["layout"].values())
        or completion.get("te_mode") not in ("stock", "lumi-bf16-wgrad")
        or not isinstance(completion.get("te_runtime_observations"), list)
    ):
        raise ValueError("Native completion must identify its eight-rank layout and TE mode.")
    if completion["te_mode"] == "stock" and completion["te_runtime_observations"]:
        raise ValueError("Stock TE completion cannot contain fallback observations.")
    traces = completion.get("rank_traces")
    if not isinstance(traces, dict) or set(traces) != {str(rank) for rank in range(8)}:
        raise ValueError("Native completion must pin all eight rank traces.")
    for rank, record in traces.items():
        expected = args.training_complete.resolve().parent / f"rank-{rank}.jsonl"
        if record.get("path") != str(expected):
            raise ValueError("Rank trace is outside its identified training attempt.")
    records = {
        "parent_conversion": completion["parent_checkpoint_receipt"],
        **{f"rank-{rank}": record for rank, record in traces.items()},
    }
    for record in records.values():
        path = Path(record["path"])
        if (
            set(record) != {"path", "sha256", "bytes"}
            or not path.is_absolute()
            or path.is_symlink()
            or type(record["bytes"]) is not int
            or record["bytes"] <= 0
            or file_hash(path) != record["sha256"]
            or path.stat().st_size != record["bytes"]
        ):
            raise ValueError("Pinned training lineage or trace file is missing or changed.")
    parent = json.loads(Path(records["parent_conversion"]["path"]).read_text())
    if (
        parent.get("passed") is not True
        or parent.get("source_weight_shards")
        != {"model.safetensors": completion["source_model"]["weight_sha256"]}
        or type(parent.get("simulation", False)) is not bool
    ):
        raise ValueError("Parent conversion does not identify the original HF model.")
    return parent, records


def run(args, *, launcher=launch_export, verifier=verify_exports):
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "schema_version": 1,
        "kind": "trained_megatron_readback",
        "passed": False,
        "simulation": launcher is not launch_export or verifier is not verify_exports,
        "scope": "serialized trained-checkpoint readback only; no forward, optimizer/RNG resume, quality or release claim",
        "terminal_execution": "requires separate successful terminal receipt; producer record alone is not terminal evidence",
        "exports": [],
    }
    try:
        receipt_raw = args.training_complete.read_bytes()
        completion = json.loads(receipt_raw)
        result["simulation"] |= (
            isinstance(completion, dict) and completion.get("simulation") is True
        )
        result["training_complete"] = completion
        result["training_complete_sha256"] = hashlib.sha256(receipt_raw).hexdigest()
        completion, iteration, marker_sha256 = validate_completion(args, completion)
        parent_conversion, evidence_records = training_evidence(args, completion)
        result["parent_conversion"] = parent_conversion
        result["simulation"] |= parent_conversion.get("simulation", False)
        roots = {
            "checkpoint": args.checkpoint,
            "parent": args.hf_model,
            "megatron": args.megatron,
            "bridge": args.bridge,
        }

        def snapshots():
            snapshot = {
                name: inventory(root, source=name in ("megatron", "bridge"))
                for name, root in roots.items()
            }
            snapshot["observed_training_sources"] = {
                name: {
                    "path": record["path"],
                    "sha256": file_hash(Path(record["path"])),
                    "bytes": Path(record["path"]).stat().st_size,
                }
                for name, record in completion["observed_sources"].items()
            }
            snapshot["harness"] = {
                name: file_hash(Path(__file__).with_name(name))
                for name in (
                    "trained_checkpoint_readback.py",
                    "native_hf_export.py",
                    "verify_hf_roundtrip.py",
                    "provenance.json",
                )
            }
            snapshot["training_evidence"] = {
                name: {
                    "path": record["path"],
                    "sha256": file_hash(Path(record["path"])),
                    "bytes": Path(record["path"]).stat().st_size,
                }
                for name, record in evidence_records.items()
            }
            return snapshot

        baseline = snapshots()
        result["input_files"] = baseline
        if (
            baseline["parent"]["model.safetensors"]["sha256"]
            != completion["source_model"]["weight_sha256"]
            or baseline["checkpoint"]["latest_checkpointed_iteration.txt"]["sha256"]
            != marker_sha256
            or baseline["observed_training_sources"] != completion["observed_sources"]
            or baseline["training_evidence"] != evidence_records
        ):
            raise ValueError(
                "Identified inputs changed between completion validation and baseline hashing."
            )
        result["probe_sha256"] = file_hash(Path(__file__))
        result["provenance_sha256"] = baseline["harness"]["provenance.json"]
        result["source_revision_scope"] = (
            "Declared repository references only; enclosing complete source-bundle verification is required. Inventories identify actual files, not repository authentication."
        )
        worker = Path(__file__).with_name("native_hf_export.py")
        result["worker_sha256"] = file_hash(worker)
        result["tensor_verifier_sha256"] = file_hash(
            Path(__file__).with_name("verify_hf_roundtrip.py")
        )
        for number in (1, 2):
            if (
                snapshots() != baseline
                or file_hash(args.training_complete) != result["training_complete_sha256"]
            ):
                raise ValueError("Identified inputs changed before native export.")
            attempt = args.output / f"export-{number}"
            attempt.mkdir()
            argv = [
                sys.executable,
                str(worker),
                "--megatron",
                str(args.megatron.resolve()),
                "--bridge",
                str(args.bridge.resolve()),
                "--hf-model",
                str(args.hf_model.resolve()),
                "--checkpoint",
                str(iteration),
                *(["--simulation"] if result["simulation"] else []),
                "--output",
                str((attempt / "hf").resolve()),
            ]
            record = {"argv": argv, "exit_code": None}
            result["exports"].append(record)
            write_json(attempt / "invocation.json", record)
            record["exit_code"] = launcher(argv, attempt)
            write_json(attempt / "invocation.json", record)
            if record["exit_code"] != 0:
                raise ValueError(f"Native export {number} failed with exit {record['exit_code']}.")
            record["native_export"] = export_record(
                attempt / "hf/native-export.json", args, iteration, result["simulation"]
            )
            if (
                number == 2
                and record["native_export"]["tokenizer"]
                != result["exports"][0]["native_export"]["tokenizer"]
            ):
                raise ValueError("Native tokenizer inputs differ between independent exports.")
            if snapshots() != baseline:
                raise ValueError("Identified inputs changed during native export.")
        result["verification"] = verifier(
            args.hf_model, args.output / "export-1/hf", args.output / "export-2/hf"
        )
        if (
            snapshots() != baseline
            or file_hash(args.training_complete) != result["training_complete_sha256"]
        ):
            raise ValueError("Identified inputs changed during verification.")
        result["passed"] = result["verification"]["passed"]
    except Exception as exc:
        result["failure"] = {
            "exception": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    write_json(args.output / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "hf-model", "training-complete", "megatron", "bridge", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    result = run(parser.parse_args(argv))
    print(json.dumps({"passed": result["passed"], "simulation": result["simulation"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
