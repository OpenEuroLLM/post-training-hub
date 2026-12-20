"""Thin handoff to the pinned Prelude native producer and Bridge exporter.

Canonicalization belongs to the common data boundary. Native repositories own
tokenization, masks, distributed launch, training and checkpoint conversion.
"""

from io import BytesIO
from itertools import zip_longest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from uuid import uuid4

from .errors import HubError
from .identity import canonical_json, digest
from .native_config_io import load_mapping
from .pinned_files import file_entry
from .sft_implementation import MEGATRON_OWNER, MEGATRON_SOURCE, validate_megatron_recipe
from .store import _read_regular, _write

PATHS = {"megatron_checkout", "megatron_source_archive", "megatron_checkpoint",
         "megatron_checkpoint_receipt", "bridge_checkout", "model_path", "tokenizer_path",
         "train_data", "chat_template", "output_root", "site_config"}
PATCHES = {
    "megatron-prelude-handoff.patch": "66b545e2c7dac469734aa11bbe1bdeb2696332c053fad9bb160e8e1f0f862fbe",
    "megatron-bridge-config-audit.patch": "ea5de9df57473fad783c3b12d196ee0042bc41c8e7de267cc6847bb39d9a25c4",
    "megatron-bridge-optional-modelopt.patch": "2b7256c102f88f5e628df10e91765e84714c5e176097b5758c8a29866ce290f5",
}
PATCH_ROOT = Path(__file__).with_name("integration_patches")
TRAIN_SHELL = '''#!/bin/bash
set -euo pipefail
source "$1"
export PATH="$2" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec "$3" "$4" train --prepared "$5"
'''


def _need(condition, message, location=""):
    if not condition:
        raise HubError("SFT_MEGATRON", message, str(location))


def _invoke(argv, cwd, log, *, allowed=(0,)):
    _write(Path(str(log) + ".command.json"), canonical_json({"argv": argv, "cwd": str(cwd)}))
    with log.open("xb") as stream:
        result = subprocess.run(argv, cwd=cwd, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            stdout=stream, stderr=subprocess.STDOUT, check=False)
    _need(result.returncode in allowed, "Native command failed; inspect retained command and log.", log)


def _source(checkout, revision, members, output, patches):
    try:
        archive = subprocess.run(["git", "-C", str(checkout), "archive", revision, *members],
                                 check=True, capture_output=True).stdout
        output.mkdir()
        with tarfile.open(fileobj=BytesIO(archive)) as stream:
            stream.extractall(output, filter="data")
        for patch in patches:
            subprocess.run(["git", "apply", str(patch)], cwd=output,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": str(output.parent)}, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise HubError("SFT_MEGATRON", "Cannot reconstruct the pinned native source; retain the failed preparation and check the checkout/patch.", str(output)) from exc


def _common_rows(source, target):
    """Decode only the common export's JSON-string tools transport."""
    with source.open("rb") as incoming, target.open("xb") as outgoing:
        for line in incoming:
            row = json.loads(line)
            if "tools" in row:
                _need(isinstance(row["tools"], str), "Canonical tools transport must be a JSON string.")
                row["tools"] = json.loads(row["tools"])
                _need(isinstance(row["tools"], list), "Canonical tools must decode to a list.")
            # Tool dictionaries are rendered by the native template in insertion
            # order. Sorting their keys would change tokens after transport decode.
            outgoing.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n")


def compare_rows(reference, native, sequence_length):
    """Verify every native row against common canonical token/mask evidence."""
    count = supervised = 0
    with reference.open("rb") as expected, native.open("rb") as actual:
        for index, (left, right) in enumerate(zip_longest(expected, actual)):
            _need(left is not None and right is not None, "Native and canonical example counts differ.", index)
            common, row = json.loads(left), json.loads(right)
            tokens, masks = common["input_ids"], common["assistant_masks"]
            _need(len(tokens) <= sequence_length and len(masks) == len(tokens),
                  "Common example exceeds the explicit native context or has invalid masks.", index)
            expected_tokens = tokens + [262144] * (sequence_length + 1 - len(tokens))
            expected_masks = masks + [0] * (sequence_length + 1 - len(masks))
            _need(row.get("tokens") == expected_tokens and row.get("loss_mask") == expected_masks
                  and row.get("cu_seqlens") == row.get("cu_seqlens_padded") == [0, sequence_length],
                  "Native tokens, shifted labels/masks, padding or explicit causal span differ from canonical evidence.", index)
            count += 1
            supervised += sum(expected_masks[1:])
    _need(count > 0, "Canonical/native comparison requires at least one example.")
    return {"examples": count, "supervised_tokens": supervised, "sequence_length": sequence_length,
            "exact_tokens_shifted_labels_masks_padding_boundaries": True,
            "reference": file_entry(reference), "native_rows": file_entry(native), "runtime_qualified": False}


def _assets(values, site):
    paths = {key: Path(values[key]) for key in PATHS}
    files = {"train_data", "chat_template", "site_config", "megatron_source_archive", "megatron_checkpoint_receipt"}
    for key, path in paths.items():
        _need(path.is_file() if key in files else path.is_dir(), "Bound local input does not exist.", key)
    _need(type(values.get("master_port")) is int and 1024 <= values["master_port"] <= 65535,
          "Bind a dedicated unprivileged master_port.")
    slurm = site["slurm"]
    _need(type(slurm.get("num_nodes")) is int and slurm["num_nodes"] == 1
          and type(slurm.get("gpus_per_node")) is int and slurm["gpus_per_node"] == 8,
          "The native profile requires one node with eight devices, TP1/PP4/DP2/CP1.")
    python = values.get("native_python", sys.executable)
    _need(isinstance(python, str) and Path(python).is_absolute() and Path(python).is_file(),
          "Bind an existing absolute native_python interpreter.")
    return paths, python


def prepare_megatron(authored_inputs, bindings, output):
    from .campaign import _inventory, _validate_model
    from .native_data import prepare_data
    from .sft_execution import _configuration

    authored, documents, pins = authored_inputs
    _validate_model(documents["model"])
    recipe = documents["training"]["config"]
    validate_megatron_recipe(recipe)
    values, site = _configuration(Path(bindings).resolve(), None, implementation="megatron-prelude")
    paths, python = _assets(values, site)
    output = Path(output).absolute()
    _need(not output.exists() and not output.is_symlink(), "Choose a new handoff directory.", output)
    output = output.resolve()
    _need(not any(output.is_relative_to(paths[key]) or paths["output_root"].is_relative_to(paths[key])
                  for key in ("megatron_checkout", "bridge_checkout")), "Keep generated files outside native checkouts.")
    model_files, tokenizer_files = _inventory(paths["model_path"]), _inventory(paths["tokenizer_path"])
    args = recipe["megatron_args"]
    _need("--seq-length" in args and args.index("--seq-length") + 1 < len(args)
          and args[args.index("--seq-length") + 1].isdigit() and int(args[args.index("--seq-length") + 1]) > 0,
          "Set an explicit positive native --seq-length.")
    sequence_length = int(args[args.index("--seq-length") + 1])
    native = paths["output_root"] / (authored["name"] + "-" + uuid4().hex[:12] + ".native")
    _need(not native.exists() and not native.is_relative_to(output) and not output.is_relative_to(native),
          "Keep immutable handoff and mutable native run separate.")
    source_options = {"source_policy": documents["source"]} if "source" in documents else {}
    with prepare_data(paths, {"sft": {"max_seq_length": sequence_length}},
                      documents["model"]["chat_template"]["sha256"], **source_options) as data:
        output.mkdir(parents=True)
        try:
            for name, pin in data.files().items():
                shutil.copyfile(data.directory / name, output / name)
                _need(file_entry(output / name) == pin, "Canonical prepared data changed during retention.", name)
            retained = []
            for name, sha in PATCHES.items():
                patch = output / name
                _write(patch, _read_regular(PATCH_ROOT / name))
                _need(file_entry(patch)["sha256"] == "sha256:" + sha, "Native integration patch changed.", name)
                retained.append(patch)
            _source(paths["megatron_checkout"], MEGATRON_OWNER["revision"],
                    ["workflows/third_party/sft-megatron"], output / "producer", retained[:1])
            _source(paths["bridge_checkout"], MEGATRON_SOURCE["converter"]["revision"],
                    ["src", "scripts"], output / "bridge", retained[1:])
            shutil.copytree(paths["tokenizer_path"], output / "tokenizer")
            _need(_inventory(output / "tokenizer") == tokenizer_files, "Tokenizer changed while retaining source assets.")
            _need(not (output / "tokenizer/chat_templates").exists(), "Named tokenizer templates are outside this native profile.")
            # The common boundary supplies the exact effective template, retaining
            # upstream bytes independently. Native tokenization must reproduce it.
            (output / "tokenizer/chat_template.jinja").write_bytes(_read_regular(output / "effective-template.jinja"))
            _common_rows(output / "prepared.jsonl", output / "native-input.jsonl")
            _write(output / "recipe.json", canonical_json(recipe))
            native_bindings = {"schema_version": 1, "source_archive": str(paths["megatron_source_archive"]),
                "tokenizer": str(output / "tokenizer"), "train_data": str(output / "native-input.jsonl"),
                "checkpoint": str(paths["megatron_checkpoint"]), "checkpoint_receipt": str(paths["megatron_checkpoint_receipt"]),
                "launch": {"nodes": site["slurm"]["num_nodes"], "gpus_per_node": site["slurm"]["gpus_per_node"],
                           "master_port": values["master_port"]}, "simulation": values.get("simulation")}
            _write(output / "native-bindings.json", canonical_json(native_bindings))
            worker = output / "producer/workflows/components/workers/prelude_sft_prepare.py"
            _invoke([python, str(worker), "prepare", "--recipe", str(output / "recipe.json"),
                "--bindings", str(output / "native-bindings.json"), "--output", str(native)], output, output / "prepare.log")
            preparation = load_mapping(native / "preparation.json")
            _need(preparation.get("kind") == "prelude_native_sft_preparation" and preparation.get("prepared") == str(native)
                  and preparation.get("preparation_id") == digest({k: v for k, v in preparation.items() if k != "preparation_id"})[7:],
                  "Native producer returned a different preparation.")
            comparison = compare_rows(output / "preparation-examples.jsonl", native / "rows.jsonl", sequence_length)
            _write(output / "canonical-comparison.json", canonical_json(comparison))
            _write(output / "native-preparation.json", canonical_json(preparation))
            _write(output / "train.sh", TRAIN_SHELL.encode())
            container = site["container"]
            argv = ["/bin/bash", str(output / "train.sh"), container["env_file"],
                    container.get("path", "/usr/local/bin:/usr/bin:/bin"), python,
                    str(native / "prelude_sft_prepare.py"), str(native)]
            _write(output / "command.json", canonical_json({"argv": argv, "cwd": str(native / "run"),
                "execution_owner": "shared site container; native worker owns Torchrun", "nodes": 1, "gpus_per_node": 8}))
            body = {"schema_version": 2, "kind": "native_campaign_handoff", "campaign": authored["name"],
                "adapter": "megatron-prelude-native@1", "implementation": "megatron-prelude",
                "status": "prepared_only", "authored_files": pins, "declared_model": documents["model"],
                "training_owner": MEGATRON_OWNER, "bindings": file_entry(bindings),
                "local_model_files": model_files, "local_tokenizer_files": tokenizer_files,
                "local_paths": {k: str(v) for k, v in paths.items()}, "native_python": python,
                "site_pins": {"configuration": file_entry(paths["site_config"]), "image": file_entry(Path(container["image"])),
                              "environment": file_entry(Path(container["env_file"]))},
                "native_preparation_id": preparation["preparation_id"], "native_prepared": str(native),
                "run_directory": str(native / "run"), "files": _inventory(output), "continuation": "fresh",
                "resume_supported": False, "runtime_qualified": False, "release_eligible": False,
                "simulation": preparation.get("simulation")}
            manifest = {**body, "handoff_id": digest(body)}
            _write(output / "manifest.json", canonical_json(manifest))
        except BaseException:
            _write(output / "preparation-failed.json", canonical_json({"status": "failed", "native_prepared": str(native)}))
            raise
    return {"campaign": authored["name"], "status": "prepared_only", "output": str(output),
            "handoff_id": manifest["handoff_id"], "source_rows": data.source_rows, "prepared_examples": data.examples,
            "runtime_qualified": False, "release_eligible": False, "argv": argv,
            "next": "Run in the selected site container once, with one task and eight devices; native owns Torchrun."}


def collect_megatron(handoff, output, *, execution_receipt):
    from .campaign import _inventory
    from .native_handoff import _verify_handoff

    handoff, output = Path(handoff).resolve(), Path(output).absolute()
    manifest = _verify_handoff(handoff)
    _need(manifest.get("implementation") == "megatron-prelude", "Select an explicit Megatron handoff.")
    _need(execution_receipt is not None, "Megatron collection requires exact process and terminal scheduler evidence.")
    process = load_mapping(execution_receipt)
    _need(process.get("kind") == "native_process_result" and process.get("schema_version") == 3
          and process.get("handoff_id") == manifest["handoff_id"] and process.get("run_directory") == manifest["run_directory"],
          "Process evidence belongs to a different handoff.")
    _need(not output.exists() and not output.is_symlink(), "Choose a new collection directory.")
    _need(_inventory(Path(manifest["local_paths"]["model_path"])) == manifest["local_model_files"],
          "Bound HF mapping reference changed after preparation.")
    output.mkdir(parents=True)
    output = output.resolve()
    receipt = {"schema_version": 1, "kind": "prelude_native_sft_process",
        "preparation_id": manifest["native_preparation_id"], "exit_code": process.get("exit_code"),
        "scheduler": process.get("scheduler"), "simulation": process.get("simulation")}
    _write(output / "execution.json", canonical_json(receipt))
    native = Path(manifest["native_prepared"])
    _invoke([manifest["native_python"], str(native / "prelude_sft_collect.py"), "--prepared", str(native),
        "--execution-receipt", str(output / "execution.json"), "--bridge", str(handoff / "bridge"),
        "--reference", manifest["local_paths"]["model_path"], "--output", str(output / "native")],
        output, output / "collect.log", allowed=(0, 1))
    native_report = load_mapping(output / "native/report.json")
    _need(native_report.get("preparation_id") == manifest["native_preparation_id"]
          and native_report.get("collection_id") == digest({k: v for k, v in native_report.items() if k != "collection_id"})[7:]
          and native_report.get("status") in {"completed", "failed"}, "Native collection identity differs.")
    body = {"schema_version": 1, "kind": "native_sft_collection", "implementation": "megatron-prelude",
        "handoff_id": manifest["handoff_id"], "status": native_report["status"], "output": str(output),
        "execution": native_report["execution"], "native_collection": native_report,
        "simulation": native_report["simulation"], "runtime_qualified": False, "release_eligible": False,
        "resume_supported": False, "files": _inventory(output)}
    report = {**body, "collection_id": digest(body)}
    _write(output / "report.json", canonical_json(report))
    return report
