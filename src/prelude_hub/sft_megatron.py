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
from .sft_bindings import MEGATRON_PATHS as PATHS
from .sft_implementation import MEGATRON_OWNER, MEGATRON_SOURCE, validate_megatron_recipe
from .store import _file_metadata, _read_regular, _write

PATCHES = {
    "megatron-prelude-handoff.patch": "60d8b523570ba727f06f9fc32cc0c5d70edf54984b9ba0fb0a4a10dabd0b7098",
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


def _simulation(*values):
    _need(all(value is None or type(value) is bool for value in values),
          "Simulation evidence must be true, false or unknown.")
    if any(value is True for value in values):
        return True
    return None if any(value is None for value in values) else False


def _terminal(process):
    from .execution_evidence import validate_terminal_step

    _need(type(process.get("exit_code")) is int, "Retain an explicit integer process exit.")
    scheduler = validate_terminal_step(process.get("scheduler"))
    return process["exit_code"] == 0 and scheduler["state"] == "COMPLETED"


def _invoke(argv, cwd, log, *, allowed=(0,)):
    _write(Path(str(log) + ".command.json"), canonical_json({"argv": argv, "cwd": str(cwd)}))
    # Hub's worker transport path is absent from native train.sh. Remove only
    # this positively identified source root; preserve the site's overlay order.
    source_root = Path(__file__).resolve().parents[1]
    entries = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    pythonpath = os.pathsep.join(entry for entry in entries
                                if not entry or Path(entry).resolve() != source_root)
    with log.open("xb") as stream:
        result = subprocess.run(argv, cwd=cwd, env={**os.environ, "PYTHONPATH": pythonpath, "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            stdout=stream, stderr=subprocess.STDOUT, check=False)
    _need(result.returncode in allowed, "Native command failed; inspect retained command and log.", log)
    return result.returncode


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
    _need(all(type(slurm.get(key)) is int and slurm[key] > 0 for key in ("num_nodes", "gpus_per_node")),
          "Bind positive native node and per-node device counts; native preparation validates the effective layout.")
    python = values.get("native_python", sys.executable)
    _need(isinstance(python, str) and Path(python).is_absolute() and Path(python).is_file(),
          "Bind an existing absolute native_python interpreter.")
    return paths, python


def _model_parent(preparation, model_files):
    """Join the actual converted parent to every bound HF weight shard."""
    weights = {name: pin for name, pin in model_files.items() if name.endswith(".safetensors")}
    expected = {name: pin["sha256"][7:] for name, pin in weights.items()}
    parent = preparation.get("parent")
    _need(bool(weights) and isinstance(parent, dict) and parent.get("source_weight_shards") == expected,
          "Native parent source_weight_shards must exactly match every bound HF safetensors weight shard.")
    return {"native_preparation_id": preparation["preparation_id"], "native_parent_identity": digest(parent),
            "source_weight_shards": expected, "bound_weight_files": weights}


def _retain_common(handoff, manifest, output):
    """Retain common evidence with its original cross-record content pins."""
    names = {"preparation.json", "preparation-examples.jsonl", "canonical-comparison.json", "recipe.json",
             "effective-template.jinja", "upstream-template.jinja", "source.jsonl", "prepared.jsonl",
             "native-input.jsonl", "native-preparation.json", "native-bindings.json", "command.json"}
    source_files = {"source-provenance.json", "source-policy.json", "source-records.jsonl"}
    files = manifest["files"]
    _need(names <= files.keys(), "Retain the complete common preparation evidence.")
    reference = load_mapping(handoff / "preparation.json")
    _need(type(reference.get("schema_version")) is int and reference["schema_version"] == 2
          and reference.get("kind") == "native_preparation_reference"
          and reference.get("examples_file") == "preparation-examples.jsonl"
          and reference.get("examples_pin") == files["preparation-examples.jsonl"],
          "Common preparation must identify its retained canonical examples.")
    _need(not source_files.intersection(files) or source_files <= files.keys(),
          "Source provenance requires policy, records and control together.")
    if source_files <= files.keys():
        provenance = load_mapping(handoff / "source-provenance.json")
        _need(set(provenance) == {"schema_version", "kind", "policy_file", "policy_pin", "records_file",
              "records_pin", "record_count", "raw_source_pin", "admission"}
              and type(provenance["schema_version"]) is int and provenance["schema_version"] == 1
              and provenance["kind"] == "native_source_provenance"
              and provenance["policy_file"] == "source-policy.json" and provenance["records_file"] == "source-records.jsonl"
              and provenance["policy_pin"] == files["source-policy.json"] and provenance["records_pin"] == files["source-records.jsonl"]
              and provenance["raw_source_pin"] == files["source.jsonl"] and provenance["admission"] == "not_assessed"
              and type(provenance["record_count"]) is int and provenance["record_count"] > 0,
              "Source provenance must preserve its original source, policy, record pins and unassessed admission.")
        names.update(source_files)
    comparison = load_mapping(handoff / "canonical-comparison.json")
    preparation = load_mapping(handoff / "native-preparation.json")
    _need(comparison.get("reference") == files["preparation-examples.jsonl"]
          and _model_parent(preparation, manifest["local_model_files"]) == manifest.get("model_parent"),
          "Retain the original canonical comparison and joined native model parent.")
    pins = {**{name: files[name] for name in names}, "manifest.json": file_entry(handoff / "manifest.json")}
    for name, pin in pins.items():
        copied = _file_metadata(handoff / name, output / "handoff" / name)
        _need(copied == {"sha256": pin["sha256"], "size": pin["bytes"]},
              "Copied common evidence differs from its original content pin.", name)
    return pins


def prepare_megatron(authored_inputs, bindings, output):
    from .campaign import _inventory, _validate_model, _verify_model_inventory
    from .native_data import prepare_data
    from .sft_execution import _configuration

    authored, documents, pins = authored_inputs
    _validate_model(documents["model"])
    recipe = documents["training"]["config"]
    sequence_length = validate_megatron_recipe(recipe)
    values, site = _configuration(Path(bindings).resolve(), None, implementation="megatron-prelude")
    paths, python = _assets(values, site)
    output = Path(output).absolute()
    _need(not output.exists() and not output.is_symlink(), "Choose a new handoff directory.", output)
    output = output.resolve()
    _need(not any(output.is_relative_to(paths[key]) or paths["output_root"].is_relative_to(paths[key])
                  for key in ("megatron_checkout", "bridge_checkout")), "Keep generated files outside native checkouts.")
    _need(not any(output.is_relative_to(paths[key]) or paths["output_root"].is_relative_to(paths[key])
                  for key in ("model_path", "tokenizer_path", "megatron_checkpoint")),
          "Keep handoff and runtime outputs outside bound model, tokenizer and checkpoint directories.")
    model_files, tokenizer_files = _inventory(paths["model_path"]), _inventory(paths["tokenizer_path"])
    _verify_model_inventory(documents["model"], model_files, paths["model_path"])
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
                "bridge": str(output / "bridge"),
                "tokenizer": str(output / "tokenizer"), "train_data": str(output / "native-input.jsonl"),
                "checkpoint": str(paths["megatron_checkpoint"]), "checkpoint_receipt": str(paths["megatron_checkpoint_receipt"]),
                "launch": {"nodes": site["slurm"]["num_nodes"], "gpus_per_node": site["slurm"]["gpus_per_node"],
                           "master_port": values["master_port"]}, "simulation": values.get("simulation")}
            if native_bindings["launch"]["nodes"] > 1:
                from .sft_execution import _sites

                _, _, timeout = _sites(output, {"site": site, "bindings": values, "implementation": "megatron-prelude"})
                native_bindings["launch"]["rendezvous_timeout_seconds"] = timeout
            _write(output / "native-bindings.json", canonical_json(native_bindings))
            worker = output / "producer/workflows/components/workers/prelude_sft_prepare.py"
            _invoke([python, str(worker), "prepare", "--recipe", str(output / "recipe.json"),
                "--bindings", str(output / "native-bindings.json"), "--output", str(native)], output, output / "prepare.log")
            preparation = load_mapping(native / "preparation.json")
            _need(preparation.get("kind") == "prelude_native_sft_preparation" and preparation.get("prepared") == str(native)
                  and preparation.get("preparation_id") == digest({k: v for k, v in preparation.items() if k != "preparation_id"})[7:],
                  "Native producer returned a different preparation.")
            model_parent = _model_parent(preparation, model_files)
            _need(preparation.get("simulation") is _simulation(values.get("simulation"),
                  preparation["parent"].get("simulation"), preparation.get("simulation")),
                  "Native preparation cannot drop simulated or unknown parent/binding evidence.")
            comparison = compare_rows(output / "preparation-examples.jsonl", native / "rows.jsonl", sequence_length)
            _write(output / "canonical-comparison.json", canonical_json(comparison))
            _write(output / "native-preparation.json", canonical_json(preparation))
            _write(output / "train.sh", TRAIN_SHELL.encode())
            container = site["container"]
            argv = ["/bin/bash", str(output / "train.sh"), container["env_file"],
                    container.get("path", "/usr/local/bin:/usr/bin:/bin"), python,
                    str(worker), str(native)]
            _write(output / "command.json", canonical_json({"argv": argv, "cwd": str(native / "run"),
                "execution_owner": "shared site container; native worker owns Torchrun",
                "nodes": site["slurm"]["num_nodes"], "gpus_per_node": site["slurm"]["gpus_per_node"]}))
            body = {"schema_version": 2, "kind": "native_campaign_handoff", "campaign": authored["name"],
                "adapter": "megatron-prelude-native@1", "implementation": "megatron-prelude",
                "status": "prepared_only", "authored_files": pins, "declared_model": documents["model"],
                "training_owner": MEGATRON_OWNER, "bindings": file_entry(bindings),
                "local_model_files": model_files, "local_tokenizer_files": tokenizer_files,
                "model_parent": model_parent,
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
            "next": "Run one native task per selected node in the shared site container; native owns Torchrun."}


def collect_megatron(handoff, output, *, execution_receipt):
    from .campaign import _inventory
    from .native_handoff import _verify_handoff

    handoff, output = Path(handoff).resolve(), Path(output).absolute()
    manifest = _verify_handoff(handoff)
    _need(manifest.get("implementation") == "megatron-prelude", "Select an explicit Megatron handoff.")
    _need(execution_receipt is not None, "Megatron collection requires exact process and terminal scheduler evidence.")
    process = load_mapping(execution_receipt)
    _need(process.get("kind") == "native_process_result" and type(process.get("schema_version")) is int and process["schema_version"] == 3
          and process.get("handoff_id") == manifest["handoff_id"] and process.get("run_directory") == manifest["run_directory"],
          "Process evidence belongs to a different handoff.")
    completed = _terminal(process)
    _need(not output.exists() and not output.is_symlink(), "Choose a new collection directory.")
    output = output.resolve()
    native = Path(manifest["native_prepared"])
    _need(not any(output.is_relative_to(source) or source.is_relative_to(output)
                  for source in (handoff, native, *(Path(manifest["local_paths"][key])
                      for key in ("megatron_checkpoint", "model_path", "tokenizer_path")))),
          "Keep collection output separate from the immutable handoff, native preparation and bound model/tokenizer inputs.")
    _need(_inventory(Path(manifest["local_paths"]["model_path"])) == manifest["local_model_files"],
          "Bound HF mapping reference changed after preparation.")
    output.mkdir(parents=True)
    common_files = _retain_common(handoff, manifest, output)
    receipt = {"schema_version": 1, "kind": "prelude_native_sft_process",
        "preparation_id": manifest["native_preparation_id"], "exit_code": process.get("exit_code"),
        "scheduler": process.get("scheduler"), "simulation": process.get("simulation")}
    if "worker_step" in process:
        receipt["worker_step"] = process["worker_step"]
    _write(output / "execution.json", canonical_json(receipt))
    worker = handoff / "producer/workflows/components/workers/prelude_sft_collect.py"
    code = _invoke([manifest["native_python"], str(worker), "--prepared", str(native),
        "--execution-receipt", str(output / "execution.json"), "--bridge", str(handoff / "bridge"),
        "--reference", manifest["local_paths"]["model_path"], "--output", str(output / "native")],
        output, output / "collect.log", allowed=(0, 1))
    _need((output / "native/report.json").is_file(),
          f"Native collection exited with code {code} without a report; inspect retained command and log.",
          output / "collect.log")
    native_report = load_mapping(output / "native/report.json")
    _need(native_report.get("preparation_id") == manifest["native_preparation_id"]
          and native_report.get("collection_id") == digest({k: v for k, v in native_report.items() if k != "collection_id"})[7:]
          and native_report.get("status") in {"completed", "failed"}, "Native collection identity differs.")
    _need(isinstance(native_report.get("execution"), dict)
          and canonical_json(native_report["execution"].get("receipt")) == canonical_json(receipt),
          "Native collection must retain the exact submitted process evidence.")
    _need(native_report["status"] != "completed" or completed,
          "Native completion requires successful process and terminal scheduler evidence.")
    _need(native_report.get("simulation") is _simulation(manifest.get("simulation"),
          process.get("simulation"), native_report.get("simulation")),
          "Native collection cannot drop simulated or unknown handoff/process evidence.")
    _need(_verify_handoff(handoff) == manifest and _inventory(output / "handoff") == common_files,
          "Common handoff evidence changed during native collection.")
    body = {"schema_version": 1, "kind": "native_sft_collection", "implementation": "megatron-prelude",
        "handoff_id": manifest["handoff_id"], "status": native_report["status"], "output": str(output),
        "execution": native_report["execution"], "native_collection": native_report,
        "handoff": {"manifest": "handoff/manifest.json", "handoff_id": manifest["handoff_id"],
                    "retained_files": common_files, "model_parent": manifest["model_parent"]},
        "simulation": native_report["simulation"], "runtime_qualified": False, "release_eligible": False,
        "resume_supported": False, "files": _inventory(output)}
    report = {**body, "collection_id": digest(body)}
    _write(output / "report.json", canonical_json(report))
    return report
