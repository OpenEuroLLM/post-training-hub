"""Authored research campaigns and a bounded, explicit native SFT handoff.

These operations prepare files only. They neither create a Hub store nor submit
work, and preparation never establishes runtime or release qualification.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from textwrap import indent
from uuid import uuid4

import yaml

from .config import fields, load_mapping
from .consumer import prepare_prelude
from .data import canonicalize, content_text
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .pinned_files import file_entry
from .review import _publication_lock
from .store import _read_regular, _sync, _write

PARTS = {"model": "model", "data": "data_plan", "training": "training_plan",
         "evaluation": "evaluation_plan", "experiment": "ablation_plan", "release": "release_requirements"}
UPSTREAM = "OpenEuroLLM/post-training"
REVISION = "dc94ffcd228bf504d74449dfb1d77ea52f2870c2"
TEMPLATE_NAME = "hub-prelude-prefix"
MAX_DATA_BYTES = 2_000_000
NATIVE_FIELDS = {
    "model": {"dtype", "attn_implementation"},
    "training": {"max_steps", "learning_rate", "effective_batch_size", "per_device_train_batch_size",
                 "gradient_checkpointing", "bf16", "seed", "use_liger_kernel"},
    "sft": {"max_seq_length", "packing", "dataset_num_proc", "truncated_span_action"},
    "checkpointing": {"save_steps", "save_total_limit", "inference_checkpoint_steps"},
    "data": {"num_proc", "seed"},
    "accelerate": {"mixed_precision", "use_deepspeed", "dynamo_backend"},
    "logging": {"report_to", "logging_steps"},
}


def _need(condition, message, location="campaign"):
    if not condition:
        raise HubError("CAMPAIGN_CONFIG", message, str(location))


def _document(path, kind):
    value = load_mapping(path)
    _need(type(value.get("schema_version")) is int and (value["schema_version"] == 1 or value["schema_version"] == 2 and kind == "training_plan")
          and value.get("kind") == kind, f"Expected a supported schema_version and kind: {kind}.", path)
    return value


def _campaign(path):
    path = Path(path).resolve()
    authored = _document(path, "campaign")
    fields(authored, {"schema_version", "kind", "name", *PARTS}, {"schema_version", "kind", "name", *PARTS}, str(path))
    _need(isinstance(authored["name"], str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", authored["name"])),
          "Use a simple nonempty campaign name.", "name")
    documents, pins = {}, {path.name: file_entry(path)}
    for name, kind in PARTS.items():
        reference = authored[name]
        _need(isinstance(reference, str) and reference and not Path(reference).is_absolute(), "Use a relative campaign YAML path.", name)
        target = (path.parent / reference).resolve()
        _need(target.is_relative_to(path.parent), "Campaign references must stay inside the model home.", reference)
        documents[name] = _document(target, kind)
        pins[reference] = file_entry(target)
        if name == "training" and documents[name]["schema_version"] == 2:
            _need("config" not in documents[name], "Version 2 training plans use native_config; remove the embedded config mapping.", reference)
            native = documents[name].get("native_config")
            _need(isinstance(native, str) and native and not Path(native).is_absolute(), "Use a relative native_config path.", reference)
            native_path = (target.parent / native).resolve()
            _need(native_path.is_relative_to(path.parent), "Native config must stay inside the model home.", native)
            documents[name]["config"] = load_mapping(native_path)
            pins[native_path.relative_to(path.parent).as_posix()] = file_entry(native_path)
    return authored, documents, pins


def check_campaign(path: Path) -> dict:
    authored, documents, pins = _campaign(path)
    _native_config(documents)
    return {"campaign": authored["name"], "status": "authored_plan", "ready_for_training": False,
            "ready_for_release": False, "files": pins,
            "components": {name: {"file": authored[name], "kind": value["kind"],
                "owner": value.get("owner", value.get("repository")),
                "revision": value.get("revision", value.get("owner", {}).get("revision") if isinstance(value.get("owner"), dict) else None),
                "pending": value.get("pending", [])} for name, value in documents.items()},
            "next": "Bind retained local assets and prepare a native handoff; review data, masks and evaluation policy before training.",
            "claim": "Native configuration is referenced; its schema is validated by the producer during prepare." if documents["training"]["schema_version"] == 2 else "The supported native profile is valid. Data, evaluation, experiment and release files are proposals checked only for kind/version; this does not approve data, qualify a runtime or select a release."}


def _git(checkout, *args):
    try:
        return subprocess.check_output(["git", "-C", str(checkout), *args], stderr=subprocess.PIPE, text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise HubError("CAMPAIGN_CHECKOUT", "Cannot inspect the pinned post-training checkout.", str(checkout)) from exc


def _visible_checkout(checkout):
    # Index visibility flags can hide edits from status. Ignored bytecode is
    # safe only in interpreter cache directories, never as importable modules.
    tracked = _git(checkout, "ls-files", "-v", "-z", "--", "src", "scripts")
    _need(all(item.startswith("H ") for item in tracked.split("\0") if item),
          "Clear assume-unchanged/skip-worktree flags in native src/scripts before preparation.", checkout)
    ignored = _git(checkout, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", "src", "scripts")
    _need(not any(Path(name).suffix in {".py", ".pyc", ".pyo", ".so", ".pyd"} and "__pycache__" not in Path(name).parts
                  for name in ignored.split("\0") if name),
          "Remove ignored importable code from native src/scripts; ordinary __pycache__ files are allowed.", checkout)


def _inputs(bindings):
    source = Path(bindings).resolve()
    value = load_mapping(source)
    names = {"post_training_checkout", "model_path", "tokenizer_path", "train_data", "chat_template", "output_root"}
    fields(value, {"schema_version", *names}, {"schema_version", *names}, str(source))
    _need(type(value["schema_version"]) is int and value["schema_version"] == 1, "Bindings require schema_version: 1.", source)
    paths = {}
    for name in names:
        _need(isinstance(value[name], str) and value[name], "Bind an explicit local path.", name)
        path = (source.parent / value[name]).resolve()
        _need(path.is_file() if name in {"train_data", "chat_template"} else path.is_dir(), "The bound local file/directory must already exist.", name)
        paths[name] = path
    _need(paths["train_data"].suffix == ".jsonl", "Supply a bounded conversational .jsonl file; other exports need an explicit adapter.", "train_data")
    return paths, {"path": str(source), **file_entry(source)}


def _inventory(root):
    files = sorted(path for path in root.rglob("*") if not path.is_dir())
    _need(files and len(files) <= 4096, "Retain a nonempty model/tokenizer directory with at most 4096 files.", root)
    return {path.relative_to(root).as_posix(): file_entry(path) for path in files}


def _native_config(documents):
    training, model = documents["training"], documents["model"]
    native_file = training["schema_version"] == 2
    names = {"schema_version", "kind", "owner", "config"} | ({"native_config"} if native_file else set())
    fields(training, names, names, "training")
    _need(training["owner"] == {"repository": UPSTREAM, "revision": REVISION}, "Use the supported native producer revision; the integration patch is recorded separately.", "training.owner")
    fields(model, {"schema_version", "kind", "repository", "revision", "tokenizer", "chat_template"},
           {"schema_version", "kind", "repository", "revision", "tokenizer", "chat_template"}, "model")
    fields(model["tokenizer"], {"repository", "revision"}, {"repository", "revision"}, "model.tokenizer")
    fields(model["chat_template"], {"repository", "revision", "path", "sha256"},
           {"repository", "revision", "path", "sha256"}, "model.chat_template")
    for name, pin in (("model", model), ("tokenizer", model["tokenizer"]), ("chat_template", model["chat_template"])):
        _need(isinstance(pin, dict) and isinstance(pin.get("repository"), str) and pin["repository"]
              and isinstance(pin.get("revision"), str) and re.fullmatch(r"[0-9a-f]{40}", pin["revision"]), "Each asset needs a repository and immutable 40-character revision.", name)
    template = model["chat_template"]
    _need(isinstance(template.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", template["sha256"]), "Pin the upstream chat template SHA256.", "model.chat_template")
    config = deepcopy(training["config"])
    if native_file:
        _need(isinstance(config, dict), "Native configuration must be a mapping.", "training.native_config")
        return config
    names = {"method", "backend", "offline", "prefetch_assets", *NATIVE_FIELDS}
    fields(config, names, names, "training.config")
    for section, allowed in NATIVE_FIELDS.items():
        fields(config[section], allowed, allowed - ({"seed"} if section == "data" else set()), "training.config." + section)
    _need(config["method"] == "sft" and config["backend"] == "trl", "The native handoff currently supports SFT through TRL only.")
    for section, keys in {"training": ["max_steps", "effective_batch_size", "per_device_train_batch_size"],
                          "sft": ["max_seq_length", "dataset_num_proc"], "data": ["num_proc"],
                          "checkpointing": ["save_steps", "save_total_limit"], "logging": ["logging_steps"]}.items():
        for key in keys:
            _need(type(config[section][key]) is int and config[section][key] > 0, "Use a positive integer.", f"{section}.{key}")
    rate = config["training"]["learning_rate"]
    _need(type(rate) in (int, float) and 0 < rate <= sys.float_info.max, "Use a finite positive learning rate.", "training.learning_rate")
    for section in ("training", "data"):
        seed = config[section].get("seed", 42)
        _need(type(seed) is int and 0 <= seed < 2**32, "Use an integer seed from 0 through 4294967295.", f"{section}.seed")
    for key in ("gradient_checkpointing", "use_liger_kernel"):
        _need(type(config["training"][key]) is bool, "Use a boolean.", f"training.{key}")
    _need(config["model"]["attn_implementation"] in ("eager", "sdpa", "flash_attention_2", "flash_attention_3"),
          "Use eager, sdpa, flash_attention_2 or flash_attention_3; the worker must support the chosen implementation.", "model.attn_implementation")
    _need(config["sft"]["truncated_span_action"] in ("warn", "drop"), "Use warn or drop.", "sft.truncated_span_action")
    interval = config["checkpointing"]["inference_checkpoint_steps"]
    _need(interval is None or type(interval) is int and interval > 0,
          "Use null or a positive integer.", "checkpointing.inference_checkpoint_steps")
    _need(config["model"]["dtype"] == "bfloat16" and config["training"]["bf16"] is True,
          "This launch profile requires model.dtype: bfloat16 and training.bf16: true.")
    _need(config["offline"] is True and config["prefetch_assets"] is False and config["logging"]["report_to"] == [],
          "This local handoff requires offline: true, prefetch_assets: false and logging.report_to: [].")
    _need(config["training"]["effective_batch_size"] == config["training"]["per_device_train_batch_size"] == 1
          and config["sft"].get("packing") is False, "The bounded native handoff requires batch size 1 and packing: false.")
    _need(config["accelerate"] == {"mixed_precision": "bf16", "use_deepspeed": False, "dynamo_backend": "no"},
          "Use the explicit single-device bf16/no-DeepSpeed/no-dynamo launch profile.")
    return config


def _prepared(paths, config, template_hash):
    source = paths["train_data"]
    _need(source.stat().st_size <= MAX_DATA_BYTES, "The input subset must be at most 2 MB.", source)
    with source.open("rb") as stream:
        raw = stream.read(MAX_DATA_BYTES + 1)
    _need(len(raw) <= MAX_DATA_BYTES, "The input subset grew beyond 2 MB.", source)
    try:
        rows = [json.loads(line.decode("utf-8")) for line in raw.split(b"\n") if line.strip()]
    except (UnicodeDecodeError, ValueError) as exc:
        raise HubError("CAMPAIGN_DATA", "Supply UTF-8 JSONL conversations.", str(source)) from exc
    _need(0 < len(rows) <= 100, "Supply 1–100 source conversations.", source)
    records = canonicalize(rows, source_id=bytes_digest(raw), file=str(source))
    upstream = _read_regular(paths["chat_template"])
    _need(bytes_digest(upstream) == "sha256:" + template_hash, "The retained upstream template differs from its declared SHA256.", "chat_template")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(paths["tokenizer_path"]), local_files_only=True, trust_remote_code=False)
    bundle = prepare_prelude(records, tokenizer, upstream.decode("utf-8"), max_tokens=config["sft"].get("max_seq_length"))
    exported = []
    for record in records:
        for target, message in enumerate(record["messages"]):
            if message["role"] != "assistant":
                continue
            messages = deepcopy(record["messages"][:target + 1])
            for index, item in enumerate(messages):
                item["content"] = content_text(item["content"])
                item["supervise"] = index == target
                if index < target and item["role"] == "assistant":
                    item["content"] = re.sub(r"<think>.*?</think>\s*", "", item["content"], flags=re.S)
                    item["reasoning_content"] = ""
                for call in item.get("tool_calls", []):
                    call["function"]["arguments"] = json.dumps(call["function"]["arguments"], ensure_ascii=False)
            # Uniform structs avoid datasets inferring List(Json), which Arrow
            # cannot slice in TRL's tokenized-dataset truncation. Null reasoning
            # preserves the template's inline-think fallback; an empty string
            # would change its meaning. Verify that padding changes no tokens.
            messages = [{"name": None, "reasoning_content": None, "tool_call_id": None,
                         "tool_calls": [], **item} for item in messages]
            rendered = tokenizer.apply_chat_template(messages, tools=record["tools"], return_dict=True, return_assistant_tokens_mask=True)
            expected = bundle["examples"][len(exported)]
            _need(rendered["input_ids"] == expected["input_ids"] and rendered["assistant_masks"] == expected["assistant_masks"],
                  "The conversational export does not preserve the qualified consumer's exact tokens and masks.")
            exported.append({"messages": messages, "tools": json.dumps(record["tools"], ensure_ascii=False)})
    return raw, upstream, tokenizer.chat_template.encode(), bundle, exported


def _launcher(checkout, output, run_directory):
    # A deliberately transparent native entrypoint: no scheduler, download or
    # trainer replacement. The unique template registration is required.
    script = f'''import fcntl, hashlib, json, os, pathlib, runpy, stat, subprocess, sys, uuid
for name, value in {{"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled"}}.items():
    os.environ[name] = value
root = pathlib.Path({str(checkout)!r})
handoff = pathlib.Path({str(output)!r})
if sys.argv[1:] != ["--config", str(handoff / "config.yaml")]:
    raise SystemExit("Use the exact command.json arguments. Edit authored settings and prepare a new handoff for changes.")
manifest = json.loads((handoff / "manifest.json").read_text())
for name in ("config.yaml", "prepared.jsonl", "preparation.json", "effective-template.jinja", "accelerate.yaml"):
    raw = (handoff / name).read_bytes()
    if manifest["files"][name] != {{"bytes": len(raw), "sha256": "sha256:" + hashlib.sha256(raw).hexdigest()}}:
        raise SystemExit("Prepared input changed: " + name + ". Restore the handoff or prepare a new one.")
if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != {REVISION!r} or subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"], text=True).strip():
    raise SystemExit("Restore the clean pinned post-training checkout before launch.")
tracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "-v", "-z", "--", "src", "scripts"], text=True)
if any(not item.startswith("H ") for item in tracked.split("\\0") if item):
    raise SystemExit("Clear assume-unchanged/skip-worktree flags in native src/scripts before launch.")
ignored = subprocess.check_output(["git", "-C", str(root), "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", "src", "scripts"], text=True)
if any(pathlib.Path(name).suffix in {{".py", ".pyc", ".pyo", ".so", ".pyd"}} and "__pycache__" not in pathlib.Path(name).parts for name in ignored.split("\\0") if name):
    raise SystemExit("Remove ignored importable code from native src/scripts; ordinary __pycache__ files are allowed.")
run_directory = pathlib.Path({str(run_directory)!r})
ownership_path = run_directory.parent / ("." + run_directory.name + ".handoff.lock")
ownership_fd = os.open(ownership_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
ownership = os.fdopen(ownership_fd, "rb")
if not stat.S_ISREG(os.fstat(ownership.fileno()).st_mode):
    raise SystemExit("Native ownership lock must be a regular file.")
try:
    fcntl.flock(ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("This prepared native run is already owned by another launcher.")
if run_directory.exists() or run_directory.is_symlink():
    raise SystemExit("Native output already exists. This fresh handoff does not authorize implicit resume; prepare a new output or use an explicitly reviewed native resume workflow.")
fallback_receipt = run_directory.parent / ("." + run_directory.name + ".process-result.json")
if fallback_receipt.exists() or fallback_receipt.is_symlink():
    raise SystemExit("A process result already exists for this handoff. Preserve it and prepare a new handoff for another attempt.")
tokenizer_root = pathlib.Path(manifest["local_paths"]["tokenizer_path"])
actual_names = {{path.relative_to(tokenizer_root).as_posix() for path in tokenizer_root.rglob("*") if not path.is_dir()}}
if actual_names != set(manifest["local_tokenizer_files"]):
    raise SystemExit("Tokenizer inventory changed; prepare a new handoff.")
for name, pin in manifest["local_tokenizer_files"].items():
    path = tokenizer_root / name
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != tokenizer_root and parent.is_relative_to(tokenizer_root)):
        raise SystemExit("Tokenizer contains a symbolic link; restore the retained files.")
    with path.open("rb") as stream:
        actual = {{"bytes": path.stat().st_size, "sha256": "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()}}
    if actual != pin:
        raise SystemExit("Tokenizer input changed: " + name + ". Prepare a new handoff.")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_root), local_files_only=True, trust_remote_code=False)
tokenizer.chat_template = (handoff / "effective-template.jinja").read_text()
rows = [json.loads(line) for line in (handoff / "prepared.jsonl").read_bytes().split(b"\\n") if line.strip()]
examples = json.loads((handoff / "preparation.json").read_text())["examples"]
if len(rows) != len(examples):
    raise SystemExit("Prepared example count changed; prepare a new handoff.")
for row, expected in zip(rows, examples, strict=True):
    actual = tokenizer.apply_chat_template(row["messages"], tools=json.loads(row["tools"]), return_dict=True, return_assistant_tokens_mask=True)
    if actual["input_ids"] != expected["input_ids"] or actual["assistant_masks"] != expected["assistant_masks"]:
        raise SystemExit("Worker tokenizer differs from the preparation-time tokens or supervision masks. Qualify this worker before training.")
import torch
visible_devices = torch.cuda.device_count()
if not torch.cuda.is_available() or visible_devices != 1:
    raise SystemExit("This native profile requires exactly one available GPU; found " + str(visible_devices) + " visible devices. Configure the execution site to expose exactly one allocated device before launch.")
sys.path.insert(0, str(root / "src"))
from post_training.chat_templates.registry import register_chat_template
register_chat_template({TEMPLATE_NAME!r}, {str(output / "effective-template.jinja")!r})
def record_result(exit_code):
    receipt_path = run_directory / "process-result.json" if run_directory.is_dir() and not run_directory.is_symlink() else fallback_receipt
    value = {{"schema_version": 2, "kind": "native_process_result", "handoff_id": manifest["handoff_id"],
              "run_directory": str(run_directory), "exit_code": exit_code,
              "simulation": True if manifest.get("simulation") is True else None}}
    directory = receipt_path.parent
    directory_fd = os.open(directory.anchor, os.O_RDONLY | os.O_DIRECTORY)
    temporary = ".pending-process-" + uuid.uuid4().hex
    created = False
    try:
        for component in directory.parts[1:]:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = child
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd)
        created = True
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, receipt_path.name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd, follow_symlinks=False)
        os.fsync(directory_fd)
    finally:
        if created:
            os.unlink(temporary, dir_fd=directory_fd)
        os.close(directory_fd)
exit_code = 0
try:
    runpy.run_path(str(root / "scripts/train.py"), run_name="__main__")
except BaseException as exc:
    if isinstance(exc, SystemExit):
        exit_code = 0 if exc.code is None else exc.code % 256 if isinstance(exc.code, int) else 1
    else:
        exit_code = -2 if isinstance(exc, KeyboardInterrupt) else 1
    raise
finally:
    record_result(exit_code)
'''
    return "def main():\n" + indent(script, "    ") + '\nif __name__ == "__main__":\n    main()\n'


def prepare_campaign(path: Path, bindings: Path, output: Path) -> dict:
    if load_mapping(Path(bindings)).get("schema_version") == 2:
        from .native_handoff import prepare_native_campaign
        return prepare_native_campaign(path, bindings, output)
    output = Path(output).absolute()
    _need(not output.exists() and not output.is_symlink(), "Choose a new output directory; a native handoff is never overwritten.", output)
    authored, documents, pins = _campaign(path)
    _need(documents["training"]["schema_version"] == 1, "Use schema_version: 2 bindings for a native training plan.")
    config = _native_config(documents)
    paths, binding_pin = _inputs(bindings)
    checkout = paths["post_training_checkout"]
    _need(not paths["output_root"].is_relative_to(checkout),
          "Keep output_root outside the pinned native checkout so execution files cannot dirty it.", paths["output_root"])
    _need(_git(checkout, "rev-parse", "HEAD") == REVISION and not _git(checkout, "status", "--porcelain", "--untracked-files=all"),
          "Use the exact pinned post-training checkout with a clean tracked tree.", checkout)
    _visible_checkout(checkout)
    _need((checkout / "scripts/train.py").is_file() and (checkout / "src/post_training/config.py").is_file(), "The native checkout is incomplete.", checkout)
    model_files, tokenizer_files = _inventory(paths["model_path"]), _inventory(paths["tokenizer_path"])
    raw, upstream, effective, prepared, rows = _prepared(paths, config, documents["model"]["chat_template"]["sha256"])
    run_name = authored["name"] + "-" + uuid4().hex[:12]
    run_directory = paths["output_root"] / run_name
    execution_directory = paths["output_root"] / (run_name + ".execution")
    _need(not run_directory.exists(), "Native run output already exists; prepare a fresh handoff.", run_directory)
    config.update(offline=True, prefetch_assets=False, run_name=run_name, deepspeed=None,
                  paths={"output_base": str(paths["output_root"])})
    config["model"].update(name_or_path=str(paths["model_path"]), tokenizer_name_or_path=str(paths["tokenizer_path"]))
    config["data"].update(chat_template=TEMPLATE_NAME, datasets=[{"name": "campaign-subset", "path": str(output / "prepared.jsonl"), "split": "train", "weight": 1.0, "transform": None}])
    config["logging"]["report_to"] = []
    accelerate = {"compute_environment": "LOCAL_MACHINE", "distributed_type": "NO", "mixed_precision": "bf16",
                  "use_cpu": False, "num_processes": 1, "num_machines": 1, "machine_rank": 0,
                  "main_training_function": "main", "rdzv_backend": "static", "same_network": True,
                  "gpu_ids": "all", "downcast_bf16": "no"}
    argv = ["accelerate", "launch", "--config_file", str(output / "accelerate.yaml"), "--num_processes", "1", "--num_machines", "1", "--mixed_precision", "bf16", "--dynamo_backend", "no", str(output / "launch.py"), "--config", str(output / "config.yaml")]
    files = {"config.yaml": yaml.safe_dump(config, sort_keys=False).encode(), "launch.py": _launcher(checkout, output, run_directory).encode(),
             "accelerate.yaml": yaml.safe_dump(accelerate, sort_keys=False).encode(),
             "source.jsonl": raw, "upstream-template.jinja": upstream, "effective-template.jinja": effective,
             "prepared.jsonl": b"".join(canonical_json(row) + b"\n" for row in rows), "preparation.json": canonical_json(prepared),
             "command.json": canonical_json({"argv": argv, "cwd": str(execution_directory), "site_binding": "separate; use an owned allocation and qualified worker environment"}),
             "README.md": b"# Prepared native SFT handoff\n\nInspect config.yaml, preparation.json and command.json before running. Run the exact command.json argv in its recorded cwd; scheduler files belong in that separate execution directory. Use launch.py with Python 3.12 or later: it registers the corrected prefix template before calling native post-training. The execution site must expose exactly one allocated GPU; the launcher refuses CPU execution or multiple visible GPUs. The launcher refuses existing run output and rechecks tokenizer files and exact tokens/masks in the worker. Model-file hashes are recorded during preparation but are not reverified at launch. Dataset-loader behavior still requires qualification in the selected worker environment. No scheduler submission, model loading or training was performed. Local asset hashes do not authenticate the declared remote revisions. Data admission, worker qualification, evaluation and release approval remain separate.\n"}
    body = {"schema_version": 1, "kind": "native_campaign_handoff", "campaign": authored["name"], "status": "prepared_only",
            "adapter": "post-training-prelude-prefix@1", "runtime_qualified": False, "release_eligible": False,
            "authored_files": pins, "bindings": binding_pin, "training_owner": documents["training"]["owner"],
            "declared_model": documents["model"], "local_model_files": model_files, "local_tokenizer_files": tokenizer_files,
            "local_paths": {name: str(value) for name, value in paths.items()}, "run_directory": str(run_directory),
            "execution_directory": str(execution_directory),
            "claim": "Local preparation and exact CPU supervision checks; remote asset provenance and native worker execution remain unqualified.",
            "files": {name: {"sha256": bytes_digest(value), "bytes": len(value)} for name, value in files.items()}}
    manifest = {**body, "handoff_id": digest(body)}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".pending-campaign-", dir=output.parent))
    try:
        for name, value in {**files, "manifest.json": canonical_json(manifest)}.items():
            _write(stage / name, value)
        _sync(stage)
        with _publication_lock(output.parent / ("." + output.name + ".campaign.lock")):
            _need(not output.exists() and not output.is_symlink(), "Another publisher created this handoff; use a new output.", output)
            try:
                execution_directory.mkdir()
            except FileExistsError as exc:
                raise HubError("CAMPAIGN_CONFIG", "Execution directory already exists; prepare a fresh handoff.", str(execution_directory)) from exc
            try:
                os.rename(stage, output)
            except BaseException:
                try:
                    execution_directory.rmdir()
                except OSError:
                    pass  # Preserve external writers' files; remove only our empty directory.
                raise
            _sync(output.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {"campaign": authored["name"], "status": "prepared_only", "output": str(output), "handoff_id": manifest["handoff_id"],
            "source_rows": len([line for line in raw.split(b"\n") if line.strip()]), "prepared_examples": len(rows),
            "runtime_qualified": False, "release_eligible": False, "argv": argv,
            "next": "Review the prepared files and qualify the native consumer/runtime before executing command.json in your site environment."}
