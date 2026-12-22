"""Collect native training evidence without executing or loading models.

A content inventory is not a resume/readiness certificate. Stock Trainer state
proves checkpoint-step progress only; runtime and row consumption stay unknown.
"""

from contextlib import contextmanager
import fcntl
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

from .campaign import REVISION, UPSTREAM
from .config import load_mapping
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .pinned_files import _safe_name, file_entry, verify_files
from .review import _publication_lock
from .store import _file_metadata, _read_regular, _regular_descriptor, _sync, _write

def _need(condition, message, location="native training"):
    if not condition:
        raise HubError("NATIVE_COLLECTION", message, str(location))


def _path(path):
    path = Path(path).absolute()
    _need(
        not any(part.is_symlink() for part in (path, *path.parents)),
        "Use paths without symbolic links.",
        path,
    )
    return path.resolve()


def _unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        _need(key not in value, "JSON object keys must be unique.", key)
        value[key] = item
    return value


def _finite_float(value):
    result = float(value)
    _need(math.isfinite(result), "JSON numbers must be finite.")
    return result


def _invalid_constant(value):
    raise HubError("NATIVE_COLLECTION", "JSON numbers must be finite.", value)


@contextmanager
def _json_stream(path):
    """Read a regular file without following links or accepting concurrent edits."""
    with _regular_descriptor(path) as descriptor:
        before = os.fstat(descriptor)
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            yield stream
        after = os.fstat(descriptor)
        with _regular_descriptor(path) as current:
            retained = os.fstat(current)
        _need(
            all(getattr(before, key) == getattr(after, key) == getattr(retained, key)
                for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")),
            "JSON evidence changed while it was being read.",
            path,
        )


def _json(path):
    try:
        with _json_stream(path) as raw, io.TextIOWrapper(raw, encoding="utf-8") as stream:
            value = json.load(stream, object_pairs_hook=_unique_pairs,
                              parse_float=_finite_float, parse_constant=_invalid_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        raise HubError(
            "NATIVE_COLLECTION", "Expected a complete UTF-8 JSON object.", str(path)
        ) from exc
    _need(isinstance(value, dict), "Expected a JSON object.", path)
    canonical_json(value)
    return value


def _trainer_state(path):
    """Validate all state bytes while retaining only one history entry in memory.

    The full native file is retained separately. Strict validation also covers
    discarded history entries, including duplicate keys and nonfinite numbers.
    """
    import ijson
    from ijson.common import ObjectBuilder

    state, entry = ObjectBuilder(), None
    containers, field = [], None
    history = None
    try:
        with _json_stream(path) as stream:
            for _, event, value in ijson.parse(stream):
                depth = len(containers)
                if event == "number" and not isinstance(value, int):
                    value = float(value)
                    _need(math.isfinite(value), "JSON numbers must be finite.", path)
                if event == "map_key":
                    _need(value not in containers[-1], "JSON object keys must be unique.", path)
                    containers[-1].add(value)
                    if depth == 1:
                        field = value
                if depth == 0:
                    _need(event == "start_map", "Expected a JSON object.", path)
                if field == "log_history" and depth > 0:
                    if depth == 1 and event != "map_key":
                        _need(event == "start_array", "Trainer log_history must be an array.", path)
                        history = {"entries": 0, "last_entry": None}
                    elif depth >= 2 and not (depth == 2 and event == "end_array"):
                        if entry is None:
                            entry = ObjectBuilder()
                        entry.event(event, value)
                        if (depth == 2 and event not in {"start_map", "start_array"}) or (
                            depth == 3 and event in {"end_map", "end_array"}
                        ):
                            history["entries"] += 1
                            history["last_entry"] = entry.value
                            entry = None
                else:
                    state.event(event, value)
                if event in {"start_map", "start_array"}:
                    containers.append(set() if event == "start_map" else None)
                elif event in {"end_map", "end_array"}:
                    containers.pop()
                    if len(containers) == 1:
                        field = None
        return state.value, history
    except (ijson.JSONError, UnicodeDecodeError, ValueError) as exc:
        raise HubError("NATIVE_COLLECTION", "Expected a complete UTF-8 JSON object.", str(path)) from exc


def _inventory(root):
    if not root.exists():
        return {}
    _need(root.is_dir(), "Native run must be a directory.", root)
    found = {}
    for path in root.rglob("*"):
        _need(not path.is_symlink(), "Native outputs must not contain symbolic links.", path)
        if path.is_dir():
            continue
        found[path.relative_to(root).as_posix()] = file_entry(path)
    return found


def _contains(expected, actual):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _contains(value, actual[key]) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(
            _contains(left, right) for left, right in zip(expected, actual, strict=True)
        )
    return type(expected) is type(actual) and expected == actual


@contextmanager
def _run_lock(run):
    path = run.parent / ("." + run.name + ".handoff.lock")
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(descriptor, "rb") as stream:
        _need(
            stat.S_ISREG(os.fstat(stream.fileno()).st_mode),
            "Run ownership lock must be a regular file.",
            path,
        )
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HubError(
                "NATIVE_COLLECTION_BUSY",
                "Another native operation owns this run. Retry preparation or collection after it exits.",
                str(run),
            ) from exc
        yield


def _native_control(root, name, files, issues, *, yaml_file=False, reader=None):
    """Preserve malformed native output as evidence; hub inputs stay strict."""
    if name not in files:
        return None
    try:
        value = load_mapping(root / name) if yaml_file else (reader or _json)(root / name)
        canonical_json(value)
        return value
    except (HubError, OSError, ValueError, TypeError) as exc:
        reason = exc.message if isinstance(exc, HubError) else type(exc).__name__
        issues.append({"file": name, "parsed": False, "retained": True, "reason": reason})
        return None


def _checkpoint(run, name, files, inference=False):
    root = run / name
    local = {
        key[len(name) + 1 :]: value for key, value in files.items() if key.startswith(name + "/")
    }
    step = int(root.name.split("-")[-1])
    issues = []
    details = _native_control(root, "trainer_state.json", local, issues, reader=_trainer_state)
    state, history = details if details is not None else (None, None)
    if state is not None and (
        type(state.get("global_step")) is not int or state["global_step"] != step
    ):
        issues.append(
            {
                "file": "trainer_state.json",
                "parsed": False,
                "retained": True,
                "reason": "Trainer global_step does not match the checkpoint directory.",
            }
        )
        state = None
    model_config = _native_control(root, "config.json", local, issues)
    weights = sorted(
        key
        for key in local
        if key.endswith(".safetensors") or key.startswith("pytorch_model") and key.endswith(".bin")
    )
    indexes = sorted(key for key in local if key.endswith(".index.json"))
    references, missing = set(), []
    for index in indexes:
        value = _native_control(root, index, local, issues)
        if value is None:
            continue
        mapping = value.get("weight_map")
        if (
            not isinstance(mapping, dict)
            or not mapping
            or not all(
                isinstance(shard, str)
                and re.fullmatch(r"[A-Za-z0-9_.-]+", shard)
                and shard.endswith((".safetensors", ".bin"))
                for shard in mapping.values()
            )
        ):
            issues.append(
                {
                    "file": index,
                    "parsed": False,
                    "retained": True,
                    "reason": "Index requires a nonempty weight_map of local weight filenames.",
                }
            )
            continue
        references.update(mapping.values())
    missing = sorted(references - set(local))
    sharded = {
        key: re.fullmatch(r"(model|pytorch_model)-(\d+)-of-(\d+)\.(safetensors|bin)", key)
        for key in weights
    }
    matches = [value for value in sharded.values() if value is not None]
    if matches:
        groups = {(value[1], int(value[3]), value[4]) for value in matches}
        ordinals = {int(value[2]) for value in matches}
        count = int(matches[0][3])
        weight_layout = (
            bool(indexes)
            and len(matches) == len(weights)
            and len(groups) == 1
            and count > 0
            and len(matches) == len(ordinals) == count
            and min(ordinals) == 1
            and max(ordinals) == count
            and references == set(weights)
        )
    else:
        weight_layout = (
            len(weights) == 1
            and weights[0] in {"model.safetensors", "pytorch_model.bin"}
            and (not indexes or references == set(weights))
        )
    if weights and not weight_layout:
        issues.append(
            {
                "file": name,
                "parsed": False,
                "retained": False,
                "reason": "Weight layout is incomplete: require a canonical single file or an index binding every shard from 1 through N.",
            }
        )
    tokenizer = {
        key: value
        for key, value in local.items()
        if key.startswith(
            (
                "tokenizer",
                "special_tokens",
                "added_tokens",
                "vocab",
                "merges",
                "chat_template",
                "spiece",
                "sentencepiece",
            )
        )
    }
    observed = (
        not issues
        and model_config is not None
        and weight_layout
        and all(local[key]["bytes"] > 0 for key in weights)
        and "tokenizer_config.json" in tokenizer
        and (
            any(
                key in tokenizer
                for key in (
                    "tokenizer.json",
                    "tokenizer.model",
                    "spiece.model",
                    "sentencepiece.bpe.model",
                )
            )
            or "vocab.json" in tokenizer
            and "merges.txt" in tokenizer
        )
        and not missing
        and (inference or state is not None)
    )
    return {
        "path": name,
        "kind": "inference" if inference else "trainer",
        "step": step,
        "trainer_global_step": state["global_step"] if state else None,
        "required_files_observed": observed,
        "resume_qualified": False,
        "weights": weights,
        "indexes": indexes,
        "missing_shards": missing,
        "tokenizer_files": tokenizer,
        "files": local,
        "trainer_state": state,
        "trainer_state_file": {
            "path": f"native/{name}/trainer_state.json", **local["trainer_state.json"]
        } if "trainer_state.json" in local else None,
        "trainer_history": history,
        "model_config": model_config,
        "parse_issues": issues,
    }


def _receipt(path, run, handoff_id):
    value = _json(path)
    _need(
        set(value)
        == {"schema_version", "kind", "handoff_id", "run_directory", "exit_code", "simulation"} | ({"scheduler"} if value.get("schema_version") == 3 else set())
        and type(value["schema_version"]) is int
        and value["schema_version"] in {1, 2, 3}
        and value["kind"] == "native_process_result"
        and value["handoff_id"] == handoff_id
        and value["run_directory"] == str(run)
        and type(value["exit_code"]) is int
        and (
            type(value["simulation"]) is bool
            or value["schema_version"] in {2, 3}
            and value["simulation"] is None
        ),
        "Process result must bind this handoff/run; v1 simulation is boolean, v2/v3 may be null, and v3 requires terminal scheduler evidence.",
        run,
    )
    if value["schema_version"] == 3:
        from .execution_evidence import validate_terminal_step
        validate_terminal_step(value["scheduler"])
    return value


def _attempt_workers(manifest, submitted, process):
    nodes = submitted.get("slurm", {}).get("num_nodes", 1)
    _need(manifest.get("worker_guard") in (None, "slurm-shared@1"), "Unsupported native worker guard; use its matching collector.")
    if manifest.get("worker_guard") != "slurm-shared@1":
        return None
    execution = _path(manifest["execution_directory"])
    marker = execution / "claimed-step"
    step = os.readlink(marker) if marker.is_symlink() else None
    records = []
    for path in sorted(execution.glob("claimed-node-*")):
        record = {"claim": path.name, "start": None, "exit_code": None, "files": {}}
        if path.is_dir() and not path.is_symlink():
            for name in ("start", "exit"):
                target = path / name
                if target.is_file() and not target.is_symlink() and target.stat().st_size <= 4096:
                    raw = _read_regular(target)
                    record["files"][name] = {"bytes": len(raw), "sha256": bytes_digest(raw)}
                    text = raw.decode("utf-8", errors="replace").splitlines()
                    if name == "start" and len(text) == 4:
                        record["start"] = {"step": text[0], "node_id": text[1], "node_name": text[2], "hostname": text[3]}
                    elif name == "exit" and len(text) == 1 and re.fullmatch(r"[0-9]{1,3}", text[0]) and int(text[0]) <= 255:
                        record["exit_code"] = int(text[0])
        records.append(record)
    scheduler = process.get("scheduler") if process is not None else None
    terminal = scheduler is not None
    if terminal:
        key = f"{scheduler['job_id']}.{scheduler['step_id']}.r{scheduler['restart_count']}"
        _need(step is None and not records or step == key, "Terminal scheduler receipt belongs to a different worker step/restart.")
        _need(all(record["start"] is None or record["start"]["node_name"] in scheduler["node_names"] for record in records), "Worker host is absent from the terminal scheduler observation.")
    complete = bool(step and re.fullmatch(r"[0-9]+\.[0-9]+\.r[0-9]+", step)) and {record["claim"] for record in records} == {f"claimed-node-{node}" for node in range(nodes)}
    complete = complete and all(record["start"] is not None and record["start"]["step"] == step and record["claim"] == "claimed-node-" + record["start"]["node_id"] and record["exit_code"] == 0 for record in records)
    if complete:
        hosts = [record["start"]["node_name"] for record in records]
        complete = len(set(hosts)) == nodes and all(record["start"]["hostname"].split(".")[0] == record["start"]["node_name"].split(".")[0] for record in records) and terminal and set(hosts) == set(scheduler["node_names"])
    return {"expected_nodes": nodes, "scheduler_step": step, "nodes": records, "all_nodes_completed": bool(complete), "terminal_step_verified": terminal, "claim": "Guarded node starts/exits plus terminal scheduler evidence; model/runtime provenance remains separate."}


def _completed_horizon(training, checkpoint, metrics):
    """Use the producer's resolved epoch target, never a historical step count."""
    if checkpoint["kind"] != "trainer" or not checkpoint["required_files_observed"]:
        return False
    steps = training.get("max_steps")
    if type(steps) is int and steps > 0:
        return checkpoint["trainer_global_step"] == steps
    epochs = training.get("num_train_epochs")
    if steps is not None or type(epochs) not in (int, float) or not math.isfinite(epochs) or epochs <= 0:
        return False
    state = checkpoint["trainer_state"]
    target, observed = state.get("max_steps"), state.get("epoch")
    return (type(target) is int and target > 0 and checkpoint["trainer_global_step"] == target
            and type(state.get("num_train_epochs")) is int and state["num_train_epochs"] == math.ceil(epochs)
            and type(observed) in (int, float) and epochs <= observed <= math.ceil(epochs)
            and type(metrics.get("epoch")) in (int, float) and metrics["epoch"] == observed)


def _report(handoff, manifest, run, submitted, files, retained_run, process):
    issues = []
    attempt_workers = _attempt_workers(manifest, submitted, process)
    expected_source = manifest.get("native_frozen_files")
    frozen_source_matches = None if expected_source is None else expected_source == {
        name: pin for name, pin in files.items() if name.startswith(("src/", "scripts/"))
    }
    effective = _native_control(retained_run, "config.yaml", files, issues, yaml_file=True)
    if effective is not None:
        _need(
            _contains(submitted, effective),
            "Native frozen config differs from the prepared settings.",
            run / "config.yaml",
        )
    checkpoints = []
    names = sorted(
        {
            "/".join(name.split("/")[:2])
            for name in files
            if re.match(
                r"^(checkpoints/checkpoint-[1-9][0-9]*|inference_checkpoints/step-[1-9][0-9]*)/",
                name,
            )
        }
    )
    for name in names:
        checkpoints.append(_checkpoint(retained_run, name, files, name.startswith("inference_")))
    metrics = _native_control(retained_run, "checkpoints/train_results.json", files, issues)
    completed = (
        not issues
        and frozen_source_matches is not False
        and (attempt_workers is None or attempt_workers["all_nodes_completed"] and process["scheduler"]["state"] == "COMPLETED" and process["scheduler"]["exit_code"] == {"status": 0, "signal": 0})
        and effective is not None
        and metrics is not None
        and any(
            _completed_horizon(submitted["training"], item, metrics)
            for item in checkpoints
        )
    )
    if attempt_workers is not None and process is not None and not attempt_workers["nodes"]:
        status = "not_started"
    elif manifest["schema_version"] == 2 and attempt_workers is None and process is not None and process["exit_code"] in {73, 74, 75, 76}:
        status = "not_started"
    elif process is not None and process["exit_code"] != 0:
        status = "failed"
    elif completed and process is not None:
        status = "completed"
    else:
        status = "partial" if files else "missing"
    return {
        "schema_version": 2,
        "kind": "native_training_collection",
        "handoff_id": manifest["handoff_id"],
        "handoff_directory": str(handoff),
        "run_directory": str(run),
        "run_name": submitted["run_name"],
        "continuation": manifest.get("continuation"),
        "parent_handoff_id": manifest.get("parent_handoff_id"),
        "native_frozen_source_matches": frozen_source_matches,
        "attempt_workers": attempt_workers,
        "output_scope": "Cumulative native run directory; process evidence identifies this attempt.",
        "training_owner": manifest["training_owner"],
        "status": status,
        "simulation": True
        if manifest.get("simulation") is True
        else (process["simulation"] if process is not None else None),
        "release_eligible": False,
        "runtime_qualified": False,
        "runtime": None,
        "model_provenance": None,
        "execution": process,
        "native_training_returned": metrics is not None,
        "requested_steps": submitted["training"].get("max_steps"),
        "requested_epochs": submitted["training"].get("num_train_epochs"),
        "consumption": {
            "granularity": "checkpoint_step_only",
            "rows": None,
            "tokens": None,
            "max_observed_global_step": max(
                (
                    item["trainer_global_step"]
                    for item in checkpoints
                    if item["trainer_global_step"] is not None
                ),
                default=None,
            ),
        },
        "submitted_configuration": submitted,
        "native_frozen_configuration": effective,
        "metrics": metrics,
        "parse_issues": issues,
        "checkpoints": checkpoints,
        "files": files,
        "claim": "Observed native outputs and content identities; checkpoint files are not certified resumable, row consumption and runtime provenance remain unknown.",
    }


def collect_training(
    handoff_dir: Path, output_dir: Path, *, execution_receipt: Path | None = None
) -> dict:
    """Publish a new local evidence report; never overwrite, train or load weights."""
    handoff, output = _path(handoff_dir), _path(output_dir)
    _need(handoff.is_dir(), "Supply an existing prepared native handoff.", handoff)
    _need(
        not output.exists(),
        "Choose a new collection directory; evidence is never overwritten.",
        output,
    )
    manifest_pin = file_entry(handoff / "manifest.json")
    manifest = _json(handoff / "manifest.json")
    _need(
        manifest.get("handoff_id")
        == digest({key: value for key, value in manifest.items() if key != "handoff_id"})
        and manifest.get("kind") == "native_campaign_handoff"
        and type(manifest.get("schema_version")) is int
        and manifest["schema_version"] in (1, 2)
        and ("simulation" not in manifest or type(manifest["simulation"]) is bool)
        and manifest.get("training_owner") == {"repository": UPSTREAM, "revision": REVISION},
        "The handoff identity or pinned native owner is invalid.",
        handoff,
    )
    if manifest["schema_version"] == 2:
        from .native_handoff import _verify_handoff
        _verify_handoff(handoff)
    else:
        verify_files(handoff, {**manifest["files"], "manifest.json": manifest_pin})
    submitted = load_mapping(handoff / "config.yaml")
    name = submitted.get("run_name")
    _need(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name),
        "Invalid native run_name.",
        handoff,
    )
    run = _path(manifest["run_directory"])
    _need(
        str(run) == manifest["run_directory"]
        and run == _path(submitted["paths"]["output_base"]) / name
        and str(run.parent) == manifest["local_paths"]["output_root"],
        "Prepared run directory does not match its configured ownership.",
        run,
    )
    _need(
        not any(
            output.is_relative_to(source) or source.is_relative_to(output)
            for source in (handoff, run)
        ),
        "Keep collection output separate from handoff and native output directories.",
        output,
    )
    with _run_lock(run):
        files = _inventory(run)
        version_two = manifest["schema_version"] == 2
        if "native_frozen_files" in manifest:
            from .native_handoff import _current_attempt
            _need(_current_attempt(run).read_text() == Path(manifest["execution_directory"]).name, "This attempt was superseded; use its already retained collection.", handoff)
        fallback = run.parent / ("." + run.name + ".process-result.json")
        has_fallback = not version_two and (fallback.exists() or fallback.is_symlink())
        _need(
            not ("process-result.json" in files and has_fallback),
            "Both run and fallback process results exist; retain one unambiguous attempt.",
            run,
        )
        receipt = (
            _path(execution_receipt)
            if execution_receipt is not None
            else None
            if version_two
            else (
                run / "process-result.json"
                if "process-result.json" in files
                else _path(fallback)
                if has_fallback
                else None
            )
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".pending-native-", dir=output.parent))
        try:
            retained = {}
            for name, pin in files.items():
                if Path(name).suffix in {".json", ".jsonl", ".yaml", ".yml", ".log", ".txt", ".jinja"}:
                    copied = _file_metadata(run / name, stage / "native" / name)
                    _need(
                        copied == {"sha256": pin["sha256"], "size": pin["bytes"]},
                        "Native control file changed during collection.",
                        name,
                    )
                    retained["native/" + name] = pin
            for name in ("manifest.json", "config.yaml", "preparation.json", "command.json"):
                copied = _file_metadata(handoff / name, stage / "handoff" / name)
                pin = {"sha256": copied["sha256"], "bytes": copied["size"]}
                _need(
                    pin == (manifest_pin if name == "manifest.json" else manifest["files"][name]),
                    "Copied handoff bytes differ from the original content pin.",
                    name,
                )
                retained["handoff/" + name] = pin
            preparation = _json(stage / "handoff/preparation.json")
            if preparation.get("schema_version") == 2:
                name, pin = preparation.get("examples_file"), preparation.get("examples_pin")
                _need(
                    type(preparation["schema_version"]) is int
                    and preparation.get("kind") == "native_preparation_reference"
                    and _safe_name(name) and isinstance(pin, dict)
                    and pin == manifest["files"].get(name),
                    "Streaming preparation requires an examples file matching its handoff content pin.",
                    handoff,
                )
                copied = _file_metadata(handoff / name, stage / "handoff" / name)
                _need(
                    copied == {"sha256": pin["sha256"], "size": pin["bytes"]},
                    "Copied preparation examples differ from the original content pin.",
                    name,
                )
                retained["handoff/" + name] = pin
            ingestion = preparation.get("receipt", {}).get("source_ingestion")
            ingestion_files = {"source-ingestion.json", "source-input-manifest.json"}
            _need((ingestion is None and not ingestion_files.intersection(manifest["files"]))
                or (ingestion is not None and ingestion_files <= manifest["files"].keys()),
                "Materialized sources require their input manifest and ingestion receipt together.", handoff)
            if ingestion is not None:
                from .native_data import validate_source_ingestion
                _need(ingestion == {"file": "source-ingestion.json", "pin": manifest["files"]["source-ingestion.json"]},
                    "Source ingestion must match its retained handoff content pin.", handoff)
                for name in sorted(ingestion_files):
                    copied = _file_metadata(handoff / name, stage / "handoff" / name)
                    pin = manifest["files"][name]
                    _need(copied == {"sha256": pin["sha256"], "size": pin["bytes"]},
                        "Copied source ingestion differs from its original content pin.", name)
                    retained["handoff/" + name] = pin
                validate_source_ingestion(_json(stage / "handoff/source-ingestion.json"),
                    _json(stage / "handoff/source-input-manifest.json"), manifest["files"]["source.jsonl"],
                    manifest["files"]["source-input-manifest.json"])
            conditioning = preparation.get("receipt", {}).get("conditioning")
            if conditioning is not None:
                _need(conditioning == {"file": "conditioning-reference.json",
                    "pin": manifest["files"].get("conditioning-reference.json")},
                    "Conditioning reference must match the retained handoff content pin.", handoff)
                frozen = _json(handoff / "conditioning-reference.json")
                _need(frozen.get("source") == manifest["files"].get("source.jsonl")
                    and frozen.get("identities") == manifest["files"].get("conditioning-identities.jsonl")
                    and frozen.get("decisions") == {"file": "conditioning-decisions.jsonl",
                        "pin": manifest["files"].get("conditioning-decisions.jsonl")},
                    "Conditioning source/identity/decision pins differ from the retained handoff.", handoff)
                for name in ("conditioning-reference.json", "conditioning-identities.jsonl", "conditioning-decisions.jsonl"):
                    copied = _file_metadata(handoff / name, stage / "handoff" / name)
                    pin = manifest["files"][name]
                    _need(copied == {"sha256": pin["sha256"], "size": pin["bytes"]},
                          "Copied native conditioning differs from its content pin.", name)
                    retained["handoff/" + name] = pin
            source_files = {"source-provenance.json", "source-policy.json", "source-records.jsonl"}
            _need(not source_files.intersection(manifest["files"]) or source_files <= manifest["files"].keys(),
                  "Source provenance requires its policy, records and control file together.", handoff)
            if "source-provenance.json" in manifest["files"]:
                provenance = _json(handoff / "source-provenance.json")
                required = {"schema_version", "kind", "policy_file", "policy_pin",
                            "records_file", "records_pin", "record_count", "raw_source_pin", "admission"}
                _need(
                    set(provenance) == required
                    and type(provenance["schema_version"]) is int and provenance["schema_version"] == 1
                    and provenance["kind"] == "native_source_provenance"
                    and provenance["policy_file"] == "source-policy.json"
                    and provenance["records_file"] == "source-records.jsonl"
                    and type(provenance["record_count"]) is int and provenance["record_count"] > 0
                    and provenance["raw_source_pin"] == manifest["files"].get("source.jsonl")
                    and provenance["admission"] == "not_assessed",
                    "Source provenance must retain the source identity, explicit policy and unassessed admission.",
                    handoff,
                )
                for name, pin in (("source-provenance.json", manifest["files"]["source-provenance.json"]),
                                  (provenance["policy_file"], provenance["policy_pin"]),
                                  (provenance["records_file"], provenance["records_pin"])):
                    _need(isinstance(pin, dict) and pin == manifest["files"].get(name),
                          "Source provenance references must match their handoff content pins.", name)
                    copied = _file_metadata(handoff / name, stage / "handoff" / name)
                    _need(copied == {"sha256": pin["sha256"], "size": pin["bytes"]},
                          "Copied source provenance differs from its original content pin.", name)
                    retained["handoff/" + name] = pin
            _need(
                load_mapping(stage / "handoff/config.yaml") == submitted
                and _json(stage / "handoff/manifest.json") == manifest,
                "Handoff controls changed during collection.",
                handoff,
            )
            submitted = load_mapping(stage / "handoff/config.yaml")
            manifest = _json(stage / "handoff/manifest.json")
            process = None
            if receipt is not None:
                copied = _file_metadata(receipt, stage / "execution/process-result.json")
                pin = {"sha256": copied["sha256"], "bytes": copied["size"]}
                _need(
                    version_two or "process-result.json" not in files or files["process-result.json"] == pin,
                    "Explicit and native process results disagree; retain one unambiguous attempt.",
                    receipt,
                )
                _need(
                    not has_fallback or file_entry(_path(fallback)) == pin,
                    "Explicit and fallback process results disagree; retain one unambiguous attempt.",
                    receipt,
                )
                retained["execution/process-result.json"] = pin
                process = _receipt(
                    stage / "execution/process-result.json", run, manifest["handoff_id"]
                )
                _need(
                    file_entry(receipt) == pin, "Process result changed during collection.", receipt
                )
            report = _report(handoff, manifest, run, submitted, files, stage / "native", process)
            for node in (report["attempt_workers"] or {}).get("nodes", []):
                for name, expected in node["files"].items():
                    relative = "execution/workers/" + node["claim"] + "/" + name
                    copied = _file_metadata(Path(manifest["execution_directory"]) / node["claim"] / name, stage / relative)
                    _need(copied == {"sha256": expected["sha256"], "size": expected["bytes"]}, "Worker evidence changed during collection.", relative)
                    retained[relative] = expected
            report["execution_source"] = (
                "explicit_path"
                if execution_receipt is not None
                else None
                if version_two
                else "run_directory"
                if "process-result.json" in files
                else "fallback"
                if receipt is not None
                else None
            )
            report["execution_receipt_path"] = str(receipt) if receipt is not None else None
            _need(
                _inventory(run) == files,
                "Native outputs changed during collection; retry after the writer exits.",
                run,
            )
            if manifest["schema_version"] == 2:
                _need(_verify_handoff(handoff) == manifest, "Handoff controls changed during collection.", handoff)
            else:
                verify_files(
                    handoff, {**manifest["files"], "manifest.json": retained["handoff/manifest.json"]}
                )
            report["retained_files"] = retained
            _need(_inventory(stage) == retained, "Retained evidence changed before publication.", stage)
            report["collection_id"] = digest(report)
            _write(stage / "report.json", canonical_json(report))
            _sync(stage)
            with _publication_lock(output.parent / ("." + output.name + ".native-collection.lock")):
                _need(
                    not output.exists() and not output.is_symlink(),
                    "Another publisher created this collection; choose a new output.",
                    output,
                )
                os.rename(stage, output)
                _sync(output.parent)
            if "native_frozen_files" in manifest and process is not None and (report["attempt_workers"] is None or report["attempt_workers"]["terminal_step_verified"]):
                marker = Path(manifest["execution_directory"]) / "collected.json"
                if not marker.exists():
                    pending_marker = marker.parent / (stage.name + ".collected.pending")
                    _write(pending_marker, canonical_json({"report": str(output / "report.json"), "pin": file_entry(output / "report.json")}))
                    os.rename(pending_marker, marker)
                    _sync(marker.parent)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return {**report, "output": str(output)}
