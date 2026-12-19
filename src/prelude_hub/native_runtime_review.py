"""Review retained native observation coverage, never qualify a runtime.

Only collection controls and trace files are reverified. Checkpoint tensors and
native source inventories are not replayed. Whole-record digests reference the
private evidence; no native values, paths or exception text leave this boundary.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .config import parse_mapping
from .campaign import REVISION, UPSTREAM
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .native_training import (
    _finite_float, _invalid_constant, _inventory, _json_stream, _path,
    _receipt, _unique_pairs,
)
from .pinned_files import _safe_name, file_entry


STAGES = ("trainer_attached_before_training", "after_first_training_microstep")
SECTIONS = (
    "model_config", "model_implementation", "trainer_args", "deepspeed_plugin_config",
    "deepspeed_engine_input_config", "deepspeed_engine_effective", "fsdp_plugin_settings",
    "wrapped_model", "import_origins", "loaded_libraries", "environment", "hardware", "driver",
    "mounts",
)
QUALIFICATION_GAPS = [
    "runtime_identity_unverified", "architecture_unverified", "import_content_unverified",
    "library_content_unverified", "omitted_environment_unclassified", "mounts_unobserved",
    "executed_kernels_unobserved", "optimizer_update_unobserved",
]
TRACE_PREFIX = "native/qualification-trace/"
# Native schema 1 envelope shapes, not model or framework configuration schemas.
CONFIG_SECTIONS = {"model_config", "trainer_args", "deepspeed_plugin_config", "deepspeed_engine_input_config"}
IMPORTS = ("torch", "transformers", "trl", "accelerate", "deepspeed", "flash_attn", "liger_kernel", "post_training")
ENVIRONMENT = (
    "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
    "NCCL_SOCKET_IFNAME", "NCCL_NET_GDR_LEVEL", "NCCL_P2P_DISABLE", "NCCL_IB_DISABLE", "GLOO_SOCKET_IFNAME",
    "HSA_FORCE_FINE_GRAIN_PCIE", "HSA_OVERRIDE_GFX_VERSION", "HIP_FORCE_DEV_KERNARG",
    "TORCH_BLAS_PREFER_HIPBLASLT", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH",
    "SINGULARITY_CONTAINER", "APPTAINER_CONTAINER",
)
OBSERVED_SHAPES = {
    **{name: {"status": (str,), "value": (dict,)} for name in CONFIG_SECTIONS},
    "deepspeed_engine_effective": {"status": (str,), "class": (str,), "accessors": (dict,),
                                   "optimizer_class": (str, type(None))},
    "fsdp_plugin_settings": {"status": (str,), "scope": (str,), "fields": (dict,)},
    "wrapped_model": {"status": (str,), "class": (str,), "sharding_strategy": None,
                      "mixed_precision": None, "first_parameter": (dict, type(None))},
    "loaded_libraries": {"status": (str,), "files": (list,), "executed_kernels": (str,)},
    "hardware": {"status": (str,), "device_index": (int,), "properties": (dict,)},
}


def _shape(value, fields):
    return isinstance(value, dict) and set(value) == set(fields) and all(
        types is None or type(value[name]) in types for name, types in fields.items())


def _failure(value):
    return _shape(value, {"status": (str,), "error_type": (str,)}) and value["status"] == "observation_failed"


def _import_shape(value):
    return (_failure(value)
            or value == {"status": "not_loaded_or_no_file"}
            or _shape(value, {"path": (str,), "size_bytes": (int,), "mtime_ns": (int,),
                             "stat_device": (int,), "stat_inode": (int,),
                             "content_sha256": (type(None),), "content_identity": (str,)})
            and value["content_identity"] == "not_observed")


def _section_shape(name, value):
    if _failure(value):
        return True
    if "status" not in value:
        if name == "model_implementation":
            return _shape(value, {"class": (str,), "configured_attention": None})
        if name == "import_origins":
            return _shape(value, {key: (dict,) for key in IMPORTS}) and all(
                _import_shape(item) for item in value.values())
        if name == "environment":
            return _shape(value, {key: (str, type(None)) for key in ENVIRONMENT})
        if name == "driver":
            return _shape(value, {"kernel_release": (str,), "amdgpu_version": (dict,),
                                  "amdgpu_srcversion": (dict,), "nvidia_version": (dict,)}) and all(
                _failure(value[key]) or _shape(value[key], {"status": (str,), "value": (str,)})
                and value[key]["status"] == "observed"
                for key in ("amdgpu_version", "amdgpu_srcversion", "nvidia_version"))
        return False
    status = value["status"]
    if status == "observed" and name in OBSERVED_SHAPES:
        return (_shape(value, OBSERVED_SHAPES[name])
                and (name != "fsdp_plugin_settings" or value["scope"] == "plugin_settings_not_resolved_runtime")
                and (name != "loaded_libraries" or value["executed_kernels"] == "not_observed"))
    allowed = ({"unavailable", "invalid_configuration"} if name in CONFIG_SECTIONS else
               {"unavailable"} if name in {"model_implementation", "fsdp_plugin_settings", "wrapped_model"} else
               {"not_constructed_or_not_used"} if name == "deepspeed_engine_effective" else
               {"not_initialized"} if name == "hardware" else
               {"not_observed"} if name == "mounts" else set())
    return _shape(value, {"status": (str,)}) and status in allowed


def _need(condition):
    if not condition:
        raise ValueError("Invalid retained observation evidence")


def _identity(value, key):
    _need(value.get(key) == digest({k: v for k, v in value.items() if k != key}))


def _pins(value):
    _need(isinstance(value, dict))
    for name, pin in value.items():
        _need(_safe_name(name) and isinstance(pin, dict) and set(pin) == {"bytes", "sha256"}
              and type(pin["bytes"]) is int and pin["bytes"] >= 0
              and isinstance(pin["sha256"], str)
              and re.fullmatch(r"sha256:[0-9a-f]{64}", pin["sha256"]) is not None)


def _document(path, pin, *, yaml_file=False):
    """Bind the bytes actually parsed, including a swap between separate reads."""
    with _json_stream(path) as stream:
        raw = stream.read()
    _need({"sha256": bytes_digest(raw), "bytes": len(raw)} == pin)
    if yaml_file:
        value = parse_mapping(raw.decode("utf-8"), "retained configuration")
    else:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs,
                           parse_float=_finite_float, parse_constant=_invalid_constant)
    _need(isinstance(value, dict))
    canonical_json(value)
    return value


def _controls(root):
    report_path = root / "report.json"
    report_pin = file_entry(report_path)
    report = _document(report_path, report_pin)
    _identity(report, "collection_id")
    _need(type(report.get("schema_version")) is int and report["schema_version"] == 2
          and report.get("kind") == "native_training_collection"
          and report.get("status") in ("completed", "failed", "not_started", "partial", "missing"))
    pins = report["retained_files"]
    _pins(pins)
    selected = {}

    def read(name, *, yaml_file=False):
        _need(name in pins)
        path = _path(root / name)
        _need(file_entry(path) == pins[name])
        result = _document(path, pins[name], yaml_file=yaml_file)
        selected[name] = pins[name]
        return result

    manifest = read("handoff/manifest.json")
    _identity(manifest, "handoff_id")
    _need(type(manifest.get("schema_version")) is int and manifest["schema_version"] in (1, 2)
          and manifest.get("kind") == "native_campaign_handoff"
          and report["handoff_id"] == manifest["handoff_id"]
          and report["run_directory"] == manifest["run_directory"]
          and report["training_owner"] == manifest["training_owner"])
    owner = manifest["training_owner"]
    _need(owner == {"repository": UPSTREAM, "revision": REVISION})
    _pins(manifest["files"])
    for name in ("config.yaml", "command.json"):
        _need(pins.get("handoff/" + name) == manifest["files"].get(name))
    submitted = read("handoff/config.yaml", yaml_file=True)
    command = read("handoff/command.json")
    _need(canonical_json(submitted) == canonical_json(report["submitted_configuration"]))
    nodes, devices = submitted["slurm"]["num_nodes"], submitted["slurm"]["gpus_per_node"]
    _need(type(nodes) is int and nodes > 0 and type(devices) is int and devices > 0
          and type(command.get("nodes")) is int and command["nodes"] == nodes
          and type(command.get("gpus_per_node")) is int and command["gpus_per_node"] == devices)
    if "native/config.yaml" in pins:
        _need(canonical_json(read("native/config.yaml", yaml_file=True))
              == canonical_json(report["native_frozen_configuration"]))
    else:
        _need(report["native_frozen_configuration"] is None)
    process = None
    if "execution/process-result.json" in pins:
        pinned_process = read("execution/process-result.json")
        process = _receipt(root / "execution/process-result.json",
                           Path(report["run_directory"]), manifest["handoff_id"])
        _need(canonical_json(process) == canonical_json(pinned_process))
    _need(canonical_json(process) == canonical_json(report["execution"]))
    _need(manifest.get("simulation") is None or type(manifest["simulation"]) is bool)
    simulation = True if manifest.get("simulation") is True else (
        process["simulation"] if process is not None else None)
    _need(report.get("simulation") is simulation)
    trace_pins = {name: pin for name, pin in pins.items()
                  if name.startswith(TRACE_PREFIX)}
    observed = {TRACE_PREFIX + name: pin for name, pin in
                _inventory(_path(root / TRACE_PREFIX)).items()}
    _need(observed == trace_pins)
    selected.update(trace_pins)
    return report, report_pin, manifest, process, nodes, devices, simulation, selected


def _observation(value):
    """Validate the producer envelope; opaque native settings stay private."""
    _need(isinstance(value, dict) and type(value.get("observation_schema")) is int
          and value["observation_schema"] > 0)
    if value["observation_schema"] != 1:
        return "unsupported_observation_schema"
    _need(value.get("scope") == "loaded_runtime_observation_not_qualification"
          and value.get("runtime_verified") is None
          and value.get("architecture_verified") is None
          and value.get("optimizer_update_observed") is False
          and value.get("attention_kernel_execution") == "not_observed")
    missing, unsupported = False, False
    for name in SECTIONS:
        if name not in value:
            missing = True
            continue
        section = value[name]
        _need(isinstance(section, dict))
        if not _section_shape(name, section):
            unsupported = True
        if not section or section.get("status") in ("observation_failed", "invalid_configuration"):
            missing = True
        if name in ("model_config", "trainer_args"):
            if section.get("status") != "observed" or not isinstance(section.get("value"), dict):
                missing = True
    return "observation_sections_unsupported" if unsupported else "observation_sections_incomplete" if missing else None


def _trace(path, pin):
    match = re.fullmatch(r"rank-(0|[1-9][0-9]*)-([0-9a-f]{32})\.jsonl", path.name)
    _need(match is not None)
    header = None
    stages = {}
    issues = []
    sha = hashlib.sha256()
    size = 0
    previous_step, previous_time = -1, -1
    with _json_stream(path) as stream:
        for index, line in enumerate(stream):
            sha.update(line)
            size += len(line)
            row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_pairs,
                             parse_float=_finite_float, parse_constant=_invalid_constant)
            _need(isinstance(row, dict) and type(row.get("schema_version")) is int
                  and row["schema_version"] > 0)
            canonical_json(row)
            if row["schema_version"] != 1:
                issues.append({"code": "unsupported_trace_schema"})
                continue
            _need(type(row.get("rank")) is int and row["rank"] == int(match[1])
                  and row.get("attempt") == match[2]
                  and isinstance(row.get("event"), str) and bool(row["event"])
                  and type(row.get("microstep")) is int and row["microstep"] >= 0
                  and type(row.get("monotonic_seconds")) in (int, float)
                  and row["monotonic_seconds"] >= 0)
            _need(row["microstep"] >= previous_step and row["monotonic_seconds"] >= previous_time)
            previous_step, previous_time = row["microstep"], row["monotonic_seconds"]
            if row["event"] == "runtime":
                _need(index == 0)
                header = row
                _need(isinstance(row.get("scheduler"), dict)
                      and isinstance(row.get("hostname"), str) and bool(row["hostname"]))
                continue
            if row["event"] != "runtime_observation":
                continue
            stage = row.get("stage")
            _need(isinstance(stage, str))
            if stage not in STAGES:
                issues.append({"code": "unsupported_observation_stage"})
                continue
            if stage in stages:
                issues.append({"code": "duplicate_observation_stage", "stage": stage})
            stages.setdefault(stage, []).append(digest(row))
            if row.get("status") == "emission_failed":
                _need("observation" not in row)
                code = "observation_emission_failed"
            else:
                _need("status" not in row)
                code = _observation(row.get("observation"))
            if code:
                issues.append({"code": code, "stage": stage})
            _need(row["microstep"] == STAGES.index(stage))
    _need({"sha256": "sha256:" + sha.hexdigest(), "bytes": size} == pin)
    return header, stages, issues


def _scheduler(header):
    scheduler = header["scheduler"]
    values = [scheduler.get(name) for name in
              ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_RESTART_COUNT")]
    _need(all(value is None or isinstance(value, str) for value in values))
    if any(value is None for value in values):
        return None
    _need(all(re.fullmatch(r"[0-9]+", value) for value in values))
    return values[0], values[1], int(values[2])


def _review(root):
    report, report_pin, manifest, process, nodes, devices, simulation, selected = _controls(root)
    scheduler = process.get("scheduler") if process is not None else None
    attempt = None if scheduler is None else (
        scheduler["job_id"], scheduler["step_id"], scheduler["restart_count"])
    gaps = []
    if attempt is None:
        gaps.append({"code": "terminal_scheduler_binding_missing"})
    current, excluded, unattributed = [], [], []
    placements = []
    expected = nodes * devices
    for name, pin in selected.items():
        if not name.startswith(TRACE_PREFIX):
            continue
        header, stages, issues = _trace(_path(root / name), pin)
        binding = _scheduler(header) if header is not None else None
        if binding is None or attempt is None:
            unattributed.append(pin["sha256"])
            continue
        if binding != attempt:
            excluded.append(pin["sha256"])
            continue
        rank = header["rank"]
        _need(rank < expected)
        current.append({"trace_sha256": pin["sha256"], "rank": rank,
                        "stages": [stage for stage in STAGES if stage in stages],
                        "observation_sha256": [item for stage in STAGES
                                               for item in stages.get(stage, [])]})
        gaps.extend({**issue, "rank": rank} for issue in issues)
        if header.get("world_size") != str(expected):
            gaps.append({"code": "world_size_mismatch", "rank": rank})
        local_rank = header.get("local_rank")
        if not (isinstance(local_rank, str) and local_rank.isdecimal()
                and int(local_rank) < devices):
            gaps.append({"code": "local_rank_invalid", "rank": rank})
        else:
            placements.append((header["hostname"].split(".")[0], int(local_rank), rank))
        if header["hostname"].split(".")[0] not in {
                node.split(".")[0] for node in scheduler["node_names"]}:
            gaps.append({"code": "scheduler_node_mismatch", "rank": rank})
        for stage in STAGES:
            if stage not in stages:
                gaps.append({"code": "observation_stage_missing", "rank": rank, "stage": stage})
    if unattributed:
        gaps.append({"code": "unattributed_traces"})
    placement_counts = Counter((host, local) for host, local, rank in placements)
    for host, local, rank in placements:
        if placement_counts[host, local] > 1:
            gaps.append({"code": "duplicate_rank_placement", "rank": rank})
    if scheduler is not None and len(scheduler["node_names"]) != nodes:
        gaps.append({"code": "scheduler_node_count_mismatch"})
    counts = Counter(item["rank"] for item in current)
    for rank in range(expected):
        if not counts[rank]:
            gaps.append({"code": "rank_missing", "rank": rank})
        elif counts[rank] > 1:
            gaps.append({"code": "duplicate_rank", "rank": rank})
    complete = [rank for rank in sorted(counts)
                if not any(gap.get("rank") == rank for gap in gaps)]
    for name, pin in selected.items():
        _need(file_entry(_path(root / name)) == pin)
    _need(file_entry(root / "report.json") == report_pin)
    result = {
        "schema_version": 1, "kind": "native_runtime_review",
        "collection_id": report["collection_id"], "collection_report_sha256": report_pin["sha256"],
        "handoff_id": manifest["handoff_id"],
        "process_receipt_sha256": selected.get("execution/process-result.json", {}).get("sha256"),
        "declared_owner_sha256": digest(manifest["training_owner"]),
        "verification_scope": "collection_controls_and_retained_traces_only",
        "training_status": report["status"],
        "process_exit_code": process["exit_code"] if process is not None else None,
        "expected_ranks": expected, "observed_ranks": sorted(counts), "complete_ranks": complete,
        "required_stages": list(STAGES),
        "status": "observations_incomplete" if gaps else "observations_complete",
        "gaps": sorted(gaps, key=canonical_json),
        "current_attempt": sorted(current, key=lambda item: (item["rank"], item["trace_sha256"])),
        "scheduler_attempt_sha256": digest(attempt) if attempt is not None else None,
        "excluded_traces": len(excluded), "excluded_trace_sha256": sorted(excluded),
        "unattributed_traces": len(unattributed), "unattributed_trace_sha256": sorted(unattributed),
        "qualification_gaps": list(QUALIFICATION_GAPS), "simulation": simulation,
        "runtime_qualified": False, "registry_eligible": False, "release_eligible": False,
    }
    return {**result, "review_id": digest(result)}


def review_collection(collection: Path) -> dict:
    """Read a stopped, portable collection; never access a cluster or registry.

    Invalid bindings or corrupt evidence reject. Missing/unsupported observations
    produce coverage gaps. Completeness refers only to observation coverage.
    """
    try:
        return _review(_path(collection))
    except (HubError, OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise HubError(
            "NATIVE_RUNTIME_REVIEW", "Retained runtime evidence is invalid or changed while reading.",
            hint="Use an intact native collection after its writer has stopped; recollect damaged evidence.",
        ) from None
