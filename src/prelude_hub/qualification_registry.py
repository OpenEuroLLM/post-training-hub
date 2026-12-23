"""Scoped evidence matching for declared native SFT configurations.

This is an advisory index of reviewed observations, not runtime verification.
Native configuration remains authoritative; unknown settings enter the match.
"""

from copy import deepcopy
from pathlib import Path
import re

from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .native_config_io import load_mapping


PROJECTION = "post-training-implementation@1"
CAPABILITIES = {"sft_implementation", "sft_capacity", "sft_checkpoint_roundtrip", "sft_optimizer_resume"}
HASH = re.compile(r"sha256:[a-f0-9]{64}\Z")
_PATCH = Path(__file__).parent / "integration_patches/post-training-native-handoff.patch"
# These are explicit exclusions, not a whitelist of settings worth retaining.
_OPERATIONAL = {"slurm.account", "slurm.job_name", "slurm.wall_time", "slurm.mail_user", "slurm.mail_type"}
_SCALARS = {"training.learning_rate", "training.seed", "data.seed"}
_BUDGET = {"training.max_steps", "training.num_train_epochs", "training.num_training_samples", "training.num_training_tokens"}


def _need(condition, message):
    if not condition:
        raise HubError("QUALIFICATION_REGISTRY", message)


def _hash(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def _omit(value, paths):
    for path in paths:
        parts, parent = path.split("."), value
        for part in parts[:-1]:
            parent = parent.get(part, {})
            if not isinstance(parent, dict):
                break
        else:
            parent.pop(parts[-1], None)


def _document(path, files):
    path = Path(path).resolve()
    raw = path.read_bytes()
    value = load_mapping(path)
    _need(raw == path.read_bytes(), "Configuration changed while reading: " + str(path))
    files[str(path)] = bytes_digest(raw)
    return value


def load_target(target, base, *, patch=_PATCH):
    """Resolve actual authored files, keeping local paths outside match identity."""
    _need(set(target) == {"id", "run", "site", "runtime", "architecture", "workload", "capabilities"},
          "A target needs id, run, site, runtime, architecture, workload and capabilities.")
    _need(isinstance(target["id"], str) and bool(target["id"]), "Name each qualification target.")
    _need(isinstance(target["capabilities"], list) and bool(target["capabilities"])
          and all(isinstance(item, str) and item in CAPABILITIES for item in target["capabilities"])
          and len(set(target["capabilities"])) == len(target["capabilities"]), "Choose unique supported SFT capabilities.")
    architecture = target["architecture"]
    _need(isinstance(architecture, dict) and set(architecture) == {"id", "config"}
          and isinstance(architecture["id"], str) and bool(architecture["id"]),
          "Author an explicit architecture id and native model config path (or null); never infer it.")
    files, missing = {}, []

    def read(reference, label, *, relative=base):
        if reference is None:
            missing.append(label)
            return None
        _need(isinstance(reference, str) and bool(reference), "Use a file path or null for " + label)
        return _document(Path(relative) / reference, files)

    run = read(target["run"], "run")
    _need(isinstance(run, dict) and run.get("kind") == "sft_run" and type(run.get("schema_version")) is int and run["schema_version"] in (1, 2),
          "Use an actual native sft_run descriptor.")
    run_home = (Path(base) / target["run"]).resolve().parent
    model = read(run.get("model"), "model", relative=run_home)
    native = read(run.get("native_config"), "native_config", relative=run_home)
    _need(isinstance(model, dict) and model.get("kind") == "model" and isinstance(native, dict),
          "The run must reference its model document and native configuration.")
    _need(isinstance(run.get("owner"), dict) and isinstance(run["owner"].get("repository"), str) and bool(run["owner"]["repository"])
          and isinstance(run["owner"].get("revision"), str)
          and re.fullmatch(r"[a-f0-9]{40}", run["owner"]["revision"]) is not None,
          "Pin the native owner repository and immutable revision.")
    supported = run["owner"]["repository"] == "OpenEuroLLM/post-training"
    if not supported:
        missing.append("framework: no projection for this native owner")
    run_extra = {key: value for key, value in run.items()
                 if key not in {"schema_version", "kind", "name", "model", "native_config", "owner", "source"}}
    if "source" in run:
        run_extra["source"] = read(run["source"], "source", relative=run_home)
    site = read(target["site"], "site")
    if site is not None:
        _need(isinstance(site.get("container"), dict) and isinstance(site.get("slurm"), dict),
              "Use the native site file with container and slurm mappings.")
    runtime = read(target["runtime"], "runtime")
    if runtime is not None:
        for field in ("container_sha256", "environment_sha256", "overlay_manifest_sha256"):
            _need(runtime.get(field) is None or _hash(runtime[field]), "Use a content hash or null for runtime." + field)
            if runtime.get(field) is None:
                missing.append("runtime." + field)
        for field in ("cluster", "hardware", "driver"):
            if not runtime.get(field):
                missing.append("runtime." + field)
    if site is not None:
        environment = site["container"].get("env_file")
        if not isinstance(environment, str) or not environment:
            missing.append("site.container.env_file")
        else:
            environment_path = (Path(base) / target["site"]).resolve().parent / environment
            try:
                observed = bytes_digest(environment_path.read_bytes())
            except OSError:
                missing.append("site.container.env_file: unavailable")
            else:
                if runtime is None or observed != runtime.get("environment_sha256"):
                    missing.append("runtime.environment_sha256: env_file differs")
    architecture_config = read(architecture["config"], "architecture.config")
    workload = read(target["workload"], "workload")
    inputs = {"framework": {**run["owner"], "integration_patch_sha256": bytes_digest(Path(patch).read_bytes()) if supported else None},
              "run": run_extra, "model": model, "native": native, "site": site, "runtime": runtime,
              "architecture": {"id": architecture["id"], "config": architecture_config}, "workload": workload}
    return {"id": target["id"], "capabilities": target["capabilities"], "inputs": inputs,
            "authored_files": files, "unknown": sorted(missing)}


def project(inputs, capability, *, architecture_scope=False):
    """Project native inputs with one reviewed, versioned exclusion policy."""
    _need(isinstance(capability, str) and capability in CAPABILITIES, "Unknown capability: " + str(capability))
    _need(not architecture_scope or capability in {"sft_implementation", "sft_capacity"},
          "Architecture reuse cannot qualify checkpoint roundtrip or optimizer restoration.")
    value = deepcopy(inputs)
    _omit(value["native"], _SCALARS)
    if capability in {"sft_implementation", "sft_capacity"}:
        _omit(value["native"], _BUDGET)
    if value["site"] is not None:
        _omit(value["site"], _OPERATIONAL)
    if architecture_scope:
        # Native model structure and tokenizer/template remain exactly matched.
        _omit(value["model"], {"repository", "revision"})
    return {"projection": PROJECTION, "capability": capability, "inputs": value}


def _differences(left, right, prefix=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(set(left) | set(right)):
            path = prefix + "." + key if prefix else key
            result.extend([path] if key not in left or key not in right else _differences(left[key], right[key], path))
        return result
    return [] if canonical_json(left) == canonical_json(right) else [prefix]


def validate_records(records):
    """Validate retained assertions; their private raw receipts need PR review."""
    by_id = {}
    for record in records:
        _need(isinstance(record, dict) and set(record) == {
            "schema_version", "id", "projection", "capability", "outcome", "inputs", "checkpoint_content_id",
            "observation", "receipts", "test_source_sha256", "limits", "reuse", "resolves"}, "Invalid evidence manifest fields.")
        _need(type(record["schema_version"]) is int and record["schema_version"] == 1
              and isinstance(record["projection"], str) and re.fullmatch(r"post-training-implementation@[1-9][0-9]*", record["projection"]) is not None,
              "Unsupported evidence/projection format.")
        _need(record["id"] == digest({key: value for key, value in record.items() if key != "id"})
              and record["id"] not in by_id, "Evidence needs a unique content identity.")
        _need(isinstance(record["capability"], str) and record["capability"] in CAPABILITIES
              and isinstance(record["outcome"], str) and record["outcome"] in {"passed", "failed"}, "Invalid evidence capability/outcome.")
        _need(_hash(record["checkpoint_content_id"]) and _hash(record["test_source_sha256"]), "Pin the exact tested checkpoint and test code.")
        _need(isinstance(record["receipts"], dict) and bool(record["receipts"])
              and all(_hash(value) for value in record["receipts"].values()), "Pin the actual native receipts.")
        observation = record["observation"]
        _need(isinstance(observation, dict) and set(observation) == {"real_gpu_execution", "runtime_verified",
              "effective_config_verified", "architecture_verified", "simulation", "native_scope"}
              and all(observation[key] is True for key in ("real_gpu_execution", "runtime_verified",
                      "effective_config_verified", "architecture_verified"))
              and type(observation["simulation"]) is bool and isinstance(observation["native_scope"], str)
              and bool(observation["native_scope"].strip()),
              "Retain observed native GPU scope and synthetic lineage separately; CPU/shim execution cannot qualify a runtime.")
        _need(isinstance(record["limits"], str) and bool(record["limits"].strip()), "State the measured scope and limits.")
        inputs = record["inputs"]
        _need(isinstance(inputs, dict) and set(inputs) == {"framework", "run", "model", "native", "site", "runtime", "architecture", "workload"}
              and all(isinstance(value, dict) for value in inputs.values()), "Retain complete observed native inputs.")
        _need(isinstance(inputs["architecture"].get("id"), str) and bool(inputs["architecture"]["id"])
              and isinstance(inputs["architecture"].get("config"), dict), "Retain the explicit verified architecture and native model config.")
        _need(all(_hash(inputs["runtime"].get(key)) for key in ("container_sha256", "environment_sha256", "overlay_manifest_sha256"))
              and all(inputs["runtime"].get(key) for key in ("cluster", "hardware", "driver")), "Observed runtime identities must be complete.")
        _need(isinstance(record["resolves"], list) and all(_hash(value) for value in record["resolves"])
              and len(set(record["resolves"])) == len(record["resolves"]), "List distinct failure identities in resolves.")
        reuse = record["reuse"]
        if reuse is not None:
            _need(record["outcome"] == "passed" and isinstance(reuse, dict)
                  and set(reuse) == {"scope", "review_sha256", "rationale"}
                  and reuse["scope"] == "architecture" and _hash(reuse["review_sha256"])
                  and isinstance(reuse["rationale"], str) and bool(reuse["rationale"].strip()), "Architecture reuse needs a pinned review and rationale.")
            project(inputs, record["capability"], architecture_scope=True)
        by_id[record["id"]] = record
    for record in records:
        for identity in record["resolves"]:
            previous = by_id.get(identity)
            _need(record["outcome"] == "passed" and previous is not None and previous["outcome"] == "failed"
                  and previous["capability"] == record["capability"]
                  and previous["projection"] == record["projection"]
                  and project(previous["inputs"], previous["capability"]) == project(record["inputs"], record["capability"]),
                  "A resolution must name an existing failure for the same capability and inputs.")
    return by_id


def match(target, records):
    """Explain exact/reviewed matches and gaps without making launch decisions."""
    by_id = validate_records(records)
    resolved_sources = {identity for record in records for identity in record["resolves"]}
    failed_sources = [record for record in records if record["outcome"] == "failed" and record["id"] not in resolved_sources]
    results = []
    for capability in target["capabilities"]:
        result = {"target": target["id"], "capability": capability, "status": "missing", "evidence": [],
                  "basis": None, "differences": [], "scopes": [], "release_eligible": False,
                  "claim": "Reviewed evidence index; CI does not verify private receipts or live runtime."}
        if target["unknown"]:
            result.update(status="unknown", differences=target["unknown"])
            # Missing bindings must not hide existing reviewed GPU evidence.
            # Related records remain separate from evidence satisfying a match.
            result["related_scopes"] = [
                {"evidence": record["id"], "outcome": record["outcome"],
                 "checkpoint_content_id": record["checkpoint_content_id"],
                 "native_scope": record["observation"]["native_scope"],
                 "simulation": record["observation"]["simulation"], "limits": record["limits"]}
                for record in records if record["capability"] == capability
                and record["inputs"]["architecture"]["id"] == target["inputs"]["architecture"]["id"]
            ]
            results.append(result)
            continue
        selected, nearby = [], []
        expected = project(target["inputs"], capability)
        for record in records:
            if record["capability"] != capability:
                continue
            observed = project(record["inputs"], capability)
            observed["projection"] = record["projection"]
            differences = _differences(expected, observed)
            basis = "exact_declared_checkpoint"
            if differences and record["reuse"] is not None and record["projection"] == PROJECTION:
                differences = _differences(project(target["inputs"], capability, architecture_scope=True),
                                           project(record["inputs"], capability, architecture_scope=True))
                basis = "reviewed_architecture"
            if not differences:
                selected.append((record, basis))
                if basis == "reviewed_architecture":
                    for failure in failed_sources:
                        if failure["capability"] == capability and failure["projection"] == record["projection"] and project(failure["inputs"], capability) == observed:
                            selected.append((failure, basis))
            elif target["inputs"]["architecture"]["id"] == record["inputs"]["architecture"]["id"]:
                nearby.append((len(differences), record["id"], differences))
        if selected:
            exact = [(record, basis) for record, basis in selected if basis == "exact_declared_checkpoint"]
            if exact:
                selected = exact  # Independent checkpoint evidence takes precedence over reuse.
            resolved = {identity for record, _ in selected for identity in record["resolves"]}
            failures = sorted({record["id"] for record, _ in selected if record["outcome"] == "failed" and record["id"] not in resolved})
            result.update(status="failed" if failures else "matched", evidence=failures or [record["id"] for record, _ in selected],
                          basis="exact_declared_checkpoint" if any(basis == "exact_declared_checkpoint" for _, basis in selected) else "reviewed_architecture")
        elif nearby:
            _, nearest, differences = min(nearby)
            result.update(status="changed", evidence=[nearest], differences=differences)
        result["scopes"] = [{"evidence": identity, "outcome": by_id[identity]["outcome"],
                              "checkpoint_content_id": by_id[identity]["checkpoint_content_id"],
                              "native_scope": by_id[identity]["observation"]["native_scope"],
                              "simulation": by_id[identity]["observation"]["simulation"],
                              "limits": by_id[identity]["limits"]} for identity in result["evidence"]]
        results.append(result)
    return results


def _discover(folder):
    _need(folder.is_dir(), "Discovery directory is unavailable: " + str(folder))
    for candidate in sorted(folder.rglob("*")):
        name = candidate.name.removesuffix(".example")
        if candidate.is_file() and Path(name).suffix in {".yaml", ".yml", ".json"}:
            try:
                value = load_mapping(candidate)
            except HubError as error:
                if error.code == "INVALID_CONFIG":
                    continue  # A valid sample array is not an authored configuration.
                raise
            yield candidate.resolve(), value


def load_catalog(path):
    path = Path(path).resolve()
    config = load_mapping(path)
    _need({"schema_version", "targets", "evidence"} <= set(config) <= {"schema_version", "targets", "evidence", "observations", "run_roots", "profile_roots"} and type(config["schema_version"]) is int
          and config["schema_version"] == 1 and isinstance(config["targets"], list)
          and isinstance(config["evidence"], list)
          and all(isinstance(item, str) and item for item in config["evidence"]),
          "Use a schema-1 target list with explicit evidence paths.")
    records = [load_mapping(path.parent / item) for item in config["evidence"]]
    validate_records(records)
    return config, records


def check_registry(path):
    """Read only the declared target/evidence lists; never enumerate a site matrix."""
    path = Path(path).resolve()
    config, records = load_catalog(path)
    targets = [load_target(target, path.parent) for target in config["targets"]]
    _need(len({target["id"] for target in targets}) == len(targets), "Qualification target names must be unique.")
    results = [result for target in targets for result in match(target, records)]
    observations = load_observations(config, path.parent)
    for target in targets:
        for result in results:
            if result["target"] == target["id"]:
                result["related_observations"] = related_observations(target, observations)
    roots = config.get("run_roots", [])
    _need(isinstance(roots, list) and all(isinstance(root, str) and root for root in roots), "run_roots must list directories to scan for SFT descriptors.")
    registered = {(path.parent / target["run"]).resolve() for target in config["targets"]}
    discovered = set()
    for root in roots:
        folder = (path.parent / root).resolve()
        for candidate, document in _discover(folder):
            if document.get("kind") == "sft_run":
                discovered.add(candidate)
    for missing in sorted(discovered - registered):
        results.append({"target": str(missing), "capability": "site_binding", "status": "unknown", "evidence": [],
                        "basis": None, "release_eligible": False, "differences": ["No intended run/site pairing registered."]})
    profiles = config.get("profile_roots", [])
    _need(isinstance(profiles, list) and all(isinstance(root, dict) and set(root) == {"path", "kind"}
          and isinstance(root["path"], str) and bool(root["path"]) and isinstance(root["kind"], str)
          and root["kind"] in {"site", "runtime", "native"} for root in profiles),
          "profile_roots needs path and kind (site, runtime or native).")
    registered_files = {Path(name) for target in targets for name in target["authored_files"]}
    for root in profiles:
        unregistered = []
        for candidate, document in _discover((path.parent / root["path"]).resolve()):
            is_profile = (root["kind"] == "runtime" or root["kind"] == "native" and "method" in document
                          or root["kind"] == "site" and "container" in document and "slurm" in document)
            if is_profile and candidate not in registered_files:
                unregistered.append(str(candidate))
        if unregistered:
            results.append({"target": root["path"], "capability": "profile_binding", "status": "unknown", "evidence": [],
                            "basis": None, "release_eligible": False, "unregistered_profiles": unregistered,
                            "differences": ["No intended pairing for: " + ", ".join(unregistered)]})
    return {"schema_version": 1, "projection": PROJECTION, "results": results,
            "observations": observations}


def load_observations(config, base):
    from .qualification_import import validate_import

    references = config.get("observations", [])
    _need(isinstance(references, list) and all(isinstance(item, str) and item for item in references),
          "observations must list imported observation files.")
    observations = []
    for reference in references:
        imported = validate_import(load_mapping(Path(base) / reference))
        observations.extend({**item, "import_id": imported["import_id"], "source": imported["source"]}
                            for item in imported["observations"])
    return observations


def related_observations(target, observations):
    architecture = target["inputs"]["architecture"]["id"]
    related = []
    for item in observations:
        if item["architecture_id"] != architecture:
            continue
        differences = _differences(target["inputs"]["framework"], item["framework"], "framework")
        runtime = target["inputs"]["runtime"]
        if runtime is None or runtime.get("cluster") != item["cluster"]:
            differences.append("runtime.cluster")
        related.append({**item, "coverage_differences": differences})
    return related
