"""Advisory matching, with deliberately synthetic records confined to tests."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, digest
from prelude_hub import qualification_registry as registry


ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def target(tmp_path):
    write(tmp_path / "run.json", {"schema_version": 1, "kind": "sft_run", "name": "example",
          "model": "model.json", "native_config": "native.json",
          "owner": {"repository": "OpenEuroLLM/post-training", "revision": "a" * 40}})
    write(tmp_path / "model.json", {"schema_version": 1, "kind": "model", "repository": "org/model", "revision": "b" * 40,
                                   "tokenizer": {"revision": "c" * 40}, "chat_template": {"sha256": "d" * 64}})
    write(tmp_path / "native.json", {"method": "sft", "backend": "trl", "model": {"dtype": "bfloat16"},
          "training": {"learning_rate": 0.01, "max_steps": 8, "seed": 2, "gradient_checkpointing_kwargs": {"early_stop": True},
                       "lr_scheduler_type": "cosine", "per_device_train_batch_size": 1}, "sft": {"max_seq_length": 65536, "packing": True},
          "data": {"seed": 5}, "deepspeed": {"zero_optimization": {"stage": 3}}})
    (tmp_path / "site.env").write_text("export OMP_NUM_THREADS=4\n")
    write(tmp_path / "site.json", {"container": {"image": "/old/image.sif", "env_file": "site.env", "path": "/bin"},
          "slurm": {"account": "team", "job_name": "run", "wall_time": "01:00:00", "num_nodes": 1, "gpus_per_node": 8}})
    write(tmp_path / "runtime.json", {"cluster": "test-cluster", "hardware": "test-device", "driver": "test-driver",
          "container_sha256": digest("image"), "environment_sha256": bytes_digest((tmp_path / "site.env").read_bytes()), "overlay_manifest_sha256": digest("overlay")})
    write(tmp_path / "architecture.json", {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 32})
    write(tmp_path / "workload.json", {"fixture": "synthetic-only", "sequence_lengths": [65536], "supervised_tokens": [15]})
    spec = {"id": "test", "run": "run.json", "site": "site.json", "runtime": "runtime.json",
            "architecture": {"id": "Authored-test-model", "config": "architecture.json"}, "workload": "workload.json",
            "capabilities": sorted(registry.CAPABILITIES)}
    return tmp_path, spec, registry.load_target(spec, tmp_path)


def record(target, capability="sft_capacity", outcome="passed", **changes):
    value = {"schema_version": 1, "projection": registry.PROJECTION, "capability": capability, "outcome": outcome,
             "inputs": deepcopy(target["inputs"]), "checkpoint_content_id": digest("CPU-test-double-weights"),
             "observation": {"real_gpu_execution": True, "runtime_verified": True, "effective_config_verified": True,
                             "architecture_verified": True, "simulation": True, "native_scope": "SYNTHETIC TEST DOUBLE"},
             "receipts": {"native": digest("CPU-test-double-receipt")}, "test_source_sha256": digest("CPU-test-double-source"),
             "limits": "Synthetic matcher test. No actual GPU evidence.", "reuse": None, "resolves": [], **changes}
    value["id"] = digest(value)
    return value


def resign(value):
    value["id"] = digest({key: data for key, data in value.items() if key != "id"})
    return value


def capacity(target, records):
    return next(item for item in registry.match(target, records) if item["capability"] == "sft_capacity")


def test_actual_source_projection_and_nonsemantic_changes(target):
    root, spec, original = target
    assert not original["unknown"]
    assert original["inputs"]["framework"]["integration_patch_sha256"] == bytes_digest(registry._PATCH.read_bytes())
    assert len(original["authored_files"]) == 7
    first = record(original)
    run = json.loads((root / "run.json").read_text())
    run["name"] = "renamed"
    write(root / "run.json", run)
    native = json.loads((root / "native.json").read_text())
    native["training"].update(learning_rate=0.03, max_steps=900, seed=22)
    native["data"]["seed"] = 8
    write(root / "native.json", native)
    site = json.loads((root / "site.json").read_text())
    site["slurm"].update(account="another", job_name="new", wall_time="04:00:00", mail_user="me", mail_type="END")
    write(root / "site.json", site)
    current = registry.load_target(spec, root)
    assert current["authored_files"] != original["authored_files"]
    result = capacity(current, [first])
    assert result["status"] == "matched" and result["basis"] == "exact_declared_checkpoint"
    assert result["scopes"][0]["checkpoint_content_id"] == first["checkpoint_content_id"]
    assert result["scopes"][0]["simulation"] is True
    assert result["scopes"][0]["limits"] == first["limits"]
    assert not result["release_eligible"]
    assert registry.project(current["inputs"], "sft_optimizer_resume") != registry.project(original["inputs"], "sft_optimizer_resume")


@pytest.mark.parametrize("path,value", [
    ("native.training.gradient_checkpointing_kwargs.early_stop", False),
    ("native.training.lr_scheduler_type", "linear"), ("native.model.dtype", "float32"),
    ("native.sft.packing", False), ("native.sft.max_seq_length", 2048),
    ("native.training.per_device_train_batch_size", 2), ("native.deepspeed.zero_optimization.stage", 2),
    ("native.new_backend_setting", "unknown"), ("run.new_knob", "unknown"),
    ("site.container.path", "/other/library/bin"), ("site.slurm.num_nodes", 2),
    ("site.container.image", "/other/image.sif"), ("site.container.env_file", "/other/env.sh"),
    ("site.slurm.partition", "new-hardware"), ("runtime.LD_LIBRARY_PATH", "/other/lib"),
    ("runtime.PYTHONPATH", "/other/python"), ("runtime.unknown_setting", "new"),
    ("runtime.container_sha256", digest("other")), ("runtime.overlay_manifest_sha256", digest("other")),
    ("runtime.hardware", "new-device"), ("runtime.driver", "new-driver"), ("runtime.cluster", "another-site"),
    ("architecture.config.hidden_size", 8192), ("model.tokenizer.revision", "a" * 40),
    ("framework.integration_patch_sha256", digest("new-patch")), ("workload.supervised_tokens", [65000]),
])
def test_structural_unknown_runtime_and_supervision_changes_are_never_ignored(target, path, value):
    _, _, original = target
    current = deepcopy(original)
    parts, parent = path.split("."), current["inputs"]
    for part in parts[:-1]:
        parent = parent[part]
    parent[parts[-1]] = value
    result = capacity(current, [record(original)])
    assert result["status"] == "changed"
    assert result["differences"] == ["inputs." + path]


def test_unknowns_and_missing_evidence_are_different(target):
    root, spec, original = target
    assert capacity(original, [record(original, capability="sft_optimizer_resume")])["status"] == "missing"
    spec["runtime"] = spec["site"] = spec["architecture"]["config"] = spec["workload"] = None
    pending = registry.load_target(spec, root)
    assert pending["unknown"] == ["architecture.config", "runtime", "site", "workload"]
    assert {item["status"] for item in registry.match(pending, [record(original)])} == {"unknown"}
    spec["runtime"] = "runtime.json"
    write(root / "runtime.json", {})
    assert "runtime.driver" in registry.load_target(spec, root)["unknown"]
    assert registry.project(pending["inputs"], "sft_capacity")["inputs"]["site"] is None


@pytest.mark.parametrize("change", ["contents", "unavailable", "missing_path", "missing_runtime"])
def test_env_file_is_bound_to_runtime_not_merely_asserted_by_sidecar(target, change):
    root, spec, original = target
    if change == "contents":
        (root / "site.env").write_text("export PYTHONPATH=/changed/imports\n")
    elif change == "unavailable":
        (root / "site.env").unlink()
    elif change == "missing_path":
        site = json.loads((root / "site.json").read_text())
        del site["container"]["env_file"]
        write(root / "site.json", site)
    else:
        spec["runtime"] = None
    current = registry.load_target(spec, root)
    assert capacity(current, [record(original)])["status"] == "unknown"


def test_failures_win_until_explicit_resolution_and_do_not_disappear(target):
    _, _, original = target
    failure, passed = record(original, outcome="failed"), record(original)
    assert capacity(original, [failure, passed])["status"] == "failed"
    resolved = record(original, resolves=[failure["id"]])
    result = capacity(original, [resolved, failure])
    assert result["status"] == "matched" and failure["id"] in result["evidence"]
    # A changed patch produces a different case; its old failure remains visible as changed.
    changed = deepcopy(original)
    changed["inputs"]["framework"]["integration_patch_sha256"] = digest("fix")
    assert capacity(changed, [failure])["status"] == "changed"


def test_reviewed_architecture_reuse_keeps_exact_test_checkpoint_and_model_structure(target):
    _, _, original = target
    current = deepcopy(original)
    current["inputs"]["model"].update(repository="org/new-checkpoint", revision="e" * 40)
    assert capacity(current, [record(original)])["status"] == "changed"
    reused = record(original, reuse={"scope": "architecture", "review_sha256": digest("scoped-review"),
                                    "rationale": "Same exact native structure, workload and runtime. Capacity only."})
    assert capacity(current, [reused])["basis"] == "reviewed_architecture"
    assert reused["checkpoint_content_id"] == digest("CPU-test-double-weights")
    current["inputs"]["architecture"]["config"]["hidden_size"] = 8192
    assert capacity(current, [reused])["status"] == "changed"
    current["inputs"]["architecture"]["id"] = "Different-explicit-architecture"
    assert capacity(current, [reused])["status"] == "missing"
    with pytest.raises(HubError, match="restoration"):
        registry.validate_records([record(original, capability="sft_optimizer_resume", reuse=reused["reuse"])])


def test_reuse_cannot_hide_an_unresolved_failure_in_its_exact_source_case(target):
    _, _, original = target
    failure = record(original, outcome="failed")
    reused = record(original, reuse={"scope": "architecture", "review_sha256": digest("review"), "rationale": "Bounded capacity reuse."})
    current = deepcopy(original)
    current["inputs"]["model"]["revision"] = "e" * 40
    for candidate in (original, current):
        result = capacity(candidate, [reused, failure])
        assert result["status"] == "failed" and result["evidence"] == [failure["id"]]
    resolved = record(original, resolves=[failure["id"]])
    assert capacity(current, [reused, failure, resolved])["status"] == "matched"
    other_failure = record(original, capability="sft_optimizer_resume", outcome="failed")
    assert capacity(current, [reused, other_failure])["status"] == "matched"


def test_independent_exact_checkpoint_evidence_takes_precedence_over_reuse_conflicts(target):
    _, _, original = target
    source_failure = record(original, outcome="failed")
    reused = record(original, reuse={"scope": "architecture", "review_sha256": digest("review"), "rationale": "Bounded capacity reuse."})
    current = deepcopy(original)
    current["inputs"]["model"]["revision"] = "e" * 40
    exact = record(current, checkpoint_content_id=digest("independent-target-checkpoint"))
    result = capacity(current, [source_failure, reused, exact])
    assert result["status"] == "matched" and result["basis"] == "exact_declared_checkpoint"
    assert result["evidence"] == [exact["id"]]
    failed_exact = record(current, outcome="failed", checkpoint_content_id=exact["checkpoint_content_id"])
    result = capacity(current, [source_failure, reused, exact, failed_exact])
    assert result["status"] == "failed" and result["evidence"] == [failed_exact["id"]]


def test_changed_projection_is_visible_as_stale_evidence_not_a_current_match(target):
    _, _, original = target
    old = record(original, projection="post-training-implementation@2")
    result = capacity(original, [old])
    assert result["status"] == "changed" and result["differences"] == ["projection"]


@pytest.mark.parametrize("change", ["fields", "version", "projection", "id", "duplicate", "capability", "outcome", "checkpoint", "code",
                                   "receipt", "cpu", "bool", "simulation", "scope", "limits", "inputs", "architecture", "runtime", "resolves", "reuse"])
def test_malformed_evidence_never_becomes_a_match(target, change):
    _, _, original = target
    item = record(original)
    if change == "fields":
        item["extra"] = True
    elif change in {"version", "projection", "id", "capability", "outcome", "checkpoint", "code", "limits", "inputs"}:
        key = {"version": "schema_version", "checkpoint": "checkpoint_content_id", "code": "test_source_sha256"}.get(change, change)
        item[key] = {"version": True, "limits": " ", "inputs": {}}.get(change, "bad")
    elif change == "receipt":
        item["receipts"] = {}
    elif change in {"cpu", "bool", "simulation", "scope"}:
        key = {"cpu": "real_gpu_execution", "bool": "real_gpu_execution", "scope": "native_scope"}.get(change, change)
        item["observation"][key] = {"cpu": False, "bool": 1, "simulation": None, "scope": ""}[change]
    elif change == "architecture":
        item["inputs"]["architecture"]["config"] = None
    elif change == "runtime":
        item["inputs"]["runtime"]["container_sha256"] = None
    elif change == "resolves":
        item["resolves"] = [digest("unknown"), digest("unknown")]
    elif change == "reuse":
        item["reuse"] = {"scope": "architecture"}
    if change != "id":
        resign(item)
    with pytest.raises(HubError):
        registry.validate_records([item, item] if change == "duplicate" else [item])


@pytest.mark.parametrize("change", ["absent", "passed", "capability", "inputs", "failure_resolves"])
def test_resolution_must_refer_to_the_same_failed_case(target, change):
    _, _, original = target
    failure = record(original, outcome="failed")
    current = record(original, resolves=[failure["id"]])
    if change == "absent":
        current["resolves"] = [digest("absent")]
    elif change == "passed":
        failure["outcome"] = "passed"
        resign(failure)
        current["resolves"] = [failure["id"]]
    elif change == "capability":
        current["capability"] = "sft_implementation"
    elif change == "inputs":
        current["inputs"]["native"]["extra"] = "different"
    else:
        current["outcome"] = "failed"
    resign(current)
    with pytest.raises(HubError, match="resolution"):
        registry.validate_records([failure, current])


@pytest.mark.parametrize("change", ["fields", "id", "capabilities", "duplicate_capability", "architecture", "path", "run", "version", "model", "owner", "site", "runtime_hash"])
def test_malformed_target_is_not_an_advisory_gap(target, change):
    root, spec, _ = target
    if change == "fields":
        spec["extra"] = True
    elif change == "id":
        spec["id"] = ""
    elif change == "capabilities":
        spec["capabilities"] = [["bad"]]
    elif change == "duplicate_capability":
        spec["capabilities"] = ["sft_capacity", "sft_capacity"]
    elif change == "architecture":
        spec["architecture"] = "guessed"
    elif change == "path":
        spec["runtime"] = 12
    elif change in {"run", "version", "model", "owner"}:
        run = json.loads((root / "run.json").read_text())
        if change == "run":
            run["kind"] = "unknown"
        elif change == "version":
            run["schema_version"] = True
        elif change == "model":
            run["model"] = None
        else:
            run["owner"] = {"repository": "different", "revision": "main"}
        write(root / "run.json", run)
    elif change == "site":
        write(root / "site.json", {"slurm": {}})
    else:
        write(root / "runtime.json", {"container_sha256": "tag-latest"})
    with pytest.raises(HubError):
        registry.load_target(spec, root)


def test_source_policy_is_loaded_not_just_named_and_unknown_fields_survive(target):
    root, spec, original = target
    run = json.loads((root / "run.json").read_text())
    run.update(schema_version=2, source="source.json", future_option=True)
    write(root / "run.json", run)
    write(root / "source.json", {"kind": "source_policy", "truncation": "reject"})
    current = registry.load_target(spec, root)
    assert current["inputs"]["run"] == {"future_option": True, "source": {"kind": "source_policy", "truncation": "reject"}}
    assert capacity(current, [record(original)])["status"] == "changed"
    write(root / "source.json", {"kind": "source_policy", "truncation": "drop"})
    assert registry.load_target(spec, root)["inputs"] != current["inputs"]


def test_new_framework_warns_unknown_without_reusing_the_post_training_patch(target):
    root, spec, original = target
    run = json.loads((root / "run.json").read_text())
    run["owner"]["repository"] = "org/another-native-framework"
    write(root / "run.json", run)
    current = registry.load_target(spec, root)
    assert current["inputs"]["framework"]["integration_patch_sha256"] is None
    assert capacity(current, [record(original)])["status"] == "unknown"


def test_changed_file_during_read_is_rejected(target, monkeypatch):
    root, spec, _ = target
    original = registry.load_mapping
    def edit(path):
        value = original(path)
        path.write_text(path.read_text() + " ")
        return value
    monkeypatch.setattr(registry, "load_mapping", edit)
    with pytest.raises(HubError, match="changed"):
        registry.load_target(spec, root)


def test_policy_retains_unknown_scalar_sections_and_nearest_is_deterministic(target):
    _, _, original = target
    current = deepcopy(original)
    current["inputs"]["native"]["training"] = "native-extension-format"
    assert registry.project(current["inputs"], "sft_capacity")["inputs"]["native"]["training"] == "native-extension-format"
    with pytest.raises(HubError, match="Unknown capability"):
        registry.project(original["inputs"], "made-up")
    a, b = record(original), record(original, limits="another retained test")
    results = [capacity(current, records) for records in ([a, b], [b, a])]
    assert results[0] == results[1] and results[0]["status"] == "changed"


def test_registry_file_and_cli_warn_without_blocking_exploration(target):
    root, spec, original = target
    evidence = record(original)
    write(root / "evidence.json", evidence)
    config = write(root / "targets.json", {"schema_version": 1, "targets": [spec], "evidence": ["evidence.json"]})
    result = registry.check_registry(config)
    assert len(result["results"]) == 4
    command = [sys.executable, str(ROOT / "qualification/environment/check_registry.py"), "--targets", str(config)]
    completed = subprocess.run(command + ["--github"], text=True, capture_output=True, check=True)
    assert "::warning" in completed.stdout and "sft_capacity — matched" in completed.stdout
    assert "Scope: SYNTHETIC TEST DOUBLE" in completed.stdout and "No actual GPU evidence." in completed.stdout
    result = subprocess.run(command + ["--json"], text=True, capture_output=True, check=True)
    assert json.loads(result.stdout)["projection"] == registry.PROJECTION
    result = subprocess.run(command + ["--json", "--github"], text=True, capture_output=True, check=True)
    assert json.loads(result.stdout)["projection"] == registry.PROJECTION
    assert "::warning" in result.stderr
    write(config, {"schema_version": 1, "targets": [spec, spec], "evidence": []})
    with pytest.raises(HubError, match="unique"):
        registry.check_registry(config)
    write(config, {"targets": []})
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 2 and "schema-1" in result.stderr
    with pytest.raises(HubError):
        registry.check_registry(config)


def test_checked_in_targets_are_real_recipes_with_explicit_unknown_runtime():
    report = registry.check_registry(ROOT / "qualification/environment/targets.yaml")
    assert len([row for row in report["results"] if row["capability"] in registry.CAPABILITIES]) == 12
    assert {row["status"] for row in report["results"]} == {"unknown"}
    assert all("workload" in row["differences"] for row in report["results"] if row["capability"] in registry.CAPABILITIES)


def test_new_run_discovery_warns_without_a_site_cross_product(target):
    root, spec, _ = target
    (root / "new").mkdir()
    write(root / "new/experiment.yaml", {"kind": "sft_run"})
    write(root / "new/samples.json", [{"messages": []}])
    (root / "new/README.md").write_text("ignored")
    config = write(root / "targets.json", {"schema_version": 1, "targets": [spec], "evidence": [], "run_roots": ["new"]})
    report = registry.check_registry(config)
    assert report["results"][-1]["capability"] == "site_binding"
    assert report["results"][-1]["target"].endswith("new/experiment.yaml")
    write(config, {"schema_version": 1, "targets": [spec], "evidence": [], "run_roots": ["absent"]})
    with pytest.raises(HubError, match="unavailable"):
        registry.check_registry(config)
    write(config, {"schema_version": 1, "targets": [spec], "evidence": [], "run_roots": "new"})
    with pytest.raises(HubError, match="run_roots"):
        registry.check_registry(config)


def test_profile_discovery_groups_active_orphans_and_supports_example_suffixes(target):
    root, spec, _ = target
    (root / "profiles").mkdir()
    write(root / "profiles/new-site.json.example", {"container": {}, "slurm": {}})
    write(root / "profiles/new-native.yaml", {"method": "new-method"})
    write(root / "profiles/model.yaml", {"kind": "model"})
    profiles = [{"path": "profiles", "kind": kind} for kind in ("site", "native", "runtime")]
    config = write(root / "targets.json", {"schema_version": 1, "targets": [spec], "evidence": [], "profile_roots": profiles})
    result = registry.check_registry(config)["results"]
    orphans = [row for row in result if row["capability"] == "profile_binding"]
    assert len(orphans) == 3 and all(row["status"] == "unknown" for row in orphans)
    assert len(orphans[0]["unregistered_profiles"]) == 1 and orphans[0]["unregistered_profiles"][0].endswith("new-site.json.example")
    write(config, {"schema_version": 1, "targets": [spec], "evidence": [], "profile_roots": [{"path": "profiles", "kind": "guess"}]})
    with pytest.raises(HubError, match="profile_roots"):
        registry.check_registry(config)
    (root / "profiles/new-native.yaml").write_text("kind: [\n")
    write(config, {"schema_version": 1, "targets": [spec], "evidence": [], "run_roots": ["profiles"]})
    with pytest.raises(HubError, match="CONFIG_READ"):
        registry.check_registry(config)
