from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest
import yaml

from prelude_hub import campaign, native_handoff as nh
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from prelude_hub.native_training import collect_training
from test_campaign import inputs as inputs, tokenizer as tokenizer, write_yaml


def finish(handoff, output, exit_code=0):
    manifest = nh._verify_handoff(handoff)
    receipt = Path(manifest["execution_directory"]) / "process-result.json"
    nodes = yaml.safe_load((handoff / "config.yaml").read_text())["slurm"]["num_nodes"]
    scheduler = {"schema_version": 1, "job_id": "42", "step_id": "3", "restart_count": 0, "state": "COMPLETED" if exit_code == 0 else "FAILED", "exit_code": {"status": exit_code, "signal": 0}, "ended_at": "2026-12-17T15:00:00+00:00", "node_names": [f"node{node}" for node in range(nodes)], "observation_sha256": "sha256:" + "a" * 64, "proctrack": "proctrack/cgroup"}
    receipt.write_bytes(canonical_json({"schema_version": 3, "kind": "native_process_result", "handoff_id": manifest["handoff_id"], "run_directory": manifest["run_directory"], "exit_code": exit_code, "simulation": True, "scheduler": scheduler}))
    return collect_training(handoff, output, execution_receipt=receipt)


@pytest.fixture
def native(inputs, monkeypatch, tmp_path):
    path, binding, output = inputs
    for key, value in {"SLURM_JOB_ID": "42", "SLURM_STEP_ID": "3", "SLURM_RESTART_COUNT": "0", "SLURM_NODEID": "0", "SLURM_PROCID": "0", "SLURM_LOCALID": "0", "SLURM_STEP_NUM_NODES": "1", "SLURM_STEP_NUM_TASKS": "1", "SLURMD_NODENAME": "node0"}.items():
        monkeypatch.setenv(key, value)
    commands = tmp_path / "commands"
    commands.mkdir()
    (commands / "hostname").write_text('#!/bin/sh\nprintf "%s\\n" "$SLURMD_NODENAME"\n')
    (commands / "hostname").chmod(0o755)
    import os
    monkeypatch.setenv("PATH", str(commands) + os.pathsep + os.environ["PATH"])
    train_path = path.parent / "configs/sft.yaml"
    training = yaml.safe_load(train_path.read_text())
    config = training.pop("config")
    config["training"]["effective_batch_size"] = 8
    config["deepspeed"] = None
    training.update(schema_version=2, native_config="sft-native.yaml")
    write_yaml(train_path, training)
    write_yaml(train_path.parent / "sft-native.yaml", config)
    (tmp_path / "image.sif").write_bytes(b"synthetic-container")
    (tmp_path / "site.env").write_text("export HF_HOME=/tmp/hf\n")
    site = {"slurm": {"num_nodes": 1, "gpus_per_node": 8}, "container": {"image": str(tmp_path / "image.sif"), "runtime": "singularity", "gpu_flag": "--rocm", "bind_mounts": [str(tmp_path)], "env_file": str(tmp_path / "site.env")}}
    write_yaml(tmp_path / "site.yaml", site)
    values = yaml.safe_load(binding.read_text())
    values.update(schema_version=2, site_config="site.yaml", native_python=sys.executable)
    write_yaml(binding, values)
    def source(checkout, target, patch):
        producer = target / "producer"
        producer.mkdir()
        (producer / "src/post_training").mkdir(parents=True)
        (producer / "src/post_training/__init__.py").write_bytes(b"")
        (producer / "scripts").mkdir()
        (producer / "scripts/train.py").write_text("# fixture\n")
        return producer
    def run(argv, cwd):
        config_path = Path(argv[argv.index("--config") + 1])
        config = yaml.safe_load(config_path.read_text())
        if "--check" in argv:
            return b"checked\n"
        run = Path(config["paths"]["output_base"]) / config["run_name"]
        new = not run.exists()
        run.mkdir(exist_ok=True)
        if new:
            for directory in ("src", "scripts"):
                shutil.copytree(cwd / directory, run / directory)
        write_yaml(run / "config.yaml", config)
        launch = Path(argv[argv.index("--launch-directory") + 1])
        launch.mkdir()
        (launch / "launch.sh").write_text("# native fixture launcher\n")
        (launch / "launch.env").write_text("export HF_HOME=/tmp/hf\n")
        return b"PREPARE_RUN_RESULT " + canonical_json({"run_dir": str(run), "launch_script": str(launch / "launch.sh"), "new_run": new, "num_nodes": config["slurm"]["num_nodes"], "gpus_per_node": config["slurm"]["gpus_per_node"]}) + b"\n"
    monkeypatch.setattr(nh, "_source", source)
    monkeypatch.setattr(nh, "_run", run)
    return inputs


def test_native_frontdoor_uses_producer_launch_and_collects_partial(native, tmp_path):
    path, binding, output = native
    checked = campaign.check_campaign(path)
    assert "configs/sft-native.yaml" in checked["files"]
    result = campaign.prepare_campaign(path, binding, output)
    assert result["argv"][:2] == ["/bin/bash", str(output / "worker-guard.sh")]
    assert result["argv"][-1] == str(output / "native-launch/launch.sh")
    assert "exec 9<" in (output / "worker-guard.sh").read_text()
    assert not (output / "launch.py").exists() and not (output / "accelerate.yaml").exists()
    manifest = nh._verify_handoff(output)
    assert manifest["schema_version"] == 2 and manifest["continuation"] == "fresh"
    assert manifest["integration_patch"]["sha256"]
    assert manifest["files"]["integration.patch"] == manifest["integration_patch"]
    assert (output / "integration.patch").read_bytes() == nh.PATCH.read_bytes()
    assert manifest["native_frozen_files"]["src/post_training/__init__.py"]["bytes"] == 0
    assert Path(manifest["execution_directory"]).parent != output
    config = yaml.safe_load((output / "config.yaml").read_text())
    assert config["training"]["effective_batch_size"] == 8
    assert config["data"]["preparation_sha256"] == digest(json.loads((output / "preparation.json").read_text()))[7:]
    report = collect_training(output, tmp_path / "collection")
    assert report["status"] == "partial"


def test_resume_retains_run_but_has_new_native_launch(native, tmp_path):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
    finish(output, tmp_path / "first-collection")
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    next_output = tmp_path / "resume"
    campaign.prepare_campaign(path, binding, next_output)
    first, second = nh._verify_handoff(output), nh._verify_handoff(next_output)
    assert second["run_directory"] == first["run_directory"]
    assert second["continuation"] == "resume" and second["parent_handoff_id"] == first["handoff_id"]
    assert second["files"]["config.yaml"] == first["files"]["config.yaml"]
    assert second["execution_directory"] != first["execution_directory"]
    assert second["simulation"] is True  # Collected fixture evidence stays synthetic.


def test_fixture_marker_is_permanent_across_resume(native, tmp_path):
    path, binding, output = native
    values = yaml.safe_load(binding.read_text())
    values["simulation"] = True
    write_yaml(binding, values)
    campaign.prepare_campaign(path, binding, output)
    finish(output, tmp_path / "first-collection")
    values.pop("simulation")
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    campaign.prepare_campaign(path, binding, tmp_path / "resumed")
    assert nh._verify_handoff(output)["simulation"] is True
    assert nh._verify_handoff(tmp_path / "resumed")["simulation"] is True


def test_native_plan_cannot_hide_an_embedded_recipe(native):
    path, _, _ = native
    training_path = path.parent / "configs/sft.yaml"
    doc = yaml.safe_load(training_path.read_text())
    doc["config"] = {"training": {"learning_rate": 999}}
    write_yaml(training_path, doc)
    with pytest.raises(HubError, match="remove the embedded"):
        campaign.check_campaign(path)


@pytest.mark.parametrize("section,key,value", [
    ("model", "name_or_path", "other/model"),
    ("model", "tokenizer_name_or_path", "other/tokenizer"),
    ("data", "datasets", [{"weight": 5}]),
    ("data", "chat_template", "other-template"),
    ("data", "chat_template_path", "/other/template"),
    ("data", "preparation_reference", "/other/reference"),
])
def test_binding_owned_fields_are_never_silently_replaced(native, section, key, value):
    path, binding, output = native
    config_path = path.parent / "configs/sft-native.yaml"
    config = yaml.safe_load(config_path.read_text())
    config[section][key] = value
    write_yaml(config_path, config)
    with pytest.raises(HubError, match="owned by bindings"):
        campaign.prepare_campaign(path, binding, output)


def test_native_run_lock_blocks_launch_collection_and_resume(native, tmp_path):
    from prelude_hub.native_training import _run_lock
    path, binding, output = native
    result = campaign.prepare_campaign(path, binding, output)
    run = Path(nh._verify_handoff(output)["run_directory"])
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    with _run_lock(run):
        assert subprocess.run(result["argv"], check=False).returncode == 73
        with pytest.raises(HubError, match="owns this run"):
            campaign.prepare_campaign(path, binding, tmp_path / "blocked-resume")
        with pytest.raises(HubError, match="owns this run"):
            collect_training(output, tmp_path / "blocked-collection")
    assert subprocess.run(result["argv"], check=False).returncode == 0


def test_native_requires_a_positive_node_count(native, tmp_path):
    path, binding, output = native
    site = tmp_path / "site.yaml"
    value = yaml.safe_load(site.read_text())
    value["slurm"]["num_nodes"] = 0
    write_yaml(site, value)
    with pytest.raises(HubError, match="num_nodes"):
        campaign.prepare_campaign(path, binding, output)


@pytest.mark.parametrize("mutation", ["extra", "hash", "manifest", "path"])
def test_resume_rejects_corrupt_handoff(native, mutation):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
    if mutation == "extra":
        (output / "unexpected").write_text("x")
    elif mutation == "hash":
        (output / "source.jsonl").write_text("changed")
    else:
        manifest = json.loads((output / "manifest.json").read_text())
        if mutation == "manifest":
            manifest["handoff_id"] = "bad"
        else:
            manifest["files"]["../unsafe"] = manifest["files"].pop("source.jsonl")
            manifest["handoff_id"] = digest({k: v for k, v in manifest.items() if k != "handoff_id"})
        (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(HubError):
        nh._verify_handoff(output)


@pytest.mark.parametrize("change", ["recipe", "source", "site"])
def test_resume_refuses_changed_scientific_inputs(native, tmp_path, change):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    if change == "recipe":
        p = path.parent / "configs/sft-native.yaml"
        config = yaml.safe_load(p.read_text())
        config["training"]["learning_rate"] = 0.02
        write_yaml(p, config)
    elif change == "site":
        (tmp_path / "site.env").write_text("export HF_HOME=/changed\n")
    else:
        p = tmp_path / "source.jsonl"
        p.write_text(p.read_text().replace("Hello", "Other"))
    with pytest.raises(HubError, match="Resume"):
        campaign.prepare_campaign(path, binding, tmp_path / "resume")


@pytest.mark.parametrize("key,value", [("schema_version", True), ("train_data", "missing.jsonl"), ("model_path", ""), ("model_path", 3), ("continuation", "fork"), ("continuation", "resume"), ("resume_handoff", "/tmp/previous"), ("native_python", "python"), ("simulation", False)])
def test_binding_errors(native, key, value):
    _, binding, _ = native
    values = yaml.safe_load(binding.read_text())
    values[key] = value
    write_yaml(binding, values)
    with pytest.raises(HubError):
        nh._bindings(binding)


def test_binding_default_interpreter_and_jsonl_policy(native, tmp_path):
    _, binding, _ = native
    values = yaml.safe_load(binding.read_text())
    values.pop("native_python")
    write_yaml(binding, values)
    assert nh._bindings(binding)[1] == sys.executable
    (tmp_path / "input.csv").write_text("x")
    values["train_data"] = "input.csv"
    write_yaml(binding, values)
    with pytest.raises(HubError, match="JSONL"):
        nh._bindings(binding)


@pytest.mark.parametrize("change", ["output", "checkout", "site-type", "image", "method", "offline", "scientific-site"])
def test_prepare_guards(native, monkeypatch, tmp_path, change):
    path, binding, output = native
    if change == "output":
        output.mkdir()
    elif change == "checkout":
        monkeypatch.setattr(campaign, "_git", lambda *args: "changed")
    elif change in {"site-type", "image"}:
        p = tmp_path / "site.yaml"
        value = yaml.safe_load(p.read_text())
        if change == "site-type":
            value["container"] = []
        else:
            value["container"]["image"] = "relative.sif"
        write_yaml(p, value)
    else:
        p = path.parent / "configs/sft-native.yaml"
        value = yaml.safe_load(p.read_text())
        value[{"method": "method", "offline": "offline", "scientific-site": "slurm"}[change]] = {"method": "dpo", "offline": False, "scientific-site": {}}[change]
        write_yaml(p, value)
    with pytest.raises(HubError):
        campaign.prepare_campaign(path, binding, output)


def test_failed_producer_is_retained_without_accepted_manifest(native, monkeypatch):
    path, binding, output = native
    def fail(*args):
        raise HubError("TEST", "producer failed")
    monkeypatch.setattr(nh, "_run", fail)
    with pytest.raises(HubError):
        campaign.prepare_campaign(path, binding, output)
    assert (output / "preparation-failed.json").is_file()
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize("bad", ["missing", "run", "launch", "json", "resources"])
def test_malformed_native_result_is_not_accepted(native, monkeypatch, bad):
    path, binding, output = native
    original = nh._run
    def corrupt(argv, cwd):
        raw = original(argv, cwd)
        if "--check" in argv:
            return raw
        if bad == "missing":
            return b"no result\n"
        if bad == "json":
            return b"PREPARE_RUN_RESULT {broken"
        value = json.loads(raw.split(b" ", 1)[1])
        value[{"run": "run_dir", "launch": "launch_script", "resources": "num_nodes"}[bad]] = "/wrong"
        return b"PREPARE_RUN_RESULT " + canonical_json(value)
    monkeypatch.setattr(nh, "_run", corrupt)
    with pytest.raises(HubError):
        campaign.prepare_campaign(path, binding, output)


@pytest.mark.parametrize("text", ["{broken", "[]"])
def test_invalid_resume_manifest_is_actionable(native, text):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
    (output / "manifest.json").write_text(text)
    with pytest.raises(HubError, match="manifest"):
        nh._verify_handoff(output)


def test_subprocess_contract(monkeypatch, tmp_path):
    observed = {}
    def run(argv, **kwargs):
        observed.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout=b"done", stderr=b"")
    monkeypatch.setattr(subprocess, "run", run)
    assert nh._run(["python"], tmp_path) == b"done"
    assert observed["env"]["HF_HUB_OFFLINE"] == "1"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 1, stdout=b"", stderr=b"bad config"))
    with pytest.raises(HubError, match="bad config"):
        nh._run([], tmp_path)
    def fail(*args, **kwargs):
        raise subprocess.TimeoutExpired([], 300)
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(HubError, match="could not complete"):
        nh._run([], tmp_path)


def test_source_export_applies_declared_patch_without_changing_checkout(monkeypatch, tmp_path):
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        entry = tarfile.TarInfo("scripts/prepare_run.py")
        entry.size = 5
        archive.addfile(entry, BytesIO(b"pass\n"))
    commands = []
    def run(argv, cwd):
        commands.append(argv)
        return stream.getvalue() if "archive" in argv else b""
    monkeypatch.setattr(nh, "_run", run)
    patch = tmp_path / "integration.patch"
    patch.write_bytes(b"retained patch")
    root = nh._source(tmp_path, tmp_path, patch)
    assert (root / "scripts/prepare_run.py").read_text() == "pass\n"
    assert commands[0][-3:] == [campaign.REVISION, "src", "scripts"]
    assert "apply" in commands[1] and str(patch) in commands[1]


def test_source_export_uses_immutable_revision_and_retained_patch(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], stderr=subprocess.PIPE)

    git("init")
    (checkout / "src").mkdir()
    (checkout / "scripts").mkdir()
    source = checkout / "src/version.py"
    script = checkout / "scripts/train.py"
    source.write_text("version = 1\n")
    script.write_text("pass\n")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "pinned")
    revision = git("rev-parse", "HEAD").decode().strip()
    script.write_text("# selected patch\npass\n")
    patch_bytes = git("diff", "--", "scripts/train.py")
    script.write_text("pass\n")
    source.write_text("version = 2\n")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "concurrent head change")
    assert git("rev-parse", "HEAD").decode().strip() != revision
    output = tmp_path / "handoff"
    output.mkdir()
    patch = output / "integration.patch"
    patch.write_bytes(patch_bytes)
    replaced = tmp_path / "package.patch"
    replaced.write_bytes(b"a concurrent replacement is not the retained patch")
    monkeypatch.setattr(campaign, "REVISION", revision)
    monkeypatch.setattr(nh, "PATCH", replaced)

    producer = nh._source(checkout, output, patch)

    assert (producer / "src/version.py").read_text() == "version = 1\n"
    assert (producer / "scripts/train.py").read_text() == "# selected patch\npass\n"
    assert source.read_text() == "version = 2\n" and script.read_text() == "pass\n"
    assert not git("status", "--porcelain")
    assert patch.read_bytes() == patch_bytes


def test_patch_is_snapshotted_before_data_preparation(native, monkeypatch, tmp_path):
    from contextlib import contextmanager
    from prelude_hub import native_data
    from prelude_hub.pinned_files import file_entry

    path, binding, output = native
    package = tmp_path / "package.patch"
    package.write_bytes(b"selected patch bytes")
    selected = file_entry(package)
    monkeypatch.setattr(nh, "PATCH", package)
    original_data, original_source = native_data.prepare_data, nh._source
    applied = []

    @contextmanager
    def prepare(*args):
        package.write_bytes(b"replacement during lengthy data preparation")
        with original_data(*args) as result:
            yield result

    def source(checkout, target, patch):
        applied.append(patch.read_bytes())
        return original_source(checkout, target, patch)

    monkeypatch.setattr(native_data, "prepare_data", prepare)
    monkeypatch.setattr(nh, "_source", source)
    campaign.prepare_campaign(path, binding, output)
    manifest = nh._verify_handoff(output)
    assert applied == [b"selected patch bytes"]
    assert manifest["integration_patch"] == manifest["files"]["integration.patch"] == selected
    assert file_entry(package) != selected


@pytest.mark.parametrize("when", ["application", "producer"])
def test_retained_patch_mutation_cannot_publish_handoff(native, monkeypatch, when):
    path, binding, output = native
    original_source, original_run = nh._source, nh._run

    def source(checkout, target, patch):
        result = original_source(checkout, target, patch)
        if when == "application":
            patch.write_bytes(b"changed during application")
        return result

    def run(argv, cwd):
        result = original_run(argv, cwd)
        if when == "producer" and "--check" not in argv:
            (output / "integration.patch").write_bytes(b"changed before publication")
        return result

    monkeypatch.setattr(nh, "_source", source)
    monkeypatch.setattr(nh, "_run", run)
    with pytest.raises(HubError, match="Retained integration patch changed"):
        campaign.prepare_campaign(path, binding, output)
    assert (output / "preparation-failed.json").is_file()
    assert not (output / "manifest.json").exists()


def test_attempt_is_single_use_and_stale_queue_cannot_start(native, tmp_path):
    path, binding, output = native
    first = campaign.prepare_campaign(path, binding, output)
    assert subprocess.run(first["argv"], check=False).returncode == 0
    assert subprocess.run(first["argv"], check=False).returncode == 74
    finish(output, tmp_path / "collected")
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    resumed = tmp_path / "resumed"
    second = campaign.prepare_campaign(path, binding, resumed)
    with pytest.raises(HubError, match="superseded"):
        campaign.prepare_campaign(path, binding, tmp_path / "sibling")
    with pytest.raises(HubError, match="superseded"):
        collect_training(output, tmp_path / "old-attempt-collection")
    finish(resumed, tmp_path / "second-collected", exit_code=73)
    values["resume_handoff"] = str(resumed)
    write_yaml(binding, values)
    campaign.prepare_campaign(path, binding, tmp_path / "third")
    assert subprocess.run(second["argv"], check=False).returncode == 75


@pytest.mark.parametrize("exit_code", [73, 74, 75])
def test_ownership_refusal_is_not_reported_as_training_failure(native, tmp_path, exit_code):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
    report = finish(output, tmp_path / "collection", exit_code)
    assert report["status"] == "not_started"
    assert report["continuation"] == "fresh" and report["parent_handoff_id"] is None
    again = finish(output, tmp_path / "second-collection", exit_code)
    assert again["status"] == "not_started"


@pytest.mark.parametrize("change", ["no-collection", "collection", "marker", "identity", "old-collection", "config", "source", "model-path", "tokenizer-path", "no-pointer", "nested-output", "prepared"])
def test_resume_guards_the_executed_parent(native, tmp_path, monkeypatch, change):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
    parent = nh._verify_handoff(output)
    if change != "no-collection":
        finish(output, tmp_path / "collection")
    run = Path(parent["run_directory"])
    target = tmp_path / "resumed"
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    if change == "collection":
        (tmp_path / "collection/report.json").write_text("changed")
    elif change == "marker":
        (Path(parent["execution_directory"]) / "collected.json").write_text("{}")
    elif change in {"identity", "old-collection"}:
        marker = Path(parent["execution_directory"]) / "collected.json"
        record = json.loads(marker.read_text())
        report = tmp_path / "collection/report.json"
        if change == "identity":
            report.write_text('{"handoff_id": "foreign"}')
        else:
            old = json.loads(report.read_text())
            old.pop("attempt_workers")
            report.write_bytes(canonical_json(old))
        record["pin"] = nh.file_entry(report)
        marker.write_bytes(canonical_json(record))
    elif change == "config":
        (run / "config.yaml").write_text("changed")
    elif change == "source":
        (run / "scripts/train.py").write_text("changed")
    elif change in {"model-path", "tokenizer-path"}:
        key = change.replace("-", "_")
        relocated = tmp_path / "relocated"
        shutil.copytree(parent["local_paths"][key], relocated)
        values[key] = str(relocated)
    elif change == "no-pointer":
        nh._current_attempt(run).unlink()
    elif change == "nested-output":
        target = run / "nested-handoff"
    elif change == "prepared":
        from contextlib import contextmanager
        from prelude_hub import native_data
        original = native_data.prepare_data
        @contextmanager
        def differing(*args):
            with original(*args) as prepared:
                template = prepared.directory / "effective-template.jinja"
                template.write_bytes(template.read_bytes() + b"\n")
                yield prepared
        monkeypatch.setattr(native_data, "prepare_data", differing)
    write_yaml(binding, values)
    with pytest.raises(HubError):
        campaign.prepare_campaign(path, binding, target)


@pytest.mark.parametrize("change", ["source", "config"])
def test_producer_cannot_change_frozen_inputs_during_resume(native, tmp_path, monkeypatch, change):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
    finish(output, tmp_path / "collection")
    parent = nh._verify_handoff(output)
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    original = nh._run
    def corrupt(argv, cwd):
        result = original(argv, cwd)
        if "--check" not in argv:
            target = "scripts/train.py" if change == "source" else "config.yaml"
            (Path(parent["run_directory"]) / target).write_text("changed")
        return result
    monkeypatch.setattr(nh, "_run", corrupt)
    with pytest.raises(HubError, match="frozen"):
        campaign.prepare_campaign(path, binding, tmp_path / "resumed")


def test_collection_records_changed_executed_source(native, tmp_path):
    from test_native_training import write_run
    path, binding, output = native
    result = campaign.prepare_campaign(path, binding, output)
    manifest = nh._verify_handoff(output)
    run = Path(manifest["run_directory"])
    saved = tmp_path / "saved-frozen-run"
    run.rename(saved)
    write_run(output, run, receipt=False)
    shutil.copyfile(saved / "config.yaml", run / "config.yaml")
    for directory in ("src", "scripts"):
        shutil.copytree(saved / directory, run / directory)
    source = run / "scripts/train.py"
    original = source.read_bytes()
    source.write_text("changed")
    assert subprocess.run(result["argv"], check=False).returncode == 0
    report = finish(output, tmp_path / "collection")
    assert report["native_frozen_source_matches"] is False and report["status"] == "partial"
    source.write_bytes(original)
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    with pytest.raises(HubError, match="did not verify the executed source"):
        campaign.prepare_campaign(path, binding, tmp_path / "resumed")


def test_version_two_ignores_other_attempts_run_level_receipts(native, tmp_path):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
    manifest = nh._verify_handoff(output)
    run = Path(manifest["run_directory"])
    (run / "process-result.json").write_text("unrelated old attempt")
    (run.parent / ("." + run.name + ".process-result.json")).write_text("another old attempt")
    report = collect_training(output, tmp_path / "no-receipt")
    assert report["execution"] is None and report["execution_source"] is None
    report = finish(output, tmp_path / "explicit")
    assert report["execution_source"] == "explicit_path"


@pytest.mark.parametrize("change", ["output", "image", "bind", "module", "accelerate", "gpu-count"])
def test_unsafe_rendering_inputs_fail_before_the_producer(native, tmp_path, change):
    path, binding, output = native
    site_path = tmp_path / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    if change == "output":
        output = tmp_path / "unsafe$(id)"
    elif change == "image":
        site["container"]["image"] = '/tmp/unsafe".sif'
    elif change == "bind":
        site["container"]["bind_mounts"].append("/tmp/has space")
    elif change == "module":
        site["slurm"]["modules"] = ["safe", "unsafe;id"]
    elif change == "gpu-count":
        site["slurm"].pop("gpus_per_node")
    else:
        recipe_path = path.parent / "configs/sft-native.yaml"
        recipe = yaml.safe_load(recipe_path.read_text())
        recipe["accelerate"]["rdzv_backend"] = "c10d;id"
        write_yaml(recipe_path, recipe)
    write_yaml(site_path, site)
    with pytest.raises(HubError):
        campaign.prepare_campaign(path, binding, output)
    assert not output.exists()


def test_symlinked_parent_is_normalized_in_returned_handoff(native, tmp_path):
    path, binding, _ = native
    directory = tmp_path / "real-directory"
    directory.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(directory, target_is_directory=True)
    result = campaign.prepare_campaign(path, binding, alias / "handoff")
    assert result["output"] == str(directory / "handoff")
    assert nh._verify_handoff(Path(result["output"]))
