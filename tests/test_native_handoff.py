from io import BytesIO
import json
from pathlib import Path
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


@pytest.fixture
def native(inputs, monkeypatch, tmp_path):
    path, binding, output = inputs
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
    def source(checkout, target):
        producer = target / "producer"
        producer.mkdir()
        (producer / "source.py").write_text("# fixture\n")
        return producer
    def run(argv, cwd):
        config_path = Path(argv[argv.index("--config") + 1])
        config = yaml.safe_load(config_path.read_text())
        if "--check" in argv:
            return b"checked\n"
        run = Path(config["paths"]["output_base"]) / config["run_name"]
        new = not run.exists()
        run.mkdir(exist_ok=True)
        write_yaml(run / "config.yaml", config)
        launch = Path(argv[argv.index("--launch-directory") + 1])
        launch.mkdir()
        (launch / "launch.sh").write_text("# native fixture launcher\n")
        (launch / "launch.env").write_text("export HF_HOME=/tmp/hf\n")
        return b"PREPARE_RUN_RESULT " + canonical_json({"run_dir": str(run), "launch_script": str(launch / "launch.sh"), "new_run": new, "num_nodes": 1, "gpus_per_node": 8}) + b"\n"
    monkeypatch.setattr(nh, "_source", source)
    monkeypatch.setattr(nh, "_run", run)
    return inputs


def test_native_frontdoor_uses_producer_launch_and_collects_partial(native, tmp_path):
    path, binding, output = native
    checked = campaign.check_campaign(path)
    assert "configs/sft-native.yaml" in checked["files"]
    result = campaign.prepare_campaign(path, binding, output)
    assert result["argv"][:5] == ["flock", "--exclusive", "--nonblock", "--conflict-exit-code", "73"]
    assert result["argv"][-2:] == ["bash", str(output / "native-launch/launch.sh")]
    assert not (output / "launch.py").exists() and not (output / "accelerate.yaml").exists()
    manifest = nh._verify_handoff(output)
    assert manifest["schema_version"] == 2 and manifest["continuation"] == "fresh"
    assert manifest["integration_patch"]["sha256"]
    assert Path(manifest["execution_directory"]).parent != output
    config = yaml.safe_load((output / "config.yaml").read_text())
    assert config["training"]["effective_batch_size"] == 8
    assert config["data"]["preparation_sha256"] == digest(json.loads((output / "preparation.json").read_text()))[7:]
    report = collect_training(output, tmp_path / "collection")
    assert report["status"] == "partial"


def test_resume_retains_run_but_has_new_native_launch(native, tmp_path):
    path, binding, output = native
    campaign.prepare_campaign(path, binding, output)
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


def test_fixture_marker_is_permanent_across_resume(native, tmp_path):
    path, binding, output = native
    values = yaml.safe_load(binding.read_text())
    values["simulation"] = True
    write_yaml(binding, values)
    campaign.prepare_campaign(path, binding, output)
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


def test_multinode_is_explicitly_outside_current_lease_profile(native, tmp_path):
    path, binding, output = native
    site = tmp_path / "site.yaml"
    value = yaml.safe_load(site.read_text())
    value["slurm"]["num_nodes"] = 2
    write_yaml(site, value)
    with pytest.raises(HubError, match="one node"):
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
    root = nh._source(tmp_path, tmp_path)
    assert (root / "scripts/prepare_run.py").read_text() == "pass\n"
    assert "apply" in commands[1] and str(nh.PATCH) in commands[1]
