"""Operator profile generation uses the real Hub profile and inventory boundary."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tomllib
import subprocess

import pytest

from prelude_hub.errors import HubError
from prelude_hub.prime_rl_postrun_entrypoint import _profile
from prelude_hub.prime_rl_postrun_runtime import deferred_binding, preflight_prefix


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "pin_runtime_profile", ROOT / "integrations/prime-rl/pin_runtime_profile.py"
)
pinning = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pinning)


@pytest.fixture
def operator_profile(tmp_path):
    source = tmp_path / "source"
    (source / "skills").mkdir(parents=True)
    (source / "skills/example.txt").write_text("synthetic source")
    (source / "skills-link").symlink_to("skills", target_is_directory=True)
    profile = {
        "schema_version": 1,
        "site": {
            "schema_version": 1,
            "name": "operator-fixture",
            "scheduler": "local",
            "work_root": str(tmp_path),
            "storage_root": str(tmp_path),
        },
        "controller_environment": {},
        "pinned_files": {str(Path(sys.executable).resolve()): {}},
        "source_roots": {str(source): {}},
        "stages": {},
    }
    for role in ("training", "audit", "evaluation"):
        stage = {"argv_prefix": [sys.executable], "resources": {}, "timeout_seconds": 30}
        if role != "audit":
            stage["native_timeout_seconds"] = 20
        profile["stages"][role] = stage
    template = tmp_path / "operator.json"
    template.write_text(json.dumps(profile))
    return template, profile, source


def test_profile_inventory_validates_both_training_and_bf16_postrun(operator_profile, tmp_path):
    template, before, source = operator_profile
    output = tmp_path / "runtime.json"
    pinning.pin(template, output)
    actual = json.loads(output.read_text())
    assert actual["stages"] == before["stages"]
    assert actual["source_roots"][str(source)]["skills-link"]["kind"] == "symlink"
    assert actual["source_roots"][str(source)]["skills-link"]["target"] == "skills"
    for training in (True, False):
        assert _profile(output, readback=False, training=training)[0] == actual
    (source / "skills/example.txt").write_text("changed source")
    with pytest.raises(HubError, match="changed"):
        _profile(output, readback=False, training=True)


def test_invalid_postrun_stage_does_not_publish_profile(operator_profile, tmp_path):
    template, profile, _ = operator_profile
    profile["stages"]["evaluation"]["argv_prefix"] += ["{task_directory}"]
    template.write_text(json.dumps(profile))
    output = tmp_path / "runtime.json"
    with pytest.raises(HubError, match="training-only"):
        pinning.pin(template, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".profile-check-*"))


@pytest.mark.parametrize(
    "roles",
    [
        ("training",),
        ("audit", "evaluation"),
        ("audit", "evaluation", "readback"),
        ("training", "audit", "evaluation", "readback"),
    ],
)
def test_public_pin_command_accepts_complete_selected_workflows(operator_profile, tmp_path, roles):
    template, profile, _ = operator_profile
    profile["stages"]["readback"] = dict(profile["stages"]["evaluation"])
    profile["stages"] = {role: profile["stages"][role] for role in roles}
    template.write_text(json.dumps(profile))
    output = tmp_path / "runtime.json"
    subprocess.run(
        [sys.executable, str(SPEC.origin), "--template", str(template), "--output", str(output)],
        check=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    actual = json.loads(output.read_text())
    assert actual["stages"] == profile["stages"]
    if "training" in roles:
        assert _profile(output, readback=False, training=True)[0] == actual
    if "evaluation" in roles:
        assert _profile(output, readback="readback" in roles)[0] == actual


@pytest.mark.parametrize(
    "roles",
    [(), ("evaluation",), ("audit",), ("readback",),
     ("evaluation", "readback"), ("audit", "readback"),
     ("training", "evaluation"), ("training", "audit"), ("training", "readback"),
     ("training", "evaluation", "readback"), ("training", "audit", "readback"),
     ("training", "unknown"), ("audit", "evaluation", "unknown")],
)
def test_incomplete_or_unknown_workflow_never_publishes(operator_profile, tmp_path, roles):
    template, profile, _ = operator_profile
    stage = dict(profile["stages"]["evaluation"])
    profile["stages"] = {role: profile["stages"].get(role, stage) for role in roles}
    template.write_text(json.dumps(profile))
    output = tmp_path / "runtime.json"
    with pytest.raises(HubError, match="Unknown fields:.*missing fields:"):
        pinning.pin(template, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".profile-check-*"))


@pytest.mark.parametrize("stages", [None, [], ["training"], [{}], "training", "missing"])
def test_malformed_stage_mapping_retains_actionable_error(operator_profile, tmp_path, stages):
    template, profile, _ = operator_profile
    if stages == "missing":
        del profile["stages"]
    else:
        profile["stages"] = stages
    template.write_text(json.dumps(profile))
    output = tmp_path / "runtime.json"
    with pytest.raises(HubError, match="Expected a mapping"):
        pinning.pin(template, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".profile-check-*"))


def test_existing_or_symlink_output_is_preserved(operator_profile, tmp_path):
    template, _, _ = operator_profile
    for name in ("regular.json", "dangling.json"):
        output = tmp_path / name
        if name == "regular.json":
            output.write_text("retained profile")
        else:
            output.symlink_to("missing.json")
        with pytest.raises(FileExistsError, match="fresh"):
            pinning.pin(template, output)
    assert (tmp_path / "regular.json").read_text() == "retained profile"
    assert (tmp_path / "dangling.json").is_symlink()


def test_profile_output_inside_source_is_rejected_before_inventory(operator_profile):
    template, _, source = operator_profile
    with pytest.raises(ValueError, match="outside every inventoried source root"):
        pinning.pin(template, source / "runtime.json")
    assert not (source / "runtime.json").exists()


@pytest.mark.parametrize("field", ["work_root", "storage_root"])
def test_execution_output_inside_source_is_rejected(operator_profile, tmp_path, field):
    template, profile, source = operator_profile
    profile["site"][field] = str(source / "outputs")
    template.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="execution work/storage roots outside"):
        pinning.pin(template, tmp_path / "runtime.json")
    assert not (tmp_path / "runtime.json").exists()


def test_bound_example_reaches_real_adapter_preflight_for_every_task(tmp_path):
    text = (ROOT / "integrations/prime-rl/runtime.profile.example.json").read_text()
    text = text.replace("/absolute/shared", str(tmp_path))
    text = text.replace("/usr/bin/python3.12", str(Path(sys.executable).resolve()))
    text = text.replace("REPLACE_WITH_OBSERVED_CONTAINER_PYTHON_SHA256", "a" * 64)
    text = text.replace("REPLACE_WITH_OBSERVED_WORKER_APPTAINER_SHA256", "b" * 64)
    profile = json.loads(text)
    deployment = tomllib.loads(
        (
            ROOT
            / "models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval/deployment.three-node.toml"
        ).read_text()
    )
    resources = profile["stages"]["training"]["resources"]
    assert resources["nodes"] == deployment["num_train_nodes"] + deployment["num_infer_nodes"]
    assert resources["gpus"] == deployment["gpus_per_node"]
    for name in profile["source_roots"]:
        directory = Path(name)
        directory.mkdir(parents=True)
        (directory / "fixture.txt").write_text("synthetic source")
    adapter = tmp_path / "hub/src/prelude_hub/prime_rl_postrun_runtime.py"
    adapter.parent.mkdir(parents=True)
    adapter.write_bytes((ROOT / "src/prelude_hub/prime_rl_postrun_runtime.py").read_bytes())
    for name in profile["pinned_files"]:
        if name != str(Path(sys.executable).resolve()):
            path = Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"inert fixture, not a container or resource")
    template = tmp_path / "edited.json"
    template.write_text(json.dumps(profile))
    output = tmp_path / "runtime.json"
    pinning.pin(template, output)
    pinned = json.loads(output.read_text())
    manifest = {"pins": pinned["pinned_files"], "source_roots": pinned["source_roots"]}
    for role, stage in pinned["stages"].items():
        prefix = stage["argv_prefix"]
        binding = deferred_binding(prefix, role)
        environments = preflight_prefix(
            prefix[prefix.index("--") + 1 :],
            role,
            binding["interpreter"],
            manifest,
            tmp_path / "work/PREP/execution" / role,
            stage["resources"],
            worker_launcher=binding["worker_launcher"],
        )
        assert len(environments) == stage["resources"]["nodes"]
        assert len({record["TRITON_CACHE_DIR"] for record in environments}) == len(environments)


def test_documented_capture_uses_profile_container_and_assigned_visibility(tmp_path, monkeypatch):
    profile = ROOT / "integrations/prime-rl/runtime.profile.example.json"
    document = (ROOT / "integrations/prime-rl/OPERATOR_BF16.md").read_text()
    code = document.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    capture = tmp_path / "capture"
    monkeypatch.setattr(
        sys,
        "argv",
        ["-", str(profile), str(capture), "/immutable/hub", "sampler", "a" * 64, "b" * 64],
    )
    for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("UNRELATED_SECRET", "synthetic-do-not-forward")
    launched = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: launched.append((argv, kwargs)))
    exec(compile(code, "documented-capture", "exec"), {})
    argv, options = launched[0]
    inner = json.loads(profile.read_text())["stages"]["training"]["argv_prefix"]
    expected = [
        value.replace("{stage_directory}", str(capture)).replace("{task_directory}", str(capture))
        for value in inner[inner.index("--") + 1 :]
    ]
    assert argv[: len(expected)] == expected
    assert argv[len(expected) :] == [
        "/immutable/hub/integrations/prime-rl/capture_native_bf16.py",
        "--role",
        "sampler",
        "--provider-sha256",
        "a" * 64,
        "--interface-sha256",
        "b" * 64,
        "--output",
        str(capture / "role.json"),
    ]
    assert options["check"] is True
    assert options["env"]["APPTAINERENV_ROCR_VISIBLE_DEVICES"] == "2,3"
    assert "UNRELATED_SECRET" not in options["env"]
    assert all((capture / "runtime" / name).is_dir() for name in ("home", "tmp", "cache"))


def test_pin_recovery_and_training_without_postrun_stages(operator_profile, tmp_path):
    template, profile, _ = operator_profile
    profile['stages'] = {'training': profile['stages']['training'], 'recovery': profile['stages']['audit']}
    template.write_text(json.dumps(profile))
    output = tmp_path / 'recovery-profile.json'
    pinning.pin(template, output)
    assert _profile(output, readback=False, recovery=True)[3] == {'recovery', 'training'}
    del profile['stages']['training']
    template.write_text(json.dumps(profile))
    with pytest.raises(HubError, match='missing fields'):
        pinning.pin(template, tmp_path / 'refused.json')


def test_profile_pinning_script_main_retains_selected_recovery_workflow(operator_profile, tmp_path, monkeypatch):
    import runpy
    template, profile, _ = operator_profile
    profile['stages'] = {'training': profile['stages']['training'], 'recovery': profile['stages']['audit']}
    template.write_text(json.dumps(profile))
    output = tmp_path / 'script-profile.json'
    monkeypatch.setattr(sys, 'argv', [str(SPEC.origin), '--template', str(template), '--output', str(output)])
    runpy.run_path(str(SPEC.origin), run_name='__main__')
    assert _profile(output, readback=False, recovery=True)[3] == {'recovery', 'training'}
