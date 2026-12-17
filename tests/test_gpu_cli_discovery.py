"""A CPU controller can discover GPU setup without accidentally launching it."""
from dataclasses import replace
import json
import os
import sys

import pytest
import yaml

from prelude_hub.cli import SCHEMAS, main, parser
from prelude_hub.composition import SCHEMA, load_adapters
from prelude_hub.execution import JobSpec, LocalBackend, Site
from prelude_hub.gpu_training import runtime_identity
from prelude_hub.registration import registered_payload


@pytest.mark.parametrize("executable", ["python", "python3"])
def test_real_python_resolves_in_worker_environment_and_shims_keep_controller(tmp_path, executable):
    worker = tmp_path / executable
    worker.write_text("#!/bin/sh\nprintf 'worker-site-python\\n'\n")
    worker.chmod(0o755)
    path = tmp_path / "adapters.yaml"
    for simulation in (False, True):
        path.write_text(yaml.safe_dump({"schema_version": 1, "training": {
            **SCHEMA["training"], "simulation": simulation, "command": [executable, "-c", "print('controller-python')"]}}))
        trainer = load_adapters(path)["trainer"]
        assert trainer.argv[0] == (sys.executable if simulation else executable)
        site = replace(Site.local(tmp_path), environment={"PATH": f"{tmp_path}:{os.defpath}"})
        result = LocalBackend(site).run(JobSpec(trainer.argv, tmp_path, simulation=simulation))
        assert result["stdout"] == ("controller-python\n" if simulation else "worker-site-python\n")


@pytest.mark.parametrize("command", [[], ["run"], ["retry"], ["evaluate"]])
def test_help_exposes_allocation_and_adapter_binding(command, capsys):
    with pytest.raises(SystemExit) as ended:
        parser().parse_args([*command, "--help"])
    assert ended.value.code == 0
    help_text = capsys.readouterr().out
    assert "--allocation JOB_ID" in help_text
    assert "--adapters FILE" in help_text


def test_gpu_schema_examples_use_existing_valid_configuration_contracts(tmp_path, capsys):
    for name in ("gpu-runtime", "gpu-adapters", "gpu-model", "slurm-site"):
        assert main(["inspect", "--schema", name, "--workspace", str(tmp_path), "--json"]) == 0
        example = json.loads(capsys.readouterr().out)["result"]
        assert example == SCHEMAS[name]
    assert runtime_identity(SCHEMAS["gpu-runtime"]) == SCHEMAS["gpu-runtime"]
    assert registered_payload("model", SCHEMAS["gpu-model"])["gpu_runtime"] == SCHEMAS["gpu-runtime"]
    site = Site.from_dict(SCHEMAS["slurm-site"])
    assert site.scheduler == "slurm" and site.resources["gpus"] == 1
    assert site.container_options == ("--rocm",)


def test_doctor_explicitly_limits_real_adapter_configuration_to_cpu_checks(tmp_path, capsys):
    wrapper = tmp_path / "must-not-run.py"
    marker = tmp_path / "real-worker-launched"
    wrapper.write_text(f"from pathlib import Path; Path({str(marker)!r}).write_text('bad')\n")
    path = tmp_path / "adapters.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "training": {
        **SCHEMA["training"], "simulation": False, "command": ["python3", str(wrapper)]}}))
    workspace = tmp_path / "workspace"
    argv = ["doctor", "--workspace", str(workspace), "--adapters", str(path)]
    assert main([*argv, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["ready"] and result["cpu_mask_check"]
    assert result["configured_adapters_probed"] is False
    assert result["qualification"] == "CPU reference only"
    assert not marker.exists()
    assert main(argv) == 0
    output = capsys.readouterr().out
    assert "configured real adapters were not exercised" in output
    assert "GPU_WORKFLOW.md" in output
    assert not marker.exists()
