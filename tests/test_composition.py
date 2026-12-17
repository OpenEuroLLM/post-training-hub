"""An ordinary CLI author can select and update replaceable framework bridges."""
from copy import deepcopy
import json
import sys

import pytest
import yaml

from prelude_hub.cli import main
from prelude_hub.composition import SCHEMA, load_adapters
from prelude_hub.errors import HubError


def call(capsys, workspace, *args, code=0):
    assert main([*map(str, args), "--workspace", str(workspace), "--json"]) == code
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is (code == 0)
    return result.get("result", result.get("error"))


def test_user_authors_adapter_file_freezes_runs_retries_and_detects_wrapper_drift(tmp_path, capsys):
    workspace = tmp_path / "campaign"
    created = call(capsys, workspace, "init", workspace)
    assert call(capsys, workspace, "inspect", "--schema", "adapters") == SCHEMA
    path = workspace / "adapters.yaml"
    path.write_text(yaml.safe_dump(SCHEMA))
    frozen = call(capsys, workspace, "--adapters", path, "freeze", created["experiment"])
    baseline = call(capsys, workspace, "run", frozen["locks"]["baseline"], "--adapters", path)
    treatment = call(capsys, workspace, "run", frozen["locks"]["treatment"], "--adapters", path, "--site", "slurm-shim")
    assert call(capsys, workspace, "compare", baseline["evaluation"], treatment["evaluation"])["eligible"]
    assert call(capsys, workspace, "retry", baseline["run"], "--adapters", path)["run"] != baseline["run"]
    assert call(capsys, workspace, "run", frozen["locks"]["baseline"], code=2)["code"] == "ADAPTER_DRIFT"
    wrapper = workspace / "bridge.py"
    wrapper.write_text("from prelude_hub.worker import main\nraise SystemExit(main())\n")
    local = deepcopy(SCHEMA)
    local["training"]["command"] = ["python3", "bridge.py", "train"]
    path.write_text(yaml.safe_dump(local))
    frozen = call(capsys, workspace, "freeze", created["experiment"], "--adapters", path)
    assert call(capsys, workspace, "run", frozen["locks"]["baseline"], "--adapters", path)["state"] == "succeeded"
    wrapper.write_text(wrapper.read_text() + "# an implementation revision\n")
    assert call(capsys, workspace, "run", frozen["locks"]["baseline"], "--adapters", path, code=2)["code"] == "ADAPTER_DRIFT"


@pytest.mark.parametrize("mutation,code", [
    ({"schema_version": True}, "SCHEMA_VERSION"), ({"schema_version": 2}, "SCHEMA_VERSION"),
    ({"schema_version": 1}, "ADAPTER_CONFIG"), ({**SCHEMA,"unknown":1}, "INVALID_FIELDS"),
    ({"schema_version":1,"training":{}}, "INVALID_FIELDS"),
    ({"schema_version":1,"training":{**SCHEMA["training"],"implementation":"unversioned"}}, "ADAPTER_CONFIG"),
    ({"schema_version":1,"training":{**SCHEMA["training"],"simulation":"true"}}, "ADAPTER_CONFIG"),
    ({"schema_version":1,"training":{**SCHEMA["training"],"command":[]}}, "ADAPTER_CONFIG"),
    ({"schema_version":1,"training":{**SCHEMA["training"],"command":["python",None]}}, "ADAPTER_CONFIG"),
    ({"schema_version":1,"training":{**SCHEMA["training"],"command":["python","\x00"]}}, "ADAPTER_CONFIG"),
    ({"schema_version":1,"training":{**SCHEMA["training"],"command":["./missing"]}}, "ADAPTER_PATH"),
    ({"schema_version":1,"training":{**SCHEMA["training"],"command":["python","missing.py"]}}, "ADAPTER_PATH"),
])
def test_malformed_composition_is_rejected_before_launch(tmp_path, mutation, code):
    path=tmp_path/"adapters.yaml"
    path.write_text(yaml.safe_dump(mutation))
    with pytest.raises(HubError,match=code):
        load_adapters(path)


def test_real_command_descriptor_loads_without_execution(tmp_path):
    path = tmp_path / "adapters.yaml"
    spec = {"schema_version": 1, "training": {**SCHEMA["training"], "simulation": False}}
    path.write_text(yaml.safe_dump(spec))
    adapters = load_adapters(path)
    assert adapters["trainer"].descriptor()["simulation"] is False
    assert adapters["evaluator"].descriptor()["simulation"] is True


def test_paths_are_relative_to_config_and_python_uses_installed_environment(tmp_path):
    config_dir=tmp_path/"configs"
    config_dir.mkdir()
    script=config_dir/"bridge.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    path=config_dir/"adapters.yaml"
    for command in (["./bridge.sh"], [str(script)], ["python","bridge.sh"]):
        path.write_text(yaml.safe_dump({"schema_version":1,"training":{**SCHEMA["training"],"command":command}}))
        adapters=load_adapters(path)
        assert adapters["trainer"].argv[-1] == str(script)
        assert adapters["evaluator"].adapter_id == "prelude-shim-evaluation@1"
    assert adapters["trainer"].argv[0] == sys.executable
    path.write_text(yaml.safe_dump({"schema_version":1,"evaluation":SCHEMA["evaluation"]}))
    assert load_adapters(path)["trainer"].descriptor()["implementation"] == "prelude-shim-trainer@1"


def test_global_adapter_flag_errors_are_actionable(tmp_path,capsys):
    for args in (("status","--adapters"),("init",tmp_path,"--adapters","missing.yaml"),("demo","--adapters","missing.yaml")):
        error=call(capsys,tmp_path,*args,code=2)
        assert error["code"] in {"USAGE","ADAPTER_CONFIG"}
