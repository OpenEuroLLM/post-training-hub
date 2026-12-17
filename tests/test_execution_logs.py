"""Real subprocess log ownership with fake scheduler placement/accounting."""

from copy import deepcopy
from dataclasses import replace
import json
import os
import subprocess
import signal
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec, LocalBackend, SlurmAllocationBackend
from prelude_hub.execution_logs import fresh_directory, log_paths, owned_path, retain_logs
from test_execution_gpu_slurm import cluster as cluster, facts, job


@pytest.fixture
def logged(cluster):
    path = cluster.site.work_root / "bin/srun"
    source = path.read_text()
    helper = """
def logfile(channel, environment):
    prefix = '--output=' if channel == 'stdout' else '--error='
    pattern = next(arg[len(prefix):] for arg in sys.argv if arg.startswith(prefix))
    return open(pattern.replace('%N', environment['SLURMD_NODENAME']).replace('%t', environment.get('SLURM_PROCID','0')), 'w')
"""
    source = source.replace("if nodes > 1:", helper + "\nif nodes > 1:")
    source = source.replace(
        "workers.append(subprocess.Popen(['/bin/bash', sys.argv[-1]], env=worker_env))",
        "workers.append(subprocess.Popen(['/bin/bash', sys.argv[-1]], env=worker_env, stdout=logfile('stdout',worker_env), stderr=logfile('stderr',worker_env)))",
    )
    source = source.replace(
        "os.execve('/bin/bash', ['/bin/bash', sys.argv[-1]], env)",
        "print('scheduler message', flush=True)\nfor channel,fd in [('stdout',1),('stderr',2)]:\n    stream=logfile(channel,env);os.dup2(stream.fileno(),fd);stream.close()\nos.execve('/bin/bash', ['/bin/bash', sys.argv[-1]], env)",
    )
    path.write_text(source)
    (cluster.site.work_root / "scontrol.out").write_text(facts(Restarts="0"))
    return cluster


def terminal_control(monkeypatch, backend, *, nodes=1):
    original = backend._control

    def control(argv):
        if argv[0] == "sacct":
            return SimpleNamespace(
                returncode=0,
                stdout=f"42.3|COMPLETED|0:0|2026-12-17T16:00:00|nodes|{nodes}|{nodes}\n",
                stderr="",
            )
        if argv[1:3] == ["show", "hostnames"]:
            return SimpleNamespace(
                returncode=0, stdout="nodeA\n" + ("nodeB\n" if nodes == 2 else ""), stderr=""
            )
        if argv[1:] == ["show", "config"]:
            return SimpleNamespace(
                returncode=0, stdout="ProctrackType = proctrack/cgroup\n", stderr=""
            )
        return original(argv)

    monkeypatch.setattr(backend, "_control", control)


def test_live_logs_and_reconnected_observation(logged, monkeypatch):
    root = logged.site.work_root
    identity = logged.submit(
        job(
            logged,
            "import time,sys;from pathlib import Path;print('live output',flush=True);print('live error',file=sys.stderr,flush=True);p=Path('release');exec('while not p.exists(): time.sleep(.01)')",
            log_directory=root / "logs",
        )
    )
    try:
        submission = logged.submission(identity)
        assert submission == json.loads((root / (identity + ".submission.json")).read_text())
        submission["logs"]["directory"] = "changed"
        assert logged.submission(identity)["logs"]["directory"] == str(root / "logs")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            file = root / "logs/stdout-nodeA-0.log"
            if file.exists() and "live output" in file.read_text():
                break
            time.sleep(0.01)
        assert file.read_text() == "live output\n" and logged.status(identity) == "running"
    finally:
        (root / "release").touch()
    receipt = logged.wait(identity)
    assert receipt["stdout"] == "scheduler message\n" and receipt["logs"]["finalized"] is False
    assert not (root / "logs.json").exists()
    # New controller instance has no process state and must not launch anything.
    other = SlurmAllocationBackend(logged.site, "42")
    terminal_control(monkeypatch, other)
    terminal = other.terminal_from_receipt(receipt, root / "observation")
    assert terminal["state"] == "COMPLETED"
    logs = json.loads((root / "observation/logs.json").read_text())
    assert logs["complete"] and logs["finalized"] and not logs["missing"]
    assert logs["files"]["stdout-nodeA-0.log"]["tail"] == "live output\n"
    assert logs["files"]["stderr-nodeA-0.log"]["bytes"] == 11
    assert other._processes == {} and receipt["logs"]["finalized"] is False


def test_multinode_log_names_are_unique_and_tails_bounded(logged, monkeypatch):
    root = logged.site.work_root
    logged.site = replace(logged.site, resources={**logged.site.resources, "nodes": 2})
    (root / "scontrol.out").write_text(
        facts(
            Restarts="0",
            NumNodes="2",
            NodeList="node[A-B]",
            NumCPUs="228",
            AllocTRES="cpu=228,mem=400G,node=2,gres/gpu=16",
        )
    )
    identity = logged.submit(
        job(
            logged,
            "import os,sys;print('x'*10000+os.environ['SLURM_NODEID']);print('y'*10000,file=sys.stderr)",
            log_directory=root / "logs",
        )
    )
    receipt = logged.wait(identity)
    terminal_control(monkeypatch, logged, nodes=2)
    logged.terminal_step(identity)
    files = list(root.glob("*.terminal-*/logs.json"))
    result = json.loads(files[0].read_text())
    assert len(result["files"]) == 4 and result["complete"]
    assert all(len(f["tail"]) == 8192 for f in result["files"].values())
    assert receipt["logs"]["finalized"] is False


@pytest.mark.parametrize(
    "case", ["existing", "symlink", "ancestor", "outside", "root", "missing_parent", "percent"]
)
def test_log_directory_refuses_unsafe_destinations(cluster, tmp_path, case):
    path = tmp_path / "logs"
    if case == "existing":
        path.mkdir()
    elif case == "symlink":
        path.symlink_to(tmp_path / "target")
    elif case == "ancestor":
        (tmp_path / "target").mkdir()
        (tmp_path / "link").symlink_to(tmp_path / "target", target_is_directory=True)
        path = tmp_path / "link/logs"
    elif case == "outside":
        path = tmp_path.parent / "outside"
    elif case == "root":
        path = tmp_path
    elif case == "missing_parent":
        path = tmp_path / "absent/logs"
    elif case == "percent":
        path = tmp_path / "logs-%j"
    with pytest.raises(HubError):
        cluster.submit(job(cluster, log_directory=path))
    assert not cluster._processes


def test_local_log_option_fails_clearly(tmp_path):
    with pytest.raises(HubError, match="allocation-bound"):
        LocalBackend().submit(
            JobSpec((sys.executable, "-c", "pass"), tmp_path, log_directory=tmp_path / "logs")
        )


def test_fresh_directory_collision_and_invalid_type(tmp_path, monkeypatch):
    with pytest.raises(HubError):
        owned_path(tmp_path, None)
    monkeypatch.setattr(Path, "mkdir", lambda *a, **k: (_ for _ in ()).throw(FileExistsError()))
    with pytest.raises(HubError, match="reserve"):
        fresh_directory(tmp_path, tmp_path / "fresh")


def test_log_inventory_rejects_extras_and_reports_missing(tmp_path):
    directory = fresh_directory(tmp_path, tmp_path / "logs")
    metadata = log_paths(directory)
    result = retain_logs(tmp_path, metadata, {"node_list": "nodeA"})
    assert not result["complete"] and len(result["missing"]) == 2
    (directory / "unexpected").touch()
    with pytest.raises(HubError, match="Unlisted"):
        retain_logs(tmp_path, metadata, {"node_list": "nodeA"})
    with pytest.raises(HubError, match="Invalid"):
        retain_logs(tmp_path, {}, {})
    with pytest.raises(HubError, match="differ"):
        retain_logs(tmp_path, {**metadata, "finalized": True}, {})


def test_log_inventory_refuses_nonregular_and_changed_files(tmp_path, monkeypatch):
    directory = fresh_directory(tmp_path, tmp_path / "logs")
    metadata = log_paths(directory)
    path = directory / "stdout-nodeA-0.log"
    path.mkdir()
    with pytest.raises(HubError, match="regular"):
        retain_logs(tmp_path, metadata, {"node_list": "nodeA"})
    path.rmdir()
    path.write_bytes(b"original")
    original = os.read

    def changing(fd, size):
        data = original(fd, size)
        if data:
            path.write_bytes(b"changed!")
        return data

    monkeypatch.setattr(os, "read", changing)
    with pytest.raises(HubError, match="changed"):
        retain_logs(tmp_path, metadata, {"node_list": "nodeA"})


@pytest.mark.parametrize(
    "change",
    [
        None,
        {},
        {"kind": "slurm_submission"},
        {"site_id": "wrong"},
        {"exit_code": None},
        {"state": "running"},
        {"state": []},
        {"scheduler": {}},
        {"resources": None},
    ],
)
def test_reconnected_observation_requires_intact_wait_receipt(logged, tmp_path, change):
    receipt = logged.run(job(logged, log_directory=tmp_path / "logs"))
    candidate = change if change is None or change == {} else {**receipt, **change}
    with pytest.raises(HubError):
        logged.terminal_from_receipt(candidate, tmp_path / "terminal")
    assert not (tmp_path / "terminal").exists()


def test_reconnected_receipt_corruption_and_log_error(logged, tmp_path, monkeypatch):
    receipt = logged.run(job(logged, log_directory=tmp_path / "logs"))
    bad = deepcopy(receipt)
    del bad["resources"]["cpus"]
    with pytest.raises(HubError, match="Malformed"):
        logged.terminal_from_receipt(bad, tmp_path / "bad")
    terminal_control(monkeypatch, logged)
    path = tmp_path / "logs/stdout-nodeA-0.log"
    path.unlink()
    path.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(HubError, match="finalize"):
        logged.terminal_from_receipt(receipt, tmp_path / "error")
    assert (tmp_path / "error/terminal.json").is_file() and not (
        tmp_path / "error/logs.json"
    ).exists()


@pytest.mark.parametrize("case", ["missing", "type", "element", "metadata", "pattern", "mismatch", "duplicate"])
def test_reconnected_logs_require_matching_submitted_arguments(logged, tmp_path, case):
    receipt = logged.run(job(logged, log_directory=tmp_path / "logs"))
    if case == "missing":
        del receipt["executed_argv"]
    elif case == "type":
        receipt["executed_argv"] = "srun"
    elif case == "element":
        receipt["executed_argv"].append(None)
    elif case == "metadata":
        receipt["logs"] = []
    elif case == "pattern":
        receipt["logs"]["stdout_pattern"] = None
    elif case == "mismatch":
        receipt["logs"]["stdout_pattern"] += ".wrong"
    else:
        receipt["executed_argv"].append("--output=elsewhere")
    with pytest.raises(HubError, match="Slurm arguments"):
        logged.terminal_from_receipt(receipt, tmp_path / "terminal")
    assert not (tmp_path / "terminal").exists()


def test_worker_logs_survive_controller_death(logged, tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import time\nfrom pathlib import Path\nprint('before controller loss',flush=True)\ndeadline=time.monotonic()+5\nwhile not Path('release').exists() and time.monotonic()<deadline: time.sleep(.01)\nprint('after controller loss',flush=True)\n"
    )
    site = {
        "schema_version": 1,
        "name": "slurm-test",
        "scheduler": "slurm",
        "work_root": str(tmp_path),
        "storage_root": str(tmp_path),
        "resources": {"cpus": 2, "gpus": 1, "memory_mb": 100},
        "partition": "gpu",
        "account": "project",
        "qos": "normal",
    }
    script = tmp_path / "controller.py"
    script.write_text(
        "from pathlib import Path\nimport os,sys,time\nfrom prelude_hub.execution import Site,JobSpec,SlurmAllocationBackend\n"
        + "backend=SlurmAllocationBackend(Site.from_dict("
        + repr(site)
        + "),'42',controller_environment={'PATH':"
        + repr(str(tmp_path / "bin") + os.pathsep + os.defpath)
        + "})\n"
        + "identity=backend.submit(JobSpec((sys.executable,"
        + repr(str(worker))
        + "),Path("
        + repr(str(tmp_path))
        + "),log_directory=Path("
        + repr(str(tmp_path / "logs"))
        + ")))\n"
        + "Path("
        + repr(str(tmp_path / "child.pid"))
        + ").write_text(str(backend._get(identity).process.pid))\ntime.sleep(60)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    controller = subprocess.Popen([sys.executable, str(script)], env=env, start_new_session=True)
    path = tmp_path / "logs/stdout-nodeA-0.log"
    child = None
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if (
                path.exists()
                and "before controller loss" in path.read_text()
                and (tmp_path / "child.pid").exists()
            ):
                break
            time.sleep(0.01)
        child = int((tmp_path / "child.pid").read_text())
        assert "before controller loss" in path.read_text()
        controller.kill()
        controller.wait(timeout=5)
        (tmp_path / "release").touch()
        while time.monotonic() < deadline and "after controller loss" not in path.read_text():
            time.sleep(0.01)
        assert path.read_text() == "before controller loss\nafter controller loss\n"
        assert len(list(tmp_path.glob("*.submission.json"))) == 1
    finally:
        (tmp_path / "release").touch()
        if controller.poll() is None:
            controller.kill()
        controller.wait(timeout=5)
        if child is not None:
            try:
                os.killpg(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
