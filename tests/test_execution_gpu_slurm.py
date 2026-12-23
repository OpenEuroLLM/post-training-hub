"""Offline contract tests; fake Slurm commands never qualify a real scheduler."""
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import (
    JobSpec, LocalBackend, Site, SlurmAllocationBackend, _slurm_allocation,
    render_slurm, render_slurm_step,
)
from prelude_hub.execution_evidence import observed_slurm_allocation, validate_allocation
from prelude_hub.identity import bytes_digest


def facts(**changes):
    values = dict(JobId="42", UserId=f"owner({os.getuid()})", JobState="RUNNING", NumNodes="1",
                  NodeList="nodeA", NumCPUs="114", AllocTRES="cpu=114,mem=2768928M,node=1,gres/gpu=8",
                  Partition="gpu", Account="project", QOS="normal")
    values.update(changes)
    return " ".join(f"{key}={value}" for key, value in values.items()) + "\n"


def site_config(path, **changes):
    return dict(schema_version=1, name="slurm-test", scheduler="slurm", work_root=str(path), storage_root=str(path),
                resources={"cpus": 2, "gpus": 1, "memory_mb": 100}, partition="gpu", account="project", qos="normal", **changes)


@pytest.fixture
def cluster(tmp_path):
    """Execute the generated step under fake scheduler metadata, using real local processes."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (tmp_path / "scontrol.out").write_text(facts())
    (tmp_path / "mode.json").write_text("{}")
    stub = f'''#!{sys.executable}
import json, os, pathlib, subprocess, sys
root = pathlib.Path({str(tmp_path)!r})
name = pathlib.Path(sys.argv[0]).name
with (root / 'calls.jsonl').open('a') as stream:
    stream.write(json.dumps([name, *sys.argv[1:]]) + '\\n')
mode = json.loads((root / 'mode.json').read_text())
if name == 'scontrol' and sys.argv[1:3] == ['show', 'hostnames']:
    print('\\n'.join(mode.get('hostnames', ['nodeA', 'nodeB'])))
    sys.exit(mode.get('hosts_exit', 0))
if name == 'scontrol':
    print((root / 'scontrol.out').read_text(), end='')
    sys.exit(mode.get('control_exit', 0))
if name == 'scancel':
    sys.exit(mode.get('cancel_exit', 0))
if mode.get('skip_worker'):
    sys.exit(0)
cpus = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--cpus-per-task='))
gpus = int(next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith(('--gpus=', '--gpus-per-node='))))
env = dict(os.environ, SLURM_JOB_ID='42', SLURM_STEP_ID='3', SLURMD_NODENAME='nodeA',
           SLURM_CPUS_PER_TASK=cpus, SLURM_STEP_GPUS=','.join(map(str, range(gpus))),
           ROCR_VISIBLE_DEVICES=','.join(map(str, range(gpus))))
env.update(mode.get('environment', {{}}))
nodes = int(next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--nodes=')))
if nodes > 1:
    workers = []
    for index in range(nodes):
        worker_env = dict(env, SLURMD_NODENAME='node'+chr(65+index), SLURM_NODEID=str(index),
                          SLURM_STEP_NUM_NODES=str(nodes), SLURM_STEP_NUM_TASKS=str(nodes), SLURM_PROCID=str(index), SLURM_LOCALID='0',
                          SLURM_STEP_NODELIST='nodeA,nodeB')
        worker_env.update(mode.get('node_environments', {{}}).get(str(index), {{}}))
        workers.append(subprocess.Popen(['/bin/bash', sys.argv[-1]], env=worker_env))
    codes = [worker.wait() for worker in workers]
    sys.exit(next((code for code in codes if code), 0))
os.execve('/bin/bash', ['/bin/bash', sys.argv[-1]], env)
'''
    for name in ("srun", "scontrol", "scancel"):
        executable = bindir / name
        executable.write_text(stub)
        executable.chmod(0o755)
    site = Site.from_dict(site_config(tmp_path))
    backend = SlurmAllocationBackend(site, "42", controller_environment={"PATH": f"{bindir}:{os.defpath}"})
    return backend


def job(cluster, code="print('worker')", **kwargs):
    return JobSpec((sys.executable, "-c", code), cluster.site.work_root, **kwargs)


def mode(cluster, **values):
    (cluster.site.work_root / "mode.json").write_text(json.dumps(values))


def calls(cluster):
    return [json.loads(line) for line in (cluster.site.work_root / "calls.jsonl").read_text().splitlines()]


def test_actual_process_boundary_and_independent_simulation(cluster, monkeypatch):
    monkeypatch.setenv("PRIVATE_USER_SECRET", "never inherit")
    code = "import os; from pathlib import Path; assert 'PRIVATE_USER_SECRET' not in os.environ; assert os.environ['ROCR_VISIBLE_DEVICES']=='0'; assert os.environ['SLURM_JOB_ID']=='42'; Path('result').write_text('ok'); print('gpu worker boundary')"
    identity = cluster.submit(job(cluster, code, simulation=True, expected_outputs=("result",)))
    result = cluster.wait(identity)
    assert result["state"] == "completed", result
    assert result["backend"] == "slurm-allocation"
    assert result["simulation"] is True
    assert result["scheduler"]["simulation"] is False
    assert result["allocation"]["simulation"] is False
    assert result["allocation"]["basis"] == "observed_slurm_step"
    assert result["scheduler"]["step"]["gpu_ids"] == ["0"]
    assert result["scheduler"]["allocation"]["resources"]["cpus"] == 114
    assert result["allocation"]["allocated"] == [
        {"unit": "logical_cpu", "quantity": 2, "hardware_model": None},
        {"unit": "accelerator_device", "quantity": 1, "hardware_model": None},
    ]
    assert result["allocation"]["consumed"][0]["unit"] == "process_wall_seconds"
    assert result["stdout"] == "gpu worker boundary\n"
    assert result["argv"][0] == sys.executable
    assert result["executed_argv"][:3] == ["srun", "--jobid", "42"]
    assert "--gpus=1" in result["executed_argv"]
    assert "--cpus-per-task=2" in result["executed_argv"]
    assert validate_allocation(result["allocation"], result)["simulation"] is False
    assert cluster.wait(identity) is result
    assert cluster.cancel(identity) is False
    assert cluster.status(identity) == "completed"
    assert [call[0] for call in calls(cluster)] == ["scontrol", "srun"]
    assert SlurmAllocationBackend(cluster.site, "43").site.identity() == cluster.site.identity()
    with pytest.raises(HubError, match="unknown_job"):
        cluster.cancel("42")


@pytest.mark.parametrize("simulation", [False, True])
def test_worker_failures_keep_real_execution_and_science_flags(cluster, simulation):
    result = cluster.run(job(cluster, "raise SystemExit(7)", simulation=simulation))
    assert result["state"] == "failed"
    assert result["exit_code"] == 7
    assert result["simulation"] is simulation
    assert result["allocation"]["simulation"] is False
    assert all(call[0] != "scancel" for call in calls(cluster))
    result = cluster.run(job(cluster, expected_outputs=("absent",)))
    assert result["state"] == "invalid_output"


def test_actual_allocation_is_rechecked_before_every_step(cluster):
    cluster.run(job(cluster))
    (cluster.site.work_root / "scontrol.out").write_text(facts(JobState="COMPLETED"))
    with pytest.raises(HubError, match="running"):
        cluster.run(job(cluster))
    assert [call[0] for call in calls(cluster)] == ["scontrol", "srun", "scontrol"]


def test_native_launcher_receives_step_topology_without_nested_container(cluster):
    """Native launch.sh uses step topology to construct its own distributed launch."""
    mode(cluster, environment={"SLURM_STEP_NUM_NODES": "1", "SLURM_STEP_NUM_TASKS": "1", "SLURM_RESTART_COUNT": "2", "SLURM_HET_SIZE": "2", "SLURM_STEP_NODELIST": "nodeA",
                               "SLURM_NODEID": "0", "SLURM_NNODES": "99"})
    cluster.site = replace(cluster.site, resources={"cpus": 8, "gpus": 8, "memory_mb": 100})
    code = ("import os; assert os.environ['SLURM_STEP_NUM_NODES']=='1'; "
            "assert os.environ['SLURM_STEP_NODELIST']=='nodeA'; "
            "assert os.environ['SLURM_STEP_NUM_TASKS']=='1'; "
            "assert os.environ['SLURM_RESTART_COUNT']=='2'; "
            "assert os.environ['SLURM_HET_SIZE']=='2'; "
            "assert os.environ['SLURM_NODEID']=='0'; "
            "assert os.environ['ROCR_VISIBLE_DEVICES']=='0,1,2,3,4,5,6,7'; "
            "assert 'SLURM_NNODES' not in os.environ; print('native topology')")
    result = cluster.run(job(cluster, code))
    assert result["state"] == "completed", result
    assert result["stdout"] == "native topology\n"
    assert result["scheduler"]["step"]["gpu_ids"] == list(map(str, range(8)))
    script = next(cluster.site.work_root.glob("slurm-allocation-*.sh")).read_text()
    assert "singularity exec" not in script and "apptainer exec" not in script


@pytest.mark.parametrize("changes", [
    {"JobId": "43"}, {"UserId": "malformed"}, {"UserId": f"other({os.getuid()+1})"},
    {"JobState": "PENDING"}, {"NumNodes": "2"}, {"NodeList": "None"}, {"NodeList": ""},
    {"NumCPUs": "128"}, {"AllocTRES": "cpu=1,mem=1G,gres/gpu=8"},
    {"AllocTRES": "cpu=114,mem=1M,gres/gpu=8"}, {"AllocTRES": "cpu=114,mem=1G"},
    {"AllocTRES": "cpu=114,mem=1G,gres/gpu=?"}, {"AllocTRES": "cpu=?,mem=1G,gres/gpu=8"},
    {"AllocTRES": "cpu=114,mem=?,gres/gpu=8"}, {"AllocTRES": ""},
    {"Partition": "other"}, {"Account": "other"}, {"QOS": "other"},
])
def test_allocation_absence_mismatch_and_insufficient_resources_reject(cluster, changes):
    (cluster.site.work_root / "scontrol.out").write_text(facts(**changes))
    with pytest.raises(HubError):
        cluster.run(job(cluster))
    assert all(call[0] != "srun" for call in calls(cluster))


@pytest.mark.parametrize("comment", ["JobState=RUNNING", "NumCPUs=114", "JobId=42"])
def test_scheduler_comment_cannot_override_allocation_facts(cluster, comment):
    (cluster.site.work_root / "scontrol.out").write_text(facts(JobState="PENDING", Comment=f"diagnostic {comment}"))
    with pytest.raises(HubError, match="ambiguous repeated fields"):
        cluster.run(job(cluster))
    assert [call[0] for call in calls(cluster)] == ["scontrol"]


@pytest.mark.parametrize("memory,expected", [("102400K", 100), ("100", 100), ("1.5G", 1536), ("1T", 1048576)])
def test_slurm_units_and_typed_gpu_resources(cluster, memory, expected):
    output = facts(AllocTRES=f"cpu=114,mem={memory},gres/gpu:mi325=8")
    observed = _slurm_allocation(output, "42", cluster.site, {"cpus": 1, "gpus": 1, "memory_mb": 100})
    assert observed["resources"] == {"cpus": 114, "gpus": 8, "memory_mb": expected}


def test_cpu_step_and_optional_placement(cluster):
    cluster.site = replace(cluster.site, resources={"cpus": 1, "gpus": 0, "memory_mb": 100}, partition=None, account=None, qos=None)
    (cluster.site.work_root / "scontrol.out").write_text(facts(AllocTRES="cpu=114,mem=1G", Partition="other"))
    result = cluster.run(job(cluster))
    assert result["state"] == "completed"
    assert result["scheduler"]["step"]["gpu_ids"] == []


def test_preflight_and_launch_errors_are_explicit(cluster, monkeypatch):
    mode(cluster, control_exit=1)
    with pytest.raises(HubError, match="slurm_allocation"):
        cluster.run(job(cluster))
    mode(cluster)
    (cluster.site.work_root / "bin" / "srun").unlink()
    with pytest.raises(HubError, match="execution_start"):
        cluster.run(job(cluster))
    for error in (OSError("missing executable"), subprocess.TimeoutExpired("scontrol", 10)):
        def fail(*args, **kwargs):
            raise error
        with monkeypatch.context() as patch:
            patch.setattr("prelude_hub.execution.subprocess.run", fail)
            with pytest.raises(HubError, match="slurm_control"):
                cluster.run(job(cluster))


@pytest.mark.parametrize("allocation_id", [None, 42, "", "42.3", "42;scancel", "0", " 42"])
def test_explicit_allocation_binding_required(tmp_path, allocation_id):
    with pytest.raises(HubError, match="allocation ID"):
        SlurmAllocationBackend(Site.from_dict(site_config(tmp_path)), allocation_id)


def test_backend_site_and_environment_guards(tmp_path, cluster):
    with pytest.raises(HubError, match="scheduler"):
        SlurmAllocationBackend(Site.local(tmp_path), "42")
    with pytest.raises(HubError, match="controller environment"):
        SlurmAllocationBackend(cluster.site, "42", controller_environment={"BASH_ENV": "malicious"})
    with pytest.raises(HubError, match="Credentials"):
        SlurmAllocationBackend(cluster.site, "42", controller_environment={"API_TOKEN": "secret"})
    for name in ("SLURM_JOB_ID", "SLURMD_NODENAME", "ROCR_VISIBLE_DEVICES"):
        with pytest.raises(HubError, match="override scheduler"):
            cluster.run(job(cluster, env={name: "99"}))
    with pytest.raises(HubError, match="requires|require"):
        render_slurm_step(job(cluster), Site.local(tmp_path), "42", tmp_path / "capture")
    with pytest.raises(HubError, match="inside"):
        render_slurm_step(job(cluster), cluster.site, "42", tmp_path.parent / "capture")
    with pytest.raises(HubError, match="Real Slurm"):
        LocalBackend(cluster.site).run(job(cluster))
    site = replace(Site.local(tmp_path), environment={"TOKENIZERS_PARALLELISM": "false"})
    assert LocalBackend(site).run(JobSpec((sys.executable, "-c", "pass"), tmp_path))["state"] == "completed"


@pytest.mark.parametrize("environment", [
    {"SLURM_JOB_ID": "43"}, {"SLURM_STEP_ID": "extern"}, {"SLURMD_NODENAME": ""},
    {"SLURM_CPUS_PER_TASK": "4"}, {"SLURM_STEP_GPUS": ""}, {"SLURM_STEP_GPUS": "0,1"},
])
def test_worker_rejects_scheduler_mismatch_before_command(cluster, environment):
    mode(cluster, environment=environment)
    result = cluster.run(job(cluster, "from pathlib import Path; Path('must-not-run').write_text('bad')"))
    assert result["state"] == "failed"
    assert result["exit_code"] == 97
    assert result["scheduler"]["step"] is None
    assert result["allocation"]["allocated"] is None
    assert not (cluster.site.work_root / "must-not-run").exists()
    validate_allocation(result["allocation"], result)


def test_zero_exit_without_scheduler_evidence_is_not_success(cluster):
    mode(cluster, skip_worker=True)
    result = cluster.run(job(cluster))
    assert result["state"] == "invalid_scheduler_evidence"
    assert result["scheduler"]["step_error"]
    assert result["allocation"]["allocated"] is None


@pytest.mark.parametrize("contents", [b"malformed", b"\xff", b"42\n3\nnodeA\n2\n0,0\n", b"42\n3\nnodeA\n2\n?\n", b"42\n3\nnodeB\n2\n0\n"])
def test_corrupt_step_observation_fails_closed(cluster, contents):
    identity = cluster.submit(job(cluster))
    task = cluster._get(identity)
    task.process.wait()
    task.scheduler_capture.write_bytes(contents)
    result = cluster.wait(identity)
    assert result["state"] == "invalid_scheduler_evidence"


def test_unreadable_or_symlinked_step_observation(cluster, monkeypatch):
    identity = cluster.submit(job(cluster))
    task = cluster._get(identity)
    task.process.wait()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", lambda path: (_ for _ in ()).throw(OSError("unreadable")))
        assert cluster._step(task)[0] is None
    destination = task.scheduler_capture.with_suffix(".other")
    task.scheduler_capture.rename(destination)
    task.scheduler_capture.symlink_to(destination)
    assert cluster.wait(identity)["state"] == "invalid_scheduler_evidence"


def test_timeout_cancels_only_observed_owned_step(cluster):
    result = cluster.run(job(cluster, "import time; time.sleep(10)", timeout_seconds=0.2))
    assert result["state"] == "timed_out"
    assert result["scheduler"]["cancellation"] == {"method": "scancel_step", "target": "42.3", "error": None}
    assert [call for call in calls(cluster) if call[0] == "scancel"] == [["scancel", "--signal=KILL", "42.3"]]
    validate_allocation(result["allocation"], result)


def test_async_cancellation_stays_owned(cluster):
    identity = cluster.submit(job(cluster, "import time; time.sleep(10)"))
    task = cluster._get(identity)
    deadline = time.monotonic() + 2
    while not task.scheduler_capture.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    results = []
    waiter = threading.Thread(target=lambda: results.append(cluster.wait(identity)))
    waiter.start()
    assert cluster.cancel(identity)
    waiter.join(timeout=3)
    assert not waiter.is_alive()
    assert results[0]["state"] == "cancelled"
    assert cluster.status(identity) == "cancelled"


@pytest.mark.parametrize("missing_step,control_error", [(True, None), (False, "exit"), (False, "exception")])
def test_cancellation_fallback_interrupts_only_owned_srun(cluster, monkeypatch, missing_step, control_error):
    identity = cluster.submit(job(cluster, "import time; time.sleep(10)"))
    task = cluster._get(identity)
    deadline = time.monotonic() + 2
    while not task.scheduler_capture.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    if missing_step:
        task.scheduler_capture.unlink()
    if control_error == "exit":
        mode(cluster, cancel_exit=1)
    elif control_error == "exception":
        monkeypatch.setattr(cluster, "_control", lambda argv: (_ for _ in ()).throw(HubError("control", "unavailable")))
    assert cluster.cancel(identity)
    result = cluster.wait(identity)
    assert result["state"] == "cancelled"
    cancellation = result["scheduler"]["cancellation"]
    assert cancellation["method"] == ("srun_interrupt" if missing_step else "scancel_step")
    assert bool(cancellation["error"]) is bool(control_error)


@pytest.mark.parametrize("vanished", [False, True])
def test_unresponsive_controller_has_bounded_cleanup(cluster, monkeypatch, vanished):
    identity = cluster.submit(job(cluster, "pass"))
    task = cluster._get(identity)
    task.process.wait()
    task.scheduler["cancellation"] = {"method": "srun_interrupt", "target": None, "error": None}
    original = task.process.communicate
    called = []
    def slow(**kwargs):
        if not called:
            called.append(True)
            raise subprocess.TimeoutExpired("srun", 5)
        return original(**kwargs)
    def signal_process(*args):
        if vanished:
            raise ProcessLookupError()
        assert args == (task.process.pid, signal.SIGKILL)
    monkeypatch.setattr(task.process, "communicate", slow)
    monkeypatch.setattr("prelude_hub.execution.os.killpg", signal_process)
    assert cluster._collect_stopped(task)[0] == ""
    assert task.scheduler["cancellation"]["controller_forced_kill"] is True


@pytest.mark.parametrize("changes", [
    {"qos": "bad value"}, {"module_init": 3}, {"module_init": "relative"},
    {"modules": ["rocm"], "module_init": "/bad\npath"}, {"module_init": "/init.sh"},
    {"container_options": "--rocm"}, {"container_options": ["--bind"]},
    {"container_options": ["--rocm", "--nv"], "container": "/image.sif"}, {"container_options": ["--rocm"]},
    {"container_binds": "path"}, {"container_binds": ["relative"]}, {"container_binds": [None]},
    {"container_binds": ["/shared:bad"], "container": "/image.sif"},
    {"container_binds": ["/shared:/short:rw"], "container": "/image.sif"},
    {"container_binds": ["/shared:/short:ro:extra"], "container": "/image.sif"},
    {"container_binds": ["/shared:/short:"], "container": "/image.sif"},
    {"container_binds": ["/shared:/short:RO"], "container": "/image.sif"},
    {"container_binds": ["/shared:relative:ro"], "container": "/image.sif"},
    {"container_binds": ["relative:/short:ro"], "container": "/image.sif"},
    {"container_binds": ["/shared::ro"], "container": "/image.sif"},
    {"container_binds": ["/shared:ro"], "container": "/image.sif"},
    {"container_binds": ["/shared:/short:ro,rw"], "container": "/image.sif"},
    {"container_binds": ["/shared:/short:ro\n"], "container": "/image.sif"},
    {"container_binds": ["/shared:/short:ro\x00"], "container": "/image.sif"},
    {"container_binds": ["/shared:"], "container": "/image.sif"},
    {"container_binds": [":/short"], "container": "/image.sif"},
    {"container_binds": ["/shared,bad"], "container": "/image.sif"},
    {"container_binds": ["/shared\nbad"], "container": "/image.sif"},
    {"container_binds": ["/shared"]},
    {"container_runtime": "docker", "container": "/image.sif"},
    {"container_runtime": None, "container": "/image.sif"},
    {"container_runtime": ["singularity"], "container": "/image.sif"},
    {"container_runtime": "singularity"},
])
def test_site_runtime_options_validate(tmp_path, changes):
    values = site_config(tmp_path)
    values.update(changes)
    with pytest.raises(HubError):
        Site.from_dict(values)


def test_site_modules_container_options_and_quoted_runtime_render(cluster):
    site = replace(cluster.site, modules=("rocm/6.4",), module_init="/etc/profile.d/modules.sh",
                   container="/shared/image with space.sif", container_options=("--rocm",),
                   container_binds=("/shared_silo", "/path with space", "/owned/long/path:/hub-tmp"),
                   environment={"TOKENIZERS_PARALLELISM": "false", "LABEL": "two words; $(touch escaped)"})
    spec = job(cluster)
    rendered = render_slurm_step(spec, site, "42", cluster.site.work_root / "capture")
    assert "source /etc/profile.d/modules.sh" in rendered
    assert "module load rocm/6.4" in rendered
    assert "apptainer exec --cleanenv --rocm" in rendered
    assert "--bind /shared_silo --bind '/path with space'" in rendered
    assert "--bind /owned/long/path:/hub-tmp" in rendered
    assert "export 'LABEL=two words; $(touch escaped)'" in rendered
    assert '"${container_env[@]}"' in rendered
    assert subprocess.run(["/bin/bash", "-n"], input=rendered, text=True, capture_output=True).returncode == 0
    batch = render_slurm(spec, site)
    assert "#SBATCH --qos=normal" in batch
    assert "source /etc/profile.d/modules.sh" in batch
    assert "apptainer exec --cleanenv --rocm" in batch
    assert "--bind /shared_silo --bind '/path with space'" in batch
    assert "--bind /owned/long/path:/hub-tmp" in batch
    assert site.identity() != cluster.site.identity()


@pytest.mark.parametrize("runtime", ["apptainer", "singularity"])
def test_readonly_container_binds_keep_permissions_in_both_launch_paths(cluster, runtime):
    binds = ["/shared", "/source:/target", "/owned/te-utils.py:/opt/runtime/utils.py:ro",
             "/owned/FA metadata:/opt/runtime/EGG-INFO:ro"]
    values = site_config(cluster.site.work_root, container="/image.sif",
                         container_runtime=runtime, container_binds=binds)
    site = Site.from_dict(values)
    assert list(site.container_binds) == binds
    writable = Site.from_dict({**values, "container_binds": [value.removesuffix(":ro") for value in binds]})
    assert site.identity() != writable.identity()
    for rendered in (render_slurm(job(cluster), site),
                     render_slurm_step(job(cluster), site, "42", cluster.site.work_root / "capture")):
        assert "--bind /shared --bind /source:/target" in rendered
        assert "--bind /owned/te-utils.py:/opt/runtime/utils.py:ro" in rendered
        assert "--bind '/owned/FA metadata:/opt/runtime/EGG-INFO:ro'" in rendered
        assert f"{runtime} exec --cleanenv" in rendered
        assert subprocess.run(["/bin/bash", "-n"], input=rendered, text=True, capture_output=True).returncode == 0


@pytest.mark.parametrize("overlays", [
    None, "/image.squashfs:ro", ("/image.squashfs:ro",), {}, [None], [1], [[]],
    [""], ["relative.squashfs:ro"], [":ro"], ["/image.squashfs"],
    ["/image.squashfs:rw"], ["/image.squashfs:"], ["/image.squashfs:RO"],
    ["/image.squashfs:ro:extra"], ["/image.squashfs:ro,rw"],
    ["/image\nsquashfs:ro"], ["/image\rsquashfs:ro"], ["/image\x00squashfs:ro"],
    ["/image,squashfs:ro"],
])
def test_container_overlays_reject_malformed_or_writable_entries(tmp_path, overlays):
    with pytest.raises(HubError, match="site.container_overlays"):
        Site.from_dict(site_config(tmp_path, container="/runtime.sif", container_overlays=overlays))


def test_container_overlays_require_image_and_revalidate_dataclass_sites(cluster):
    with pytest.raises(HubError, match="site.container_overlays"):
        Site.from_dict(site_config(cluster.site.work_root, container_overlays=["/eval.squashfs:ro"]))
    invalid = replace(cluster.site, container="/runtime.sif", container_overlays=("/eval.squashfs:rw",))
    with pytest.raises(HubError, match="site.container_overlays"):
        render_slurm(job(cluster), invalid)
    with pytest.raises(HubError, match="site.container_overlays"):
        render_slurm_step(job(cluster), invalid, "42", cluster.site.work_root / "capture")


@pytest.mark.parametrize("runtime", ["apptainer", "singularity"])
def test_container_overlays_preserve_literal_order_at_process_boundary(cluster, runtime):
    root = cluster.site.work_root
    overlays = ["/owned/eval.squashfs:ro", "/owned/eval $(touch escaped); 'quoted'.squashfs:ro"]
    # A fake runtime captures argv only; this checks both real shell launch paths,
    # without claiming the images exist or that any container/GPU was exercised.
    executable = root / "bin" / runtime
    executable.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    executable.chmod(0o755)
    site = Site.from_dict(site_config(root, container="/runtime with space.sif", container_runtime=runtime,
                                    container_binds=["/owned:/mnt:ro"], container_overlays=overlays,
                                    environment={"PATH": f"{root / 'bin'}:{os.defpath}"}))
    assert site.container_overlays == tuple(overlays)
    cluster.site = site
    task = job(cluster)
    batch = subprocess.run(["/bin/bash"], input=render_slurm(task, site), text=True, capture_output=True)
    assert batch.returncode == 0, batch.stderr
    step = cluster.run(task)
    assert step["state"] == "completed", step
    for output in (batch.stdout, step["stdout"]):
        argv = json.loads(output)
        positions = [index for index, value in enumerate(argv) if value == "--overlay"]
        assert [argv[index + 1] for index in positions] == overlays
        assert max(positions) < argv.index(site.container)
        assert argv[:5] == ["exec", "--cleanenv", "--bind", "/owned:/mnt:ro", "--overlay"]
        assert argv[argv.index(site.container) + 1:] == list(task.argv)
    assert not (root / "escaped").exists()


def test_container_overlays_preserve_old_identity_and_record_overlay_order():
    values = dict(schema_version=1, name="overlay-compatibility", scheduler="slurm",
                  work_root="/owned/work", storage_root="/owned/storage", container="/images/runtime.sif")
    # Captured before the optional field was added.
    previous = "sha256:073813aa9c0eaea4ffb07e55591e255785dd59465fe0bb2c23fb9ea1bf60d763"
    assert Site.from_dict(values).identity() == previous
    assert Site.from_dict({**values, "container_overlays": []}).identity() == previous
    first = "/owned/first.squashfs:ro"
    second = "/owned/second.squashfs:ro"
    identities = {Site.from_dict({**values, "container_overlays": paths}).identity()
                  for paths in ([], [first], [second], [first, second], [second, first])}
    assert len(identities) == 5


def test_container_runtime_is_explicit_and_keeps_default_site_identity(cluster):
    original = replace(cluster.site, container="/shared/image with space.sif")
    values = site_config(cluster.site.work_root, container=original.container)
    implicit = Site.from_dict(values)
    explicit = Site.from_dict({**values, "container_runtime": "apptainer"})
    singularity = Site.from_dict({**values, "container_runtime": "singularity"})
    assert implicit.identity() == explicit.identity()
    assert implicit.identity() != singularity.identity()
    spec = job(cluster)
    for rendered in (render_slurm(spec, singularity), render_slurm_step(spec, singularity, "42", cluster.site.work_root / "capture")):
        assert "singularity exec --cleanenv" in rendered
        assert "apptainer exec" not in rendered
        assert subprocess.run(["/bin/bash", "-n"], input=rendered, text=True, capture_output=True).returncode == 0


def test_module_initialization_executes_without_hidden_shell_state(cluster):
    init = cluster.site.work_root / "modules.sh"
    init.write_text("module() { export LOADED_MODULE=\"$2\"; }\n")
    cluster.site = replace(cluster.site, modules=("rocm/6.4",), module_init=str(init), environment={"LABEL": "literal; $(touch escaped)"})
    code = "import os; assert os.environ['LOADED_MODULE']=='rocm/6.4'; assert os.environ['LABEL']=='literal; $(touch escaped)'; print('module ok')"
    result = cluster.run(job(cluster, code))
    assert result["state"] == "completed", result
    assert result["stdout"] == "module ok\n"
    assert not (cluster.site.work_root / "escaped").exists()


@pytest.fixture
def receipt(cluster):
    return cluster.run(job(cluster))


@pytest.mark.parametrize("section,field,value", [
    ("scheduler", "name", "fake"), ("scheduler", "simulation", True), ("scheduler", "allocation_id", "42.3"),
    ("allocation", "job_id", "43"), ("allocation", "user_id", -1), ("allocation", "state", "PENDING"),
    ("allocation", "node_count", 2), ("allocation", "node_list", ""), ("allocation", "partition", []),
    ("allocation", "resources", {"cpus": 1, "gpus": 0, "memory_mb": 1}),
    ("allocation", "observed_at", "2099-01-01T00:00:00+00:00"), ("allocation", "observation_sha256", "invalid"),
    ("step", "job_id", "43"), ("step", "step_id", "extern"), ("step", "node_list", "other"),
    ("step", "cpus", 3), ("step", "gpu_ids", ["bad id"]), ("step", "observation_sha256", "invalid"),
])
def test_slurm_evidence_independently_rejects_tampering(receipt, section, field, value):
    broken = deepcopy(receipt)
    target = broken["scheduler"] if section == "scheduler" else broken["scheduler"][section]
    target[field] = value
    with pytest.raises(HubError, match="ALLOCATION_EVIDENCE"):
        observed_slurm_allocation(broken)


def test_slurm_evidence_cannot_be_promoted_or_cancel_whole_allocation(receipt):
    broken = deepcopy(receipt)
    broken["scheduler"]["step"] = None
    with pytest.raises(HubError, match="Missing scheduler"):
        observed_slurm_allocation(broken)
    broken = deepcopy(receipt)
    broken["scheduler"]["cancellation"] = {"method": "scancel_step", "target": "42", "error": None}
    with pytest.raises(HubError, match="Cancellation"):
        observed_slurm_allocation(broken)
    altered = deepcopy(receipt["allocation"])
    altered["allocated"].append({"unit": "MiB", "quantity": 100, "hardware_model": None})
    with pytest.raises(HubError, match="must match"):
        validate_allocation(altered, receipt)
    altered = deepcopy(receipt["allocation"])
    altered["simulation"] = True
    with pytest.raises(HubError, match="retain their measurement"):
        validate_allocation(altered, receipt)
    assert receipt["scheduler"]["allocation"]["observation_sha256"] == bytes_digest(facts().encode())
