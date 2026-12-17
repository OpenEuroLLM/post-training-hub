from dataclasses import replace
import subprocess
import sys
import threading

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec, LocalBackend, Site, SlurmShimBackend, render_slurm


def job(tmp_path, code="print('cpu worker')", **kwargs):
    return JobSpec((sys.executable, "-c", code), tmp_path, **kwargs)


def config(tmp_path, **kwargs):
    return {"schema_version": 1, "name": "test", "work_root": str(tmp_path), "storage_root": str(tmp_path), **kwargs}


def test_local_environment_outputs_and_cached_wait(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIVATE_USER_SECRET", "never inherit")
    site = Site.from_dict(config(tmp_path, environment={"TEST_VALUE": "supplied"}))
    backend = LocalBackend(site)
    task = job(tmp_path, "import os; from pathlib import Path; assert 'PRIVATE_USER_SECRET' not in os.environ; assert os.environ['TEST_VALUE']=='supplied'; Path('output').write_text('ok'); print('done')", expected_outputs=("output",))
    identity = backend.submit(task)
    assert backend.status(identity) in {"running", "completed"}
    receipt = backend.wait(identity)
    assert receipt["state"] == "completed"
    assert receipt["exit_code"] == 0
    assert receipt["stdout"] == "done\n"
    assert receipt["environment_names"] == ["LANG", "PATH", "TEST_VALUE"]
    assert backend.wait(identity) is receipt
    assert backend.status(identity) == "completed"
    assert backend.cancel(identity) is False
    assert "environment" not in receipt  # Values are bound by digest, not copied into receipts.


def test_process_failures_and_missing_output(tmp_path):
    backend = LocalBackend()
    assert backend.run(job(tmp_path, "raise SystemExit(3)"))["state"] == "failed"
    assert backend.run(job(tmp_path, expected_outputs=("absent",)))["state"] == "invalid_output"
    timeout = backend.run(job(tmp_path, "import time; time.sleep(5)", timeout_seconds=0.05))
    assert timeout["state"] == "timed_out"
    assert timeout["exit_code"] < 0
    with pytest.raises(HubError, match="unknown_job"):
        backend.status("somebody-elses-job")
    with pytest.raises(HubError, match="execution_start"):
        backend.run(JobSpec((str(tmp_path / "missing-binary"),), tmp_path))


def test_async_cancel_while_waiting(tmp_path):
    backend = LocalBackend()
    task = backend.submit(job(tmp_path, "import time; time.sleep(10)"))
    result = []
    waiter = threading.Thread(target=lambda: result.append(backend.wait(task)))
    waiter.start()
    assert backend.cancel(task)
    waiter.join(timeout=2)
    assert not waiter.is_alive()
    assert result[0]["state"] == "cancelled"
    assert backend.status(task) == "cancelled"


def test_poll_completed_and_failed_before_wait(tmp_path):
    backend = LocalBackend()
    for exit_code, state in [(0, "completed"), (2, "failed")]:
        task = backend.submit(job(tmp_path, f"raise SystemExit({exit_code})"))
        backend._get(task).process.wait()
        assert backend.status(task) == state
        backend.wait(task)


def test_cancel_race(tmp_path, monkeypatch):
    backend = LocalBackend()
    task = backend.submit(job(tmp_path, "import time; time.sleep(.1)"))
    with monkeypatch.context() as patch:
        def vanished(*args):
            raise ProcessLookupError()
        patch.setattr("prelude_hub.execution.os.killpg", vanished)
        assert backend.cancel(task) is False
    backend.wait(task)


@pytest.mark.parametrize("changes", [
    {"schema_version": 2}, {"schema_version": True}, {"extra": True}, {"name": ""}, {"work_root": None},
    {"name": "bad\n#SBATCH --evil"}, {"partition": 12}, {"scheduler": "kubernetes"}, {"scheduler": []},
    {"modules": "cuda"}, {"modules": [None]}, {"container": ""}, {"container": "bad\nimage"},
    {"modules": ["cuda"]}, {"container": "image.sif"}, {"partition": "gpu"}, {"account": "a"},
    {"environment": []}, {"environment": {"BAD-NAME": "x"}}, {"environment": {1: "x"}},
    {"environment": {"API_KEY": "secret"}}, {"environment": {"X": 1}}, {"environment": {"X": "a\nb"}},
    {"resources": []}, {"resources": {"nodes": 2}}, {"resources": {"gpus": -1}},
    {"resources": {"cpus": True}}, {"resources": {"memory_mb": 0}},
])
def test_bad_site_fields_fail_closed(tmp_path, changes):
    with pytest.raises(HubError):
        Site.from_dict(config(tmp_path, **changes))


def test_site_nonmapping_and_relative_roots(tmp_path, monkeypatch):
    with pytest.raises(HubError):
        Site.from_dict([])
    monkeypatch.chdir(tmp_path)
    cfg = config(tmp_path, work_root="runs", storage_root="artifacts")
    assert Site.from_dict(cfg).work_root == tmp_path / "runs"
    assert Site.from_dict(cfg, base=tmp_path).storage_root == tmp_path / "artifacts"
    assert Site.local(tmp_path).identity() == Site.from_dict(config(tmp_path, name="local-cpu")).identity()


@pytest.mark.parametrize("changes", [
    {"argv": ()}, {"argv": "echo"}, {"argv": ("\x00",)}, {"argv": (None,)}, {"argv": ("",)},
    {"timeout_seconds": 0}, {"timeout_seconds": True}, {"timeout_seconds": float("nan")},
    {"timeout_seconds": float("inf")}, {"timeout_seconds": float("-inf")},
    {"expected_outputs": ("../oops",)}, {"expected_outputs": ("/tmp/oops",)}, {"expected_outputs": ("",)},
    {"expected_outputs": "output"}, {"expected_outputs": [None]}, {"input_ids": None}, {"input_ids": [""]},
    {"simulation": "false"}, {"cwd": None},
])
def test_bad_jobs(tmp_path, changes):
    with pytest.raises(HubError):
        replace(job(tmp_path), **changes).validate()


@pytest.mark.parametrize("seconds", [86401, 259200, 450000.0])
def test_explicit_multiday_budget_is_preserved_in_slurm_request(tmp_path, seconds):
    site = Site.from_dict(config(tmp_path, scheduler="slurm"))
    task = replace(job(tmp_path), timeout_seconds=seconds)
    task.validate()
    assert f"#SBATCH --time={int((seconds + 59) // 60)}" in render_slurm(task, site)


def test_bad_cwd_site_boundary_and_conflicts(tmp_path):
    with pytest.raises(HubError, match="directory does not exist"):
        replace(job(tmp_path), cwd=tmp_path / "absent").validate()
    with pytest.raises(HubError, match="outside"):
        LocalBackend(Site.local(tmp_path / "different")).run(job(tmp_path))
    site = Site.from_dict(config(tmp_path, environment={"MODE": "site"}))
    with pytest.raises(HubError, match="conflicting"):
        LocalBackend(site).run(job(tmp_path, env={"MODE": "job"}))
    assert LocalBackend(site).run(job(tmp_path, env={"MODE": "site"}))["state"] == "completed"
    with pytest.raises(HubError):
        LocalBackend(Site("bad\nname", tmp_path, tmp_path)).run(job(tmp_path))


def test_slurm_render_quotes_site_and_command(tmp_path):
    root = tmp_path / "directory with spaces"
    root.mkdir()
    site = Site.from_dict(config(root, scheduler="slurm", partition="gpu", account="project", modules=["cuda/12"], container="/images/with space.sif", resources={"gpus": 2}))
    task = JobSpec(("python", "script.py", "a; touch should-never-exist"), root, env={"LABEL": "two words"})
    script = render_slurm(task, site)
    assert "#SBATCH --gpus=2" in script
    assert "#SBATCH --partition=gpu" in script
    assert "#SBATCH --account=project" in script
    assert "module load cuda/12" in script
    assert "'a; touch should-never-exist'" in script
    assert "'LABEL=two words'" in script
    assert "apptainer exec --cleanenv --env 'LABEL=two words' '/images/with space.sif'" in script
    parsed = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert parsed.returncode == 0
    with pytest.raises(HubError, match="Real Slurm"):
        LocalBackend(site).run(task)
    with pytest.raises(HubError, match="requires a Slurm"):
        render_slurm(task, Site.local(root))
    with pytest.raises(HubError, match="slurm-shim"):
        SlurmShimBackend(Site.local(root))


def test_slurm_shim_and_cpu_resource_guards(tmp_path):
    site = Site.from_dict(config(tmp_path, scheduler="slurm-shim"))
    backend = SlurmShimBackend(site)
    receipt = backend.run(job(tmp_path))
    assert receipt["job_id"].startswith("slurm-shim-")
    assert receipt["state"] == "completed"
    assert receipt["executed_argv"][0] == "/bin/bash"
    assert receipt["argv"][0] == sys.executable
    assert receipt["script_sha256"].startswith("sha256:")
    assert len(list(tmp_path.glob("submission-*.sh"))) == 1
    for fields in ({"resources": {"gpus": 1}}, {"modules": ["cuda/12"]}, {"container": "image.sif"}):
        with pytest.raises(HubError, match="cannot honor"):
            LocalBackend(Site.from_dict(config(tmp_path, scheduler="slurm-shim", **fields))).run(job(tmp_path))


def test_timeout_exit_race_and_non_utf8_logs(tmp_path, monkeypatch):
    backend = LocalBackend()
    identity = backend.submit(job(tmp_path, "pass"))
    task = backend._get(identity)
    task.process.wait()
    original = task.process.communicate
    called = []
    def timed_once(**kwargs):
        if not called:
            called.append(True)
            raise subprocess.TimeoutExpired(task.job.argv, 0.01)
        return original(**kwargs)
    monkeypatch.setattr(task.process, "communicate", timed_once)
    assert backend.wait(identity)["state"] == "timed_out"
    result = backend.run(job(tmp_path, "import sys; sys.stdout.buffer.write(bytes([255]))"))
    assert result["stdout"] == "\ufffd"
    assert result["resource_enforcement"] == "local_process_without_cpu_or_memory_reservation"


def test_symlinked_outputs_fail_validation(tmp_path):
    (tmp_path / "target").write_text("untrusted evidence")
    (tmp_path / "link").symlink_to(tmp_path / "target")
    receipt = LocalBackend().run(job(tmp_path, expected_outputs=("link",)))
    assert receipt["state"] == "invalid_output"


def test_slurm_shim_executes_script_not_just_underlying_command(tmp_path, monkeypatch):
    site = Site.from_dict(config(tmp_path, scheduler="slurm-shim"))
    monkeypatch.setattr("prelude_hub.execution.render_slurm", lambda *args: "#!/bin/bash\nexit 23\n")
    result = SlurmShimBackend(site).run(job(tmp_path, "print('would succeed')"))
    assert result["state"] == "failed"
    assert result["exit_code"] == 23
    assert result["stdout"] == ""


def test_slurm_shim_preserves_literal_shell_metacharacters(tmp_path):
    site = Site.from_dict(config(tmp_path, scheduler="slurm-shim", environment={"LITERAL": "two words; $(touch escaped)"}))
    task = job(tmp_path, "import os; print(os.environ['LITERAL'])")
    result = SlurmShimBackend(site).run(task)
    assert result["state"] == "completed"
    assert result["stdout"] == "two words; $(touch escaped)\n"
    assert not (tmp_path / "escaped").exists()


def test_slurm_shim_relative_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "relative-attempt").mkdir()
    site = Site.from_dict(config(tmp_path, scheduler="slurm-shim"))
    result = SlurmShimBackend(site).run(job("relative-attempt", "from pathlib import Path; print(Path.cwd().name)"))
    assert result["state"] == "completed"
    assert result["stdout"] == "relative-attempt\n"
    assert result["executed_argv"][1].startswith(str(tmp_path / "relative-attempt"))
