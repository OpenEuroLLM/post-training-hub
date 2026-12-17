"""Qualification controller orchestration; GPU arithmetic is a live-site check."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

spec = importlib.util.spec_from_file_location("lumi_qualify", Path(__file__).parents[1] / "qualification/lumi/qualify.py")
qualify_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualify_module)


@pytest.fixture
def site(tmp_path):
    image = tmp_path / "image.sif"
    image.write_bytes(b"test image")
    path = tmp_path / "site.json"
    path.write_text(json.dumps({"schema_version": 1, "name": "lumi-test", "scheduler": "slurm",
        "work_root": str(tmp_path), "storage_root": str(tmp_path), "container": str(image),
        "container_runtime": "singularity", "resources": {"cpus": 7, "gpus": 1, "memory_mb": 16384}}))
    return path


def successful_worker(job, site):
    result = {"worker_sha256": qualify_module.file_fact(Path(qualify_module.__file__).with_name("smoke.py"))["sha256"],
              "image": qualify_module.file_fact(Path(json.loads(site.read_text())["container"])),
              "scheduler": {"SLURM_JOB_ID": "123", "SLURM_STEP_ID": "5"},
              "real_gpu_execution": True, "weights_changed": True,
              "checkpoint_roundtrip_equal": True, "python_optimize": 0}
    (job.cwd / "gpu-smoke.json").write_text(json.dumps(result))
    (job.cwd / "gpu-smoke.pt").write_bytes(b"checkpoint")
    return {"state": "completed", "simulation": False,
            "scheduler": {"step": {"job_id": "123", "step_id": "5"}}}


@pytest.mark.parametrize("failure", [None, "failed", "exception"])
def test_qualification_retains_real_boundaries_and_stops_after_failure(site, tmp_path, failure):
    jobs = []
    class Backend:
        def __init__(self, bound, allocation):
            assert bound.container_runtime == "singularity" and allocation == "123"
        def run(self, job):
            jobs.append(job)
            if failure == "exception":
                raise RuntimeError("allocation unavailable")
            state = failure or ("timed_out" if job.cwd.name == "timeout" else "completed")
            if state == "completed":
                return successful_worker(job, site)
            return {"state": state, "simulation": job.simulation}
    output = tmp_path / "qualification"
    result = qualify_module.qualify(site, "123", output, "a" * 40, Backend)
    assert json.loads((output / "qualification.json").read_text()) == result
    assert all(job.simulation is False and job.resources["gpus"] == 1 for job in jobs)
    if failure:
        assert result["status"] == "failed" and len(jobs) == 1
        assert not (output / "recovery").exists()
    else:
        assert result["status"] == "completed" and result["allocation_survived_step_timeout"]
        assert [job.cwd.name for job in jobs] == ["gpu-smoke", "timeout", "recovery"]
        assert jobs[1].timeout_seconds == 5 and "sleep(60)" in jobs[1].argv[-1]
        assert "--image" in jobs[0].argv and "--image" in jobs[2].argv
        assert all(result["stages"][0]["worker_binding"].values())
        assert result["stages"][0]["outputs"]["gpu-smoke.json"] == qualify_module.file_fact(output / "gpu-smoke/gpu-smoke.json")["sha256"]
        assert result["stages"][0]["execution_sha256"] == qualify_module.file_fact(output / "gpu-smoke/execution.json")["sha256"]
    with pytest.raises(FileExistsError):
        qualify_module.qualify(site, "123", output, "a" * 40, Backend)


@pytest.mark.parametrize("change", ["commit", "outside", "cpu", "container", "local"])
def test_qualification_rejects_incorrect_boundary_before_writing(site, tmp_path, change):
    value = json.loads(site.read_text())
    if change == "cpu":
        value["resources"]["gpus"] = 0
    if change == "container":
        value["container"] = None
        value["container_runtime"] = "apptainer"
    if change == "local":
        value["scheduler"] = "slurm-shim"
    site.write_text(json.dumps(value))
    output = tmp_path.parent / "outside" if change == "outside" else tmp_path / "new-output"
    with pytest.raises(ValueError):
        qualify_module.qualify(site, "123", output, "main" if change == "commit" else "a" * 40)
    assert not output.exists()


@pytest.mark.parametrize("change", ["source", "image", "job", "step", "simulation", "weights",
                                    "roundtrip", "optimize", "malformed", "missing", "checkpoint"])
def test_successful_process_does_not_override_missing_or_mismatched_evidence(site, tmp_path, change):
    class Backend:
        def __init__(self, *args):
            pass
        def run(self, job):
            result = successful_worker(job, site)
            path = job.cwd / "gpu-smoke.json"
            worker = json.loads(path.read_text())
            if change == "source":
                worker["worker_sha256"] = "sha256:" + "0" * 64
            elif change == "image":
                worker["image"]["bytes"] += 1
            elif change == "job":
                worker["scheduler"]["SLURM_JOB_ID"] = "124"
            elif change == "step":
                worker["scheduler"]["SLURM_STEP_ID"] = "6"
            elif change == "simulation":
                result["simulation"] = True
            elif change == "weights":
                worker["weights_changed"] = False
            elif change == "roundtrip":
                worker["checkpoint_roundtrip_equal"] = False
            elif change == "optimize":
                worker["python_optimize"] = 1
            path.write_text(json.dumps(worker))
            if change == "malformed":
                path.write_text("{")
            elif change == "missing":
                path.unlink()
            elif change == "checkpoint":
                (job.cwd / "gpu-smoke.pt").unlink()
            return result
    output = tmp_path / "bound-result"
    result = qualify_module.qualify(site, "123", output, "a" * 40, Backend)
    assert result["status"] == "failed" and len(result["stages"]) == 1
    assert not result["stages"][0]["passed"]
    assert (output / "gpu-smoke/execution.json").exists()
    assert not (output / "timeout").exists()


def test_missing_image_is_retained_without_launch(site, tmp_path):
    Path(json.loads(site.read_text())["container"]).unlink()
    result = qualify_module.qualify(site, "123", tmp_path / "no-image", "a" * 40)
    assert result["status"] == "failed" and result["error"]["type"] == "FileNotFoundError"
    assert result["stages"] == []


def test_worker_checks_survive_python_optimization(tmp_path):
    worker = Path(qualify_module.__file__).with_name("smoke.py")
    script = f'''import importlib.util, sys
from types import SimpleNamespace
from pathlib import Path
spec=importlib.util.spec_from_file_location("smoke", {str(worker)!r})
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.modules["torch"]=SimpleNamespace(version=SimpleNamespace(hip=None))
module.run(Path({str(tmp_path / "output.json")!r}))
'''
    result = subprocess.run([sys.executable, "-O", "-c", script], capture_output=True, text=True)
    assert result.returncode != 0 and "requires a ROCm PyTorch worker" in result.stderr
    assert not (tmp_path / "output.json").exists()


@pytest.mark.parametrize("labels, expected", [([11, 4, -100], True), ([11, -100, -100], False),
                                              ([4, 12], False), ([-100, -100], False)])
def test_native_stop_check_allows_unsupervised_trailing_whitespace(labels, expected):
    spec = importlib.util.spec_from_file_location("native_check", Path(qualify_module.__file__).with_name("native_check.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.final_stop_supervised(labels, 4) is expected
