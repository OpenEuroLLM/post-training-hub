"""Qualification controller orchestration; GPU arithmetic is a live-site check."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("lumi_qualify", Path(__file__).parents[1] / "qualification/lumi/qualify.py")
qualify_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualify_module)


@pytest.fixture
def site(tmp_path):
    path = tmp_path / "site.json"
    path.write_text(json.dumps({"schema_version": 1, "name": "lumi-test", "scheduler": "slurm",
        "work_root": str(tmp_path), "storage_root": str(tmp_path), "container": "/image.sif",
        "container_runtime": "singularity", "resources": {"cpus": 7, "gpus": 1, "memory_mb": 16384}}))
    return path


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
        assert "--image" in jobs[0].argv and "--image" not in jobs[2].argv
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
