"""Two real local worker processes exercise the shared multi-node Slurm contract."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec, Site, render_slurm
from prelude_hub.execution_evidence import observed_slurm_allocation, validate_allocation
from test_execution_gpu_slurm import cluster as cluster, facts, job, mode, calls


@pytest.fixture
def multi(cluster):
    cluster.site = replace(
        cluster.site, resources={"nodes": 2, "cpus": 2, "gpus": 1, "memory_mb": 100}
    )
    (cluster.site.work_root / "scontrol.out").write_text(
        facts(
            NumNodes="2",
            NodeList="node[A-B]",
            NumCPUs="228",
            AllocTRES="cpu=228,mem=400G,node=2,gres/gpu=16",
        )
    )
    return cluster


def test_two_workers_are_observed_and_resources_are_per_node(multi):
    result = multi.run(
        job(
            multi,
            "import os;from pathlib import Path;assert os.environ['SLURM_STEP_NUM_NODES']=='2';Path('rank'+os.environ['SLURM_NODEID']).write_text(os.environ['SLURMD_NODENAME'])",
            expected_outputs=("rank0", "rank1"),
        )
    )
    assert result["state"] == "completed", result
    assert result["scheduler"]["allocation"]["nodes"] == ["nodeA", "nodeB"]
    assert [row["node_name"] for row in result["scheduler"]["step"]["nodes"]] == ["nodeA", "nodeB"]
    assert result["allocation"]["allocated"] == [
        {"unit": "logical_cpu", "quantity": 4, "hardware_model": None},
        {"unit": "accelerator_device", "quantity": 2, "hardware_model": None},
    ]
    assert result["allocation"]["requested"][0]["quantity"] == 4
    assert "--nodes=2" in result["executed_argv"] and "--ntasks=2" in result["executed_argv"]
    assert (
        "--ntasks-per-node=1" in result["executed_argv"]
        and "--gpus-per-node=1" in result["executed_argv"]
    )
    assert validate_allocation(result["allocation"], result)["simulation"] is False


def test_single_worker_can_use_one_node_of_larger_allocation(multi):
    result = multi.run(job(multi, resources={"nodes": 1}))
    assert result["state"] == "completed", result
    assert result["scheduler"]["step"]["node_list"] == "nodeA"
    assert validate_allocation(result["allocation"], result)["simulation"] is False


def test_multi_node_cpu_step_and_failed_worker_keep_observations(multi):
    result = multi.run(
        job(
            multi,
            "import os;raise SystemExit(int(os.environ['SLURM_NODEID']))",
            resources={"gpus": 0},
        )
    )
    assert result["state"] == "failed" and result["exit_code"] == 1
    assert all(row["gpu_ids"] == [] for row in result["scheduler"]["step"]["nodes"])


@pytest.mark.parametrize(
    "changes",
    [
        {"hostnames": ["nodeA"]},
        {"hostnames": ["nodeA", "nodeA"]},
        {"hostnames": ["nodeA", "bad host"]},
        {"hosts_exit": 1},
    ],
)
def test_ambiguous_host_expansion_prevents_launch(multi, changes):
    mode(multi, **changes)
    with pytest.raises(HubError, match="expand"):
        multi.run(job(multi))
    assert not any(call[0] == "srun" for call in calls(multi))


@pytest.mark.parametrize(
    "environment",
    [
        {"SLURM_NODEID": "2"},
        {"SLURM_NODEID": "bad"},
        {"SLURM_STEP_NUM_NODES": "1"},
        {"SLURM_STEP_NUM_TASKS": "3"},
        {"SLURM_PROCID": "0"},
        {"SLURM_LOCALID": "1"},
        {"SLURM_JOB_ID": "43"},
    ],
)
def test_bad_worker_topology_fails_before_work(multi, environment):
    mode(multi, node_environments={"1": environment})
    result = multi.run(job(multi))
    assert result["state"] == "failed"
    assert result["scheduler"]["step"] is None


def stopped(multi):
    identity = multi.submit(job(multi))
    task = multi._get(identity)
    task.process.wait(timeout=5)
    return identity, task, Path(str(task.scheduler_capture) + ".1")


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "extra",
        "shape",
        "unicode",
        "symlink",
        "job",
        "step",
        "host",
        "cpus",
        "gpu_count",
        "gpu_duplicate",
        "gpu_name",
        "rank",
        "count",
        "process",
        "local",
        "mixed_step",
        "duplicate_host",
        "restart",
        "tasks",
    ],
)
def test_corrupt_per_node_observation_cannot_qualify_success(multi, change):
    identity, task, path = stopped(multi)
    fields = path.read_text().splitlines()
    if change == "missing":
        path.unlink()
    elif change == "extra":
        Path(str(task.scheduler_capture) + ".9").write_text("unexpected")
    elif change == "shape":
        path.write_text("short")
    elif change == "unicode":
        path.write_bytes(b"\xff")
    elif change == "symlink":
        retained = path.parent / "original-observation"
        path.rename(retained)
        path.symlink_to(retained)
    else:
        index, value = {
            "job": (0, "43"),
            "step": (1, "extern"),
            "host": (2, "outside"),
            "cpus": (3, "9"),
            "gpu_count": (4, ""),
            "gpu_duplicate": (4, "0,0"),
            "gpu_name": (4, "bad/name"),
            "rank": (5, "0"),
            "count": (6, "3"),
            "process": (7, "0"),
            "local": (8, "1"),
            "mixed_step": (1, "4"),
            "duplicate_host": (2, "nodeA"),
            "restart": (9, "1"),
            "tasks": (10, "3"),
        }[change]
        fields[index] = value
        path.write_text("\n".join(fields) + "\n")
    result = multi.wait(identity)
    assert result["state"] == "invalid_scheduler_evidence"
    assert result["scheduler"]["step"] is None and result["allocation"]["allocated"] is None


def test_unreadable_node_evidence(multi, monkeypatch):
    identity, task, path = stopped(multi)
    read = Path.read_bytes

    def failing(self):
        if self == path:
            raise OSError("unreadable")
        return read(self)

    monkeypatch.setattr(Path, "read_bytes", failing)
    assert multi.wait(identity)["state"] == "invalid_scheduler_evidence"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["scheduler"]["allocation"].update(nodes=["nodeA", "nodeA"]),
        lambda r: r["scheduler"]["step"].update(node_count=1),
        lambda r: r["scheduler"]["step"]["nodes"][1].update(node_name="nodeA"),
        lambda r: r["scheduler"]["step"]["nodes"][1].update(gpu_ids=["0", "0"]),
        lambda r: r["scheduler"]["step"]["nodes"][1].update(node_id=0),
        lambda r: r["scheduler"]["step"]["nodes"][1].update(observation_sha256="bad"),
        lambda r: r["scheduler"]["step"].update(observation_sha256="sha256:" + "0" * 64),
    ],
)
def test_independent_multi_node_evidence_rejects_tampering(multi, mutation):
    result = deepcopy(multi.run(job(multi)))
    mutation(result)
    with pytest.raises(HubError):
        observed_slurm_allocation(result)


def test_total_capacity_and_supported_render_boundary(multi):
    with pytest.raises(HubError, match="exceed"):
        multi.run(job(multi, resources={"cpus": 115}))
    with pytest.raises(HubError, match="batch renderer"):
        render_slurm(job(multi), multi.site)
    with pytest.raises(HubError, match="Multiple nodes"):
        from prelude_hub.execution import LocalBackend

        LocalBackend(Site.local(multi.site.work_root)).run(
            JobSpec((sys.executable, "-c", "pass"), multi.site.work_root, resources={"nodes": 2})
        )
