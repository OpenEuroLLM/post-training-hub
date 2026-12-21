"""Explicit node sets at the shared execution boundary; fake Slurm, real CPU workers."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import Site, SlurmAllocationBackend, render_slurm
from test_execution_gpu_slurm import cluster as cluster, calls, facts, job, mode, site_config
from test_execution_multinode import multi as multi


@pytest.mark.parametrize("names", [[], "nodeA", ("nodeA",), [1], [None], [{}],
                                  ["nodeA", "nodeA"], [""], ["node[A-B]"], ["nodeA,nodeB"],
                                  ["node A"], ["nodeA\n"], ["bad/name"], ["$(touch bad)"], ["--all"]])
def test_selector_requires_distinct_literal_host_list(tmp_path, names):
    with pytest.raises(HubError, match="distinct literal hostnames"):
        Site.from_dict(site_config(tmp_path, node_names=names))


@pytest.mark.parametrize("scheduler", ["local", "slurm-shim"])
def test_selector_requires_real_slurm_site(tmp_path, scheduler):
    config = site_config(tmp_path, node_names=["nodeA"])
    config["scheduler"] = scheduler
    with pytest.raises(HubError, match="node_names require scheduler: slurm"):
        Site.from_dict(config)


def test_omitted_selector_preserves_prechange_identity_and_output(cluster):
    config = dict(schema_version=1, name="legacy-node-test", scheduler="slurm",
                  work_root="/fixed/work", storage_root="/fixed/store",
                  resources={"cpus": 2, "gpus": 1, "memory_mb": 100}, partition="gpu", account="project")
    # Golden obtained from the unmodified execution module before this change.
    expected = "sha256:663a7d69d32737f6b60331a0b4ec7cfc5d49b9157250316cdae3e8f0dfb0b23e"
    assert Site.from_dict(config).identity() == expected
    assert Site.from_dict({**config, "node_names": None}).identity() == expected
    identity = cluster.submit(job(cluster))
    assert "node_names" not in cluster.submission(identity)
    receipt = cluster.wait(identity)
    assert not any(arg.startswith("--nodelist") for arg in receipt["executed_argv"])
    assert "--nodelist" not in render_slurm(job(cluster), cluster.site)


def roundtrip(site):
    return Site.from_dict(json.loads(json.dumps({**asdict(site), "schema_version": 1}, default=str)))


def test_selector_roundtrip_and_identity_describe_set_only(tmp_path):
    original = Site.from_dict(site_config(tmp_path, node_names=["nodeB", "nodeA"]))
    assert original.node_names == ("nodeA", "nodeB")
    assert roundtrip(original) == original
    assert original.identity() == replace(original, node_names=("nodeB", "nodeA")).identity()
    assert original.identity() != replace(original, node_names=None).identity()
    assert original.identity() != replace(original, node_names=("nodeA", "nodeC")).identity()


@pytest.mark.parametrize("names", [("nodeA", "nodeA"), "nodeA", True, {"nodeA"}, {"nodeA": 1}])
def test_programmatic_selector_validation(cluster, names):
    cluster.site = replace(cluster.site, node_names=names)
    with pytest.raises(HubError, match="distinct literal hostnames"):
        cluster.submit(job(cluster))
    assert not (cluster.site.work_root / "calls.jsonl").exists()


def test_effective_job_count_is_checked_before_control(cluster):
    cluster.site = replace(cluster.site, node_names=("nodeA", "nodeB"))
    with pytest.raises(HubError, match="effective job node count"):
        cluster.submit(job(cluster))
    cluster.site = replace(cluster.site, node_names=("nodeA",))
    with pytest.raises(HubError, match="effective job node count"):
        cluster.submit(job(cluster, resources={"nodes": 2}))
    assert not (cluster.site.work_root / "calls.jsonl").exists()


def test_selected_single_host_matches_allocation_and_batch_render(cluster):
    cluster.site = replace(cluster.site, node_names=("nodeA",))
    identity = cluster.submit(job(cluster))
    assert cluster.submission(identity)["node_names"] == ["nodeA"]
    assert "#SBATCH --nodelist=nodeA\n" in render_slurm(job(cluster), cluster.site)
    result = cluster.wait(identity)
    assert result["state"] == "completed"
    assert "--nodelist=nodeA" in result["executed_argv"]
    assert result["scheduler"]["step"]["node_list"] == "nodeA"


def test_one_selected_host_of_larger_allocation_is_revalidated_each_submission(multi):
    multi.site = replace(multi.site, node_names=("nodeB",))
    mode(multi, environment={"SLURMD_NODENAME": "nodeB"})
    result = multi.run(job(multi, "import os;print(os.environ['SLURMD_NODENAME'])", resources={"nodes": 1}))
    assert result["state"] == "completed" and result["stdout"] == "nodeB\n"
    assert result["scheduler"]["step"]["node_list"] == "nodeB"
    assert "--nodelist=nodeB" in result["executed_argv"]
    mode(multi, hostnames=["nodeA", "nodeC"])
    with pytest.raises(HubError, match="outside the freshly observed held allocation"):
        multi.submit(job(multi, resources={"nodes": 1}))
    assert sum(call[0] == "srun" for call in calls(multi)) == 1


def test_host_outside_single_allocation_is_refused_before_srun(cluster):
    cluster.site = replace(cluster.site, node_names=("nodeB",))
    with pytest.raises(HubError, match="outside the freshly observed held allocation"):
        cluster.submit(job(cluster))
    assert [call[0] for call in calls(cluster)] == ["scontrol"]


def test_wrong_worker_host_is_rejected_before_user_command(multi):
    multi.site = replace(multi.site, node_names=("nodeB",))
    result = multi.run(job(multi, "from pathlib import Path;Path('must-not-run').touch()", resources={"nodes": 1}))
    assert result["state"] == "failed" and result["exit_code"] == 97
    assert "Worker node differs from requested node_names" in result["stderr"]
    assert result["scheduler"]["step"] is None
    assert not (multi.site.work_root / "must-not-run").exists()


def test_retained_single_worker_on_other_allocated_host_cannot_qualify(multi):
    multi.site = replace(multi.site, node_names=("nodeA",))
    identity = multi.submit(job(multi, resources={"nodes": 1}))
    task = multi._get(identity)
    task.process.wait(timeout=5)
    fields = task.scheduler_capture.read_text().splitlines()
    fields[2] = "nodeB"
    task.scheduler_capture.write_text("\n".join(fields) + "\n")
    result = multi.wait(identity)
    assert result["state"] == "invalid_scheduler_evidence"
    assert result["allocation"]["allocated"] is None


def three_host_allocation(multi):
    (multi.site.work_root / "scontrol.out").write_text(facts(
        NumNodes="3", NodeList="node[A-C]", NumCPUs="342", Restarts="0",
        AllocTRES="cpu=342,mem=600G,node=3,gres/gpu=24"))
    multi.site = replace(multi.site, node_names=("nodeC", "nodeA"))
    mode(multi, hostnames=["nodeA", "nodeB", "nodeC"],
         node_environments={"1": {"SLURMD_NODENAME": "nodeC"}})


def terminal_control(backend, monkeypatch, names):
    outputs = {
        "accounting": f"42.3|COMPLETED|0:0|2026-12-17T16:00:00|{','.join(names)}|{len(names)}|{len(names)}\n",
        "hostnames": "\n".join(names) + "\n",
        "configuration": "ProctrackType = proctrack/cgroup\n",
    }

    def control(argv, **kwargs):
        key = "accounting" if argv[0] == "sacct" else "hostnames" if argv[2] == "hostnames" else "configuration"
        return SimpleNamespace(stdout=outputs[key], stderr="", returncode=0)

    monkeypatch.setattr(backend, "_control", control)


def test_multinode_selection_is_unordered_and_survives_receipt_reobservation(multi, monkeypatch):
    three_host_allocation(multi)
    # Cardinality follows the effective job, including an override of site defaults.
    multi.site = replace(multi.site, resources={**multi.site.resources, "nodes": 1})
    result = multi.run(job(multi, resources={"nodes": 2}))
    assert result["state"] == "completed", result
    assert "--nodelist=nodeA,nodeC" in result["executed_argv"]
    assert [row["node_name"] for row in result["scheduler"]["step"]["nodes"]] == ["nodeA", "nodeC"]
    reopened = SlurmAllocationBackend(roundtrip(multi.site), "42")
    terminal_control(reopened, monkeypatch, ["nodeC", "nodeA"])
    terminal = reopened.terminal_from_receipt(result, multi.site.work_root / "reobserved")
    assert terminal["node_names"] == ["nodeC", "nodeA"]
    assert (multi.site.work_root / "reobserved/terminal.json").is_file()


def test_retained_multinode_other_allocated_host_cannot_qualify(multi):
    three_host_allocation(multi)
    identity = multi.submit(job(multi))
    task = multi._get(identity)
    task.process.wait(timeout=5)
    path = Path(str(task.scheduler_capture) + ".1")
    fields = path.read_text().splitlines()
    fields[2] = "nodeB"
    path.write_text("\n".join(fields) + "\n")
    result = multi.wait(identity)
    assert result["state"] == "invalid_scheduler_evidence"
    assert result["scheduler"]["step_error"] == "Worker nodes differ from requested node_names."


def test_terminal_must_match_request_even_if_worker_and_accounting_agree(multi, monkeypatch):
    multi.site = replace(multi.site, node_names=("nodeA",))
    (multi.site.work_root / "scontrol.out").write_text(facts(
        NumNodes="2", NodeList="node[A-B]", NumCPUs="228", Restarts="0",
        AllocTRES="cpu=228,mem=400G,node=2,gres/gpu=16"))
    receipt = multi.run(job(multi, resources={"nodes": 1}))
    terminal_control(multi, monkeypatch, ["nodeB"])
    with pytest.raises(HubError, match="Terminal host identity"):
        multi.terminal_from_receipt(receipt, multi.site.work_root / "wrong-terminal")
    changed = deepcopy(receipt)
    changed["scheduler"]["step"]["node_list"] = "nodeB"
    with pytest.raises(HubError, match="Terminal hosts differ from requested node_names"):
        multi.terminal_from_receipt(changed, multi.site.work_root / "aligned-wrong-host")
    assert not list(multi.site.work_root.glob("*/terminal.json"))
