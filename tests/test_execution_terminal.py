"""Terminal accounting is an explicit, independently checked post-process step."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import _slurm_allocation
from prelude_hub.execution_evidence import validate_terminal_step
from prelude_hub.identity import digest
from test_execution_gpu_slurm import cluster as cluster, facts, job


def certificate(**changes):
    return dict(
        schema_version=1,
        job_id="42",
        step_id="3",
        restart_count=0,
        state="COMPLETED",
        exit_code={"status": 0, "signal": 0},
        ended_at="2026-12-17T16:00:00+00:00",
        node_names=["nodeA"],
        observation_sha256="sha256:" + "0" * 64,
        proctrack="proctrack/cgroup",
        **changes,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("job_id", "0"),
        ("step_id", "batch"),
        ("restart_count", True),
        ("restart_count", -1),
        ("state", "RUNNING"),
        ("state", "PENDING"),
        ("exit_code", {"status": 0}),
        ("exit_code", {"status": 1, "signal": 0}),
        ("exit_code", {"status": False, "signal": 0}),
        ("ended_at", "Unknown"),
        ("ended_at", "2026-12-17T16:00:00"),
        ("node_names", []),
        ("node_names", ["nodeA", "nodeA"]),
        ("node_names", ["bad/name"]),
        ("node_names", [1]),
        ("observation_sha256", "bad"),
        ("proctrack", "proctrack/linuxproc"),
    ],
)
def test_terminal_validator_rejects_incomplete_or_nonterminal_claims(field, value):
    record = certificate()
    record[field] = value
    with pytest.raises(HubError):
        validate_terminal_step(record)


def test_failed_terminal_step_remains_usable_failure_evidence():
    record = certificate()
    record.update(state="CANCELLED", exit_code={"status": 0, "signal": 9})
    assert validate_terminal_step(record) == record
    with pytest.raises(HubError):
        validate_terminal_step([])


@pytest.fixture
def terminal(cluster, monkeypatch):
    (cluster.site.work_root / "scontrol.out").write_text(facts(Restarts="0"))
    identity = cluster.submit(job(cluster))
    cluster.wait(identity)
    mode = {
        "accounting": "42.3|COMPLETED|0:0|2026-12-17T16:00:00|nodeA|1|1\n",
        "hostnames": "nodeA\n",
        "configuration": "ProctrackType = proctrack/cgroup\n",
    }

    def control(argv, **kwargs):
        key = (
            "accounting"
            if argv[0] == "sacct"
            else "hostnames"
            if argv[2] == "hostnames"
            else "configuration"
        )
        return SimpleNamespace(stdout=mode[key], stderr="", returncode=mode.get(key + "_exit", 0))

    monkeypatch.setattr(cluster, "_control", control)
    return cluster, identity, mode


def test_terminal_observation_retains_raw_evidence_and_does_not_mutate_process_receipt(terminal):
    backend, identity, mode = terminal
    before = deepcopy(backend.wait(identity))
    result = backend.terminal_step(identity)
    assert result["state"] == "COMPLETED" and result["node_names"] == ["nodeA"]
    assert backend.wait(identity) == before
    assert len(list(backend.site.work_root.glob("*.terminal-*/terminal.json"))) == 1
    assert len(list(backend.site.work_root.glob("*.terminal-*/accounting.stdout"))) == 1
    mode["accounting"] = mode["accounting"].replace("COMPLETED|0:0", "CANCELLED by 123|0:9")
    assert backend.terminal_step(identity)["state"] == "CANCELLED"


@pytest.mark.parametrize(
    "changes",
    [
        {"accounting": ""},
        {"accounting": "42.3|partial"},
        {"accounting": "42.3|x\n42.3|x\n"},
        {"accounting_exit": 1},
        {"accounting": "42.3|COMPLETED|0:0|2026-12-17T16:00:00|nodeA|2|1\n"},
        {"accounting": "42.3|COMPLETED|0:0|2026-12-17T16:00:00|nodeA|1|2\n"},
        {"hostnames_exit": 1},
        {"configuration_exit": 1},
        {"hostnames": "nodeB\n"},
        {"configuration": ""},
        {"configuration": "ProctrackType = a\nProctrackType = b\n"},
        {"accounting": "42.3|COMPLETED|unknown|2026-12-17T16:00:00|nodeA|1|1\n"},
        {"accounting": "42.3|RUNNING|0:0|Unknown|nodeA|1|1\n"},
        {"accounting": "42.3||0:0|2026-12-17T16:00:00|nodeA|1|1\n"},
    ],
)
def test_terminal_observation_failures_never_relaunch(terminal, changes):
    backend, identity, mode = terminal
    mode.update(changes)
    with pytest.raises(HubError):
        backend.terminal_step(identity)
    assert not list(backend.site.work_root.glob("*.terminal-*/terminal.json"))


def test_terminal_needs_wait_and_observed_identity(cluster):
    identity = cluster.submit(job(cluster))
    with pytest.raises(HubError, match="Wait"):
        cluster.terminal_step(identity)
    cluster.wait(identity)
    with pytest.raises(HubError, match="restart"):
        cluster.terminal_step(identity)
    cluster._get(identity).scheduler["allocation"]["restart_count"] = 0
    cluster._get(identity).scheduler["step"] = None
    with pytest.raises(HubError, match="worker identity"):
        cluster.terminal_step(identity)
    with pytest.raises(HubError, match="restart"):
        _slurm_allocation(facts(Restarts="bad"), "42", cluster.site, cluster.site.resources)


def test_multi_node_terminal_certificate(terminal):
    backend, identity, mode = terminal
    task = backend._get(identity)
    task.resources = {**task.resources, "nodes": 2}
    task.receipt["resources"] = task.resources
    task.scheduler["allocation"].update(node_count=2, node_list="node[A-B]", nodes=["nodeA", "nodeB"])
    original = task.scheduler["step"]
    task.scheduler["step"] = {
        "job_id": "42", "step_id": "3", "node_list": "nodeA,nodeB", "node_count": 2,
        "restart_count": 0, "observation_sha256": digest([original["observation_sha256"]] * 2),
        "nodes": [{"node_id": rank, "node_name": host, "cpus": original["cpus"],
                   "gpu_ids": original["gpu_ids"], "observation_sha256": original["observation_sha256"]}
                  for rank, host in enumerate(["nodeA", "nodeB"])],
    }
    mode["accounting"] = "42.3|COMPLETED|0:0|2026-12-17T16:00:00|node[A-B]|2|2\n"
    mode["hostnames"] = "nodeA\nnodeB\n"
    assert backend.terminal_step(identity)["node_names"] == ["nodeA", "nodeB"]
