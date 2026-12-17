"""Validate terminal accounting and a two-node GPU collective in one owned allocation."""

import argparse
import json
from pathlib import Path
from prelude_hub.execution import JobSpec, Site, SlurmAllocationBackend
from two_node_controller import observe_terminal, save

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, required=True)
p.add_argument("--site", type=Path, required=True)
p.add_argument("--allocation", required=True)
p.add_argument("--attempt", default="preflight-01")
a = p.parse_args()
root = a.root.resolve()
if Path(a.attempt).name != a.attempt or a.attempt in ("", ".", ".."):
    p.error("Use a fresh simple attempt name")
out = root / "evidence" / a.attempt
out.mkdir(exist_ok=False)
native = json.loads(a.site.read_text())
resources = {"nodes": 2, "cpus": 7, "gpus": 1, "memory_mb": 65536}
common = {
    "schema_version": 1,
    "name": "lumi-two-node-preflight",
    "scheduler": "slurm",
    "work_root": str(root),
    "storage_root": str(root / "evidence"),
    "partition": native["slurm"]["partition"],
    "account": native["slurm"]["account"],
    "resources": resources,
}
outer = Site.from_dict(common)
failed_dir = out / "failed-step"
failed_dir.mkdir()
backend = SlurmAllocationBackend(outer, a.allocation)
identifier = backend.submit(
    JobSpec(
        ("python3", str(Path(__file__).with_name("failed_step.py")), str(failed_dir)),
        failed_dir,
        resources=resources,
        timeout_seconds=60,
        simulation=True,
    )
)
receipt = backend.wait(identifier)
save(failed_dir / "execution.json", receipt)
terminal = observe_terminal(backend, identifier, failed_dir)
if not (receipt["state"] == "failed" and terminal["state"] == "FAILED"):
    raise RuntimeError(
        "Qualification predicate failed: receipt['state'] == 'failed' and terminal['state'] == 'FAILED'"
    )
if not (terminal["exit_code"]["status"] == 9):
    raise RuntimeError("Qualification predicate failed: terminal['exit_code']['status'] == 9")
if not (len(set(terminal["node_names"])) == 2):
    raise RuntimeError("Qualification predicate failed: len(set(terminal['node_names'])) == 2")
print("Deliberate failed-step terminal observation passed", flush=True)
worker = Site.from_dict(
    {
        **common,
        "container": native["container"]["image"],
        "container_runtime": native["container"]["runtime"],
        "container_options": [native["container"]["gpu_flag"]],
        "container_binds": native["container"]["bind_mounts"],
        "environment": {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "TMPDIR": "/hub-tmp",
            "XDG_CACHE_HOME": str(root / "cache"),
            "TORCH_HOME": str(root / "cache/torch"),
            "TORCH_EXTENSIONS_DIR": str(root / "cache/torch-extensions"),
            "TRITON_CACHE_DIR": str(root / "cache/triton"),
        },
    }
)
collective_dir = out / "collective"
collective_dir.mkdir()
backend = SlurmAllocationBackend(worker, a.allocation)
identifier = backend.submit(
    JobSpec(
        (
            "python3",
            str(Path(__file__).with_name("collective_probe.py")),
            "--master",
            terminal["node_names"][0],
            "--port",
            str(18000 + int(a.allocation) % 10000),
            "--output",
            str(collective_dir),
        ),
        collective_dir,
        resources=resources,
        timeout_seconds=240,
        simulation=True,
    )
)
receipt = backend.wait(identifier)
save(collective_dir / "execution.json", receipt)
print(receipt["state"], receipt["stdout"][-5000:], receipt["stderr"][-5000:], flush=True)
terminal = observe_terminal(backend, identifier, collective_dir)
if not (receipt["state"] == "completed" and terminal["state"] == "COMPLETED"):
    raise RuntimeError(
        "Qualification predicate failed: receipt['state'] == 'completed' and terminal['state'] == 'COMPLETED'"
    )
rank_results = [
    json.loads((collective_dir / f"collective-rank-{rank}.json").read_text()) for rank in range(2)
]
if not (all(row["status"] == "passed" and row["sum"] == 3.0 for row in rank_results)):
    raise RuntimeError(
        "Qualification predicate failed: all(row['status'] == 'passed' and row['sum'] == 3.0 for row in rank_results)"
    )
save(
    out / "result.json",
    {
        "status": "passed",
        "simulation": True,
        "real_gpu_execution": True,
        "nodes": terminal["node_names"],
        "failed_step_terminal_verified": True,
        "gpu_collective_verified": True,
    },
)
