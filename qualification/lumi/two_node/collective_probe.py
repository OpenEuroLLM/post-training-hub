"""Small cross-host GPU collective with independently checkable rank evidence."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import socket
import torch
import torch.distributed as dist

p = argparse.ArgumentParser()
p.add_argument("--master", required=True)
p.add_argument("--port", type=int, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
rank = int(os.environ["SLURM_PROCID"])
world = int(os.environ["SLURM_STEP_NUM_TASKS"])
if not (world == 2 and rank in (0, 1)):
    raise RuntimeError("Qualification predicate failed: world == 2 and rank in (0, 1)")
if not (torch.cuda.is_available() and torch.cuda.device_count() == 1):
    raise RuntimeError(
        "Qualification predicate failed: torch.cuda.is_available() and torch.cuda.device_count() == 1"
    )
torch.cuda.set_device(0)
identity = {
    "rank": rank,
    "hostname": socket.gethostname(),
    "node_name": os.environ["SLURMD_NODENAME"],
    "device_count": torch.cuda.device_count(),
    "device": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "rccl": list(torch.cuda.nccl.version()),
    "environment": {
        key: os.environ.get(key)
        for key in (
            "SLURM_JOB_ID",
            "SLURM_STEP_ID",
            "SLURM_STEP_GPUS",
            "ROCR_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "NCCL_SOCKET_IFNAME",
            "NCCL_NET",
            "FI_PROVIDER",
            "NCCL_NET_GDR_LEVEL",
        )
    },
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
print(json.dumps({"stage": "before_collective", **identity}), flush=True)
dist.init_process_group(
    "nccl",
    init_method=f"tcp://{a.master}:{a.port}",
    rank=rank,
    world_size=world,
    timeout=timedelta(seconds=90),
)
value = torch.tensor([rank + 1.0], device="cuda")
dist.all_reduce(value)
torch.cuda.synchronize()
if not (value.item() == 3.0):
    raise RuntimeError("Qualification predicate failed: value.item() == 3.0")
identities = [None] * world
dist.all_gather_object(identities, identity)
if not (len({entry["hostname"].split(".")[0] for entry in identities}) == 2):
    raise RuntimeError(
        "Qualification predicate failed: len({entry['hostname'].split('.')[0] for entry in identities}) == 2"
    )
if not ({entry["rank"] for entry in identities} == {0, 1}):
    raise RuntimeError(
        "Qualification predicate failed: {entry['rank'] for entry in identities} == {0, 1}"
    )
result = {
    "schema_version": 1,
    "status": "passed",
    "simulation": True,
    "real_gpu_execution": True,
    "rank": rank,
    "world_size": world,
    "sum": value.item(),
    "identities": identities,
    "claim": "Two distinct physical workers completed this bounded RCCL collective.",
}
with (a.output / f"collective-rank-{rank}.json").open("x") as stream:
    json.dump(result, stream, indent=2)
dist.barrier()
dist.destroy_process_group()
print(json.dumps(result), flush=True)
