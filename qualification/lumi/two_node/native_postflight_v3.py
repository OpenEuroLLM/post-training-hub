"""Read-only native checkpoint inspection plus a new serialized roundtrip artifact."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
import yaml

p = argparse.ArgumentParser()
p.add_argument("--handoff", type=Path, required=True)
p.add_argument("--base", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--resume-execution", type=Path, required=True)
p.add_argument("--world-size", type=int, default=2)
p.add_argument("--resume-step", type=int, default=100)
a = p.parse_args()
if not (1 <= a.world_size <= 16 and a.resume_step > 0):
    raise ValueError("Invalid world size or resume step")
output = a.output.resolve()
output.mkdir(exist_ok=False)
manifest = json.loads((a.handoff / "manifest.json").read_text())
config = yaml.safe_load((a.handoff / "config.yaml").read_text())
run = Path(manifest["run_directory"])
step = config["training"]["max_steps"]
checkpoint = run / "checkpoints" / f"checkpoint-{step}"
if manifest["simulation"] is not True:
    raise RuntimeError("Only synthetic handoffs accepted")
if not config["slurm"]["num_nodes"] * config["slurm"]["gpus_per_node"] == a.world_size:
    raise RuntimeError("Native configured world size differs")
if not (torch.cuda.is_available() and torch.cuda.device_count() == 1):
    raise RuntimeError("Need exactly one allocated GPU")
state = json.loads((checkpoint / "trainer_state.json").read_text())
if not state["global_step"] == step:
    raise RuntimeError("Postflight invariant failed: state['global_step'] == step")
prep = json.loads((run / "preparation-check.json").read_text())
if prep["exact_tokens_masks_and_labels"] is not True:
    raise RuntimeError("Postflight invariant failed: prep['exact_tokens_masks_and_labels'] is True")
reference = json.loads((a.handoff / "preparation.json").read_text())
expected_hash = hashlib.sha256((a.handoff / "preparation.json").read_bytes()).hexdigest()
if not prep["reference_sha256"] == expected_hash:
    raise RuntimeError("Postflight invariant failed: prep['reference_sha256'] == expected_hash")
receipt = json.loads(a.resume_execution.read_text())
if not (receipt["state"] == "completed" and receipt["exit_code"] == 0):
    raise RuntimeError(
        "Postflight invariant failed: receipt['state'] == 'completed' and receipt['exit_code'] == 0"
    )
combined = receipt["stdout"] + "\n" + receipt["stderr"]
wanted = f"resume_check PASSED at step {a.resume_step}: weights and optimizer state match on all {a.world_size} ranks."
if wanted not in combined:
    raise RuntimeError("Missing native weight/optimizer fingerprint validation")
fingers = [
    json.loads((checkpoint / "resume_check" / f"rank{i}.json").read_text())
    for i in range(a.world_size)
]
if not all((any((row["state"] for row in rank)) for rank in fingers)):
    raise RuntimeError("No optimizer state fingerprint observed")
model = (
    AutoModelForCausalLM.from_pretrained(
        str(checkpoint), local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    .to("cuda")
    .eval()
)
base = AutoModelForCausalLM.from_pretrained(
    str(a.base), local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
).eval()
base_state = base.state_dict()
changed = [
    name
    for name, value in model.state_dict().items()
    if not torch.equal(base_state[name], value.cpu())
]
if not changed:
    raise RuntimeError("Training did not change model bytes")
tokens = torch.tensor([reference["examples"][0]["input_ids"]], device="cuda")
with torch.no_grad():
    logits = model(tokens).logits[:, -1, :]
if not bool(torch.isfinite(logits).all()):
    raise RuntimeError("Nonfinite final forward")
model.save_pretrained(output / "roundtrip")
reloaded = (
    AutoModelForCausalLM.from_pretrained(
        str(output / "roundtrip"),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    .to("cuda")
    .eval()
)
with torch.no_grad():
    again = reloaded(tokens).logits[:, -1, :]
if not torch.equal(logits, again):
    raise RuntimeError("Roundtrip changed fixed-input logits")
result = {
    "schema_version": 1,
    "simulation": True,
    "real_gpu_execution": True,
    "scope": "synthetic_native_ddp_interrupt_resume_checkpoint",
    "world_size": a.world_size,
    "resumed_from_step": a.resume_step,
    "two_distinct_hosts_verified_by_this_probe": False,
    "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "handoff_id": manifest["handoff_id"],
    "checkpoint": str(checkpoint),
    "global_step": step,
    "exact_native_tokens_masks_labels": True,
    "preparation_sha256": expected_hash,
    "native_resume_check": wanted,
    "optimizer_fingerprints_ranks": len(fingers),
    "changed_parameter_tensors": len(changed),
    "checkpoint_forward_finite": True,
    "checkpoint_roundtrip_logits_exact": True,
    "logits_float32_sha256": hashlib.sha256(logits.float().cpu().numpy().tobytes()).hexdigest(),
    "device": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__,
    "hip_version": torch.version.hip,
    "scheduler": {
        key: os.environ[key]
        for key in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_STEP_GPUS", "ROCR_VISIBLE_DEVICES")
        if key in os.environ
    },
    "model_quality_claim": False,
    "release_eligible": False,
    "resume_claim": "Native weight/optimizer fingerprints matched within native tolerances",
    "resume_unverified": ["byte-identical tensors", "scheduler", "RNG", "sampler"],
}
(output / "postflight.json").write_text(json.dumps(result, indent=2, sort_keys=True))
print(json.dumps(result, indent=2, sort_keys=True))
