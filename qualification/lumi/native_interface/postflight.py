"""Verify an attempt and reload its checkpoint or an explicit HF export on one GPU.

Run inside the chosen native worker image. This is a short checkpoint probe,
not a context-capacity test, evaluator, or exact optimizer/RNG restoration claim.
An explicit export uses the attempt only as a token reference, not ancestry proof.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

from controller import checkpoint_ready, identity, inspect_collection, inspect_logs, inventory, pin, positive, read, require, save


def pinned(root, name, expected):
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts,
            "Pinned path must stay within its evidence directory.")
    path = root / relative
    require(path.resolve().is_relative_to(root.resolve()) and path.is_file(),
            "Pinned evidence file is absent or escapes its directory: " + name)
    require(pin(path) == expected, "Pinned evidence bytes changed: " + name)
    return path


def reference_tokens(handoff, manifest, probe_tokens):
    """Verify the complete reference while materializing only its first example."""
    positive(probe_tokens, "probe_tokens")
    path = pinned(handoff, "preparation.json", manifest["files"]["preparation.json"])
    reference = read(path)
    version = reference.get("schema_version")
    require(type(version) is int and version in (1, 2), "Unsupported preparation reference schema.")
    if version == 2:
        name, expected = reference["examples_file"], reference["examples_pin"]
        require(expected == manifest["files"].get(name), "Preparation sidecar pin differs from the handoff.")
        examples = pinned(handoff, name, expected)
        first, count = None, 0
        with examples.open() as stream:
            for line in stream:
                example = json.loads(line)
                if first is None:
                    first = example
                count += 1
        require(count == reference["example_count"] and count > 0, "Preparation sidecar count differs.")
    else:
        require(bool(reference["examples"]), "Preparation reference has no examples.")
        first = reference["examples"][0]
    tokens = first["input_ids"]
    require(isinstance(tokens, list) and tokens and all(type(token) is int and token >= 0 for token in tokens),
            "Probe needs nonempty nonnegative integer input IDs.")
    return tokens[:probe_tokens], pin(path)


def inspect_attempt(attempt, resume_step, probe_tokens):
    """Bind the probe to collected public-worker evidence and the frozen recipe."""
    if resume_step is not None:
        positive(resume_step, "resume_step")
    handoff = attempt / "handoff"
    manifest = read(handoff / "manifest.json")
    require(manifest["handoff_id"] == identity({key: value for key, value in manifest.items() if key != "handoff_id"}),
            "Handoff identity differs.")
    require(manifest["schema_version"] == 2 and manifest["continuation"] in {"fresh", "resume"},
            "Probe requires a public native handoff.")
    if resume_step is not None:
        require(manifest["continuation"] == "resume" and manifest["parent_handoff_id"],
                "Resume verification requires a public resumed handoff.")
    import yaml
    config = yaml.safe_load(pinned(handoff, "config.yaml", manifest["files"]["config.yaml"]).read_text())
    nodes = positive(config["slurm"]["num_nodes"], "nodes")
    gpus = positive(config["slurm"]["gpus_per_node"], "gpus_per_node")
    world_size = nodes * gpus
    simulation = manifest.get("simulation")
    require(simulation is None or type(simulation) is bool, "Handoff simulation must be boolean or unclassified.")
    report, receipt, terminal = inspect_collection(attempt, "completed", nodes=nodes,
                                                  gpus_per_node=gpus, simulation=simulation)
    require(report["handoff_id"] == manifest["handoff_id"] and report["run_directory"] == manifest["run_directory"],
            "Collection belongs to a different handoff or native run.")
    require(report["retained_files"]["handoff/manifest.json"] == pin(handoff / "manifest.json"),
            "Collected handoff manifest differs.")
    wanted = (f"resume_check PASSED at step {resume_step}: weights and optimizer state match on all {world_size} ranks."
              if resume_step is not None else None)
    inspect_logs(attempt, wanted, nodes=nodes)
    run = Path(manifest["run_directory"])
    step = positive(config["training"]["max_steps"], "max_steps")
    if resume_step is not None:
        require(step > resume_step, "Final target must follow the resume checkpoint.")
    checkpoint = run / "checkpoints" / f"checkpoint-{step}"
    prefix = str(checkpoint.relative_to(run)) + "/"
    expected = {name.removeprefix(prefix): value for name, value in report["files"].items() if name.startswith(prefix)}
    require(expected and inventory(checkpoint) == expected, "Checkpoint membership or bytes differ from the collection.")
    trainer_step = read(checkpoint / "trainer_state.json").get("global_step")
    require(type(trainer_step) is int and trainer_step == step,
            "Saved trainer step differs from the final checkpoint target.")
    if resume_step is not None:
        require(checkpoint_ready(checkpoint, step, world_size), "Final checkpoint lacks complete per-rank optimizer fingerprints.")
        require(checkpoint_ready(run / "checkpoints" / f"checkpoint-{resume_step}", resume_step, world_size),
                "Original resume checkpoint lacks complete per-rank optimizer fingerprints.")
    prep = read(pinned(run, "preparation-check.json", report["files"]["preparation-check.json"]))
    tokens, reference_pin = reference_tokens(handoff, manifest, probe_tokens)
    require(prep["exact_tokens_masks_and_labels"] is True
            and prep["reference_sha256"] == reference_pin["sha256"].removeprefix("sha256:"),
            "Native preparation check does not match this reference.")
    evidence = {"schema_version": 1, "simulation": simulation, "release_eligible": False,
        "scope": "native_checkpoint_short_forward_roundtrip", "handoff_id": manifest["handoff_id"],
        "collection_id": report["collection_id"], "checkpoint": str(checkpoint),
        "checkpoint_files": expected, "global_step": step, "resumed_from_step": resume_step,
        "nodes": nodes, "gpus_per_node": gpus, "world_size": world_size,
        "distinct_physical_hosts": terminal["node_names"], "training_job_id": receipt["job_id"],
        "exact_native_tokens_masks_labels": True, "preparation_pin": reference_pin,
        "probe_token_limit": probe_tokens, "probe_token_count": len(tokens),
        "probe_input_sha256": identity(tokens), "native_resume_check": wanted,
        "optimizer_fingerprints_ranks": world_size if resume_step is not None else 0,
        "native_resume_fingerprints_verified": resume_step is not None,
        "resume_claim": ("Native aggregate weight/optimizer fingerprints matched within native tolerances"
                         if resume_step is not None else None),
        "unverified": ["tensor-byte restoration", "in-memory scheduler/RNG/sampler restoration",
                       "training changed model parameters", "full-context capacity", "quality", "cross-cluster parity"]
                      + (["weight/optimizer restoration not requested"] if resume_step is None else [])}
    return checkpoint, tokens, evidence


def roundtrip(checkpoint, tokens, output, *, torch, model_class):
    """Keep only one model resident; never ask the model for all-token logits."""
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Need exactly one allocated GPU.")
    input_ids = torch.tensor([tokens], device="cuda")

    def load(path):
        model, loading = model_class.from_pretrained(str(path), local_files_only=True, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa", output_loading_info=True)
        require(all(not loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
                "Checkpoint did not load cleanly: " + json.dumps(loading, default=str))
        require({parameter.dtype for parameter in model.parameters() if parameter.is_floating_point()} == {torch.bfloat16},
                "Loaded model parameter dtype differs from the BF16 probe.")
        require(model.config._attn_implementation == "sdpa", "Loaded attention implementation differs from SDPA.")
        return model.to("cuda").eval()

    def forward(model):
        with torch.no_grad():
            # A backend without this argument fails; there is no full-logits fallback.
            logits = model(input_ids=input_ids, logits_to_keep=1).logits
        require(tuple(logits.shape[:2]) == (1, 1), "Model did not return exactly one position's logits.")
        require(bool(torch.isfinite(logits).all()), "Checkpoint forward contains nonfinite logits.")
        return logits.detach().cpu()

    torch.cuda.reset_peak_memory_stats()
    model = load(checkpoint)
    logits = forward(model)
    destination = output / "roundtrip"
    model.save_pretrained(destination)
    first_peak = torch.cuda.max_memory_allocated()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    reloaded = load(destination)
    again = forward(reloaded)
    second_peak = torch.cuda.max_memory_allocated()
    del reloaded
    gc.collect()
    torch.cuda.empty_cache()
    require(torch.equal(logits, again), "Roundtrip changed fixed-input logits.")
    return {"real_gpu_execution": True, "checkpoint_forward_finite": True,
            "checkpoint_roundtrip_logits_exact": True, "logits_to_keep": 1,
            "logits_float32_sha256": hashlib.sha256(logits.float().numpy().tobytes()).hexdigest(),
            "roundtrip_files": inventory(destination),
            "probe_memory_allocated_bytes": {"load_forward_save_peak": first_peak, "reload_forward_peak": second_peak},
            "probe_dtype": "bfloat16", "probe_attention": "sdpa", "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__), "hip_version": torch.version.hip}


def export_inventory(checkpoint):
    """Include every shard the HF loader may select in the recorded file set."""
    require(checkpoint.is_dir() and (checkpoint / "config.json").is_file(),
            "Select an existing HF export directory containing config.json.")
    files = inventory(checkpoint)
    require("adapter_config.json" not in files,
            "Select a standalone HF export; adapter base-model dependencies are not covered.")
    indexes = {"model.safetensors.index.json", "pytorch_model.bin.index.json"}
    require(bool(({"model.safetensors", "pytorch_model.bin"} | indexes) & files.keys()),
            "HF export has no supported weights or shard index.")
    for name in indexes & files.keys():
        mapping = read(checkpoint / name).get("weight_map")
        require(isinstance(mapping, dict) and bool(mapping), "HF shard index needs a nonempty weight_map.")
        require(all(isinstance(shard, str) and shard in files for shard in mapping.values()),
                "HF shard references escape or are missing from the recorded export files; "
                "materialize the referenced shards inside the export directory.")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--export", type=Path,
                        help="Probe an explicit HF export using this attempt's reference tokens")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-step", type=int, help="Also require nonempty native restoration fingerprints and new resume logs")
    parser.add_argument("--probe-tokens", type=int, default=64)
    args = parser.parse_args()
    output = args.output.resolve()
    require(not output.exists(), "Choose a new postflight output directory.")
    sources = {"worker_pin": Path(__file__), "controller_pin": Path(__file__).with_name("controller.py")}
    source_pins = {name: pin(path) for name, path in sources.items()}
    checkpoint, tokens, evidence = inspect_attempt(args.attempt.resolve(), args.resume_step, args.probe_tokens)
    require(not output.is_relative_to(checkpoint.parent.parent)
            and not output.is_relative_to(args.attempt.resolve()),
            "Keep postflight outputs outside the original native run and attempt.")
    reference = checkpoint, tokens, evidence
    if args.export is not None:
        checkpoint = args.export.resolve()
        require(not output.is_relative_to(checkpoint), "Keep postflight outputs outside the export.")
        evidence = {
            "schema_version": 1, "scope": "explicit_hf_export_short_forward_roundtrip",
            # A real reference does not establish this separately selected export's ancestry.
            "simulation": True if reference[2]["simulation"] is True else None,
            "release_eligible": False, "checkpoint": str(checkpoint),
            "checkpoint_files": export_inventory(checkpoint), "reference_attempt": reference[2],
            "probe_token_count": len(tokens), "probe_input_sha256": identity(tokens),
            "unverified": ["export ancestry", "export weights correspond to trainer weights",
                           "trainer-logit agreement", "vLLM serving", "full-context capacity",
                           "model quality", "cross-cluster parity"],
        }
    output.mkdir(parents=True, exist_ok=False)
    save(output / "inputs.json", evidence)
    import torch
    from transformers import AutoModelForCausalLM
    result = {**evidence, **roundtrip(checkpoint, tokens, output, torch=torch, model_class=AutoModelForCausalLM),
              "transformers_version": importlib.metadata.version("transformers"),
              **source_pins,
              "scheduler": {key: os.environ[key] for key in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_STEP_GPUS", "ROCR_VISIBLE_DEVICES") if key in os.environ}}
    require(inspect_attempt(args.attempt.resolve(), args.resume_step, args.probe_tokens)
            == reference, "Postflight inputs changed during the GPU roundtrip.")
    if args.export is not None:
        require(export_inventory(checkpoint) == evidence["checkpoint_files"],
                "Export inputs changed during the GPU roundtrip.")
    require({name: pin(path) for name, path in sources.items()} == source_pins,
            "Postflight source changed during the GPU roundtrip.")
    save(output / "postflight.json", result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
