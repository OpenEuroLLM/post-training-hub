"""Create bounded JSON inputs or pin a clean candidate; never launches work."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def pin(path):
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        while raw := stream.read(1024 * 1024):
            digest.update(raw)
            size += len(raw)
    return {"bytes": size, "sha256": "sha256:" + digest.hexdigest()}


def freeze(hub, output):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(hub), *args])

    if git("status", "--porcelain", "--untracked-files=all").strip():
        raise ValueError("Commit the complete candidate before freezing its source.")
    names = git("ls-files", "-z").decode().strip("\0").split("\0")
    files = {name: pin(hub / name) for name in names}
    write(output, {"commit": git("rev-parse", "HEAD").decode().strip(), "files": files})


def inputs(root, retained, site, checkpoint_step=100):
    positive(checkpoint_step, "checkpoint interval")
    native = json.loads(site.read_text())
    nodes = positive(native["slurm"]["num_nodes"], "nodes")
    gpus = positive(native["slurm"]["gpus_per_node"], "gpus_per_node")
    fixture = retained / "work/native-smoke-final"
    revision = json.loads((fixture / "fixture.json").read_text())["source_commit"]
    root.mkdir(parents=True, exist_ok=False)
    (root / "outputs").mkdir()
    write(root / "sft/run.yaml", {"schema_version": 1, "kind": "sft_run",
        "name": "synthetic-native-interface", "model": "model.yaml", "native_config": "train.yaml",
        "owner": {"repository": "OpenEuroLLM/post-training", "revision": "dc94ffcd228bf504d74449dfb1d77ea52f2870c2"}})
    write(root / "sft/model.yaml", {"schema_version": 1, "kind": "model",
        "repository": "OpenEuroLLM/post-training-hub:synthetic-Qwen3-fixture", "revision": revision,
        "tokenizer": {"repository": "openeurollm/tokenizer-256k", "revision": "94bae05cf351c4feb435d6a73c2aa8edfd88ae04"},
        "chat_template": {"repository": "OpenEuroLLM/post-training", "revision": "491f3a402f610a92889f396e8c5dac6115e4a5ce",
            "path": "src/post_training/chat_templates/templates/qwen3.jinja", "sha256": "9c0479e87a6a3445c3b2a0c11827a3fa2604175874f297aca9efa92101a8cd56"}})
    write(root / "sft/train.yaml", {"method": "sft", "backend": "trl", "offline": True, "prefetch_assets": False,
        "model": {"dtype": "bfloat16", "attn_implementation": "sdpa"},
        "training": {"max_steps": 2 * checkpoint_step, "learning_rate": 1e-5, "effective_batch_size": nodes * gpus,
            "per_device_train_batch_size": 1, "gradient_checkpointing": False, "bf16": True, "seed": 42,
            "use_liger_kernel": False},
        "sft": {"max_seq_length": 512, "packing": False, "dataset_num_proc": 1, "truncated_span_action": "drop"},
        "checkpointing": {"save_steps": checkpoint_step, "save_total_limit": 2, "inference_checkpoint_steps": None},
        "data": {"num_proc": 1}, "accelerate": {"mixed_precision": "bf16", "use_deepspeed": False, "dynamo_backend": "no"},
        "logging": {"report_to": [], "logging_steps": 10}, "deepspeed": None, "debug": {"resume_check": True}})
    write(root / "bindings.json", {"schema_version": 2, "simulation": True,
        "post_training_checkout": str(retained / "work/native-upstream"), "model_path": str(fixture / "model"),
        "tokenizer_path": str(retained / "tokenizer-inputs/qwen"), "train_data": str(fixture / "synthetic.jsonl"),
        "chat_template": str(retained / "tokenizer-inputs/qwen3.jinja"), "output_root": str(root / "outputs"),
        "site_config": str(site)})
    write(root / "fixture.json", {"simulation": True, "checkpoint_step": checkpoint_step,
        "nodes": nodes, "gpus_per_node": gpus, "final_step": 2 * checkpoint_step,
        "fixture": str(fixture), "source": "Retained random Qwen3 and two synthetic conversations"})


def positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(name + " must be a positive integer.")
    return value


def configured(root, run, bindings, *, checkpoint_step, final_step, nodes, gpus_per_node,
               timeout_seconds=780, drain_timeout_seconds=180):
    """Describe a trial using an existing authored run without changing its science."""
    for name, value in {"checkpoint_step": checkpoint_step, "final_step": final_step,
                        "nodes": nodes, "gpus_per_node": gpus_per_node,
                        "timeout_seconds": timeout_seconds, "drain_timeout_seconds": drain_timeout_seconds}.items():
        positive(value, name)
    if final_step <= checkpoint_step:
        raise ValueError("Final step must follow the interrupted checkpoint.")
    values = json.loads(bindings.read_text())
    output = Path(values["output_root"])
    if not output.is_absolute():
        output = (bindings.parent / output).resolve()
    if not run.exists() or list((output / ".hub-sft-attempts").glob("*")):
        raise ValueError("Use an existing authored run and a fresh output root.")
    simulation = values.get("simulation")
    if simulation is not None and type(simulation) is not bool:
        raise ValueError("simulation must be a boolean or null (unclassified).")
    validate_schedule(run, checkpoint_step, final_step)
    root.mkdir(parents=True, exist_ok=False)
    write(root / "fixture.json", {"run": str(run.resolve()), "bindings": str(bindings.resolve()),
        "output_root": str(output), "simulation": simulation, "nodes": nodes,
        "gpus_per_node": gpus_per_node, "checkpoint_step": checkpoint_step,
        "final_step": final_step, "timeout_seconds": timeout_seconds,
        "drain_timeout_seconds": drain_timeout_seconds})


def validate_schedule(run, checkpoint_step, final_step):
    """Setup uses PyYAML; the running controller remains standard-library only."""
    import yaml
    authored = run / "run.yaml" if run.is_dir() else run
    document = yaml.safe_load(authored.read_text())
    native = (authored.parent / document["native_config"]).resolve()
    if not native.is_relative_to(authored.parent.resolve()):
        raise ValueError("Native configuration must stay inside the authored run directory.")
    config = yaml.safe_load(native.read_text())
    if config["training"]["max_steps"] != final_step or config["checkpointing"]["save_steps"] != checkpoint_step:
        raise ValueError("Trial checkpoint and final steps must match the authored native schedule.")
    retained = config["checkpointing"].get("save_total_limit")
    needed = (final_step + checkpoint_step - 1) // checkpoint_step
    if retained is not None and (type(retained) is not int or retained < needed):
        raise ValueError("Checkpoint retention would remove the original resume parent.")
    if config.get("debug", {}).get("resume_check") is not True:
        raise ValueError("Enable native debug.resume_check for this qualification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    source = commands.add_parser("source")
    source.add_argument("--hub", type=Path, required=True)
    source.add_argument("--output", type=Path, required=True)
    setup = commands.add_parser("inputs")
    for name in ("root", "retained", "site"):
        setup.add_argument("--" + name, type=Path, required=True)
    setup.add_argument("--checkpoint-step", type=int, default=100)
    existing = commands.add_parser("configured", help="Qualify an existing authored SFT run")
    for name in ("root", "run", "bindings"):
        existing.add_argument("--" + name, type=Path, required=True)
    for name in ("checkpoint-step", "final-step", "nodes", "gpus-per-node"):
        existing.add_argument("--" + name, type=int, required=True)
    existing.add_argument("--timeout-seconds", type=int, default=780)
    existing.add_argument("--drain-timeout-seconds", type=int, default=180)
    args = parser.parse_args()
    if args.action == "source":
        freeze(args.hub.resolve(), args.output.resolve())
    elif args.action == "inputs":
        inputs(args.root.resolve(), args.retained.resolve(), args.site.resolve(), args.checkpoint_step)
    else:
        configured(args.root.resolve(), args.run.resolve(), args.bindings.resolve(),
                   checkpoint_step=args.checkpoint_step, final_step=args.final_step,
                   nodes=args.nodes, gpus_per_node=args.gpus_per_node,
                   timeout_seconds=args.timeout_seconds, drain_timeout_seconds=args.drain_timeout_seconds)


if __name__ == "__main__":
    main()
