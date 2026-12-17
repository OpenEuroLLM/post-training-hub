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
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": "sha256:" + hashlib.sha256(raw).hexdigest()}


def freeze(hub, output):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(hub), *args])

    if git("status", "--porcelain", "--untracked-files=all").strip():
        raise ValueError("Commit the complete candidate before freezing its source.")
    names = git("ls-files", "-z").decode().strip("\0").split("\0")
    files = {name: pin(hub / name) for name in names}
    write(output, {"commit": git("rev-parse", "HEAD").decode().strip(), "files": files})


def inputs(root, retained, site, checkpoint_step=100):
    if not 100 <= checkpoint_step <= 1000:
        raise ValueError("Use a checkpoint interval between 100 and 1000 steps.")
    native = json.loads(site.read_text())
    if (native["slurm"]["num_nodes"], native["slurm"]["gpus_per_node"]) != (2, 1):
        raise ValueError("This qualification requires two nodes and one GPU per node.")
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
        "training": {"max_steps": 2 * checkpoint_step, "learning_rate": 1e-5, "effective_batch_size": 2,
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
        "fixture": str(fixture), "source": "Retained random Qwen3 and two synthetic conversations"})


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
    args = parser.parse_args()
    if args.action == "source":
        freeze(args.hub.resolve(), args.output.resolve())
    else:
        inputs(args.root.resolve(), args.retained.resolve(), args.site.resolve(), args.checkpoint_step)


if __name__ == "__main__":
    main()
