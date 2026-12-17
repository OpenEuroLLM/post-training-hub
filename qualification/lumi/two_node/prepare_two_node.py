"""Create a bounded standalone SFT run; cluster topology remains in site YAML."""

import argparse
import json
from pathlib import Path
import shutil

import yaml
from prelude_hub.sft_run import prepare_sft_run


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "hub", "retained", "site"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 100 <= args.checkpoint_step <= 5000:
        parser.error("Use a bounded checkpoint interval from 100 to 5000 steps.")
    site = yaml.safe_load(args.site.read_text())
    if (site["slurm"]["num_nodes"], site["slurm"]["gpus_per_node"]) != (2, 1):
        raise ValueError("This qualification requires two physical nodes and one GPU per node.")
    root = args.root.resolve()
    if args.resume:
        bindings = yaml.safe_load((root / "bindings.yaml").read_text())
        bindings.update(continuation="resume", resume_handoff=str(root / "handoff"))
        with (root / "resume-bindings.yaml").open("x") as stream:
            yaml.safe_dump(bindings, stream, sort_keys=False)
        result = prepare_sft_run(
            root / "sft/baseline/run.yaml", root / "resume-bindings.yaml", root / "resume-handoff"
        )
        print(json.dumps(result), flush=True)
        return
    root.mkdir(exist_ok=False)
    authored = root / "sft" / "baseline"
    shutil.copytree(args.hub / "models/prelude/next/sft/baseline", authored)
    descriptor = yaml.safe_load((authored / "run.yaml").read_text())
    descriptor["name"] = "synthetic-two-node-sft"
    (authored / "run.yaml").write_text(yaml.safe_dump(descriptor, sort_keys=False))
    model = yaml.safe_load((authored / "model.yaml").read_text())
    fixture = args.retained / "work/native-smoke-final"
    model.update(
        repository="OpenEuroLLM/post-training-hub:synthetic-Qwen3-fixture",
        revision=json.loads((fixture / "fixture.json").read_text())["source_commit"],
    )
    (authored / "model.yaml").write_text(yaml.safe_dump(model, sort_keys=False))
    config = yaml.safe_load((authored / "train.yaml").read_text())
    config["training"].update(
        effective_batch_size=2, max_steps=2 * args.checkpoint_step, gradient_checkpointing=False
    )
    config["checkpointing"].update(save_steps=args.checkpoint_step, save_total_limit=2)
    config["logging"]["logging_steps"] = 25
    config["debug"] = {"resume_check": True}
    (authored / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (root / "outputs").mkdir()
    bindings = {
        "schema_version": 2,
        "simulation": True,
        "post_training_checkout": str(args.retained / "work/native-upstream"),
        "model_path": str(fixture / "model"),
        "tokenizer_path": str(args.retained / "tokenizer-inputs/qwen"),
        "train_data": str(fixture / "synthetic.jsonl"),
        "chat_template": str(args.retained / "tokenizer-inputs/qwen3.jinja"),
        "output_root": str(root / "outputs"),
        "site_config": str(args.site.resolve()),
    }
    (root / "bindings.yaml").write_text(yaml.safe_dump(bindings, sort_keys=False))
    result = prepare_sft_run(authored / "run.yaml", root / "bindings.yaml", root / "handoff")
    (root / "fixture.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "simulation": True,
                "source": "Retained random Qwen3 fixture and two synthetic conversations",
                "checkpoint_step": args.checkpoint_step,
                "preparation": result,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
