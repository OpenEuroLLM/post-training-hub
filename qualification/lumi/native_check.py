"""Inspect actual native preprocessing and checkpoint behavior without training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def final_stop_supervised(labels, eos_token_id):
    targets = [value for value in labels if value != -100]
    return bool(targets) and targets[-1] == eos_token_id


def inspect(handoff, upstream, output):
    import torch
    from transformers import AutoModelForCausalLM

    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(upstream / "src"))
    from post_training.chat_templates.registry import register_chat_template
    from post_training.config import PostTrainingConfig
    from post_training.methods.sft import build_sft_trainer

    config = PostTrainingConfig.load(handoff / "config.yaml")
    register_chat_template(config.data.chat_template, str(handoff / "effective-template.jinja"))
    trainer = build_sft_trainer(config, output / "inspection")
    expected = json.loads((handoff / "preparation.json").read_text())["examples"]
    rows = [{name: row[name] for name in ("input_ids", "assistant_masks", "labels")}
            for row in trainer.train_dataset]
    with (output / "native-preprocessing.json").open("x") as stream:
        stream.write(json.dumps(rows, indent=2) + "\n")
    def signature(row):
        return tuple(row["input_ids"]), tuple(row["assistant_masks"])
    require(Counter(map(signature, rows)) == Counter(map(signature, expected)),
            "Native loader/TRL tokens or masks differ from the retained preparation.")
    batch = trainer.data_collator(list(trainer.train_dataset))
    for index, row in enumerate(rows):
        labels = [token if mask else -100
                  for token, mask in zip(row["input_ids"], row["assistant_masks"], strict=True)]
        require(row["labels"] == labels, "TRL stored labels differ from the expected supervision.")
        require(batch["labels"][index][:len(labels)].tolist() == labels,
                "The native collator changed supervised labels.")
        require(all(value == -100 for value in batch["labels"][index][len(labels):].tolist()),
                "The native collator supervises padding tokens.")
        require(final_stop_supervised(labels, trainer.processing_class.eos_token_id),
                "The final assistant stop token is not supervised.")
    manifest = json.loads((handoff / "manifest.json").read_text())
    checkpoint = Path(manifest["run_directory"]) / "checkpoints" / f"checkpoint-{config.training.max_steps}"
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Checkpoint inspection requires one allocated GPU.")
    recovered = AutoModelForCausalLM.from_pretrained(str(checkpoint), local_files_only=True,
                                                   dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    trained = recovered.state_dict()
    base = trainer.model.state_dict()
    weights_changed = any(not torch.equal(base[name].to(value.device, dtype=value.dtype), value)
                          for name, value in trained.items())
    require(weights_changed, "The final checkpoint has no observed parameter update.")
    tokens = torch.tensor([expected[0]["input_ids"]], device="cuda")
    with torch.no_grad():
        logits = recovered(tokens).logits[:, -1, :]
    require(bool(torch.isfinite(logits).all()), "Checkpoint forward produced nonfinite logits.")
    recovered.save_pretrained(output / "roundtrip")
    reloaded = AutoModelForCausalLM.from_pretrained(str(output / "roundtrip"), local_files_only=True,
                                                  dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    with torch.no_grad():
        again = reloaded(tokens).logits[:, -1, :]
    equal = bool(torch.equal(logits, again))
    require(equal, "Checkpoint serialization/reload changed fixed-input logits.")
    result = {"schema_version": 1, "scope": "synthetic_native_training_smoke", "simulation": True,
              "worker_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "handoff_id": manifest["handoff_id"], "training_owner": manifest["training_owner"],
              "preparation_sha256": "sha256:" + hashlib.sha256((handoff / "preparation.json").read_bytes()).hexdigest(),
              "native_examples": rows, "exact_preprocessing": True, "exact_collator_labels": True,
              "all_final_stop_tokens_supervised": True, "weights_changed": weights_changed,
              "checkpoint_forward_finite": True, "checkpoint_roundtrip_equal": equal,
              "logit_shape": list(logits.shape), "logit_sample": logits[0, :8].float().cpu().tolist(),
              "logits_float32_sha256": "sha256:" + hashlib.sha256(logits.float().cpu().numpy().tobytes()).hexdigest(),
              "real_gpu_execution": True, "training_performed_by_this_check": False,
              "release_eligible": False, "model_quality_claim": False}
    with (output / "native-check.json").open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("handoff", "upstream", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.handoff.resolve(), args.upstream.resolve(), args.output.resolve())
    print(json.dumps({key: value for key, value in result.items() if key != "native_examples"}, indent=2))
