"""Prepare a tiny synthetic model for the real pinned native SFT entrypoint.

Run inside the selected training container. This creates only local fixtures;
it never downloads a model or dataset and does not launch training itself.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from prelude_hub.campaign import prepare_campaign


def prepare(root, hub, upstream, inputs, source_commit):
    import torch
    import yaml
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("Retain the exact fixture source commit.")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    home = root / "campaign"
    shutil.copytree(hub / "models/prelude/next", home)
    campaign = yaml.safe_load((home / "campaign.yaml").read_text())
    campaign["name"] = "synthetic-lumi-native-smoke"
    (home / "campaign.yaml").write_text(yaml.safe_dump(campaign, sort_keys=False))
    declared = yaml.safe_load((home / "model.yaml").read_text())
    declared.update(repository="OpenEuroLLM/post-training-hub:synthetic-Qwen3-fixture", revision=source_commit)
    (home / "model.yaml").write_text(yaml.safe_dump(declared, sort_keys=False))
    tokenizer = AutoTokenizer.from_pretrained(str(inputs / "qwen"), local_files_only=True)
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, max_position_embeddings=512, tie_word_embeddings=True,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    ))
    model.save_pretrained(root / "model")
    rows = [
        {"messages": [
            {"role": "user", "content": "Laske yksi plus yksi."},
            {"role": "assistant", "content": "Kaksi.", "reasoning_content": "Laske huolellisesti."},
            {"role": "user", "content": "Now greet me in Norwegian."},
            {"role": "assistant", "content": "Hei 🌈"},
        ]},
        {"tools": [{"type": "function", "function": {
            "name": "weather", "description": "Weather lookup.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }}], "messages": [
            {"role": "user", "content": "Check Helsinki's weather."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "weather-1", "type": "function", "function": {
                    "name": "weather", "arguments": {"city": "Helsinki"},
                },
            }]},
            {"role": "tool", "tool_call_id": "weather-1", "content": "12 C"},
            {"role": "assistant", "content": "It is 12 C."},
        ]},
    ]
    source = root / "synthetic.jsonl"
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    output = root / "training-output"
    output.mkdir()
    bindings = root / "bindings.yaml"
    bindings.write_text(yaml.safe_dump({
        "schema_version": 1, "post_training_checkout": str(upstream.resolve()),
        "model_path": str(root / "model"), "tokenizer_path": str((inputs / "qwen").resolve()),
        "train_data": str(source), "chat_template": str((inputs / "qwen3.jinja").resolve()),
        "output_root": str(output),
    }))
    result = prepare_campaign(home / "campaign.yaml", bindings, root / "handoff")
    evidence = {"schema_version": 1, "scope": "synthetic_native_training_smoke", "simulation": True,
                "source_commit": source_commit,
                "fixture_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "seed": torch.initial_seed(), "model_parameters": sum(p.numel() for p in model.parameters()),
                "source_rows": len(rows), "preparation": result,
                "claim": "Random synthetic Qwen3 fixture; no Prelude weights, model-quality or release claim."}
    with (root / "fixture.json").open("x") as stream:
        stream.write(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "hub", "upstream", "inputs"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.hub, args.upstream, args.inputs, args.source_commit), indent=2))
