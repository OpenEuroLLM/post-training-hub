"""Exercise actual TRL SFTTrainer's frozen-row preparation and dataloader on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    from trl import SFTConfig, SFTTrainer

    torch.set_num_threads(2)
    frozen = [json.loads(line) for line in args.rows.read_text().splitlines()]
    cases = {row["id"]: row for row in json.loads(args.cases.read_text())}
    rows = [
        {
            "input_ids": r["tokens"][:-1],
            "assistant_masks": r["loss_mask"][:-1],
            "messages": cases[r["source_case"]]["messages"],
        }
        for r in frozen
    ]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def refuse_render(*_args, **_kwargs):
        raise AssertionError("The frozen-data control must not rerender conversations.")

    tokenizer.apply_chat_template = refuse_render
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=262145,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(rows),
        args=SFTConfig(
            output_dir=str(args.output / "trainer"),
            use_cpu=True,
            bf16=False,
            report_to="none",
            max_length=512,
            packing=False,
            assistant_only_loss=True,
            train_sampling_strategy="sequential",
            remove_unused_columns=False,
            per_device_train_batch_size=1,
            dataloader_num_workers=0,
        ),
    )
    for index, prepared in enumerate(trainer.train_dataset):
        assert prepared["input_ids"] == frozen[index]["tokens"][:-1]
        assert prepared["assistant_masks"] == frozen[index]["loss_mask"][:-1]
    loader = trainer.get_train_dataloader()
    sampler = trainer._get_train_sampler(trainer.train_dataset)
    sampled_indices = list(sampler)
    assert sampled_indices == list(range(len(frozen)))
    checked = []
    for index, batch in enumerate(loader):
        row = frozen[index]
        assert batch["input_ids"][0].tolist() == row["tokens"][:-1]
        assert batch["labels"][0].tolist() == [
            t if m else -100 for t, m in zip(row["tokens"][:-1], row["loss_mask"][:-1], strict=True)
        ]
        checked.append(
            {
                "dataset_index": index,
                "id": row["id"],
                "supervised_tokens": int((batch["labels"] != -100).sum()),
            }
        )
    assert len(checked) == len(frozen)
    result = {
        "scope": "actual CPU TRL SFTTrainer preparation and sequential dataloader; no optimizer or distributed execution",
        "passed": True,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "rows_sha256": hashlib.sha256(args.rows.read_bytes()).hexdigest(),
        "rerender_forbidden": True,
        "sampler_indices": sampled_indices,
        "rows": checked,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": True, "rows": len(checked)}))


if __name__ == "__main__":
    main()
