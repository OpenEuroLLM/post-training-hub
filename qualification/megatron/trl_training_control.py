"""Actual TRL/DeepSpeed engineering timing control on frozen Prelude rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    rank = int(os.environ["RANK"])
    if rank == 0:
        digest = hashlib.sha256()
        with (a.hf_model / "model.safetensors").open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        assert (
            digest.hexdigest() == "58b1ea3c382caf88d02f01a3165b65cd01196c6726fc3c486e89b9da207b0847"
        )
    path = a.output / f"rank-{rank}.jsonl"
    path.touch(exist_ok=False)

    def write(event):
        with path.open("a") as stream:
            stream.write(json.dumps(event, default=str) + "\n")

    rows_sha = hashlib.sha256(a.rows.read_bytes()).hexdigest()
    control = json.loads((Path(__file__).parent / "proposed-control.json").read_text())
    assert rows_sha == control["common_rows_sha256"]
    frozen = [json.loads(line) for line in a.rows.read_text().splitlines()]
    for row in frozen:
        assert row["loss_mask"][0] == row["loss_mask"][-1] == 0
        trl_targets = [
            token if active else -100
            for token, active in zip(row["tokens"][:-1], row["loss_mask"][:-1], strict=True)
        ][1:] + [-100]
        native_targets = [
            token if active else -100
            for token, active in zip(row["tokens"][1:], row["loss_mask"][1:], strict=True)
        ]
        assert trl_targets == native_targets
    cases = {case["id"]: case for case in json.loads(a.cases.read_text())}
    rows = [
        {
            "input_ids": row["tokens"][:-1],
            "assistant_masks": row["loss_mask"][:-1],
            "messages": cases[row["source_case"]]["messages"],
        }
        for row in frozen
    ]
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)

    def refuse_render(*_args, **_kwargs):
        raise AssertionError("Frozen control must not rerender chat.")

    tokenizer.apply_chat_template = refuse_render
    ds = {
        "train_batch_size": 8,
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "fp16": {"enabled": False},
        "gradient_clipping": 1.0,
        "communication_data_type": "fp32",
        "data_types": {"grad_accum_dtype": "fp32"},
        "zero_optimization": {
            "stage": 3,
            "overlap_comm": False,
            "contiguous_gradients": True,
            "reduce_bucket_size": 50000000,
            "stage3_prefetch_bucket_size": 50000000,
            "stage3_param_persistence_threshold": 100000,
            "stage3_gather_16bit_weights_on_model_save": True,
        },
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
        },
    }
    (a.output / f"deepspeed-rank-{rank}.json").write_text(json.dumps(ds, indent=2) + "\n")

    class Clock(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            if state.global_step >= 2:
                torch.cuda.reset_peak_memory_stats()
            self.start = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            optimizer = kwargs["optimizer"]
            native = getattr(optimizer, "optimizer", optimizer)
            grad_norm = getattr(native, "_global_grad_norm", None)
            write(
                {
                    "kind": "step-complete",
                    "step": state.global_step - 1,
                    "elapsed_seconds": time.monotonic() - self.start,
                    "measured": state.global_step > 2,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "global_grad_norm": float(grad_norm) if grad_norm is not None else None,
                }
            )

    class ObservedTrainer(SFTTrainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            if self.state.global_step == 0:
                optimizer = getattr(model, "optimizer", None)
                write(
                    {
                        "kind": "actual-deepspeed-runtime",
                        "optimizer": type(optimizer).__name__,
                        "communication_dtype": str(
                            getattr(optimizer, "communication_data_type", None)
                        ),
                        "gradient_accumulation_dtype": str(
                            getattr(optimizer, "gradient_accumulation_dtype", None)
                        ),
                    }
                )
            if self.state.global_step < 2:
                write(
                    {
                        "kind": "actual-trainer-input",
                        "step": self.state.global_step,
                        "input_ids": inputs["input_ids"].detach().cpu().tolist(),
                        "labels": inputs["labels"].detach().cpu().tolist(),
                        "global_supervised_denominator": int(num_items_in_batch)
                        if num_items_in_batch is not None
                        else None,
                    }
                )
            value = super().training_step(model, inputs, num_items_in_batch)
            if self.state.global_step < 2:
                write({"kind": "loss", "step": self.state.global_step, "value": float(value)})
            return value

    config = SFTConfig(
        output_dir=str(a.output / "trainer"),
        bf16=True,
        report_to="none",
        max_length=512,
        packing=False,
        assistant_only_loss=True,
        train_sampling_strategy="sequential",
        remove_unused_columns=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=4,
        learning_rate=1e-5,
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        seed=1234,
        data_seed=1234,
        average_tokens_across_devices=True,
        use_liger_kernel=False,
        gradient_checkpointing=False,
        logging_steps=1,
        save_strategy="no",
        deepspeed=ds,
        model_init_kwargs={
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "local_files_only": True,
        },
        dataloader_num_workers=0,
    )
    trainer = ObservedTrainer(
        model=str(a.hf_model),
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(rows),
        args=config,
        callbacks=[Clock()],
    )
    write(
        {
            "kind": "launch",
            "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "config": config.to_dict(),
            "rows_sha256": rows_sha,
            "identified_model_sha256": "58b1ea3c382caf88d02f01a3165b65cd01196c6726fc3c486e89b9da207b0847",
            "numerical_parity_qualified": False,
            "scope": "four native TRL updates; first two instrumented, last two timing; kernel differences unresolved",
        }
    )
    result = trainer.train()
    write({"kind": "train-complete", "metrics": result.metrics})
    trainer.save_model(str(a.output / "hf-final"))


if __name__ == "__main__":
    main()
