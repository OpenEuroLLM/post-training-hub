"""Real Transformers Trainer worker. No downloads, scheduler or site bindings."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from .errors import HubError
from .gpu_training import train, validate_request, verify_checkpoint_files, verify_files
from .identity import canonical_json, digest
from .training import training_schedule, validate_prepared


def native_configuration(args, model_config, settings: dict) -> dict:
    """Read framework-owned JSON; native id2label maps use integer Python keys."""
    return {"trainer_arguments": args.to_dict(), "model_config": json.loads(model_config.to_json_string(use_diff=False)),
        "effective": {"learning_rate": args.learning_rate, "micro_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation": args.gradient_accumulation_steps, "sequence_length": settings["sequence_length"], "packing": False}}


def config_preflight(config, examples: list[dict], sequence_length: int) -> dict:
    """Use declared context capacity conservatively, including RoPE models.

    RoPE scaling factors do not by themselves establish a larger supported
    context. Require the requested length to fit the model's declared limit.
    """
    vocabulary = getattr(config, "vocab_size", None)
    if type(vocabulary) is not int or vocabulary <= 0:
        raise HubError("GPU_MODEL_CAPACITY", "The model must declare a positive causal vocabulary size.")
    max_token = max(max(row["input_ids"]) for row in examples)
    if max_token >= vocabulary:
        raise HubError("GPU_VOCABULARY", "Prepared token IDs exceed the pretrained model's declared vocabulary.")
    limits = [value for key in ("max_position_embeddings", "n_positions")
              if type(value := getattr(config, key, None)) is int and value > 0]
    context_limit = min(limits) if limits else None
    max_tokens = max(len(row["input_ids"]) for row in examples)
    if max_tokens > sequence_length or (context_limit is not None and sequence_length > context_limit):
        raise HubError("GPU_CONTEXT", "Prepared or requested sequence length exceeds the declared model context.",
                       hint="Lower the explicit sequence budget; this bridge does not infer extra capacity from RoPE scaling.")
    return {"declared_vocabulary": vocabulary, "max_input_token_id": max_token,
        "max_prepared_tokens": max_tokens, "requested_sequence_length": sequence_length,
        "declared_context_limit": context_limit, "context_basis": "declared_config" if limits else "not_declared"}


def model_preflight(model, examples: list[dict], sequence_length: int) -> dict:
    """Validate actual input/output embedding capacity before device execution."""
    result = config_preflight(model.config, examples, sequence_length)
    inputs, outputs = model.get_input_embeddings(), model.get_output_embeddings()
    input_size = getattr(inputs, "num_embeddings", None)
    output_shape = getattr(getattr(outputs, "weight", None), "shape", ())
    output_size = output_shape[0] if len(output_shape) == 2 else None
    if (type(input_size) is not int or type(output_size) is not int
            or result["max_input_token_id"] >= min(input_size, output_size)):
        raise HubError("GPU_MODEL_CAPACITY", "Prepared IDs exceed actual input embeddings or causal output-head capacity.")
    return {**result, "input_embedding_tokens": input_size, "output_embedding_tokens": output_size}


def run_transformers(request: dict, runtime: dict, directory: Path, *, parent_directory=None,
                     stop_after_steps=None) -> dict:
    """The maintained Trainer owns backward, AdamW, scheduler and native restoration."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, Trainer, TrainerCallback, TrainingArguments, set_seed

    settings = validate_request(request, runtime)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise HubError("GPU_DEVICE", "Expose exactly one CUDA/ROCm GPU through the execution site's device binding.")
    versions = {name: version(name) for name in ("torch", "transformers", "accelerate")}
    if "packages" in runtime and runtime["packages"] != versions:
        raise HubError("GPU_PACKAGES", "Installed training packages differ from the frozen runtime pins.",
                       hint="Restore the pinned worker software or freeze a new experiment; evaluation software is a separate binding.")
    if request["continuation"] == "resume" and request["parent"]["runtime"]["versions"] != versions:
        raise HubError("GPU_RESUME_RUNTIME", "Full-state resume requires the original torch, Transformers and Accelerate versions.")
    set_seed(request["lock"]["seed"])
    dtype = getattr(torch, runtime["dtype"])
    spec = runtime["model"]
    original = request["prepared"]["examples"]
    source = parent_directory if parent_directory is not None else spec.get("path")
    if source is not None:
        if parent_directory is None:
            verify_files(Path(source), spec["files"])
        config = AutoConfig.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
        config_preflight(config, original, settings["sequence_length"])
        model = AutoModelForCausalLM.from_pretrained(str(source), local_files_only=True,
            trust_remote_code=False, use_safetensors=True, torch_dtype=dtype, attn_implementation="eager")
    else:
        model = GPT2LMHeadModel(GPT2Config(vocab_size=spec["vocab_size"], n_embd=spec["hidden_size"],
            n_layer=spec["layers"], n_head=spec["heads"], n_positions=settings["sequence_length"],
            n_ctx=settings["sequence_length"], resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
            bos_token_id=0, eos_token_id=0, pad_token_id=0)).to(dtype=dtype)
    model.config.use_cache = False
    preflight = model_preflight(model, original, settings["sequence_length"])
    examples, _, _, prior_steps = training_schedule(request)
    # Trainer resumes its native sequential dataloader by skipping global_step
    # rows; preserving the full original schedule is essential to that behavior.
    dataset = [{key: row[key] for key in ("input_ids", "labels")}
               for row in [original[i % len(original)] for i in range(request["lock"]["steps"])]]
    # 4.57 defaults to safetensors; 5.2 always saves them and removed the flag.
    # The retained checkpoint verifier independently requires safetensors bytes.
    args = TrainingArguments(output_dir=str(directory), per_device_train_batch_size=1,
        gradient_accumulation_steps=1, learning_rate=settings["learning_rate"],
        max_steps=request["lock"]["steps"], lr_scheduler_type="constant", warmup_steps=0,
        optim="adamw_torch", weight_decay=0.0, max_grad_norm=1.0,
        save_strategy="steps", save_steps=request["lock"]["steps"],
        logging_strategy="no", report_to=[], disable_tqdm=True, dataloader_num_workers=0,
        dataloader_pin_memory=False, remove_unused_columns=False, seed=request["lock"]["seed"],
        data_seed=request["lock"]["seed"], bf16=runtime["dtype"] == "bfloat16", fp16=False,
        tf32=False, push_to_hub=False)
    if args.world_size != 1 or args.n_gpu != 1:
        raise HubError("GPU_DISTRIBUTED", "This bridge requires a single process and GPU; distributed training is unsupported.")
    native = native_configuration(args, model.config, settings)
    native["model_preflight"] = preflight
    (directory / "native-training.json").write_bytes(canonical_json(native))

    def parameter_sample():
        value = hashlib.sha256()
        for name, tensor in model.named_parameters():
            value.update(canonical_json({"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}))
            value.update(tensor.detach().reshape(-1)[:1024].float().cpu().numpy().tobytes())
        return "sha256:" + value.hexdigest()

    initial = parameter_sample()
    observed_rows, points, pending = [], [], []
    target = request["lock"]["steps"] if stop_after_steps is None else prior_steps + stop_after_steps

    class ObservedTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            actual = {key: inputs[key].detach().cpu().tolist()[0] for key in ("input_ids", "labels")}
            expected = examples[len(observed_rows)]
            if actual != {key: expected[key] for key in actual} or pending:
                raise HubError("GPU_MODEL_INPUT", "Trainer changed prepared input IDs/labels or performed an unexpected forward pass.")
            # Do not pass num_items_in_batch: model-native causal loss computes
            # the exact mean over nonignored shifted targets for this one row.
            loss = super().compute_loss(model, inputs, return_outputs=False)
            if not loss.requires_grad or not torch.isfinite(loss).item():
                raise HubError("GPU_LOSS", "Training requires a finite differentiable causal loss.")
            pending.append(float(loss.detach().float().cpu().item()))
            observed_rows.append(digest(actual))
            return loss

    class CommitObserver(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if len(pending) != 1 or state.global_step != prior_steps + len(points) + 1:
                raise HubError("GPU_OPTIMIZER_STEP", "Native optimizer callbacks do not match one row per committed step.")
            row = examples[len(points)]
            supervised = sum(label != -100 for label in row["labels"])
            loss = pending.pop()
            points.append({"optimizer_step": state.global_step,
                "attempt_input_tokens": sum(len(item["input_ids"]) for item in examples[:len(points) + 1]),
                "attempt_supervised_tokens": sum(sum(label != -100 for label in item["labels"]) for item in examples[:len(points) + 1]),
                "loss": loss, "loss_numerator": loss * supervised, "loss_denominator": supervised,
                "learning_rate": kwargs["optimizer"].param_groups[0]["lr"],
                "observed_at": datetime.now(timezone.utc).isoformat()})
            if state.global_step >= target:
                control.should_save = True
                control.should_training_stop = True
            return control

    def collate(rows):
        if len(rows) != 1:
            raise HubError("GPU_BATCH", "The exact-label bridge accepts one unpadded row per optimizer step.")
        return {key: torch.tensor([rows[0][key]], dtype=torch.long) for key in ("input_ids", "labels")}

    trainer = ObservedTrainer(model=model, args=args, train_dataset=dataset, data_collator=collate,
                              callbacks=[CommitObserver()])
    trainer.train(resume_from_checkpoint=str(parent_directory) if request["continuation"] == "resume" else None)
    torch.cuda.synchronize()
    checkpoint = directory / f"checkpoint-{trainer.state.global_step}"
    return {"series": points, "rows": observed_rows, "initial_parameter_sample": initial,
        "final_parameter_sample": parameter_sample(), "checkpoint_directory": str(checkpoint),
        "device": {"type": "cuda", "count": torch.cuda.device_count(), "name": torch.cuda.get_device_name(0),
                   "runtime": "rocm" if torch.version.hip else "cuda", "runtime_version": torch.version.hip or torch.version.cuda},
        "versions": versions}


def score_checkpoint(checkpoint: dict, directory: Path, prepared: dict) -> dict:
    """Observed teacher-forced NLL for workflow checks, never benchmark accuracy."""
    import torch
    from transformers import AutoModelForCausalLM

    verify_checkpoint_files(checkpoint, directory)
    validate_prepared(prepared)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise HubError("GPU_DEVICE", "Expose exactly one CUDA/ROCm GPU for checkpoint scoring.")
    model = AutoModelForCausalLM.from_pretrained(str(directory), local_files_only=True,
        trust_remote_code=False, use_safetensors=True, torch_dtype=getattr(torch, checkpoint["runtime"]["dtype"]),
        attn_implementation="eager")
    model_preflight(model, prepared["examples"], max(len(row["input_ids"]) for row in prepared["examples"]))
    model.to("cuda")
    model.eval()
    rows = []
    with torch.no_grad():
        for example in prepared["examples"]:
            if len(example["labels"]) < 2 or example["labels"][0] != -100:
                raise HubError("GPU_CAUSAL_MASK", "Teacher-forced loss requires an unsupervised first token.")
            inputs = {key: torch.tensor([example[key]], dtype=torch.long, device="cuda") for key in ("input_ids", "labels")}
            loss = float(model(**inputs).loss.float().cpu().item())
            supervised = sum(label != -100 for label in example["labels"])
            rows.append({"record_id": example["record_id"], "variant_id": example.get("variant_id", example["record_id"]),
                "input_digest": digest({key: example[key] for key in inputs}), "input_tokens": len(example["input_ids"]),
                "loss": loss, "loss_numerator": loss * supervised, "loss_denominator": supervised})
    result = {"schema_version": 1, "simulation": False, "checkpoint_id": checkpoint["checkpoint_id"],
        "qualification_scope": "workflow", "scientific_evidence": False,
        "preparation_id": digest(prepared), "metric": "teacher-forced-causal-nll@1", "unit": "nats",
        "synthetic_model": checkpoint["runtime"]["synthetic_model"],
        "qualification": "Workflow measurement on supplied prepared rows; not held-out benchmark accuracy or model quality.",
        "rows": rows, "loss_numerator": sum(row["loss_numerator"] for row in rows),
        "loss_denominator": sum(row["loss_denominator"] for row in rows)}
    canonical_json(result)  # Reject nonfinite model observations before publication.
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Bounded real single-GPU Transformers training; no downloads.")
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent-directory", type=Path)
    parser.add_argument("--stop-after-steps", type=int)
    args = parser.parse_args(argv)
    try:
        result = train(json.loads(args.request.read_text()), json.loads(args.runtime.read_text()), args.output.parent,
            runner=run_transformers, parent_directory=args.parent_directory, stop_after_steps=args.stop_after_steps)
        args.output.write_bytes(canonical_json(result))
    except HubError as exc:
        (args.output.parent / "gpu-failure.json").write_bytes(canonical_json(exc.as_dict()))
        print(str(exc))
        return 2
    print("Real GPU training complete; retained checkpoint files and runtime receipt verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
