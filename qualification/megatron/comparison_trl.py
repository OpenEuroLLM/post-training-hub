"""Matched TRL/DeepSpeed control; native TRL owns training and HF export.

Launch with torchrun on eight ranks. See MATCHED_CONTROL.md for explicit windows.
"""
from contextlib import ExitStack, contextmanager, nullcontext
import argparse
import functools
import inspect
import json
import math
import os
from pathlib import Path

from comparison_control import (MODEL_SHA, TIMING, Recorder, add_windows, completion, cpu,
                                file_pin, load_rows, need, observe_norm, optimizer_groups, rank_max,
                                replaced, source_pin, verify_known_sources, verify_trl_batch, windows, write_new)
from gradient_trace import GradientTrace, MODE, bind_runtime_sources


def deepspeed_config():
    return {
        "train_batch_size": 8, "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1, "bf16": {"enabled": True},
        "fp16": {"enabled": False}, "gradient_clipping": 1.0,
        "communication_data_type": "fp32", "data_types": {"grad_accum_dtype": "fp32"},
        "zero_optimization": {
            "stage": 3, "overlap_comm": False, "contiguous_gradients": True,
            "reduce_bucket_size": 50000000, "stage3_prefetch_bucket_size": 50000000,
            "stage3_param_persistence_threshold": 100000,
            "stage3_gather_16bit_weights_on_model_save": True},
        "optimizer": {"type": "AdamW", "params": {
            "lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}}}


def trainer_config(args):
    return dict(
        output_dir=str(args.output / "trainer"), bf16=True, report_to="none", max_length=512,
        packing=False, assistant_only_loss=True, train_sampling_strategy="sequential",
        remove_unused_columns=False, per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_steps=sum(windows(args)), learning_rate=1e-5, lr_scheduler_type="constant", warmup_steps=0,
        weight_decay=0.0, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8, max_grad_norm=1.0,
        seed=1234, data_seed=1234, average_tokens_across_devices=True, use_liger_kernel=False,
        gradient_checkpointing=False, logging_steps=1, save_strategy="no",
        deepspeed=deepspeed_config(), model_init_kwargs={
            "dtype": "bfloat16", "attn_implementation": "sdpa", "local_files_only": True},
        dataloader_num_workers=0)


def identified_collator(native):
    def collate(examples):
        indices = [e["hub_row_index"] for e in examples]
        result = native([{k: v for k, v in e.items() if k != "hub_row_index"} for e in examples])
        result["hub_row_indices"] = indices
        return result
    return collate


def trainer_type(base, recorder):
    class ObservedTrainer(base):
        def get_batch_samples(self, *args, **kwargs):
            recorder.begin()  # Before acquisition, count gathering and Trainer callbacks.
            return super().get_batch_samples(*args, **kwargs)

        def training_step(self, model, inputs, num_items_in_batch=None):
            indices = inputs.pop("hub_row_indices")
            recorder.consume(indices)  # CPU integer metadata, never passed to the model.
            if recorder.diagnostic:
                verify_trl_batch(recorder, inputs, indices, num_items_in_batch)
            value = super().training_step(model, inputs, num_items_in_batch)
            if recorder.diagnostic:
                loss = float(value)
                need(math.isfinite(loss), "Nonfinite actual TRL loss.")
                recorder.record("loss", value=loss)
            return value

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            value = super().compute_loss(model, inputs, return_outputs=return_outputs,
                                         num_items_in_batch=num_items_in_batch)
            if recorder.diagnostic:
                actual = float(value[0] if return_outputs else value)
                need(recorder.raw_loss is not None
                     and math.isclose(actual, recorder.raw_loss * 8, rel_tol=1e-6, abs_tol=1e-7),
                     "Actual Trainer loss rescale differs from DP8 compensation.")
                recorder.record("actual-trainer-loss-rescale", factor=8, raw_loss=recorder.raw_loss,
                                rescaled_loss=actual)
            return value
    return ObservedTrainer


def callback_type(base, recorder, observations):
    class Clock(base):
        def on_step_end(self, args, state, control, **kwargs):
            if recorder.diagnostic:
                need(observations["rotary"] > 0 and observations["attention"] > 0,
                     "Actual resolved position/attention observations did not execute.")
            need(state.global_step == recorder.step + 1, "TRL step count drifted.")
            recorder.finish()  # After the actual DeepSpeed update and scheduler bookkeeping.
            observations.update(rotary=0, attention=0)
    return Clock


def observe_positions(recorder, positions):
    need(cpu(positions) == [list(range(512))], "Resolved TRL positions differ from the control.")
    recorder.record("actual-resolved-position-ids", position_ids=cpu(positions))


def observe_attention(recorder, args, kwargs):
    query, key, value = args[:3]
    mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
    dropout = kwargs.get("dropout_p", args[4] if len(args) > 4 else 0.0)
    causal = kwargs.get("is_causal", args[5] if len(args) > 5 else False)
    need(mask is None and causal is True and dropout == 0.0,
         "Expected unpadded causal SDPA with zero dropout; changed mask needs new qualification.")
    need(query.shape[-2:] == key.shape[-2:] == value.shape[-2:] == (512, 128),
         "Actual SDPA sequence/head dimensions drifted.")
    recorder.record("actual-sdpa-attention", query_shape=list(query.shape), key_shape=list(key.shape),
                    value_shape=list(value.shape), mask=None, is_causal=causal, dropout=dropout,
                    scale=kwargs.get("scale"), enable_gqa=kwargs.get("enable_gqa", False))


@contextmanager
def applied_optimizer_groups(optimizer):
    """Observe ZeRO-3's populated FP32 groups at each real subgroup update."""
    base = optimizer.optimizer
    flats = list(optimizer.fp32_partitioned_groups_flat)
    need(bool(flats) and len(flats) == len(optimizer.fp16_groups),
         "DeepSpeed optimizer subgroup population is missing or inconsistent.")
    need(optimizer.offload_optimizer is False, "This control does not qualify optimizer offload.")
    mapping = optimizer.sub_group_to_group_id
    need(set(mapping) == set(range(len(flats))), "DeepSpeed optimizer subgroup mapping is incomplete.")
    group_indices = [mapping[index] for index in range(len(flats))]
    need(all(type(index) is int and 0 <= index < len(base.param_groups) for index in group_indices),
         "DeepSpeed optimizer subgroup mapping is invalid.")
    need(all(str(parameter.dtype) == "torch.float32" and parameter.numel() > 0 for parameter in flats),
         "DeepSpeed optimizer subgroups must contain nonempty FP32 parameters.")
    evidence = {"observation_scope": "inside-base-optimizer-step", "expected_subgroup_steps": len(flats),
                "subgroup_steps": 0, "subgroup_group_indices": group_indices,
                "subgroup_parameter_elements": [parameter.numel() for parameter in flats], "groups": []}
    original = base.step

    @functools.wraps(original)
    def applied(*args, **kwargs):
        index = evidence["subgroup_steps"]
        need(index < len(flats), "DeepSpeed performed an extra optimizer subgroup update.")
        groups = optimizer_groups(base)  # Validate actual settings, including inactive groups.
        bound = [(group_index, parameter) for group_index, group in enumerate(base.param_groups)
                 for parameter in group["params"]]
        need(len(bound) == 1 and bound[0][0] == group_indices[index] and bound[0][1] is flats[index],
             "DeepSpeed applied optimizer parameters differ from the expected FP32 subgroup.")
        result = original(*args, **kwargs)
        evidence["groups"].append(groups[group_indices[index]])
        evidence["subgroup_steps"] += 1
        return result

    with replaced(base, "step", applied):
        yield evidence
    need(evidence["subgroup_steps"] == len(flats), "DeepSpeed optimizer subgroup updates are missing.")


@contextmanager
def hooks(recorder, engine_class, rotary_class, functional, observations, sources, distributed, trace=None):
    step, rotary, attention = engine_class.step, rotary_class.forward, functional.scaled_dot_product_attention

    @functools.wraps(step)
    def engine_step(engine, *args, **kwargs):
        before, skipped = engine.global_steps, engine.skipped_steps
        if recorder.diagnostic:
            optimizer = engine.optimizer
            need(str(optimizer.communication_data_type) == "torch.float32"
                 and str(optimizer.gradient_accumulation_dtype) == "torch.float32",
                 "DeepSpeed reduction/accumulation must use FP32.")
            need(distributed.get_world_size(optimizer.dp_process_group) == 8
                 and optimizer.gradient_predivide_factor == 1.0 and optimizer.postscale_gradients is True,
                 "DeepSpeed must use the observed DP8 postscaled averaging convention.")
            sources["deepspeed_optimizer"] = source_pin(type(optimizer))
            with applied_optimizer_groups(optimizer) as applied, (trace.deepspeed_update(engine, distributed)
                                                                  if trace is not None else nullcontext()):
                result = step(engine, *args, **kwargs)
            recorder.record("actual-optimizer-groups", **applied,
                            wrapper=type(optimizer).__name__, communication_dtype=str(optimizer.communication_data_type),
                            accumulation_dtype=str(optimizer.gradient_accumulation_dtype), dp_world_size=8,
                            gradient_predivide_factor=optimizer.gradient_predivide_factor,
                            postscale_gradients=optimizer.postscale_gradients)
        else:
            result = step(engine, *args, **kwargs)  # Native clipping/update/scheduler lives here.
        need(engine.global_steps == before + 1 and engine.skipped_steps == skipped,
             "DeepSpeed did not perform exactly one non-skipped update.")
        recorder.updated()
        norm = engine.optimizer._global_grad_norm
        recorder.after_timer.append(lambda: observe_norm(recorder, norm))
        return result

    @functools.wraps(rotary)
    def resolved(self, x, position_ids):
        if recorder.diagnostic:
            observe_positions(recorder, position_ids)
            observations["rotary"] += 1
        return rotary(self, x, position_ids)

    def sdpa(*args, **kwargs):
        if recorder.diagnostic:
            observe_attention(recorder, args, kwargs)
            observations["attention"] += 1
        return attention(*args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(replaced(engine_class, "step", engine_step))
        stack.enter_context(replaced(rotary_class, "forward", resolved))
        stack.enter_context(replaced(functional, "scaled_dot_product_attention", sdpa))
        yield


@contextmanager
def loss_hook(recorder, model):
    original = model.loss_function
    signature = inspect.signature(original)

    @functools.wraps(original)
    def loss(*args, **kwargs):
        if recorder.diagnostic:
            count = signature.bind(*args, **kwargs).arguments.get("num_items_in_batch")
            need(count is not None and float(count) == recorder.denominator,
                 "Actual causal loss did not receive the global supervised-token denominator.")
        value = original(*args, **kwargs)
        if recorder.diagnostic:
            recorder.raw_loss = float(value.detach())
            need(math.isfinite(recorder.raw_loss), "Actual causal loss is nonfinite.")
            recorder.record("actual-causal-loss", global_supervised_denominator=float(count),
                            value=recorder.raw_loss)
        return value

    with replaced(model, "loss_function", loss):
        yield


def model_observation(model):
    config = model.config
    rope = getattr(config, "rope_parameters", None)
    theta = rope.get("rope_theta") if isinstance(rope, dict) else getattr(config, "rope_theta", None)
    need(config.vocab_size == 262145 and config.rms_norm_eps == 1e-6
         and theta == 20000000 and config.attention_dropout == 0.0,
         "TRL architecture/normalization/RoPE differs from the identified model.")
    norms = {name: float(module.variance_epsilon) for name, module in model.named_modules()
             if hasattr(module, "variance_epsilon")}
    need(bool(norms) and all(eps == 1e-6 for eps in norms.values()), "Actual TRL RMSNorm epsilon drifted.")
    return {"config": config.to_dict(), "norm_eps": norms,
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()})}


def refuse_render(*args, **kwargs):
    raise ValueError("The identified prepared rows must not be re-rendered.")


def run(args, torch, Dataset, AutoTokenizer, TrainerCallback, SFTConfig, SFTTrainer,
        DataCollator, Engine, Rotary, EngineWrapper):
    counts = windows(args)
    rank = int(os.environ["RANK"])
    need(int(os.environ["WORLD_SIZE"]) == 8, "TRL control requires DP8.")
    if rank == 0:
        need(file_pin(args.hf_model / "model.safetensors")["sha256"] == MODEL_SHA, "Wrong source weights.")
    rows = load_rows(args.rows)
    args.output.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(args.output, rank, rows, "trl", torch.cuda, counts=counts,
                        aggregate=lambda elapsed, peak: rank_max(torch, elapsed, peak))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer.apply_chat_template = refuse_render
    cases = {case["id"]: case for case in json.loads(args.cases.read_text())}
    examples = [{"input_ids": row["tokens"][:-1], "assistant_masks": row["loss_mask"][:-1],
                 "messages": cases[row["source_case"]]["messages"], "hub_row_index": i}
                for i, row in enumerate(rows)]
    config = SFTConfig(**trainer_config(args))
    observations = {"rotary": 0, "attention": 0}
    trainer = trainer_type(SFTTrainer, recorder)(
        model=str(args.hf_model), processing_class=tokenizer, train_dataset=Dataset.from_list(examples),
        data_collator=identified_collator(DataCollator(pad_token_id=tokenizer.pad_token_id,
                                                     completion_only_loss=False)),
        args=config, callbacks=[callback_type(TrainerCallback, recorder, observations)()])
    need(trainer.model_accepts_loss_kwargs and trainer.args.average_tokens_across_devices
         and trainer.accelerator.num_processes == 8, "Actual Trainer loss normalization configuration drifted.")
    from transformers.loss.loss_utils import ForCausalLMLoss
    from trl.trainer.utils import pad
    need(trainer.model.loss_function is ForCausalLMLoss, "Expected the native causal LM loss function.")
    sources = {name: source_pin(value) for name, value in {
        "trainer": SFTTrainer, "trainer_batch": SFTTrainer.get_batch_samples,
        "trainer_count": SFTTrainer._get_num_items_in_batch,
        "accelerate_backward": EngineWrapper.backward, "deepspeed_step": Engine.step,
        "rotary": Rotary.forward, "collator": DataCollator,
        "causal_loss": trainer.model.loss_function, "trl_pad": pad,
        "comparison_trl": run, "comparison_control": Recorder}.items()}
    verify_known_sources(sources, "python_packages")
    trace = GradientTrace(recorder, sources) if getattr(args, "gradient_trace", None) == MODE else None
    if trace is not None:
        bind_runtime_sources("trl", sources)
    recorder.record("launch", config=config.to_dict(), actual_model=model_observation(trainer.model),
                    observed_sources=sources.copy(), timing_scope=TIMING, counts=list(counts),
                    gradient_parity_qualified=False, numerical_parity_qualified=False,
                    **({"gradient_trace": trace.contract} if trace is not None else {}))
    recorder.flush()
    with loss_hook(recorder, trainer.model), hooks(
            recorder, Engine, Rotary, torch.nn.functional, observations, sources, torch.distributed, trace):
        result = trainer.train()
    recorder.completed()
    recorder.record("train-complete", metrics=result.metrics)
    recorder.flush()
    trainer.save_model(str(args.output / "hf-final"))
    torch.distributed.barrier()
    if rank == 0:
        need((args.output / "hf-final/config.json").is_file()
             and any((args.output / "hf-final").glob("*.safetensors")), "Native HF export is missing.")
        value = completion(recorder, args, sources,
                           {"path": str((args.output / "hf-final").resolve()), "iteration": recorder.step})
        if trace is not None:
            value.update(gradient_trace=trace.contract, performance_comparison_qualified=False)
        write_new(args.output / "training-complete.json", value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hf-model", "tokenizer", "rows", "cases", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gradient-trace", choices=(MODE,), help="Capture first-update mapped gradients; diagnostic timings only.")
    add_windows(parser)
    args = parser.parse_args()
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    from deepspeed.runtime.engine import DeepSpeedEngine
    from accelerate.utils.deepspeed import DeepSpeedEngineWrapper
    run(args, torch, Dataset, AutoTokenizer, TrainerCallback, SFTConfig, SFTTrainer,
        DataCollatorForLanguageModeling, DeepSpeedEngine, Qwen3RotaryEmbedding, DeepSpeedEngineWrapper)


if __name__ == "__main__":
    main()
