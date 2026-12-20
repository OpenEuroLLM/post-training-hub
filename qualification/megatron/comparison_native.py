"""Matched native Megatron control; the preserved entrypoint owns all training.

Stock TE and the explicit LUMI BF16 wgrad fallback are separate runtime modes.
"""
from contextlib import ExitStack, contextmanager, nullcontext
import argparse
import functools
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

from comparison_control import (MODEL_SHA, TIMING, Recorder, add_windows, completion, cpu,
                                file_pin, load_rows, need, observe_norm, optimizer_groups, rank_max,
                                replaced, source_pin, verify_known_sources, windows, write_new)
from gradient_trace import GradientTrace, MODE, bind_runtime_sources


def checkpoint_source(args, rank):
    receipt = json.loads(args.checkpoint_receipt.read_text())
    need(receipt["passed"] is True and Path(receipt["checkpoint_path"]).resolve() == args.checkpoint.resolve()
         and receipt["source_weight_shards"] == {"model.safetensors": MODEL_SHA},
         "Converted native checkpoint does not identify the control source.")
    need(bool(receipt["native_checkpoint_files"]), "Native conversion receipt contains no files.")
    if rank == 0:
        need(file_pin(args.hf_model / "model.safetensors")["sha256"] == MODEL_SHA, "Wrong original weights.")
        for relative, identity in receipt["native_checkpoint_files"].items():
            path = (args.checkpoint / relative).resolve()
            need(path.is_relative_to(args.checkpoint.resolve()), "Checkpoint inventory escaped its root.")
            need(file_pin(path) == identity, "Native checkpoint bytes differ from conversion receipt.")
    return {"path": str(args.checkpoint_receipt.resolve()), **file_pin(args.checkpoint_receipt)}


def native_arguments(args):
    control = json.loads((Path(__file__).parent / "proposed-control.json").read_text())
    replacements = {"TOKENIZER_DIRECTORY": str(args.tokenizer), "FROZEN_COMMON_ROWS_JSONL": str(args.rows),
                    "IDENTIFIED_CONVERTED_CHECKPOINT": str(args.checkpoint)}
    values = [replacements.get(value, value) for value in control["megatron_args"]]
    total = str(sum(windows(args)))
    values[values.index("--train-iters") + 1] = total
    values += ["--num-workers", "0", "--no-barrier-with-level-1-timing", "--eval-interval", total,
               "--eval-iters", "0", "--log-interval", "1", "--timing-log-level", "1",
               "--transformer-impl", "transformer_engine", "--ckpt-format", "torch_dist",
               "--save", str(args.output / "native-final"), "--save-interval", total,
               "--no-save-optim", "--no-save-rng", "--data-cache-path", str(args.output / "data-cache")]
    return [str(args.root / "megatron-native/pretrain_gpt.py"), *values]


def bound_loss_mask(loss_fn):
    need(isinstance(loss_fn, functools.partial), "Native loss must remain an inspectable partial.")
    bound = inspect.signature(loss_fn.func).bind_partial(*loss_fn.args, **(loss_fn.keywords or {}))
    need("loss_mask" in bound.arguments, "Native loss partial does not bind loss_mask.")
    return bound.arguments["loss_mask"]


def observe_model(recorder, model, bound, pp_rank):
    row = recorder.rows[recorder.sample_ids[-1]]
    evidence = {key: cpu(bound.get(key)) for key in ("input_ids", "position_ids", "labels", "attention_mask")}
    if pp_rank in (0, 3):
        need(evidence["input_ids"] == [row["tokens"][:-1]]
             and evidence["position_ids"] == [list(range(512))]
             and evidence["labels"] == [row["tokens"][1:]], "Native shifted inputs/positions drifted.")
    else:
        need(all(value is None for value in evidence.values()), "Middle PP stage unexpectedly receives tokens.")
    need(evidence["attention_mask"] is None, "Changed explicit native attention mask.")
    packed = bound.get("packed_seq_params")
    need(packed is not None and packed.qkv_format == "thd", "Native packed THD boundaries are missing.")
    boundaries = {key: cpu(getattr(packed, key)) for key in
                  ("cu_seqlens_q", "cu_seqlens_kv", "cu_seqlens_q_padded", "cu_seqlens_kv_padded")}
    need(boundaries["cu_seqlens_q"] == boundaries["cu_seqlens_kv"] == [0, 512]
         and boundaries["cu_seqlens_q_padded"] in (None, [0, 512])
         and boundaries["cu_seqlens_kv_padded"] in (None, [0, 512])
         and packed.max_seqlen_q == packed.max_seqlen_kv == 512, "Native attention boundaries drifted.")
    norms = {name: float(module.eps) for name, module in model.named_modules()
             if hasattr(module, "eps") and ("norm" in name or "norm" in type(module).__name__.lower()
                                            or hasattr(module, "layer_norm_weight"))}
    need(bool(norms) and all(eps == 1e-6 for eps in norms.values())
         and model.config.layernorm_epsilon == 1e-6, "Native normalization drifted.")
    recorder.record("actual-native-model-input", pipeline_rank=pp_rank, row_index=recorder.sample_ids[-1],
                    sample_id=row["id"], boundaries=boundaries, norm_eps=norms, **evidence)


def observe_scaling(recorder, model, factor):
    need(model.ddp_config.grad_reduce_in_fp32 and not model.ddp_config.average_in_collective
         and model.config.calculate_per_token_loss
         and math.isclose(float(factor), 1 / recorder.denominator, rel_tol=1e-6, abs_tol=0),
         "Native global token normalization or FP32 sum reduction drifted.")
    recorder.record("actual-gradient-scaling", scaling_factor=float(factor),
                    expected_global_supervised_denominator=recorder.denominator,
                    grad_reduce_in_fp32=True, average_in_collective=False, written_after_timer=True)


def observe_loss(recorder, row_index, loss_sum, count):
    need(float(count) == sum(recorder.rows[row_index]["loss_mask"][1:])
         and math.isfinite(float(loss_sum)), "Native loss count/finiteness drifted.")
    recorder.record("actual-native-loss", row_index=row_index, loss_sum=float(loss_sum),
                    supervised_tokens=int(count), written_after_timer=True)


@contextmanager
def hooks(recorder, deps, sources, trace=None):
    training, package, parallel = deps.training, deps.package, deps.parallel
    original_step, original_pretrain = training.train_step, package.pretrain
    original_forward, signature = deps.GPT.forward, inspect.signature(deps.GPT.forward)
    original_sample, original_scale = deps.Sampler.__iter__, deps.DDP.scale_gradients
    original_row = deps.LowLevelDataset.__getitem__
    observed = {"model": 0, "loss": 0, "scaling": 0}

    def sample(self):
        need(self.data_parallel_rank == recorder.native_dp_rank, "Sampler DP rank differs from runtime.")
        for indices in original_sample(self):
            recorder.record("actual-sampler-indices", indices=[int(i) for i in indices])
            yield indices

    def dataset_row(self, index):
        row = original_row(self, index)
        actual_id = self.dataset[index]["id"]
        recorder.consume([int(index)])
        need(actual_id == recorder.rows[int(index)]["id"], "Actual low-level row identity drifted.")
        recorder.record("actual-dataset-row", physical_row_index=int(index), sample_id=actual_id)
        return row

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if recorder.diagnostic:
            observe_model(recorder, self, signature.bind(self, *args, **kwargs).arguments,
                          parallel.get_pipeline_model_parallel_rank())
            observed["model"] += 1
        return original_forward(self, *args, **kwargs)

    def scaling(self, factor):
        recorder.after_timer.append(lambda: observe_scaling(recorder, self, factor))
        observed["scaling"] += 1
        return original_scale(self, factor)

    def pretrain(*args, **kwargs):
        positional = list(args)
        actual = positional[3] if len(positional) > 3 else kwargs["forward_step_func"]

        def observed_forward(*fargs, **fkwargs):
            output, loss_fn = actual(*fargs, **fkwargs)
            row_index = recorder.sample_ids[-1]

            def loss(*largs, **lkwargs):
                if recorder.diagnostic:
                    mask = bound_loss_mask(loss_fn)
                    need(cpu(mask) == [recorder.rows[row_index]["loss_mask"][1:]],
                         "Applied native shifted loss mask drifted.")
                    recorder.record("actual-applied-loss-mask", row_index=row_index, mask=cpu(mask))
                values = loss_fn(*largs, **lkwargs)
                loss_sum, count = values[0].detach(), values[1]
                recorder.after_timer.append(lambda: observe_loss(recorder, row_index, loss_sum, count))
                observed["loss"] += 1
                return values
            return output, loss

        if len(positional) > 3:
            positional[3] = observed_forward
        else:
            kwargs["forward_step_func"] = observed_forward
        return original_pretrain(*positional, **kwargs)

    @functools.wraps(original_step)
    def step(*args, **kwargs):
        bound = inspect.signature(original_step).bind(*args, **kwargs).arguments
        optimizer = bound["optimizer"]
        need(parallel.get_data_parallel_world_size() == 2
             and parallel.get_pipeline_model_parallel_world_size() == 4
             and parallel.get_tensor_model_parallel_world_size() == 1
             and parallel.get_context_parallel_world_size() == 1, "Expected TP1/PP4/DP2/CP1.")
        recorder.native_dp_rank = parallel.get_data_parallel_rank()
        if recorder.diagnostic:
            recorder.record("actual-native-layout", data_parallel_rank=recorder.native_dp_rank,
                            pipeline_rank=parallel.get_pipeline_model_parallel_rank(),
                            data_parallel_ranks=deps.torch.distributed.get_process_group_ranks(parallel.get_data_parallel_group()),
                            pipeline_ranks=deps.torch.distributed.get_process_group_ranks(parallel.get_pipeline_model_parallel_group()))
        original_update = optimizer.step

        def update(*uargs, **ukwargs):
            if recorder.diagnostic:
                sources["native_optimizer"] = source_pin(type(optimizer))
                recorder.record("actual-optimizer-groups", groups=optimizer_groups(optimizer))
            if trace is not None:
                need(observed["scaling"] == 1, "Trace requires completed global token gradient scaling.")
            with trace.native_update(optimizer, bound["model"], parallel) if trace is not None else nullcontext():
                result = original_update(*uargs, **ukwargs)
            need(result[0], "Native optimizer skipped its update.")
            recorder.updated()
            recorder.after_timer.append(lambda: observe_norm(recorder, result[1]))
            return result

        recorder.begin()
        observed.update(model=0, loss=0, scaling=0)
        with replaced(optimizer, "step", update):
            result = original_step(*args, **kwargs)
        need(result[1] == 0 and not result[3] and result[4] in (None, 0), "Native step skipped or requested exit.")
        need(observed == {"model": 4 if recorder.diagnostic else 0, "scaling": 1,
                          "loss": 4 if parallel.get_pipeline_model_parallel_rank() == 3 else 0},
             "Native model/mask/global normalization observations did not execute as expected.")
        recorder.finish()
        return result

    with ExitStack() as stack:
        for owner, name, replacement in ((training, "train_step", step), (package, "pretrain", pretrain),
                                        (deps.GPT, "forward", forward), (deps.Sampler, "__iter__", sample),
                                        (deps.DDP, "scale_gradients", scaling),
                                        (deps.LowLevelDataset, "__getitem__", dataset_row)):
            stack.enter_context(replaced(owner, name, replacement))
        yield


@contextmanager
def te_mode(mode, recorder, sources):
    need(mode in ("stock", "lumi-bf16-wgrad"), "Unknown explicit TE mode.")
    enabled = os.environ.get("NVTE_ROCM_BF16_WGRAD", "0")
    need(enabled == ("1" if mode == "lumi-bf16-wgrad" else "0"),
         "Explicit TE mode and NVTE_ROCM_BF16_WGRAD disagree.")
    fallback = None
    if mode == "lumi-bf16-wgrad":
        fallback = importlib.import_module("transformer_engine.pytorch.cpp_extensions.rocm_bf16_wgrad")
        sources["lumi_wgrad"] = {"path": str(Path(fallback.__file__).resolve()), **file_pin(fallback.__file__)}
        recorder.record("te-wgrad-initial-state", native_state=fallback.bf16_wgrad_state(),
                        helper_source=sources["lumi_wgrad"], pid=os.getpid(),
                        local_rank=int(os.environ["LOCAL_RANK"]))
        recorder.flush()
    try:
        yield
    finally:
        if fallback is not None:
            primary = sys.exception()
            try:
                recorder.record("te-wgrad-final-state", native_state=fallback.bf16_wgrad_state())
                fallback.close_bf16_wgrad()
                recorder.record("te-wgrad-cleanup", native_state=fallback.bf16_wgrad_state())
                recorder.flush()
            except Exception as exc:
                if primary is None:
                    raise
                primary.add_note(f"Additional native wgrad cleanup failure: {exc}")


def run(args, deps):
    counts = windows(args)
    rank = int(os.environ["RANK"])
    need(int(os.environ["WORLD_SIZE"]) == 8, "Native control requires eight ranks.")
    receipt = checkpoint_source(args, rank)
    rows = load_rows(args.rows)
    args.output.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(args.output, rank, rows, "megatron", deps.torch.cuda, counts=counts,
                        aggregate=lambda elapsed, peak: rank_max(deps.torch, elapsed, peak))
    sources = {name: source_pin(value) for name, value in {
        "native_step": deps.training.train_step, "native_pretrain": deps.package.pretrain,
        "native_forward": deps.GPT.forward, "native_scale": deps.DDP.scale_gradients,
        "native_sampler": deps.Sampler, "comparison_native": run, "comparison_control": Recorder,
        "native_low_level_dataset": deps.LowLevelDataset, "native_schedule": deps.schedule,
        "native_finalize_grads": deps.finalize_grads,
        "te_linear": deps.te_linear.general_gemm}.items()}
    sources["te_extension"] = {"path": str(Path(deps.te_extension.__file__).resolve()),
                               **file_pin(deps.te_extension.__file__)}
    argv = native_arguments(args)
    sources["native_entrypoint"] = {"path": str(Path(argv[0]).resolve()), **file_pin(argv[0])}
    verify_known_sources(sources, "megatron")
    trace = GradientTrace(recorder, sources) if getattr(args, "gradient_trace", None) == MODE else None
    if trace is not None:
        bind_runtime_sources("megatron", sources)
    recorder.record("launch", argv=argv, observed_sources=sources.copy(), timing_scope=TIMING,
                    counts=list(counts), checkpoint_receipt=receipt, te_mode=args.te_mode,
                    gradient_parity_qualified=False, numerical_parity_qualified=False,
                    **({"gradient_trace": trace.contract} if trace is not None else {}))
    recorder.flush()
    with te_mode(args.te_mode, recorder, sources), hooks(recorder, deps, sources, trace), replaced(sys, "argv", argv):
        deps.run_path(argv[0], run_name="__main__")
    recorder.completed()
    deps.torch.distributed.barrier()
    if rank == 0:
        checkpoint = args.output / "native-final"
        need(int((checkpoint / "latest_checkpointed_iteration.txt").read_text()) == recorder.step,
             "Native final checkpoint iteration differs from completed training.")
        value = completion(recorder, args, sources,
                           {"path": str(checkpoint.resolve()), "iteration": recorder.step})
        value.update(parent_checkpoint_receipt=receipt, te_mode=args.te_mode,
                     te_runtime_observations=[event for event in recorder.events if event["kind"].startswith("te-wgrad-")])
        if trace is not None:
            value.update(gradient_trace=trace.contract, performance_comparison_qualified=False)
        write_new(args.output / "training-complete.json", value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "hf-model", "tokenizer", "rows", "checkpoint", "checkpoint-receipt", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--te-mode", choices=("stock", "lumi-bf16-wgrad"), default="stock")
    parser.add_argument("--gradient-trace", choices=(MODE,), help="Capture first-update mapped gradients; diagnostic timings only.")
    add_windows(parser)
    args = parser.parse_args()
    sys.path[:0] = [str(args.root / "megatron-native"), str(args.root / "megatron-bridge/src")]
    import torch
    import megatron.training.training as training
    import megatron.training as package
    from megatron.core import parallel_state
    from megatron.core.models.gpt import GPTModel
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
    from megatron.training.datasets.data_samplers import MegatronPretrainingSampler
    from megatron.training.datasets.packed_sft_dataset import PackedSFTLowLevelDataset
    from megatron.core.pipeline_parallel.schedules import forward_step
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    import transformer_engine.pytorch.module.linear as te_linear
    import transformer_engine_torch
    run(args, SimpleNamespace(torch=torch, training=training, package=package, parallel=parallel_state,
        GPT=GPTModel, DDP=DistributedDataParallel, Sampler=MegatronPretrainingSampler,
        LowLevelDataset=PackedSFTLowLevelDataset, schedule=forward_step, finalize_grads=finalize_model_grads,
        te_linear=te_linear, te_extension=transformer_engine_torch, run_path=runpy.run_path))


if __name__ == "__main__":
    main()
