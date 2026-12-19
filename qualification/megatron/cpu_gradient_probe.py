"""Check pinned loss-normalization functions with two CPU/Gloo ranks and a toy model.

This executes source-extracted functions, not a Megatron/TRL distributed trainer.
GPU kernels, native DDP/ZeRO buckets, PP/CP and mixed precision remain unqualified.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from datetime import timedelta
import functools
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F


WORLD_SIZE = 2
VOCAB_SIZE = 11
LEARNING_RATE = 0.125
ATOL = 1e-7
MODES = (
    "native_global_tokens",
    "native_mean_of_means",
    "native_wrong_average_collective",
    "trl_global_tokens",
    "trl_injected_compensation_omission",
    "native_masked_padding",
    "trl_masked_padding",
    "native_mask_ignored",
)
MATCHING_MODES = {"native_global_tokens", "trl_global_tokens",
                  "native_masked_padding", "trl_masked_padding"}


def compile_nodes(nodes, path, namespace):
    """Keep function bodies intact; defer annotations to avoid importing GPU code."""
    tree = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
              *nodes],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)


def extract(path, names, namespace, class_name=None, base=None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if class_name:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef)
                    and node.name == class_name)
    nodes = [node for node in body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f"Missing source function in {path.name}: {names}")
    if class_name:
        nodes = [ast.ClassDef(name=class_name,
                             bases=[ast.Name(id=base, ctx=ast.Load())] if base else [],
                             keywords=[], body=nodes, decorator_list=[])]
    compile_nodes(nodes, path, namespace)


def verify_sources(roots, pins):
    for group, files in pins.items():
        for relative, expected in files.items():
            actual = hashlib.sha256((roots[group] / relative).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Source changed: {group}/{relative}")


def forbidden(*_args, **_kwargs):
    raise AssertionError("An excluded native model feature unexpectedly executed")


def load_functions(roots):
    native = roots["megatron"]
    packages = roots["python_packages"]
    namespace = {
        "torch": torch, "nn": torch.nn, "F": F,
        "has_nvidia_modelopt": False,
        "get_args": lambda: SimpleNamespace(check_for_nan_in_loss_and_grad=False,
                                            check_for_spiky_loss=False),
        "get_rerun_state_machine": lambda: None,
        "get_model_config": lambda model: model.config,
        "get_pp_last_rank": lambda group: dist.get_process_group_ranks(group)[-1],
    }
    # These are inapplicable to the single-matrix, untied, non-MoE toy model.
    for name in ("_allreduce_conditional_embedding_grads", "_allreduce_non_tensor_model_parallel_grads",
                 "_allreduce_word_embedding_grads", "_allreduce_position_embedding_grads",
                 "reset_model_temporary_tensors"):
        namespace[name] = lambda *_args: None
    extract(native / "pretrain_gpt.py", {"loss_func"}, namespace)
    extract(native / "megatron/core/pipeline_parallel/schedules.py",
            {"forward_step_calc_loss"}, namespace)
    extract(native / "megatron/core/distributed/finalize_model_grads.py",
            {"finalize_model_grads"}, namespace)
    extract(packages / "transformers/loss/loss_utils.py",
            {"ForCausalLMLoss", "fixed_cross_entropy"}, namespace)
    extract(packages / "transformers/trainer.py",
            {"compute_loss", "_get_num_items_in_batch"}, namespace, "Trainer")
    extract(packages / "trl/trainer/utils.py", {"entropy_from_logits"}, namespace)
    extract(packages / "trl/trainer/sft_trainer.py", {"compute_loss"}, namespace,
            "SFTTrainer", "Trainer")
    # The schedule imports MTP even when disabled. Fail if that stub is used.
    mtp = ModuleType("megatron.core.transformer.multi_token_prediction")
    mtp.MTPLossAutoScaler = SimpleNamespace(set_loss_scale=forbidden)
    sys.modules[mtp.__name__] = mtp
    return namespace


def batches(rank, *, change_padding=False):
    """Two microbatches/rank, supervised counts [1,0] and [2,3]."""
    rows = [([1, 2, 3, 4, 0, 0], [0, 0, 1, 0, 0, 0]),
            ([5, 6, 7, 8, 0, 0], [0, 0, 0, 0, 0, 0]),
            ([2, 4, 6, 8, 0, 0], [0, 0, 1, 1, 0, 0]),
            ([3, 5, 7, 9, 0, 0], [0, 1, 1, 1, 0, 0])]
    result = []
    for tokens, mask in rows[2 * rank:2 * rank + 2]:
        if change_padding:
            tokens = tokens[:-2] + [10, 10]
        result.append({"input_ids": torch.tensor([tokens]),
                       "labels": torch.tensor([[token if active else -100
                                                for token, active in zip(tokens, mask, strict=True)]]),
                       "attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0]])})
    return result


def initial_weights():
    return torch.sin(torch.arange(VOCAB_SIZE * VOCAB_SIZE).reshape(VOCAB_SIZE, VOCAB_SIZE)
                     .to(torch.float32) * 0.37) * 0.7


def oracle(change_padding=False):
    """Independent objective: explicitly gather each supervised next-token log-probability."""
    weight = initial_weights().requires_grad_()
    selected = []
    for rank in range(WORLD_SIZE):
        for batch in batches(rank, change_padding=change_padding):
            for position in range(1, batch["labels"].shape[1]):
                target = int(batch["labels"][0, position])
                if target != -100:
                    previous = int(batch["input_ids"][0, position - 1])
                    selected.append(-weight[previous].log_softmax(-1)[target])
    loss = torch.stack(selected).mean()
    loss.backward()
    return {"supervised_tokens": len(selected), "loss": float(loss.detach()),
            "gradient": weight.grad, "update": weight.detach() - LEARNING_RATE * weight.grad}


def fault_oracle(mode):
    """Analytic softmax-minus-onehot gradients with the fault's explicit token weights."""
    weights = initial_weights()
    gradient = torch.zeros_like(weights)
    probabilities = weights.softmax(-1)
    for rank in range(WORLD_SIZE):
        for batch in batches(rank):
            tokens = batch["input_ids"][0].tolist()
            labels = batch["labels"][0].tolist()
            count = sum(label != -100 for label in labels)
            for position, previous in enumerate(tokens):
                target = tokens[position + 1] if position + 1 < len(tokens) else 0
                supervised = position + 1 < len(labels) and labels[position + 1] != -100
                if mode == "native_mask_ignored":
                    coefficient = 1 / 24
                elif not supervised:
                    continue
                elif mode == "native_mean_of_means":
                    coefficient = 1 / (4 * count)
                else:
                    # Both injected DP errors are exactly half the global-token gradient.
                    coefficient = 1 / 12
                contribution = probabilities[previous].clone()
                contribution[target] -= 1
                gradient[previous] += coefficient * contribution
    return {"gradient": gradient, "update": weights - LEARNING_RATE * gradient}


class ToyModel(torch.nn.Module):
    def __init__(self, causal_loss):
        super().__init__()
        self.weight = torch.nn.Parameter(initial_weights())
        self.causal_loss = causal_loss
        self.config = SimpleNamespace(timers=None, moe_router_enable_expert_bias=False,
                                      calculate_per_token_loss=True)
        self.average_collective = False
        self.scales = []

    def forward(self, input_ids, labels, num_items_in_batch, **_kwargs):
        logits = self.weight[input_ids]
        loss = self.causal_loss(logits, labels, VOCAB_SIZE, num_items_in_batch)
        class Output(dict):
            __getattr__ = dict.__getitem__
        return Output(loss=loss, logits=logits)

    def finish_grad_sync(self, force_all_reduce=False):
        # Explicit test adapter, not native DDP bucket code.
        dist.all_reduce(self.weight.grad, op=dist.ReduceOp.SUM)
        if self.average_collective:
            self.weight.grad.div_(WORLD_SIZE)

    def scale_gradients(self, scaling):
        self.scales.append(float(scaling))
        self.weight.grad.mul_(scaling)


def gather(value):
    values = [torch.empty_like(value) for _ in range(WORLD_SIZE)]
    dist.all_gather(values, value)
    return torch.stack(values)


def exercise(mode, rank, functions, groups):
    model = ToyModel(functions["ForCausalLMLoss"])
    microbatches = batches(rank, change_padding=mode.endswith("masked_padding"))
    local_counts = [int(batch["labels"].ne(-100).sum()) for batch in microbatches]
    if mode.startswith("native_"):
        token_mode = mode != "native_mean_of_means"
        model.config.calculate_per_token_loss = token_mode
        model.average_collective = mode in {"native_mean_of_means", "native_wrong_average_collective"}
        count = torch.tensor(0, dtype=torch.int)
        for batch in microbatches:
            logits = model.weight[batch["input_ids"]]
            # Native CE receives real token IDs at *all* positions. Only its
            # loss_mask excludes prompt, padding and the final next-token target.
            targets = F.pad(batch["input_ids"], (0, 1), value=0)[..., 1:]
            mask = F.pad(batch["labels"], (0, 1), value=-100)[..., 1:].ne(-100)
            if mode == "native_mask_ignored":
                mask = torch.ones_like(mask)
            losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(),
                                     reduction="none").view_as(targets)
            loss, tokens = functions["forward_step_calc_loss"](
                model, losses, functools.partial(functions["loss_func"], mask), model.config,
                None, False, len(microbatches), [], cp_group_size=1, is_last_stage=True)
            loss.backward()
            count += tokens
        functions["finalize_model_grads"]([model], count if token_mode else None,
                                           pg_collection=groups)
        denominator = int(count) if token_mode else None
    else:
        trainer = functions["SFTTrainer"]()
        trainer.model = model
        trainer.args = SimpleNamespace(average_tokens_across_devices=True, n_gpu=0,
                                       world_size=WORLD_SIZE, use_liger_kernel=False)
        trainer.accelerator = SimpleNamespace(num_processes=WORLD_SIZE, gather=gather,
                                              gather_for_metrics=gather, parallelism_config=None)
        trainer.label_smoother = trainer.compute_loss_func = None
        trainer.model_accepts_loss_kwargs = True
        trainer.num_virtual_tokens = trainer._total_train_tokens = 0
        trainer.aux_loss_enabled = False
        trainer._metrics = {"train": defaultdict(list)}
        count = trainer._get_num_items_in_batch(microbatches, torch.device("cpu"))
        denominator = int(count)
        if mode == "trl_injected_compensation_omission":
            trainer.args.average_tokens_across_devices = False
        for batch in microbatches:
            trainer.compute_loss(model, dict(batch), num_items_in_batch=count).backward()
        model.average_collective = True
        model.finish_grad_sync()
    gradient = model.weight.grad.detach().clone()
    torch.optim.SGD(model.parameters(), lr=LEARNING_RATE).step()
    return {"mode": mode, "local_counts": local_counts, "global_denominator": denominator,
            "scales": model.scales, "gradient": gradient.tolist(),
            "update": model.weight.detach().tolist()}


def worker(rank, roots, pins, output):
    torch.set_num_threads(1)
    verify_sources(roots, pins)
    functions = load_functions(roots)
    dist.init_process_group("gloo", init_method=(output / "gloo-init").as_uri(),
                            rank=rank, world_size=WORLD_SIZE, timeout=timedelta(seconds=45))
    try:
        singletons = [dist.new_group([member]) for member in range(WORLD_SIZE)]
        groups = SimpleNamespace(tp=singletons[rank], pp=singletons[rank], embd=None,
                                 pos_embd=None, dp_cp=dist.group.WORLD)
        results = [exercise(mode, rank, functions, groups) for mode in MODES]
        (output / f"rank-{rank}.json").write_text(json.dumps(results, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


def evaluate(rank_results):
    if len(rank_results) != WORLD_SIZE or any(len(rows) != len(MODES) for rows in rank_results):
        raise ValueError("Expected every mode on both ranks")
    reference = oracle()
    padded = oracle(change_padding=True)
    if not torch.equal(reference["gradient"], padded["gradient"]):
        raise AssertionError("Masked padding altered the oracle gradient")
    if reference["supervised_tokens"] != 6:
        raise AssertionError("Unexpected reference token count")
    checks = []
    for index, mode in enumerate(MODES):
        observed = [rank[index] for rank in rank_results]
        if any(row["mode"] != mode for row in observed):
            raise ValueError("Modes differ between rank receipts")
        gradients = [torch.tensor(row["gradient"]) for row in observed]
        updates = [torch.tensor(row["update"]) for row in observed]
        if any(value.shape != (VOCAB_SIZE, VOCAB_SIZE) or not bool(value.isfinite().all())
               for value in [*gradients, *updates]):
            raise ValueError("Expected complete finite toy gradients and updates")
        if [row["local_counts"] for row in observed] != [[1, 0], [2, 3]]:
            raise ValueError("Unexpected microbatch supervision counts")
        error = max(float((gradient - reference["gradient"]).abs().max()) for gradient in gradients)
        update_error = max(float((update - reference["update"]).abs().max()) for update in updates)
        expected_match = mode in MATCHING_MODES
        identical_ranks = all(torch.equal(gradients[0], gradient) for gradient in gradients[1:])
        identical_ranks &= all(torch.equal(updates[0], update) for update in updates[1:])
        expected_denominator = (None if mode == "native_mean_of_means" else
                                24 if mode == "native_mask_ignored" else 6)
        denominator_ok = all(row["global_denominator"] == expected_denominator for row in observed)
        expected_scales = ([1 / expected_denominator] if mode.startswith("native_")
                           and expected_denominator else [])
        scales_ok = all(len(row["scales"]) == len(expected_scales)
                        and all(abs(actual - expected) <= ATOL for actual, expected
                                in zip(row["scales"], expected_scales, strict=True))
                        for row in observed)
        matches = error <= ATOL and update_error <= ATOL
        expected_difference = error > ATOL and update_error > ATOL
        expected = reference if expected_match else fault_oracle(mode)
        control_error = max(float((value - expected[field]).abs().max())
                            for field, values in (("gradient", gradients), ("update", updates))
                            for value in values)
        checks.append({"mode": mode, "expected_match": expected_match, "matches_reference": matches,
                       "max_gradient_error": error, "max_update_error": update_error,
                       "max_error_against_expected_control": control_error,
                       "identical_rank_gradients_and_updates": identical_ranks,
                       "passed": (matches if expected_match else expected_difference)
                       and identical_ranks and denominator_ok and scales_ok and control_error <= ATOL})
    return {"passed": all(check["passed"] for check in checks), "atol": ATOL, "checks": checks,
            "reference": {key: value.tolist() if isinstance(value, torch.Tensor) else value
                          for key, value in reference.items()}, "masked_padding_invariance": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megatron", type=Path, required=True)
    parser.add_argument("--python-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = {"megatron": args.megatron, "python_packages": args.python_packages}
    pins_path = Path(__file__).with_name("gradient-source-pins.json")
    pins = json.loads(pins_path.read_text())
    verify_sources(roots, pins)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.multiprocessing.spawn(worker, args=(roots, pins, output), nprocs=WORLD_SIZE, join=True)
    result = evaluate([json.loads((output / f"rank-{rank}.json").read_text())
                       for rank in range(WORLD_SIZE)])
    result.update({"schema_version": 1, "scope": __doc__, "cpu_only": True,
                   "torch": torch.__version__, "world_size": WORLD_SIZE,
                   "model": "FP32 bigram logits; 11x11 trainable matrix; SGD first update",
                   "source_sha256": pins,
                   "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "source_pins_sha256": hashlib.sha256(pins_path.read_bytes()).hexdigest(),
                   "rank_sha256": {f"rank-{rank}.json": hashlib.sha256(
                       (output / f"rank-{rank}.json").read_bytes()).hexdigest()
                       for rank in range(WORLD_SIZE)},
                   "excluded": ["native DDP/ZeRO buckets", "Trainer/Accelerate backward",
                                "PP/CP/TP execution", "GPU kernels and precision", "AdamW",
                                "attention/packing semantics", "Prelude numerical parity"]})
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
