"""Single-device packed-input isolation measurements through real TRL and Liger.

This bounded diagnostic takes a retained CPU input-contract report. It performs
forward/backward without optimizer updates, serving, distributed execution, or
checkpoint publication. Run only inside an explicitly selected GPU job.

Moved from OpenEuroLLM/post-training@d08af36a46243c7a295947a11084893fa0ba509f.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

from . import packed_inputs
from .packed_inputs import (
    audit_batch,
    conversation_rows,
    perturbation_inputs,
    pin,
    require,
)


RUNTIME_PROFILES = {
    "lumi-rocm724": {
        "packages": {
            "trl": "0.29.0",
            "transformers": "5.3.0",
            "liger-kernel": "0.7.0",
            "flash-attn": "2.8.3.post1",
        },
        "torch_release": "2.9.1",
        "hip_prefix": "7.2.",
    },
    "tensorwave-primus262": {
        "packages": {
            "trl": "0.29.0",
            "transformers": "5.2.0",
            "liger-kernel": "0.7.0",
            "flash-attn": "2.8.3",
        },
        "torch_exact": "2.10.0a0+git449b176",
        "hip_exact": "7.2.26015",
    },
}


def validate_runtime_profile(name, packages, *, torch_version, hip_version):
    """Named support is checked in addition to the exact retained runtime pins."""
    require(name in RUNTIME_PROFILES, "Unknown packed-probe runtime profile.")
    profile = RUNTIME_PROFILES[name]
    for package, expected in profile["packages"].items():
        require(
            packages.get(package) == expected,
            f"Runtime profile {name} requires {package}=={expected}.",
        )
    if "torch_exact" in profile:
        require(
            torch_version == profile["torch_exact"] and hip_version == profile["hip_exact"],
            f"Selected Torch/HIP build differs from runtime profile {name}.",
        )
    else:
        require(
            torch_version.split("+")[0] == profile["torch_release"],
            f"Selected Torch release differs from runtime profile {name}.",
        )
        require(
            hip_version is not None and hip_version.startswith(profile["hip_prefix"]),
            f"Selected HIP version differs from runtime profile {name}.",
        )


def callable_identity(value):
    """Retain raw and unwrapped provenance; metadata does not establish identity."""

    def describe(function):
        path = inspect.getfile(function)
        return {
            "module": function.__module__,
            "qualname": function.__qualname__,
            "file": path,
            "source": pin(path),
        }

    return {"raw": describe(value), "unwrapped": describe(inspect.unwrap(value))}


def validate_liger_binding(model, expected):
    """Require the exact selected Liger function bound to the measured instance."""
    forward = model.forward
    require(
        inspect.ismethod(forward) and forward.__self__ is model and forward.__func__ is expected,
        "Actual model forward is not the exact Liger Qwen3 function bound to this model.",
    )


def initialize_liger_for_direct_loss(trainer, result):
    """Apply Trainer.train's official setup before this standalone loss probe."""
    from liger_kernel.transformers.model.qwen3 import lce_forward
    from transformers.integrations.liger import apply_liger_kernel

    require(trainer.args.use_liger_kernel, "Direct-loss probe requires Liger enabled.")
    model = trainer.model
    record = {
        "entrypoint": callable_identity(apply_liger_kernel),
        "kernel_config": trainer.args.liger_kernel_config,
        "before": callable_identity(model.forward),
        "expected": callable_identity(lce_forward),
        "verified_exact_binding": False,
    }
    result["liger_lifecycle"] = record
    # 5.2 applies Liger during construction; 5.3 defers it to Trainer.train().
    # Reuse an already exact binding rather than applying the integration twice.
    already_bound = (
        inspect.ismethod(model.forward)
        and model.forward.__self__ is model
        and model.forward.__func__ is lce_forward
    )
    record["already_bound_by_trainer"] = already_bound
    if not already_bound:
        apply_liger_kernel(model, trainer.args.liger_kernel_config)
    record["after"] = callable_identity(model.forward)
    validate_liger_binding(model, lce_forward)
    record["verified_exact_binding"] = True


def tensor_summary(tensor):
    import torch

    value = tensor.detach()
    # Bound temporaries even for the billion-element embedding/head matrices.
    # Sum chunk norms in Python float64; never square a full float64 GPU copy.
    squares = 0.0
    maximum = 0.0
    finite = True
    for chunk in value.reshape(-1).split(16_777_216):
        finite = finite and bool(torch.isfinite(chunk).all())
        maximum = max(maximum, float(chunk.abs().max()))
        norm = float(torch.linalg.vector_norm(chunk, dtype=torch.float64))
        squares += norm * norm
    return {
        "shape": list(value.shape),
        "finite": finite,
        "abs_max": maximum,
        "l2": math.sqrt(squares),
        "rms": math.sqrt(squares / value.numel()),
    }


def difference(left, right):
    import torch

    left, right = left.double(), right.double()
    delta = left - right
    return {
        "abs_max": float(delta.abs().max()),
        "l2": float(torch.linalg.vector_norm(delta)),
        "relative_l2": float(
            torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(left).clamp_min(1e-30)
        ),
    }


@contextmanager
def observe_flash_calls():
    """Observe actual dispatched functions; preserve their args and results."""
    import transformers.modeling_flash_attention_utils as flash

    original = flash.lazy_import_flash_attention
    calls = []

    def loader(*args, **kwargs):
        (dense, varlen, pad, unpad), process = original(*args, **kwargs)

        def observe(function, kind):
            def wrapped(*values, **options):
                calls.append(
                    {
                        "kind": kind,
                        "q_shape": list(values[0].shape),
                        "q_dtype": str(values[0].dtype),
                        "causal": bool(options.get("causal", False)),
                        "dropout_p": float(options.get("dropout_p", 0.0)),
                        "deterministic": bool(options.get("deterministic", False)),
                        "window_size": [int(n) for n in options.get("window_size", (-1, -1))],
                        "softcap": float(options.get("softcap", 0.0)),
                        "cu_seqlens_q": (
                            options["cu_seqlens_q"].tolist() if kind == "varlen" else None
                        ),
                        "cu_seqlens_k": (
                            options["cu_seqlens_k"].tolist() if kind == "varlen" else None
                        ),
                        "max_seqlen_q": int(options["max_seqlen_q"]) if kind == "varlen" else None,
                        "max_seqlen_k": int(options["max_seqlen_k"]) if kind == "varlen" else None,
                        "callable_module": function.__module__,
                        "callable_name": function.__qualname__,
                    }
                )
                return function(*values, **options)

            return wrapped

        return (observe(dense, "dense"), observe(varlen, "varlen"), pad, unpad), process

    flash.lazy_import_flash_attention = loader
    try:
        yield calls
    finally:
        flash.lazy_import_flash_attention = original


def validate_dispatch(calls, boundaries, layers, *, deterministic=False):
    require(
        len(calls) == layers, "Expected one observed FA call per layer; checkpointing is disabled."
    )
    for call in calls:
        require(
            call["kind"] == "varlen" and call["causal"] is True,
            "Actual attention dispatch was not causal variable-length Flash Attention.",
        )
        require(
            call["cu_seqlens_q"] == call["cu_seqlens_k"] == boundaries,
            "Actual Flash Attention boundaries differ from the requested condition.",
        )
        require(
            call["max_seqlen_q"]
            == call["max_seqlen_k"]
            == max(b - a for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)),
            "Actual Flash Attention maximum length differs.",
        )
        require(call["dropout_p"] in (None, 0, 0.0), "Attention dropout must be zero.")
        require(
            call["deterministic"] is deterministic,
            "Actual FA backward mode differs from the selected condition.",
        )
        require(
            call["callable_module"].startswith("flash_attn."),
            "Actual dispatch did not use the selected Flash Attention package.",
        )


def run_one(trainer, batch, report, *, merged, loss_path, seed, deterministic=False):
    import torch

    model = trainer.model
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    inputs = {key: value.clone().to(trainer.args.device) for key, value in batch.items()}
    total = inputs["input_ids"].shape[1]
    boundaries = [0, total] if merged else report["pair"]["boundaries"]
    if merged:
        # Deliberate negative control: change only FA boundaries. Keep local
        # position_ids intact so the RoPE positions remain identical.
        cu = torch.tensor(boundaries, dtype=torch.int32, device=trainer.args.device)
        inputs.update(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=total, max_length_k=total)
    count = int((inputs["labels"][:, 1:] != -100).sum())
    require(
        count == report["intervention"]["document_b"]["assistant_targets"],
        "B-only shifted-target denominator changed.",
    )
    require(int((inputs["labels"] != -100).sum()) == count, "Unexpected first-token target.")
    denominator = trainer._get_num_items_in_batch([inputs], trainer.args.device)
    require(
        denominator is not None and int(denominator) == count,
        "Actual Trainer token denominator differs from the independent shifted count.",
    )
    activations, handles, forwarded = {}, [], []

    def remember(name):
        def hook(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            value.retain_grad()
            activations[name] = value

        return hook

    def forward_hook(module, values, kwargs):
        forwarded.append(
            {
                "skip_logits": kwargs.get("skip_logits"),
                "return_token_accuracy": kwargs.get("return_token_accuracy"),
                "use_token_scaling": kwargs.get("use_token_scaling"),
                "use_cache": kwargs.get("use_cache"),
                "num_items_in_batch": int(kwargs["num_items_in_batch"]),
                "position_ids": kwargs["position_ids"].tolist(),
            }
        )

    handles.append(model.register_forward_pre_hook(forward_hook, with_kwargs=True))
    handles.append(model.get_input_embeddings().register_forward_hook(remember("embedding_output")))
    indices = sorted({0, len(model.model.layers) // 2, len(model.model.layers) - 1})
    for index in indices:
        handles.append(model.model.layers[index].register_forward_hook(remember(f"layer_{index}")))
    try:
        with observe_flash_calls() as calls, trainer.compute_loss_context_manager():
            if loss_path == "liger":
                loss, outputs = trainer.compute_loss(
                    model, inputs, return_outputs=True, num_items_in_batch=denominator
                )
            else:
                # Separate diagnostic: same patched model, materialized logits,
                # bypassing SFTTrainer's required skip_logits=True selection.
                outputs = model(
                    **inputs, skip_logits=False, use_cache=False, num_items_in_batch=denominator
                )
                loss = outputs.loss
        require(
            len(forwarded) == 1 and forwarded[0]["skip_logits"] is (loss_path == "liger"),
            "Model did not receive the selected skip_logits value.",
        )
        require(
            forwarded[0]["position_ids"] == batch["position_ids"].tolist(),
            "Model RoPE positions changed between conditions.",
        )
        require(
            (outputs.logits is None) == (loss_path == "liger"),
            "Actual logits presence differs from the selected loss path.",
        )
        if loss_path == "liger":
            require(
                forwarded[0]["return_token_accuracy"] is True
                and forwarded[0]["use_token_scaling"] is False,
                "Actual TRL Liger loss options differ from SFT expectations.",
            )
        require(bool(torch.isfinite(loss)), "Non-finite B-only loss.")
        trainer.accelerator.backward(loss)
        torch.cuda.synchronize()
        validate_dispatch(calls, boundaries, len(model.model.layers), deterministic=deterministic)
        a, b = report["intervention"]["document_a"], report["intervention"]["document_b"]
        measurements = {
            "loss": float(loss.detach()),
            "denominator": count,
            "forwarded": forwarded[0],
            "flash_calls": calls,
            "activations": {},
            "parameter_gradients": {},
            "parameter_gradient_comparison_rows": {},
        }
        retained = {}
        for name, value in activations.items():
            require(value.grad is not None, f"Missing retained activation gradient: {name}")
            measurements["activations"][name] = {}
            for label, document in (("A", a), ("B", b)):
                region = (slice(None), slice(document["start"], document["end"]))
                measurements["activations"][name][label] = {
                    "value": tensor_summary(value[region]),
                    "gradient": tensor_summary(value.grad[region]),
                }
                require(
                    all(
                        part["finite"] for part in measurements["activations"][name][label].values()
                    ),
                    f"Non-finite activation/gradient in {name}/{label}",
                )
                if name == "embedding_output" or label == "B":
                    retained[f"{name}.{label}.gradient"] = value.grad[region].detach().float().cpu()
            if name == "embedding_output":
                measurements["embedding_positions"] = {
                    "input_ids": batch["input_ids"][0].tolist(),
                    "value_rms": value.detach().double().square().mean(-1).sqrt()[0].tolist(),
                    "gradient_rms": value.grad.detach()
                    .double()
                    .square()
                    .mean(-1)
                    .sqrt()[0]
                    .tolist(),
                    "gradient_abs_max": value.grad.detach().abs().amax(-1)[0].tolist(),
                }
            if name.startswith("layer_"):
                retained[f"{name}.B.value"] = value[:, b["start"] : b["end"]].detach().float().cpu()
        # Every parameter gradient is checked; only named representative matrices
        # are retained for cross-run comparison. Shared weight rows are not
        # interpreted as position-specific attention evidence.
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            require(parameter.grad is not None, f"Missing trainable parameter gradient: {name}")
            summary = tensor_summary(parameter.grad)
            require(summary["finite"], f"Non-finite parameter gradient: {name}")
            measurements["parameter_gradients"][name] = summary
            if any(
                name == f"model.layers.{index}.self_attn.{projection}.weight"
                for index in indices
                for projection in ("q_proj", "v_proj")
            ):
                rows = sorted({0, parameter.shape[0] // 2, parameter.shape[0] - 1})
                measurements["parameter_gradient_comparison_rows"][name] = rows
                retained[f"parameter.{name}"] = parameter.grad.detach()[rows].float().cpu()
        require(
            any(key.startswith("parameter.") for key in retained), "No comparison parameters found."
        )
        return measurements, retained
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)


def assess(measurements, comparisons, *, atol, rtol, sensitivity_factor):
    """Apply prespecified thresholds; inconclusive sensitivity never passes."""
    repeat = [row for row in comparisons if row["kind"] == "repeat"]
    isolated = [row for row in comparisons if row["kind"] == "isolated_change"]
    negative = [row for row in comparisons if row["kind"] == "merged_change"]
    loss_floor = max(row["loss_abs"] for row in repeat)
    gradient_floor = max(
        row["tensors"]["embedding_output.B.gradient"]["relative_l2"] for row in repeat
    )
    loss_limit = max(atol, sensitivity_factor * loss_floor)
    gradient_limit = max(rtol, sensitivity_factor * gradient_floor)
    tensor_keys = set(isolated[0]["tensors"]) - {"embedding_output.A.gradient"}
    repeat_stable = all(
        row["loss_abs"] <= atol
        and all(row["tensors"][key]["relative_l2"] <= rtol for key in tensor_keys)
        for row in repeat
    )
    isolated_zero = all(
        row["activations"]["embedding_output"]["A"]["gradient"]["abs_max"] == 0.0
        for name, row in measurements.items()
        if name.startswith("isolated_")
    )
    isolated_stable = all(
        row["loss_abs"] <= atol
        and all(row["tensors"][key]["relative_l2"] <= rtol for key in tensor_keys)
        for row in isolated
    )
    negative_gradient = all(
        row["activations"]["embedding_output"]["A"]["gradient"]["abs_max"] > 0.0
        for name, row in measurements.items()
        if name.startswith("merged_")
    )
    sensitivity = all(
        row["loss_abs"] > loss_limit
        or row["tensors"]["embedding_output.B.gradient"]["relative_l2"] > gradient_limit
        for row in negative
    )
    return {
        "repeat_noise_within_prespecified_limits": repeat_stable,
        "isolated_A_input_gradient_exact_zero": isolated_zero,
        "isolated_B_and_selected_parameter_stability": isolated_stable,
        "merged_A_input_gradient_nonzero": negative_gradient,
        "merged_perturbation_sensitive": sensitivity,
        "fixture_isolation_test_passed": repeat_stable
        and isolated_zero
        and isolated_stable
        and negative_gradient
        and sensitivity,
        "loss_repeat_floor": loss_floor,
        "B_gradient_repeat_relative_floor": gradient_floor,
        "sensitivity_loss_threshold": loss_limit,
        "sensitivity_B_gradient_relative_threshold": gradient_limit,
        "isolation_loss_limit": atol,
        "isolation_tensor_relative_limit": rtol,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-profile", choices=sorted(RUNTIME_PROFILES), required=True)
    parser.add_argument("--cpu-report", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-config-sha256", required=True)
    parser.add_argument("--runtime-inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--loss-path", choices=("liger", "plain-logits"), default="liger")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-atol", type=float, default=1e-6)
    parser.add_argument("--gradient-rtol", type=float)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Separate deterministic-FA diagnostic; changes the default FA algorithm.",
    )
    parser.add_argument("--sensitivity-factor", type=float, default=10.0)
    args = parser.parse_args(argv)
    if args.gradient_rtol is None:
        args.gradient_rtol = 1e-6 if args.deterministic else 1e-2
    args.output.mkdir(parents=True, exist_ok=False)

    result = {
        "schema_version": 1,
        "status": "initializing",
        "simulation": False,
        "gpu_executed": None,
        "gpu_execution_attempted": False,
        "production_training_qualified": False,
        "distributed_training_qualified": False,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    try:
        execute(args, result)
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        result["tensor_artifacts"] = {p.name: pin(p) for p in args.output.glob("*.pt")}
        (args.output / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")


def execute(args, result):
    original_deterministic = os.environ.get("FLASH_ATTENTION_DETERMINISTIC")
    if args.deterministic:
        os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    else:
        require(
            original_deterministic in (None, "0"),
            "Default-path probe cannot inherit deterministic FA; use its separate explicit mode.",
        )
    result["flash_attention_environment"] = {
        "inherited": original_deterministic,
        "effective": os.environ.get("FLASH_ATTENTION_DETERMINISTIC"),
        "explicit_algorithm_delta": args.deterministic,
    }
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    require(args.repeats >= 3, "Require at least three repeats per condition.")
    require(
        args.loss_atol > 0 and args.gradient_rtol > 0 and args.sensitivity_factor >= 10,
        "Require positive tolerances and a sensitivity factor of at least ten.",
    )
    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Require exactly one explicitly visible GPU.",
    )
    validate_runtime_profile(
        args.runtime_profile,
        {
            "trl": trl.__version__,
            "transformers": transformers.__version__,
            "liger-kernel": importlib.metadata.version("liger-kernel"),
            "flash-attn": importlib.metadata.version("flash-attn"),
        },
        torch_version=torch.__version__,
        hip_version=torch.version.hip,
    )
    runtime = json.loads(args.runtime_inventory.read_text())
    require(
        runtime["gpu_executed"] is False, "Require independently retained CPU source inventory."
    )
    for name, version in runtime["packages"].items():
        require(importlib.metadata.version(name) == version, f"Runtime package changed: {name}")
    distributions = {
        "trl": "trl",
        "transformers": "transformers",
        "liger_kernel": "liger-kernel",
        "flash_attn": "flash-attn",
        "torch": "torch",
    }
    critical = {
        "trl/trainer/sft_trainer.py",
        "transformers/modeling_flash_attention_utils.py",
        "transformers/models/qwen3/modeling_qwen3.py",
        "liger_kernel/transformers/model/qwen3.py",
        "liger_kernel/transformers/model/loss_utils.py",
        "flash_attn/flash_attn_interface.py",
    }
    require(
        critical <= set(runtime["sources"]), "Runtime inventory lacks critical selected sources."
    )
    for relative, expected_pin in runtime["sources"].items():
        distribution = importlib.metadata.distribution(distributions[relative.split("/")[0]])
        located = Path(distribution.locate_file(relative))
        imported = importlib.import_module(relative.removesuffix(".py").replace("/", "."))
        require(
            Path(imported.__file__).resolve() == located.resolve(),
            f"Runtime import is shadowed by another source path: {relative}",
        )
        require(
            pin(imported.__file__) == {key: expected_pin[key] for key in ("bytes", "sha256")},
            f"Runtime source changed: {relative}",
        )
    result["runtime_inventory"] = pin(args.runtime_inventory)
    result["packages"] = dict(runtime["packages"])
    result["torch_runtime"] = {"version": torch.__version__, "hip": torch.version.hip}
    require(
        pin(args.model / "config.json")["sha256"] == args.model_config_sha256,
        "Model configuration differs from the selected source pin.",
    )
    report = json.loads(args.cpu_report.read_text())
    require(report["status"] == "cpu_packed_input_contract_passed", "CPU contract did not pass.")
    require(
        pin(packed_inputs.__file__) == report["probe"],
        "Imported input audit source differs from the CPU report; rerun CPU preparation.",
    )
    require(pin(args.cases) == report["cases"], "Cases differ from CPU evidence.")
    require(
        pin(args.tokenizer / "tokenizer.json") == report["tokenizer"],
        "Tokenizer differs from CPU evidence.",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    require(
        hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == report["template_sha256"],
        "Template differs from CPU evidence.",
    )
    selected = {doc["matching_source_ids"][0] for doc in report["pair"]["documents"]}
    cases = [row for row in json.loads(args.cases.read_text()) if row["id"] in selected]
    expected = [
        {
            "id": doc["matching_source_ids"][0],
            "input_ids": report["pair"]["tokens"][doc["start"] : doc["end"]],
            "assistant_masks": report["pair"]["assistant_masks"][doc["start"] : doc["end"]],
        }
        for doc in report["pair"]["documents"]
    ]
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    require(model.config.model_type == "qwen3", "This diagnostic is limited to selected Qwen3.")
    require(model.config.attention_dropout == 0, "Selected model has nonzero attention dropout.")
    config = SFTConfig(
        output_dir=str(args.output / "trainer"),
        bf16=True,
        report_to="none",
        packing=True,
        assistant_only_loss=True,
        max_length=512,
        # Keep the two-row preparation in-process; num_proc=1 still creates
        # a Manager socket and can exceed AF_UNIX limits under a long TMPDIR.
        dataset_num_proc=None,
        dataloader_num_workers=0,
        per_device_train_batch_size=1,
        gradient_checkpointing=False,
        use_liger_kernel=True,
        seed=args.seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(conversation_rows(cases)),
    )
    require(
        trainer.accelerator.num_processes == 1 and trainer.args.n_gpu == 1,
        "Distributed and DataParallel execution are outside this diagnostic.",
    )
    require(
        trainer.model_accepts_loss_kwargs
        and trainer.compute_loss_func is None
        and trainer.label_smoother is None,
        "Unexpected Trainer loss customization.",
    )
    require(
        trainer.padding_free
        and trainer.args.packing_strategy == "bfd"
        and len(trainer.train_dataset) == 1,
        "Actual selected packing mode differs.",
    )
    require(trainer.model is model, "Trainer replaced the measured model instance.")
    initialize_liger_for_direct_loss(trainer, result)
    packed = trainer.train_dataset[0]
    batch = trainer.data_collator([packed])
    require(
        audit_batch(packed, batch, expected) == report["pair"],
        "Actual GPU runtime's trainer/collator inputs differ from CPU report.",
    )
    documents = report["pair"]["documents"]
    a = documents.index(report["intervention"]["document_a"])
    b = documents.index(report["intervention"]["document_b"])
    replacement_a = documents[a]
    replacement = {
        key: report["changed_pair"][key][replacement_a["start"] : replacement_a["end"]]
        for key in ("tokens", "assistant_masks")
    }
    replacement["input_ids"] = replacement.pop("tokens")
    baseline, changed, _ = perturbation_inputs(
        batch,
        report["pair"],
        document_a=a,
        document_b=b,
        replacement=replacement,
        protected_ids=set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values()),
        vocab_size=len(tokenizer),
    )
    require(
        all(value.tolist() == report["baseline"][key] for key, value in baseline.items())
        and all(value.tolist() == report["changed"][key] for key, value in changed.items()),
        "GPU-derived B-only inputs differ from the CPU contract.",
    )
    model.train()
    measurements, comparisons, references = {}, [], {}
    result.update(
        {
            "schema_version": 1,
            "status": "running",
            "simulation": False,
            "loss_path": args.loss_path,
            "gpu_executed": None,
            "cpu_report": pin(args.cpu_report),
            "model_config": pin(args.model / "config.json"),
            "model_weights_identity": "Owned job must join this report to its independently verified model inventory.",
            "probe": pin(__file__),
            "thresholds": {
                "loss_atol": args.loss_atol,
                "gradient_rtol": args.gradient_rtol,
                "sensitivity_factor": args.sensitivity_factor,
            },
            "sources": {
                "model_forward": pin(inspect.getfile(model.forward)),
                "trainer": pin(inspect.getfile(SFTTrainer)),
            },
            "model": {
                "type": model.config.model_type,
                "layers": model.config.num_hidden_layers,
                "dtype": str(model.dtype),
                "device": str(model.device),
                "attention": model.config._attn_implementation,
                "liger_modules": {
                    "norm": model.model.norm.forward.__module__,
                    "mlp": model.model.layers[0].mlp.forward.__module__,
                    "rope": __import__(
                        "transformers.models.qwen3.modeling_qwen3",
                        fromlist=["apply_rotary_pos_emb"],
                    ).apply_rotary_pos_emb.__module__,
                },
            },
            "measurements": measurements,
            "comparisons": comparisons,
            "production_training_qualified": False,
            "distributed_training_qualified": False,
        }
    )
    for merged in (False, True):
        family = "merged" if merged else "isolated"
        for altered, inputs in ((False, baseline), (True, changed)):
            condition = family + ("_changed" if altered else "_baseline")
            for repeat in range(args.repeats):
                name = f"{condition}_{repeat}"
                result["gpu_execution_attempted"] = True
                observed, tensors = run_one(
                    trainer,
                    inputs,
                    report,
                    merged=merged,
                    loss_path=args.loss_path,
                    seed=args.seed,
                    deterministic=args.deterministic,
                )
                measurements[name] = observed
                torch.save(tensors, args.output / f"{name}.pt")
                if repeat == 0:
                    references[condition] = (observed, tensors)
                previous, reference = references[condition]
                if repeat:
                    comparisons.append(
                        {
                            "kind": "repeat",
                            "condition": name,
                            "loss_abs": abs(observed["loss"] - previous["loss"]),
                            "tensors": {
                                key: difference(reference[key], value)
                                for key, value in tensors.items()
                            },
                        }
                    )
                if altered:
                    previous, reference = references[family + "_baseline"]
                    comparisons.append(
                        {
                            "kind": family + "_change",
                            "condition": name,
                            "loss_abs": abs(observed["loss"] - previous["loss"]),
                            "tensors": {
                                key: difference(reference[key], value)
                                for key, value in tensors.items()
                            },
                        }
                    )
                result["gpu_executed"] = True
                (args.output / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
                print(json.dumps({"condition": name, "loss": observed["loss"]}), flush=True)
    result["assessment"] = assess(
        measurements,
        comparisons,
        atol=args.loss_atol,
        rtol=args.gradient_rtol,
        sensitivity_factor=args.sensitivity_factor,
    )
    result["status"] = (
        "fixture_passed"
        if result["assessment"]["fixture_isolation_test_passed"]
        else "fixture_failed_or_insensitive"
    )


if __name__ == "__main__":
    main()
