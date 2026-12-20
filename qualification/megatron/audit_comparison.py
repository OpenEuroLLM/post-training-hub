"""Independently audit the new eight-rank runtime controls and compare their timings.

This validates retained evidence, not its producer's authenticity. It establishes
no numerical/gradient parity, checkpoint readback, quality or production ranking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

from audit_training_logs import number, parse, require, same, select, subset
from comparison_control import MODEL_SHA, ROWS_SHA, TIMING

ARCHITECTURE = {"model_type": "qwen3", "vocab_size": 262145, "hidden_size": 4096,
                "intermediate_size": 12288, "num_hidden_layers": 36, "num_attention_heads": 32,
                "num_key_value_heads": 8, "head_dim": 128, "hidden_act": "silu",
                "rms_norm_eps": 1e-6, "max_position_embeddings": 262144,
                "tie_word_embeddings": False, "attention_bias": False, "attention_dropout": 0.0,
                "use_sliding_window": False, "sliding_window": None,
                "rope_parameters": {"rope_theta": 20000000, "rope_type": "default"}}
SCIENCE = {"sequence_length": 512, "global_batch": 8, "precision": "bfloat16",
           "optimizer": "AdamW", "learning_rate": 1e-5, "betas": [0.9, 0.999],
           "epsilon": 1e-8, "weight_decay": 0.0, "clip_grad": 1.0,
           "loss_normalization": "global_supervised_token_mean", "dropout": 0.0, "architecture": ARCHITECTURE}
COMMON = {"launch", "step-complete", "actual-optimizer-groups", "actual-global-preclip-norm"}
TRL_EVENTS = COMMON | {"actual-trainer-input", "actual-resolved-position-ids", "actual-sdpa-attention", "loss", "train-complete", "actual-causal-loss", "actual-trainer-loss-rescale"}
NATIVE_EVENTS = COMMON | {"actual-native-layout", "actual-native-model-input", "actual-applied-loss-mask",
                         "actual-native-loss", "actual-gradient-scaling", "actual-global-preclip-norm",
                         "te-wgrad-initial-state", "te-wgrad-final-state", "te-wgrad-cleanup", "actual-sampler-indices", "actual-dataset-row"}
SOURCE_ROLES = {
    "trl": {"trainer", "trainer_batch", "trainer_count", "accelerate_backward", "deepspeed_step",
            "rotary", "collator", "causal_loss", "trl_pad", "comparison_trl", "comparison_control"},
    "megatron": {"native_step", "native_pretrain", "native_forward", "native_scale", "native_sampler",
                 "native_low_level_dataset", "native_schedule", "native_finalize_grads", "te_linear",
                 "te_extension", "native_entrypoint", "comparison_native", "comparison_control"},
}


def pin(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Expected regular evidence file: {path}")
    raw = path.read_bytes()
    return raw, {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def sources(records):
    require(isinstance(records, dict) and bool(records), "Observed source files absent")
    for record in records.values():
        require(isinstance(record, dict) and set(record) == {"path", "sha256", "bytes"}, "Malformed source identity")
        require(isinstance(record["path"], str) and Path(record["path"]).is_absolute()
                and isinstance(record["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                and type(record["bytes"]) is int and record["bytes"] > 0, "Invalid source identity")


def optimizer(event):
    groups = event["groups"]
    require(isinstance(groups, list) and bool(groups), "Optimizer groups absent")
    for group in groups:
        subset(group["settings"], {"lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}, "Actual optimizer")
        require(type(group["parameter_count"]) is int and group["parameter_count"] >= 0
                and type(group["parameter_elements"]) is int and group["parameter_elements"] >= 0
                and isinstance(group["parameter_dtypes"], list), "Invalid optimizer group population")
    require(sum(group["parameter_count"] for group in groups) > 0, "No optimizer parameters")


def known_sources(records, framework):
    require(SOURCE_ROLES[framework] <= records.keys(), "Required observed source roles absent")
    manifest = json.loads(Path(__file__).with_name("gradient-source-pins.json").read_text())
    for relative, identity in manifest["python_packages" if framework == "trl" else "megatron"].items():
        observed = {(value["path"], value["sha256"]) for value in records.values()
                    if value["path"].endswith("/" + relative)}
        require(len(observed) == 1 and next(iter(observed))[1] == identity,
                "Known source absent, ambiguous or changed: " + relative)


def native_options(argv):
    require(isinstance(argv, list) and bool(argv) and all(isinstance(v, str) for v in argv), "Malformed native argv")
    result = {}
    index = 1
    while index < len(argv):
        name = argv[index]
        require(name.startswith("--") and name not in result, "Duplicate or invalid native option")
        has_value = index + 1 < len(argv) and not argv[index + 1].startswith("--")
        result[name] = argv[index + 1] if has_value else True
        index += 2 if has_value else 1
    return result


def launch_checks(launch, completion, framework, counts, lumi=None):
    subset(launch, {"counts": counts, "timing_scope": TIMING, "gradient_parity_qualified": False,
                    "numerical_parity_qualified": False}, "Launch contract")
    sources(launch["observed_sources"])
    known_sources(launch["observed_sources"], framework)
    require(all(same(record, completion["observed_sources"].get(key))
                for key, record in launch["observed_sources"].items()), "Launch/completion source identity differs")
    for name in ("comparison_control", "comparison_trl" if framework == "trl" else "comparison_native"):
        _, identity = pin(Path(__file__).with_name(name + ".py"))
        subset(launch["observed_sources"][name], identity, "Observer source differs from audited version")
    if framework == "trl":
        config = launch["config"]
        subset(config, {"max_steps": sum(counts), "max_length": 512, "learning_rate": 1e-5,
                        "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8,
                        "weight_decay": 0.0, "max_grad_norm": 1.0, "lr_scheduler_type": "constant",
                        "warmup_steps": 0, "bf16": True, "fp16": False, "packing": False,
                        "assistant_only_loss": True, "train_sampling_strategy": "sequential",
                        "average_tokens_across_devices": True, "use_liger_kernel": False,
                        "gradient_checkpointing": False, "per_device_train_batch_size": 1,
                        "gradient_accumulation_steps": 1, "seed": 1234, "data_seed": 1234}, "TRL config")
        ds = config["deepspeed"]
        subset(ds, {"train_batch_size": 8, "train_micro_batch_size_per_gpu": 1, "gradient_accumulation_steps": 1,
                    "gradient_clipping": 1.0, "communication_data_type": "fp32",
                    "data_types": {"grad_accum_dtype": "fp32"},
                    "optimizer": {"type": "AdamW", "params": {"lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}}}, "DeepSpeed config")
        subset(ds["zero_optimization"], {"stage": 3, "overlap_comm": False}, "ZeRO configuration")
        subset(config["model_init_kwargs"], {"dtype": "bfloat16", "attn_implementation": "sdpa", "local_files_only": True}, "HF runtime")
        model = launch["actual_model"]
        subset(model["config"], ARCHITECTURE, "Actual HF architecture")
        require(bool(model["norm_eps"]) and all(same(value, 1e-6) for value in model["norm_eps"].values()), "Actual HF norms differ")
    else:
        options = native_options(launch["argv"])
        control = json.loads(Path(__file__).with_name("proposed-control.json").read_text())
        expected = native_options(["pretrain_gpt.py", *control["megatron_args"]])
        expected.update({"--train-iters": str(sum(counts)), "--num-workers": "0",
                         "--no-barrier-with-level-1-timing": True, "--eval-interval": str(sum(counts)),
                         "--eval-iters": "0", "--log-interval": "1", "--timing-log-level": "1",
                         "--transformer-impl": "transformer_engine", "--ckpt-format": "torch_dist",
                         "--save": "BOUND_PATH", "--save-interval": str(sum(counts)),
                         "--no-save-optim": True, "--no-save-rng": True, "--data-cache-path": "BOUND_PATH"})
        bound_paths = {"--tokenizer-model", "--data-path", "--load", "--save", "--data-cache-path"}
        require(options.keys() == expected.keys(), "Native options differ from the frozen control")
        for name, value in expected.items():
            if name in bound_paths:
                require(isinstance(options[name], str) and bool(options[name]), "Missing native bound path: " + name)
            else:
                require(same(options[name], value), "Native option differs: " + name)
        require(launch["te_mode"] == ("lumi-bf16-wgrad" if lumi else "stock"), "Fallback runtime needs its separate qualified audit")


def trl_diagnostic(events, step, rank, rows, denominator):
    row = rows[(step * 8 + rank) % 16]
    (batch,) = select(events, "actual-trainer-input", 1, step)
    subset(batch, {"row_indices": [(step * 8 + rank) % 16], "sample_ids": [row["id"]],
                   "input_ids": [row["tokens"][:-1]],
                   "labels": [[token if mask else -100 for token, mask in zip(row["tokens"][:-1], row["loss_mask"][:-1])]],
                   "attention_mask": [[1] * 512], "global_supervised_denominator": denominator}, "TRL diagnostic input")
    (causal,) = select(events, "actual-causal-loss", 1, step)
    require(same(causal["global_supervised_denominator"], float(denominator))
            and number(causal["value"]) and causal["value"] >= 0, "Actual causal loss/denominator differs")
    (rescale,) = select(events, "actual-trainer-loss-rescale", 1, step)
    require(same(rescale["factor"], 8) and same(rescale["raw_loss"], causal["value"])
            and number(rescale["rescaled_loss"])
            and abs(rescale["rescaled_loss"] - 8 * causal["value"]) <= 1e-6 * max(1, abs(8 * causal["value"])),
            "Trainer DP loss rescaling differs")
    (loss,) = select(events, "loss", 1, step)
    require(number(loss["value"]) and loss["value"] >= 0, "Invalid TRL loss")
    positions = select(events, "actual-resolved-position-ids", step=step)
    attention = select(events, "actual-sdpa-attention", step=step)
    require(bool(positions) and bool(attention), "Position/attention evidence absent")
    for event in positions:
        subset(event, {"position_ids": [list(range(512))]}, "Resolved TRL positions")
    for event in attention:
        subset(event, {"mask": None, "is_causal": True, "dropout": 0.0}, "Observed SDPA")
        require(all(event[key][-2:] == [512, 128] for key in ("query_shape", "key_shape", "value_shape")), "Observed attention shape differs")
    (groups,) = select(events, "actual-optimizer-groups", 1, step)
    optimizer(groups)
    subset(groups, {"observation_scope": "inside-base-optimizer-step"}, "Applied ZeRO-3 subgroup observation")
    count = groups["expected_subgroup_steps"]
    require(type(count) is int and count > 0 and same(groups["subgroup_steps"], count)
            and len(groups["groups"]) == count, "Applied ZeRO-3 subgroup count differs")
    indices, elements = groups["subgroup_group_indices"], groups["subgroup_parameter_elements"]
    require(isinstance(indices, list) and isinstance(elements, list) and len(indices) == len(elements) == count,
            "Applied ZeRO-3 subgroup population absent")
    for group, index, size in zip(groups["groups"], indices, elements, strict=True):
        require(type(index) is int and index >= 0 and type(size) is int and size > 0,
                "Invalid applied ZeRO-3 subgroup mapping/population")
        subset(group, {"parameter_count": 1, "parameter_elements": size, "parameter_dtypes": ["torch.float32"]},
               "Applied ZeRO-3 FP32 partition differs")
    subset(groups, {"wrapper": "DeepSpeedZeroOptimizer_Stage3", "communication_dtype": "torch.float32",
                    "accumulation_dtype": "torch.float32", "dp_world_size": 8,
                    "gradient_predivide_factor": 1.0, "postscale_gradients": True}, "Actual DeepSpeed runtime")


def native_diagnostic(events, step, rows, denominator):
    (layout,) = select(events, "actual-native-layout", 1, step)
    dp, pp = layout["data_parallel_rank"], layout["pipeline_rank"]
    require(type(dp) is int and dp in (0, 1) and type(pp) is int and pp in range(4), "Invalid native rank topology")
    indices = [(step * 8 + micro * 2 + dp) % 16 for micro in range(4)]
    model_events = select(events, "actual-native-model-input", 4, step)
    for index, event in zip(indices, model_events):
        row = rows[index]
        subset(event, {"pipeline_rank": pp, "row_index": index, "sample_id": row["id"], "attention_mask": None}, "Native input identity")
        expected = {"input_ids": [row["tokens"][:-1]], "position_ids": [list(range(512))], "labels": [row["tokens"][1:]]}
        if pp not in (0, 3):
            expected = {name: None for name in expected}
        subset(event, expected, "Native stage inputs")
        boundaries = event["boundaries"]
        subset(boundaries, {"cu_seqlens_q": [0, 512], "cu_seqlens_kv": [0, 512]}, "Native packed boundaries")
        require(all(boundaries[key] is None or same(boundaries[key], [0, 512]) for key in ("cu_seqlens_q_padded", "cu_seqlens_kv_padded")), "Native padded boundaries differ")
        require(bool(event["norm_eps"]) and all(same(value, 1e-6) for value in event["norm_eps"].values()), "Native normalization differs")
    masks = select(events, "actual-applied-loss-mask", 4 if pp == 3 else 0, step)
    for index, mask in zip(indices, masks):
        # The native FP32 loss mask serializes as JSON floats. Keep strict
        # element equality: coercing observations would admit bools/fractions.
        expected_mask = [float(value) for value in rows[index]["loss_mask"][1:]]
        subset(mask, {"row_index": index, "mask": [expected_mask]}, "Applied native mask")
    (groups,) = select(events, "actual-optimizer-groups", 1, step)
    optimizer(groups)
    return layout


def all_step_checks(events, step, framework, indices, rows, denominator, layout):
    (norm,) = select(events, "actual-global-preclip-norm", 1, step)
    require(number(norm["value"]) and norm["value"] >= 0 and norm["gradient_parity_qualified"] is False
            and norm["written_after_timer"] is True, "Invalid all-step gradient norm")
    if framework == "megatron":
        samples = select(events, "actual-sampler-indices", 4, step)
        data = select(events, "actual-dataset-row", 4, step)
        dp, pp = layout["data_parallel_rank"], layout["pipeline_rank"]
        for micro, (index, sample, row) in enumerate(zip(indices, samples, data, strict=True)):
            subset(sample, {"indices": [step * 8 + micro * 2 + dp]}, "Actual sampler index")
            subset(row, {"physical_row_index": index, "sample_id": rows[index]["id"]}, "Actual fetched dataset row")
        losses = select(events, "actual-native-loss", 4 if pp == 3 else 0, step)
        for index, loss in zip(indices, losses):
            subset(loss, {"row_index": index, "supervised_tokens": sum(rows[index]["loss_mask"][1:]),
                          "written_after_timer": True}, "Native token count")
            require(number(loss["loss_sum"]) and loss["loss_sum"] >= 0, "Invalid native loss")
        (scale,) = select(events, "actual-gradient-scaling", 1, step)
        subset(scale, {"expected_global_supervised_denominator": denominator, "grad_reduce_in_fp32": True,
                       "average_in_collective": False, "written_after_timer": True}, "Native normalization")
        require(number(scale["scaling_factor"]) and abs(scale["scaling_factor"] * denominator - 1) < 1e-6,
                "Native denominator differs")


def audit_records(traces, completion, rows, framework, lumi=None):
    require(framework in ("trl", "megatron"), "Unknown comparison framework")
    require(lumi is None or framework == "megatron", "LUMI qualification applies only to native controls")
    require(set(traces) == set(range(8)) and all(type(rank) is int for rank in traces), "Exactly eight ranks required")
    subset(completion, {"schema_version": 1, "kind": framework + "_comparison_training", "status": "completed",
                        "rows_sha256": ROWS_SHA, "timing_scope": TIMING,
                        "numerical_parity_qualified": False, "gradient_parity_qualified": False}, "Training completion")
    require(type(completion["simulation"]) is bool, "Explicit simulation marker required")
    require(isinstance(completion["step_windows"], dict) and set(completion["step_windows"]) == {"diagnostic", "warmup", "measured"}, "Invalid windows")
    counts = [completion["step_windows"][name] for name in ("diagnostic", "warmup", "measured")]
    require(all(type(value) is int for value in counts) and counts[0] >= 2 and counts[1] >= 0 and counts[2] >= 1, "Invalid window counts")
    total = sum(counts)
    require(same(completion["completed_steps"], total) and same(completion["checkpoint"]["iteration"], total), "Completion/update counts differ")
    require(completion["source_model"]["weight_sha256"] == MODEL_SHA, "Wrong model population")
    require(len(rows) == 16 and len({row["id"] for row in rows}) == 16, "Wrong row population")
    denominators = [sum(sum(row["loss_mask"][1:]) for row in rows[start:start + 8]) for start in (0, 8)]
    require(denominators == [122, 124], "Wrong supervised population")
    subset(completion, {"world_size": 8,
                        "layout": {"TP": 1, "PP": 4, "DP": 2, "CP": 1} if framework == "megatron"
                                  else {"TP": 1, "PP": 1, "DP": 8, "CP": 1, "zero_stage": 3}}, "Completion layout")
    require(isinstance(completion["rank_traces"], dict) and set(completion["rank_traces"]) == {str(rank) for rank in range(8)},
            "Completion rank-trace identities absent")
    sources(completion["rank_traces"])
    if framework == "megatron":
        if lumi is None:
            require(completion["te_mode"] == "stock" and completion["te_runtime_observations"] == [],
                    "Completion runtime mode differs")
        else:
            from audit_lumi_wgrad import training_records
            training_records(traces, completion, lumi)
        sources({"parent": completion["parent_checkpoint_receipt"]})
    sources(completion["observed_sources"])
    require(("deepspeed_optimizer" if framework == "trl" else "native_optimizer") in completion["observed_sources"],
            "Actual optimizer source absent")
    declared = json.loads(Path(__file__).with_name("provenance.json").read_text())["source_repositories"]
    require(same(completion["source_revisions"], declared), "Declared framework source revisions differ")
    launches, layouts, completed = {}, {}, {}
    for rank, events in sorted(traces.items()):
        require(isinstance(events, list) and bool(events) and all(isinstance(event, dict) for event in events), "Malformed trace")
        allowed = TRL_EVENTS if framework == "trl" else NATIVE_EVENTS
        if framework == "megatron" and lumi is None:
            require(not any(event.get("kind", "").startswith("te-wgrad-") for event in events),
                    "Stock runtime contains fallback observations")
        for event in events:
            require(event.get("kind") in allowed and type(event.get("step")) is int
                    and 0 <= event["step"] < total + (event["kind"] == "train-complete" or lumi is not None and event["kind"] in ("te-wgrad-final-state", "te-wgrad-cleanup")),
                    "Unknown event or invalid step")
            if event["kind"] not in {"launch", "step-complete", "train-complete", "te-wgrad-initial-state", "te-wgrad-final-state", "te-wgrad-cleanup", "actual-sampler-indices", "actual-dataset-row",
                                      "actual-global-preclip-norm", "actual-gradient-scaling", "actual-native-loss"}:
                require(event["step"] < counts[0], "Diagnostic observation entered timing window")
        require(events[0]["kind"] == "launch", "Launch must be first")
        (launch,) = select(events, "launch", 1)
        require(launch["step"] == 0, "Launch step differs")
        launch_checks(launch, completion, framework, counts, lumi)
        if framework == "megatron":
            require(same(launch["checkpoint_receipt"], completion["parent_checkpoint_receipt"]),
                    "Native parent checkpoint receipt differs")
        launches[rank] = launch
        steps = select(events, "step-complete", total)
        require([event["step"] for event in steps] == list(range(total)), "Steps missing, duplicated or out of order")
        completed[rank] = steps
        if framework == "trl":
            (end,) = select(events, "train-complete", 1)
            require(end is events[-1] and end["step"] == total, "TRL final record absent/misordered")
        for step in range(counts[0]):
            if framework == "trl":
                trl_diagnostic(events, step, rank, rows, denominators[step % 2])
            else:
                layout = native_diagnostic(events, step, rows, denominators[step % 2])
                require(rank not in layouts or same(layouts[rank], {key: value for key, value in layout.items() if key != "step"}), "Native layout changed across steps")
                layouts[rank] = {key: value for key, value in layout.items() if key != "step"}
        for step, event in enumerate(steps):
            phase = "diagnostic" if step < counts[0] else "warmup" if step < sum(counts[:2]) else "measured"
            indices = [(step * 8 + rank) % 16] if framework == "trl" else [(step * 8 + micro * 2 + layouts[rank]["data_parallel_rank"]) % 16 for micro in range(4)]
            all_step_checks(events, step, framework, indices, rows, denominators[step % 2], layouts.get(rank))
            subset(event, {"phase": phase, "measured": phase == "measured", "row_indices": indices,
                           "sample_ids": [rows[index]["id"] for index in indices],
                           "expected_global_supervised_denominator": denominators[step % 2]}, "Step population/window")
            require(number(event["elapsed_seconds"]) and event["elapsed_seconds"] > 0
                    and type(event["peak_allocated_bytes"]) is int and event["peak_allocated_bytes"] > 0,
                    "Nonpositive/nonfinite timing or memory")
    first = launches[0]
    def comparable_launch(value):
        if framework == "trl":
            value = {**value, "config": {key: field for key, field in value["config"].items()
                                        if key not in ("local_rank", "logging_dir", "run_name")}}
        return value
    for launch in launches.values():
        require(same(comparable_launch(launch), comparable_launch(first)), "Launch settings/source identities differ across ranks")
    if framework == "megatron":
        require({(value["pipeline_rank"], value["data_parallel_rank"]) for value in layouts.values()} == {(pp, dp) for pp in range(4) for dp in range(2)}, "Native topology coverage differs")
        for rank, layout in layouts.items():
            expected_dp = [r for r, item in layouts.items() if item["pipeline_rank"] == layout["pipeline_rank"]]
            expected_pp = [r for r, item in layouts.items() if item["data_parallel_rank"] == layout["data_parallel_rank"]]
            require(same(sorted(layout["data_parallel_ranks"]), expected_dp)
                    and same(sorted(layout["pipeline_ranks"]), expected_pp), "Observed native group membership differs")
    maxima = []
    for step in range(total):
        seconds = max(completed[rank][step]["elapsed_seconds"] for rank in traces)
        memory = max(completed[rank][step]["peak_allocated_bytes"] for rank in traces)
        for rank in traces:
            subset(completed[rank][step], {"max_rank_elapsed_seconds": seconds, "max_rank_peak_allocated_bytes": memory}, "Cross-rank MAX differs")
        if step >= sum(counts[:2]):
            maxima.append({"step": step, "seconds_max": seconds, "peak_allocated_bytes_max": memory})
    return {"schema_version": 1, "kind": "matched_control_audit", "framework": framework,
            "simulation": completion["simulation"], "completed_steps": total, "step_windows": completion["step_windows"],
            "population": {"model_sha256": MODEL_SHA, "rows_sha256": ROWS_SHA, "supervised_denominators": denominators},
            "scientific_control": SCIENCE, "timing_scope": TIMING, "observed_sources": completion["observed_sources"],
            "native_mode": first.get("te_mode"), **({"lumi_wgrad_qualification": lumi} if lumi is not None else {}), "measured_step_maxima": maxima,
            "median_seconds": statistics.median(row["seconds_max"] for row in maxima),
            "numerical_parity_qualified": False, "gradient_parity_qualified": False,
            "checkpoint_readback_qualified": False, "quality_qualified": False,
            "scope": "Retained engineering control only; observer contracts and serialized evidence do not authenticate the producer or establish steady-state throughput."}


def argument(argv, name, default=None):
    require(isinstance(argv, list) and argv.count(name) <= 1, "Duplicate worker argument: " + name)
    if name not in argv:
        return default
    index = argv.index(name) + 1
    require(index < len(argv), "Missing worker argument value: " + name)
    return argv[index]


def execution_checks(receipt, terminal, worker, completion, framework, launch, lumi=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from prelude_hub.prime_rl_postrun import require_execution

    require_execution(receipt, simulation=completion["simulation"], terminal=terminal)
    require(receipt["resources"]["gpus"] * receipt["resources"].get("nodes", 1) == 8,
            "Matched control execution must retain eight allocated devices")
    subset(worker, {"schema_version": 1, "simulation": completion["simulation"], "exit_code": 0,
                    "execution_inputs_unchanged": True}, "Worker exit")
    for name in ("image", "worker_launcher", "request"):
        require(same(worker[name], worker[name + "_after"]), "Worker input changed: " + name)
        record = worker[name]
        require(isinstance(record["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                and type(record["bytes"]) is int and record["bytes"] > 0, "Invalid worker input pin")
    request = worker["request"]
    sources({"worker_script": {key: worker["worker_script"][key] for key in ("path", "sha256", "bytes")}})
    require(receipt["input_ids"] == ["sha256:" + request["sha256"]]
            and receipt["argv"][-3:] == [worker["worker_script"]["path"], request["path"], request["sha256"]]
            and Path(request["path"]).parent == Path(receipt["cwd"]), "Worker request does not bind executed receipt")
    if terminal is not None:
        require(worker["host"] in terminal["node_names"], "Worker host differs from terminal evidence")
    argv = worker["argv"]
    observer = completion["observed_sources"]["comparison_trl" if framework == "trl" else "comparison_native"]
    require(argv[0] == worker["worker_launcher"]["path"]
            and argv.count(observer["path"]) == 1 and argv.count(worker["image"]["path"]) == 1,
            "Worker command does not identify the observed control/image")
    remote_run = str(Path(completion["checkpoint"]["path"]).parent)
    require(Path(remote_run).is_absolute() and ".." not in Path(remote_run).parts
            and Path(remote_run).is_relative_to(receipt["cwd"])
            and argument(argv, "--output") == remote_run
            and argument(argv, "--hf-model") == completion["source_model"]["path"], "Worker command/output/model differs")
    for name, default in (("diagnostic", 2), ("warmup", 0), ("measured", 2)):
        require(str(argument(argv, "--" + name + "-steps", default)) == str(completion["step_windows"][name]),
                "Worker window differs: " + name)
    if framework == "megatron":
        options = native_options(launch["argv"])
        require(argument(argv, "--checkpoint-receipt") == completion["parent_checkpoint_receipt"]["path"]
                and argument(argv, "--te-mode", "stock") == ("lumi-bf16-wgrad" if lumi else "stock"), "Worker native parent/mode differs")
        if lumi is not None:
            require(worker["image"]["sha256"] == lumi["candidate_image_sha256"], "LUMI worker image differs from qualified runtime")
            require(receipt["resources"].get("nodes", 1) == 1 and receipt["resources"]["gpus"] == 8,
                    "LUMI fallback audit requires one node with eight local ranks")
        for option, argument_name in (("--load", "--checkpoint"), ("--tokenizer-model", "--tokenizer"),
                                      ("--data-path", "--rows")):
            require(options[option] == argument(argv, argument_name), "Native binding differs: " + option)
        require(launch["argv"][0] == str(Path(argument(argv, "--root")) / "megatron-native/pretrain_gpt.py")
                == launch["observed_sources"]["native_entrypoint"]["path"]
                and options["--save"] == completion["checkpoint"]["path"]
                and options["--data-cache-path"] == str(Path(remote_run) / "data-cache"),
                "Native execution paths differ")
    else:
        require(launch["config"]["output_dir"] == str(Path(remote_run) / "trainer")
                and completion["checkpoint"]["path"] == str(Path(remote_run) / "hf-final"), "TRL output paths differ")
    return {"image": {key: worker["image"][key] for key in ("sha256", "bytes")},
            "worker_launcher": {key: worker["worker_launcher"][key] for key in ("sha256", "bytes")},
            "worker_script": {key: worker["worker_script"][key] for key in ("sha256", "bytes")},
            "worker_host": worker["host"], "job_id": receipt["job_id"],
            "runtime_scope": "Observed image, launcher and framework source pins; full host/library qualification remains separate."}


def audit_run(run, execution_receipt, terminal, worker_exit, framework, lumi_matrix=None, lumi_prepared=None):
    result = {"schema_version": 1, "kind": "matched_control_audit", "framework": framework,
              "status": "incomplete", "simulation": None, "issues": [], "evidence": {},
              "numerical_parity_qualified": False, "gradient_parity_qualified": False,
              "checkpoint_readback_qualified": False, "quality_qualified": False}
    paths = {"completion": Path(run) / "training-complete.json", "execution_receipt": Path(execution_receipt),
             "worker_exit": Path(worker_exit), "rows": Path(__file__).with_name("common-rows-released.jsonl")}
    if terminal is not None:
        paths["terminal"] = Path(terminal)
    try:
        require((lumi_matrix is None) == (lumi_prepared is None), "Provide both LUMI matrix and prepared evidence")
        lumi = None
        if lumi_matrix is not None:
            from audit_lumi_wgrad import qualify_matrix
            lumi = qualify_matrix(lumi_matrix, lumi_prepared)
        require({path.name for path in Path(run).glob("rank-*.jsonl")} == {f"rank-{rank}.jsonl" for rank in range(8)}, "Exact rank trace files absent")
        paths.update({f"rank-{rank}": Path(run) / f"rank-{rank}.jsonl" for rank in range(8)})
        raw = {}
        for name, path in paths.items():
            raw[name], result["evidence"][name] = pin(path)
        completion = parse(raw["completion"])
        result["simulation"] = completion.get("simulation")
        require(result["evidence"]["rows"]["sha256"] == ROWS_SHA, "Frozen rows changed")
        traces = {rank: [parse(line) for line in raw[f"rank-{rank}"].splitlines()] for rank in range(8)}
        rows = [parse(line) for line in raw["rows"].splitlines()]
        audited = audit_records(traces, completion, rows, framework, lumi)
        remote_run = Path(completion["checkpoint"]["path"]).parent
        for rank in range(8):
            subset(completion["rank_traces"][str(rank)],
                   {**result["evidence"][f"rank-{rank}"], "path": str(remote_run / f"rank-{rank}.jsonl")},
                   "Completion trace pin differs from retained bytes")
        runtime = execution_checks(parse(raw["execution_receipt"]), parse(raw["terminal"]) if terminal is not None else None,
                                   parse(raw["worker_exit"]), completion, framework, traces[0][0], lumi)
        for name, path in paths.items():
            require(pin(path)[1] == result["evidence"][name], "Evidence changed while auditing: " + name)
        if lumi is not None:
            require(same(qualify_matrix(lumi_matrix, lumi_prepared), lumi), "LUMI qualification changed during audit")
        result.update(audited, runtime=runtime, status="fixture_pass" if audited["simulation"] else "observed_scope_pass")
    except Exception as error:
        result["issues"].append(f"{type(error).__name__}: {error}")
    return result


def compare_reports(trl, megatron, allow_lumi=False):
    result = {"schema_version": 1, "kind": "matched_runtime_comparison", "passed": False,
              "simulation": trl.get("simulation") is not False or megatron.get("simulation") is not False,
              "issues": [], "numerical_parity_qualified": False, "gradient_parity_qualified": False,
              "quality_qualified": False, "production_ranking_qualified": False,
              "scope": "Engineering runtime of this repeated 16-row, context512 control; no production ranking."}
    try:
        for report, framework in ((trl, "trl"), (megatron, "megatron")):
            subset(report, {"schema_version": 1, "kind": "matched_control_audit", "framework": framework,
                            "issues": [], "numerical_parity_qualified": False, "gradient_parity_qualified": False,
                            "checkpoint_readback_qualified": False, "quality_qualified": False,
                            "timing_scope": TIMING}, "Audited report")
            require(same(report["scientific_control"], SCIENCE)
                    and same(report["population"], {"model_sha256": MODEL_SHA, "rows_sha256": ROWS_SHA,
                                                    "supervised_denominators": [122, 124]}), "Audit population/science differs from this control")
            require(type(report["simulation"]) is bool and report["status"] == ("fixture_pass" if report["simulation"] else "observed_scope_pass"), "Audit did not pass")
        if allow_lumi:
            from audit_lumi_wgrad import comparison_scope
            comparison_scope(megatron)
        else:
            require(megatron["native_mode"] == "stock", "Native runtime variant needs a separate comparison")
        for name in ("simulation", "population", "scientific_control", "step_windows", "completed_steps", "timing_scope"):
            require(same(trl[name], megatron[name]), "Controls differ: " + name)
        require(same(trl["runtime"]["image"], megatron["runtime"]["image"]), "Controls use different images")
        require(same(trl["runtime"]["worker_launcher"], megatron["runtime"]["worker_launcher"]), "Controls use different container launchers")
        require(same(trl["runtime"]["worker_script"], megatron["runtime"]["worker_script"]), "Controls use different workers")
        start = sum(trl["step_windows"][name] for name in ("diagnostic", "warmup"))
        total = trl["completed_steps"]
        for report in (trl, megatron):
            measurements = report["measured_step_maxima"]
            require([value["step"] for value in measurements] == list(range(start, total)), "Measured population differs")
            require(all(number(value["seconds_max"]) and value["seconds_max"] > 0
                        and type(value["peak_allocated_bytes_max"]) is int and value["peak_allocated_bytes_max"] > 0
                        for value in measurements), "Invalid comparison measurements")
            require(report["median_seconds"] == statistics.median(value["seconds_max"] for value in measurements), "Median differs from retained updates")
        result.update(passed=True, population=trl["population"], scientific_control=trl["scientific_control"],
                      step_windows=trl["step_windows"], timing_scope=TIMING,
                      trl={name: trl[name] for name in ("runtime", "observed_sources", "measured_step_maxima", "median_seconds")},
                      megatron={name: megatron[name] for name in ("runtime", "observed_sources", "native_mode", "measured_step_maxima", "median_seconds")},
                      ratio_trl_seconds_over_megatron_seconds=trl["median_seconds"] / megatron["median_seconds"])
        if allow_lumi:
            result["lumi_wgrad_qualification"] = megatron["lumi_wgrad_qualification"]
    except Exception as error:
        result["issues"].append(f"{type(error).__name__}: {error}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--framework", choices=("trl", "megatron"), required=True)
    for name in ("run", "execution-receipt", "worker-exit"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--terminal", type=Path)
    run.add_argument("--lumi-wgrad-matrix", type=Path)
    run.add_argument("--lumi-wgrad-prepared", type=Path)
    pair = commands.add_parser("compare")
    pair.add_argument("--trl", type=Path, required=True)
    pair.add_argument("--megatron", type=Path, required=True)
    pair.add_argument("--lumi-wgrad", action="store_true")
    for command in (run, pair):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        result = audit_run(args.run, args.execution_receipt, args.terminal, args.worker_exit, args.framework, args.lumi_wgrad_matrix, args.lumi_wgrad_prepared)
        passed = result["status"] in ("fixture_pass", "observed_scope_pass")
    else:
        left, right = pin(args.trl), pin(args.megatron)
        result = compare_reports(parse(left[0]), parse(right[0]), args.lumi_wgrad)
        result["audited_inputs"] = {"trl": left[1], "megatron": right[1]}
        passed = result["passed"]
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": passed, "output": str(args.output)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
