"""Validate opt-in diagnostic receipts without changing native journal rows."""

import re

from qualification.prime_rl.parity import blas_controls, check

EVENTS = {
    "shared_fa2_worker_state_start", "shared_fa2_worker_state_end",
    "shared_fa2_request_coverage", "shared_fa2_trainer_provider",
}
SAMPLER_EVENTS = [
    "worker_state_start", "shared_fa2_worker_state_start", "worker_state_end",
    "shared_fa2_worker_state_end", "shared_fa2_request_coverage",
]


def options(plan):
    effective = plan.get("runtime", {}).get("sampler", {}).get("effective_config", {})
    native = effective.get("native_inference_config", {})
    selected = native.get("shared_fa2_diagnostic")
    if selected is None:
        return None
    hashes = ("provider_sha256", "interface_sha256")
    check.fields(selected, (*hashes, *(["decode_attention"] if "decode_attention" in selected else [])),
                 "shared FA2 options")
    check.need(all(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)
                   for value in (selected[key] for key in hashes)), "Shared FA2 requires explicit provider hashes")
    mode = selected.get("decode_attention", "gathered")
    check.need(mode in ("gathered", "paged_split1"), "Unsupported shared FA2 decode route")
    if mode == "paged_split1":
        check.need(type(native.get("vllm_extra", {}).get("block_size")) is int
                   and native["vllm_extra"]["block_size"] == 256
                   and type(native.get("model", {}).get("max_model_len")) is int
                   and 0 < native["model"]["max_model_len"] <= 2048,
                   "Paged split1 requires explicit page256/context2048 configuration")
    check.need(effective["dtype"] == "torch.bfloat16" and effective["tp_size"] == 1
               and effective["prefix_caching"] is False and effective["chunked_prefill"] is False
               and native["preserve_hf_qwen3_ops"] is True and native["enable_fp32_lm_head"] is True
               and not plan.get("capture_attention_layers"), "Shared FA2 plan exceeds reviewed diagnostic scope")
    return selected


def provider(payload, selected):
    actual = payload["provider"]
    check.need(actual["use_triton_rocm"] is False
               and actual["compiled_provider"]["sha256"] == selected["provider_sha256"]
               and actual["interface"]["sha256"] == selected["interface_sha256"],
               "Shared FA2 provider differs from the plan")
    for key, name in (("dense", "flash_attn_func"), ("varlen", "flash_attn_varlen_func")):
        check.need(payload[key] == {"module": "flash_attn.flash_attn_interface", "qualname": name,
                                    "source_sha256": selected["interface_sha256"]},
                   "Shared FA2 actual dispatch source differs from the pinned interface")


def state(value, load, selected, plan=None):
    controlled = plan is not None and blas_controls.requested(plan) is not None
    keys = ("enabled", "receipt", "calls", "blas_preference", "linear_controls") if controlled else ("enabled", "receipt", "calls")
    paged = selected.get("decode_attention", "gathered") == "paged_split1"
    if paged:
        keys = (*keys, "cache_geometry")
    check.fields(value, keys, "shared FA2 worker state")
    if controlled:
        blas_controls.sampler(value, load, selected)
    receipt = value["receipt"]
    check.need(value["enabled"] is True and receipt["kind"] == "prime_rl_shared_fa2_diagnostic"
               and receipt["load_state_sha256"] == check.digest(load)
               and all(receipt[key] == load[key] for key in ("rank", "checkpoint", "generation", "phase")),
               "Shared FA2 receipt differs from the immutable native load")
    provider(receipt, selected)
    layers = receipt["layers"]
    check.need(type(layers) is int and layers > 0 and layers == receipt["model_config"]["num_hidden_layers"],
               "Shared FA2 layer count differs from actual model config")
    controls = receipt["controls"]
    native = {**load["native"], "compilation_mode": 0}
    if paged:
        context = plan["runtime"]["sampler"]["effective_config"]["native_inference_config"]["model"]["max_model_len"]
        native.update(block_size=256, max_model_len=context)
    check.need(controls["native"] == native and controls["native"]["enforce_eager"] is True
               and controls["native"]["compilation_mode"] == 0
               and controls["additional_config"]["shared_fa2_diagnostic"] == selected
               and controls["additional_config"]["preserve_hf_qwen3_ops"] is True
               and controls["additional_config"]["fp32_lm_head"] is True,
               "Shared FA2 observed controls differ from native load/plan")
    head = controls["fp32_head"]
    check.need(head["module"] == "prime_rl.inference.patches"
               and head["qualname"] == "monkey_patch_fp32_lm_head.<locals>._patched_get_logits"
               and re.fullmatch(r"[a-f0-9]{64}", head["source_sha256"]), "Shared FA2 output head differs")
    adapter = receipt["adapter"]
    check.need(adapter["module"] == "prime_rl.inference.shared_fa2" and adapter["qualname"] == "SharedFA2Attention"
               and re.fullmatch(r"[a-f0-9]{64}", adapter["source_sha256"]), "Shared FA2 adapter source is unpinned")
    calls = value["calls"]
    check.need(set(calls) == {str(i) for i in range(layers)}, "Shared FA2 must observe every decoder layer")
    check.need(receipt.get("decode_attention", "gathered") == selected.get("decode_attention", "gathered"),
               "Shared FA2 observed decode route differs from the plan")
    for row in calls.values():
        check.fields(row, ("dense", "varlen", "tokens", "paged_split1") if paged else ("dense", "varlen", "tokens"),
                     "shared FA2 counters")
        check.need(all(type(count) is int and count >= 0 for count in row.values()), "Invalid shared FA2 counters")
    if paged:
        paged_state(value)
    else:
        check.need("paged_decode" not in receipt
                   and not {"kvcache", "kvcache_entrypoint"}.intersection(receipt["provider"]),
                   "Unrequested paged decode receipt")
    return receipt, calls


def paged_state(value):
    receipt, calls = value["receipt"], value["calls"]
    model = receipt["model_config"]
    dimensions = [model.get(key) for key in ("num_attention_heads", "num_key_value_heads", "head_dim")]
    check.need(all(type(size) is int for size in dimensions) and dimensions == [32, 8, 128],
               "Paged split1 model geometry differs")
    paged, actual = receipt["paged_decode"], receipt["provider"]
    check.fields(actual, ("provider_module", "use_triton_rocm", "compiled_provider", "interface", "kvcache", "kvcache_entrypoint"),
                 "paged compiled provider")
    check.fields(paged, ("function", "prepare", "page_size", "num_splits", "cache_append", "cache_writer"),
                 "paged decode receipt")
    check.need(type(paged["page_size"]) is int and paged["page_size"] == 256
               and type(paged["num_splits"]) is int and paged["num_splits"] == 1
               and paged["cache_append"] is False and paged["cache_writer"] == "native_vllm"
               and paged["function"] == actual["kvcache"] == {
                   "module": "flash_attn.flash_attn_interface", "qualname": "flash_attn_with_kvcache",
                   "source_sha256": actual["interface"]["sha256"]}
               and isinstance(actual["provider_module"], str)
               and actual["kvcache_entrypoint"] == actual["provider_module"] + ".fwd_kvcache",
               "Paged split1 provider/cache contract differs")
    prepare = paged["prepare"]
    check.fields(prepare, ("module", "qualname", "source_sha256"), "paged preparation source")
    check.need(prepare["module"] == "prime_rl.inference.paged_fa2" and prepare["qualname"] == "prepare_paged"
               and isinstance(prepare["source_sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", prepare["source_sha256"]),
               "Paged split1 preparation source differs")
    geometry = value["cache_geometry"]
    check.need(set(geometry) == {layer for layer, row in calls.items() if row["tokens"] > 0},
               "Paged split1 cache geometry coverage differs")
    for observed in geometry.values():
        check.fields(observed, ("shape", "stride", "dtype"), "paged cache geometry")
        shape, stride = observed["shape"], observed["stride"]
        check.need(isinstance(shape, list) and len(shape) == 4 and all(type(size) is int for size in shape)
                   and shape[0] > 0 and shape[1:] == [8, 256, 256]
                   and isinstance(stride, list) and all(type(size) is int for size in stride)
                   and stride in ([524288, 65536, 256, 1], [524288, 256, 2048, 1])
                   and observed["dtype"] == "torch.bfloat16", "Paged split1 observed cache geometry differs")


def one(rows, event):
    selected = [row for row in rows if row["event"] == event]
    check.need(len(selected) == 1, "Require exactly one " + event)
    return selected[0]


def validate(rows, role, plan):
    selected = options(plan)
    loaded = one(rows, "loaded")
    if role == "trainer":
        observed = one(rows, "shared_fa2_trainer_provider")
        check.need(observed["sequence"] == loaded["sequence"] + 1
                   and observed["payload"]["loaded_receipt"] == loaded["receipt"],
                   "Shared FA2 trainer provider is not bound immediately after its load")
        provider(observed["payload"], selected)
        return
    loads = loaded["payload"]["workers"]
    check.need(len(loads) == 1, "Shared FA2 requires one sampler worker")
    previous, previous_geometry, used = None, None, set()
    for record in (row for row in rows if row["event"] == "sampler_record"):
        raw = record["payload"]
        context = raw["weight_context"]
        start = rows[context["sequence_start"] - 1]
        between = rows[context["sequence_start"]:context["sequence_end"] - 1]
        events = [row["event"] for row in between]
        expected = SAMPLER_EVENTS
        if plan.get("capture_hidden_vectors", False):
            expected = [*expected[:2], "hidden_context_bound", *expected[2:]]
        check.need(events == expected, "Shared FA2 request event sequence differs")
        observed = []
        for event in ("shared_fa2_worker_state_start", "shared_fa2_worker_state_end"):
            row = one(between, event)
            used.add(row["sequence"])
            payload = row["payload"]
            check.need(payload["forward_start_receipt"] == start["receipt"] and len(payload["workers"]) == 1,
                       "Shared FA2 observation belongs to another forward/worker")
            value = payload["workers"][0]
            observed.append(state(value, loads[0], selected, plan))
        (before_receipt, before), (after_receipt, after) = observed
        check.need(before_receipt == after_receipt, "Shared FA2 receipt changed inside the request")
        check.need((previous == (before_receipt, before)) if previous is not None
                   else all(all(count == 0 for count in row.values()) for row in before.values()),
                   "Shared FA2 counter reset/gap outside the acknowledged load")
        prompt = len(start["payload"]["token_ids"])
        rollout = rows[0]["payload"]["phase"] == "rollout"
        generated = len(raw["token_ids"]) - prompt if rollout else 1
        check.need(generated > 1 if rollout else generated == 1, "Shared FA2 rollout must exercise actual decode")
        expected_delta = {"dense": 1, "varlen": generated - 1, "tokens": prompt + generated - 1}
        if selected.get("decode_attention", "gathered") == "paged_split1":
            expected_delta.update(varlen=0, paged_split1=generated - 1)
            first, last = [one(between, name)["payload"]["workers"][0]["cache_geometry"]
                           for name in ("shared_fa2_worker_state_start", "shared_fa2_worker_state_end")]
            check.need((previous_geometry == first if previous_geometry is not None else first == {})
                       and all(last.get(layer) == geometry for layer, geometry in first.items()),
                       "Paged split1 cache geometry changed between observations")
            previous_geometry = last
        delta = {layer: {key: count - before[layer][key] for key, count in row.items()} for layer, row in after.items()}
        check.need(all(row == expected_delta for row in delta.values()), "Shared FA2 per-layer token/call coverage differs")
        coverage = one(between, "shared_fa2_request_coverage")
        used.add(coverage["sequence"])
        check.need(coverage["payload"] == {"per_layer": delta, "decode_exercised": rollout},
                   "Shared FA2 coverage receipt differs from actual tokens/counters")
        previous = after_receipt, after
    check.need(used == {row["sequence"] for row in rows if row["event"] in EVENTS},
               "Extra or unconsumed shared FA2 diagnostic event")


def continuity(before, after):
    first = next(row for row in after if row["event"] == "shared_fa2_worker_state_start")["payload"]["workers"][0]["receipt"]
    last = [row for row in before if row["event"] == "shared_fa2_worker_state_end"][-1]["payload"]["workers"][0]["receipt"]
    changing = {"load_state_sha256", "checkpoint", "phase", "generation"}
    check.need({key: value for key, value in first.items() if key not in changing}
               == {key: value for key, value in last.items() if key not in changing},
               "Shared FA2 provider/model/controls changed across physical reload")
