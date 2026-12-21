"""Synthetic native journals; diagnostic validation preserves their raw chain."""

import copy
import json

import pytest

from qualification.prime_rl.parity import check, collect, shared_fa2
from qualification.prime_rl.parity.test_collect import activate, params, plan_fixture
from qualification.prime_rl.parity.test_collect import capture as capture


@pytest.fixture
def diagnostic(tmp_path):
    selected = {"provider_sha256": "a" * 64, "interface_sha256": "b" * 64}
    plan = {"simulation": True, "capture_hidden_vectors": False,
            "phases": {"rollout": {"mode": "rollout"}},
            "runtime": {"sampler": {"capture_code": "sha256:" + "c" * 64, "effective_config": {
                "dtype": "torch.bfloat16", "tp_size": 1, "prefix_caching": False, "chunked_prefill": False,
                "native_inference_config": {"shared_fa2_diagnostic": selected,
                                            "preserve_hf_qwen3_ops": True, "enable_fp32_lm_head": True}}}}}
    rows = []

    def append(event, payload):
        row = {"schema_version": 1, "sequence": len(rows) + 1, "previous": rows[-1]["receipt"] if rows else None,
               "event": event, "payload": payload}
        row["receipt"] = check.digest(row)
        rows.append(row)
        return row

    append("opened", {"plan": check.digest(plan), "phase": "rollout", "role": "sampler", "engine_id": "sampler-0",
                      "simulation": True, "capture_code": plan["runtime"]["sampler"]["capture_code"]})
    append("load_start", {})
    load = {"rank": 0, "checkpoint": "sha256:" + "d" * 64, "generation": 3, "phase": "rollout",
            "native": {"enforce_eager": True}}
    ack = append("loaded", {"workers": [load]})
    receipt = {"kind": "prime_rl_shared_fa2_diagnostic", "rank": 0, "checkpoint": load["checkpoint"],
               "generation": 3, "phase": "rollout", "load_state_sha256": check.digest(load), "layers": 2,
               "model_config": {"num_hidden_layers": 2},
               "controls": {"native": {"enforce_eager": True, "compilation_mode": 0},
                            "additional_config": {"shared_fa2_diagnostic": selected, "preserve_hf_qwen3_ops": True,
                                                  "fp32_lm_head": True},
                            "fp32_head": {"module": "prime_rl.inference.patches",
                                          "qualname": "monkey_patch_fp32_lm_head.<locals>._patched_get_logits",
                                          "source_sha256": "e" * 64}},
               "adapter": {"module": "prime_rl.inference.shared_fa2", "qualname": "SharedFA2Attention",
                           "source_sha256": "f" * 64},
               "provider": {"use_triton_rocm": False, "compiled_provider": {"sha256": "a" * 64},
                            "interface": {"sha256": "b" * 64}},
               **{key: {"module": "flash_attn.flash_attn_interface", "qualname": name, "source_sha256": "b" * 64}
                  for key, name in (("dense", "flash_attn_func"), ("varlen", "flash_attn_varlen_func"))}}
    start = append("forward_start", {"case_id": "probe", "checkpoint": load["checkpoint"], "policy_version": 1,
                                     "ack_sequence": ack["sequence"], "token_ids": [1, 2, 3]})
    before = {"enabled": True, "receipt": receipt,
              "calls": {str(i): {"dense": 0, "varlen": 0, "tokens": 0} for i in range(2)}}
    after = copy.deepcopy(before)
    for row in after["calls"].values():
        row.update(dense=1, varlen=2, tokens=5)
    append("worker_state_start", {"workers": [load]})
    append("shared_fa2_worker_state_start", {"workers": [before], "forward_start_receipt": start["receipt"]})
    append("worker_state_end", {"workers": [load]})
    append("shared_fa2_worker_state_end", {"workers": [after], "forward_start_receipt": start["receipt"]})
    append("shared_fa2_request_coverage", {"per_layer": after["calls"], "decode_exercised": True})
    end = append("forward_end", {"start_sequence": start["sequence"], "checkpoint": load["checkpoint"], "policy_version": 1})
    context = {"sequence_start": start["sequence"], "sequence_end": end["sequence"], "ack_sequence": ack["sequence"],
               "forward_checkpoint": load["checkpoint"], "version_start": 1, "version_end": 1}
    append("sampler_record", {"token_ids": [1, 2, 3, 4, 5, 6], "weight_context": context})
    path = tmp_path / "rollout.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return plan, rows, path, context


def test_raw_diagnostic_journal_context_and_chain_are_preserved(diagnostic):
    plan, rows, path, context = diagnostic
    raw = path.read_bytes()
    actual = collect.read_journal(path, plan, "rollout", "sampler", "sampler-0")
    assert actual == rows and path.read_bytes() == raw
    assert collect.context(actual, context, context["forward_checkpoint"], 1, plan) == rows[3]
    with pytest.raises(check.ParityError):
        collect.context(actual, context, context["forward_checkpoint"], 1)


def test_diagnostic_and_hidden_observer_events_keep_exact_forward_context(diagnostic):
    plan, rows, path, context = diagnostic
    plan["capture_hidden_vectors"] = True
    rows = copy.deepcopy(rows)
    start = rows[3]
    workers = rows[2]["payload"]["workers"]
    binding = {"forward_start_receipt": None, "forward_start_sequence": start["sequence"],
               "plan": check.digest(plan), "phase": "rollout", "checkpoint": start["payload"]["checkpoint"],
               "policy_version": 1, "case_id": "probe", "mode": "rollout"}
    rows.insert(6, {"schema_version": 1, "event": "hidden_context_bound",
                    "payload": {"workers": [{"rank": w["rank"], "generation": w["generation"],
                                              "forward_context": binding} for w in workers]}})
    rows.append({"schema_version": 1, "event": "hidden_context_cleared", "payload": {
        "workers": [{"rank": w["rank"], "generation": w["generation"], "forward_context": None} for w in workers]}})
    context["sequence_end"] += 1
    rows[-2]["payload"]["weight_context"] = context
    rows[0]["payload"]["plan"] = check.digest(plan)
    previous = None
    for number, row in enumerate(rows, 1):
        row.update(sequence=number, previous=previous)
        if row["event"] in ("shared_fa2_worker_state_start", "shared_fa2_worker_state_end"):
            row["payload"]["forward_start_receipt"] = rows[3]["receipt"]
        if row["event"] == "hidden_context_bound":
            binding["forward_start_receipt"] = rows[3]["receipt"]
        row["receipt"] = check.digest({key: value for key, value in row.items() if key != "receipt"})
        previous = row["receipt"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    raw = path.read_bytes()
    actual = collect.read_journal(path, plan, "rollout", "sampler", "sampler-0")
    assert collect.context(actual, context, context["forward_checkpoint"], 1, plan) == actual[3]
    assert path.read_bytes() == raw


@pytest.mark.parametrize("fault", ["disabled", "provider", "source", "receipt", "load", "layer", "count", "gap",
                                  "bound", "coverage", "decode", "extra", "unknown", "order", "end-missing"])
def test_diagnostic_receipts_reject_corrupt_or_unplanned_evidence(diagnostic, fault):
    plan, rows, path, context = diagnostic
    before = rows[5]["payload"]["workers"][0]
    after = rows[7]["payload"]["workers"][0]
    if fault == "disabled":
        plan["runtime"]["sampler"]["effective_config"]["native_inference_config"].pop("shared_fa2_diagnostic")
    elif fault == "provider":
        before["receipt"]["provider"]["compiled_provider"]["sha256"] = "0" * 64
    elif fault == "source":
        before["receipt"]["dense"]["qualname"] = "another_function"
    elif fault == "receipt":
        after["receipt"]["adapter"]["source_sha256"] = "0" * 64
    elif fault == "load":
        rows[2]["payload"]["workers"][0]["generation"] += 1
    elif fault == "layer":
        after["calls"].pop("1")
    elif fault == "count":
        after["calls"]["1"]["varlen"] = 1
    elif fault == "gap":
        before["calls"]["0"]["tokens"] = 1
    elif fault == "bound":
        rows[5]["payload"]["forward_start_receipt"] = "sha256:" + "0" * 64
    elif fault == "coverage":
        rows[8]["payload"]["decode_exercised"] = False
    elif fault == "decode":
        rows[-1]["payload"]["token_ids"] = [1, 2, 3, 4]
    elif fault == "extra":
        rows.append(copy.deepcopy(rows[8]))
    elif fault == "unknown":
        rows[8]["event"] = "shared_fa2_unrecognized"
    elif fault == "order":
        rows[5], rows[6] = rows[6], rows[5]
    else:
        rows[7]["event"] = "worker_state_end"
    with pytest.raises((check.ParityError, KeyError)):
        collect.validate_order(rows, "sampler", plan)


def test_trainer_provider_is_once_immediately_after_immutable_load(diagnostic):
    plan, rows, path, context = diagnostic
    receipt = rows[5]["payload"]["workers"][0]["receipt"]
    trainer = copy.deepcopy(rows[:3])
    trainer[0]["payload"]["role"] = "trainer"
    provider = {key: receipt[key] for key in ("provider", "dense", "varlen")}
    provider["loaded_receipt"] = trainer[2]["receipt"]
    trainer.append({"sequence": 4, "event": "shared_fa2_trainer_provider", "payload": provider})
    shared_fa2.validate(trainer, "trainer", plan)
    trainer[-1]["sequence"] = 5
    with pytest.raises(check.ParityError):
        shared_fa2.validate(trainer, "trainer", plan)
    trainer[-1]["sequence"] = 4
    trainer.append(copy.deepcopy(trainer[-1]))
    with pytest.raises(check.ParityError):
        shared_fa2.validate(trainer, "trainer", plan)


def test_reload_preserves_sources_and_resets_counters_only_after_load(diagnostic):
    plan, rows, path, context = diagnostic
    after = copy.deepcopy(rows)
    first = after[5]["payload"]["workers"][0]["receipt"]
    first.update(generation=4, phase="next", checkpoint="sha256:" + "0" * 64, load_state_sha256="sha256:" + "1" * 64)
    shared_fa2.continuity(rows, after)
    first["adapter"]["source_sha256"] = "0" * 64
    with pytest.raises(check.ParityError):
        shared_fa2.continuity(rows, after)


@pytest.fixture
def completed_shared(capture, tmp_path, monkeypatch, diagnostic):
    from types import SimpleNamespace as NS

    plan = plan_fixture(capture, tmp_path)
    model = plan["runtime"]["trainer"]["effective_config"]["native_model_config"]
    model.update(compute_dtype="bfloat16", attn="flash_attention_2", reduce_dtype="float32")
    selected = shared_fa2.options(diagnostic[0])
    effective = plan["runtime"]["sampler"]["effective_config"]
    effective.update(dtype="torch.bfloat16", prefix_caching=False, native_inference_config={
        "shared_fa2_diagnostic": selected, "preserve_hf_qwen3_ops": True, "enable_fp32_lm_head": True})
    plan["runtime"]["trainer"]["effective_config"]["dtype"] = "torch.bfloat16"
    plan_path, root = activate(capture, plan, tmp_path, monkeypatch)
    sampler = None
    for generation, (phase, spec) in enumerate(plan["phases"].items(), 1):
        prior = None
        if sampler is not None:
            prior = {"phase": sampler.phase, "receipt": sampler.previous}
            sampler.emit("phase_closed", {"next_phase": phase, "receipt": sampler.previous})
            sampler.file.close()
        sampler = capture.Journal(plan, phase, "sampler", "sampler-0", prior_phase=prior)
        checkpoint = check.digest(plan["checkpoints"][spec["checkpoint"]]["files"])
        sampler.begin("load", {"path": plan["checkpoints"][spec["checkpoint"]]["directory"]})
        native = {key: effective[key] for key in ("dtype", "quantization", "tp_size", "prefix_caching", "kv_cache_dtype")}
        native.update(logprobs_mode="raw_logprobs", enforce_eager=True)
        load = {"kind": "prime_rl_parity_worker_loaded", "load_completed": True, "rank": 0,
                "checkpoint": checkpoint, "policy_version": spec["policy_version"], "plan": check.digest(plan),
                "phase": phase, "load_nonce": sampler.active["receipt"], "generation": generation,
                "host": "synthetic", "pid": 1234, "native": native}
        sampler.loaded(checkpoint, {"workers": [load], "cache_reset": True})
        prompt = spec["probes"][0]["prompt_token_ids"]
        tokens = prompt if phase != "rollout" else prompt + [3, 4]
        scoring = capture.sampling_snapshot(params(max_tokens=2 if phase == "rollout" else 1))
        sampler.start_forward({"case_id": "probe", "token_ids": prompt, "sampling_params": scoring, "mode": spec["mode"]})
        start_receipt = sampler.active["receipt"]
        receipt = copy.deepcopy(diagnostic[1][5]["payload"]["workers"][0]["receipt"])
        receipt.update({key: load[key] for key in ("checkpoint", "generation", "phase")})
        receipt["load_state_sha256"] = check.digest(load)
        receipt["controls"]["native"] = {**native, "compilation_mode": 0}
        before = {"enabled": True, "receipt": receipt,
                  "calls": {str(i): {"dense": 0, "varlen": 0, "tokens": 0} for i in range(2)}}
        after = copy.deepcopy(before)
        for row in after["calls"].values():
            row.update(dense=1, varlen=1 if phase == "rollout" else 0,
                       tokens=len(tokens) - 1 if phase == "rollout" else len(tokens))
        sampler.emit("worker_state_start", {"workers": [load]})
        sampler.emit("shared_fa2_worker_state_start", {"workers": [before], "forward_start_receipt": start_receipt})
        sampler.emit("worker_state_end", {"workers": [load]})
        sampler.emit("shared_fa2_worker_state_end", {"workers": [after], "forward_start_receipt": start_receipt})
        sampler.emit("shared_fa2_request_coverage", {"per_layer": after["calls"], "decode_exercised": phase == "rollout"})
        context = sampler.end_forward()
        logp = -1. if phase == "fixed" else -.5
        scores = [None] * len(prompt) + [logp] * 2 if phase == "rollout" else [None, logp, logp]
        sampler.emit("sampler_record", {"case_id": "probe", "token_ids": tokens, "logprobs": scores,
                                       "weight_context": context, "request_receipt": start_receipt, "sampling_params": scoring})
        monkeypatch.setenv("PRIME_RL_PARITY_PHASE", phase)
        native_config = {"model": {"name": plan["checkpoints"][spec["checkpoint"]]["directory"], **model},
                         "optim": {"lr": 0}, "weight_broadcast": {"type": "filesystem"}, "max_steps": 1,
                         "max_concurrent_runs": 1, "enable_token_export": True, "ckpt": None}
        config = NS(**{**native_config, "model": NS(**{**native_config["model"], "debug": NS(random_init=False)}),
                       "optim": NS(lr=0), "weight_broadcast": NS(type="filesystem"),
                       "tokenizer": NS(name=plan["tokenizer_asset"]["directory"]), "model_dump": lambda **_: native_config})
        trainer = capture.trainer_start(config, NS(rank=0))
        capture.trainer_loaded(trainer, config, object())
        trainer.emit("shared_fa2_trainer_provider", {**{key: receipt[key] for key in ("provider", "dense", "varlen")},
                                                   "loaded_receipt": trainer.ack["receipt"]})
        capture.trainer_forward_start(trainer, 0, 0, [len(tokens)])
        context = capture.trainer_forward_end(trainer)
        mask = spec["probes"][0].get("loss_mask", [False] * len(prompt) + [True] * 2)
        capture.trainer_export(trainer, {"step": 0, "micro_step": 0, "env_name": "probe", "token_ids": tokens,
                                        "position_ids": list(range(len(tokens))), "loss_mask": mask,
                                        "trainer_logprobs": [0. if value is None else value for value in scores],
                                        "inference_logprobs": [0. if value is None else value for value in scores]},
                               context, [1.] * len(tokens))
        capture.trainer_optimizer(trainer, NS(param_groups=[{"lr": 0}]))
        capture.trainer_optimizer_complete(trainer, NS(param_groups=[{"lr": 0}]))
        trainer.file.close()
    sampler.file.close()
    return plan, plan_path, root


def test_shared_three_phase_assembly_preserves_thresholds_and_raw_scores(completed_shared, tmp_path):
    plan, path, root = completed_shared
    original = {file: file.read_bytes() for file in root.glob("*.jsonl")}
    target = tmp_path / "assembled-shared"
    assert collect.main([str(path), str(root), "--output", str(target)]) == 0
    assert check.bundle_report(target / "bundle.json")["status"] == "passed"
    for phase in plan["phases"]:
        tolerance = json.loads((target / f"{phase}-tolerance.json").read_text())
        assert tolerance["limits"] == plan["phases"][phase]["tolerance"]["limits"]
    assert all(file.read_bytes() == raw for file, raw in original.items())
    trainer_path = target / "rollout-trainer.json"
    trainer = json.loads(trainer_path.read_text())
    trainer["records"][0]["logprobs"][-1] -= .1
    trainer_path.write_text(json.dumps(trainer))
    assert check.bundle_report(target / "bundle.json")["status"] == "failed"
