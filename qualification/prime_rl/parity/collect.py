"""Assemble native boundary journals into the existing environment-parity contract."""
import argparse
import copy
import json
from pathlib import Path

from qualification.prime_rl.parity import blas_controls, check
from qualification.prime_rl.parity import shared_fa2


def read_journal(path, plan, phase, role, engine):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    check.need(rows, f"Empty native journal: {path}")
    previous = None
    for number, row in enumerate(rows, 1):
        check.fields(row, ("schema_version", "sequence", "previous", "event", "payload", "receipt"), "journal")
        check.need(row["schema_version"] == 1 and row["sequence"] == number and row["previous"] == previous
                   and row["receipt"] == check.digest({k: v for k, v in row.items() if k != "receipt"}), "Broken native journal chain")
        check.need(row["event"] != "failed", "Native capture reported a failed operation")
        previous = row["receipt"]
    opened = rows[0]
    check.need(opened["event"] == "opened", "Missing native journal header")
    header = opened["payload"]
    check.need(header["plan"] == check.digest(plan) and header["phase"] == phase and header["role"] == role
               and header["engine_id"] == engine and header["simulation"] == plan["simulation"]
               and header["capture_code"] == plan["runtime"][role]["capture_code"], "Native journal does not bind this plan/runtime")
    check.need(len([r for r in rows if r["event"] == "loaded"]) == 1, "Require exactly one native load per phase")
    validate_order(rows, role, plan)
    return rows


def validate_order(rows, role, plan):
    state, record_count = "opened", 0
    hidden = plan.get("capture_hidden_vectors", False)
    check.need(type(hidden) is bool, "capture_hidden_vectors must be boolean")
    bound_workers, forward, loaded = None, None, None
    diagnostic = shared_fa2.options(plan)
    for row in rows[1:]:
        event = row["event"]
        if event == "load_start":
            check.need(state == "opened", "Unexpected native load start")
            state = "loading"
        elif event == "loaded":
            check.need(state == "loading", "Native load completion without load start")
            state = "ready"
            loaded = row
        elif event == "forward_start":
            check.need(state == "ready" or (state == "scored" and record_count > 0), "Overlapping or unfinished native forward")
            check.need(bound_workers is None, "Observer context was not cleared before the next forward")
            state, record_count = "forward", 0
            forward = row
        elif event in ("worker_state_start", "worker_state_end"):
            check.need(role == "sampler" and state == "forward", "Worker-state observation outside native decode")
        elif event in blas_controls.EVENTS:
            blas_controls.event(row, role, state, plan)
        elif event == "cohort_loss_normalization":
            check.need(plan.get("cohort", {}).get("policy") == "rank_replicated_cases_v1"
                       and role == "trainer" and state == "ready",
                       "Unplanned or misplaced replicated loss normalization")
        elif event in shared_fa2.EVENTS:
            check.need(diagnostic is not None, "Unplanned shared FA2 diagnostic event")
            expected = ("trainer", "ready") if event == "shared_fa2_trainer_provider" else ("sampler", "forward")
            check.need((role, state) == expected, "Shared FA2 event outside its native operation")
        elif event == "hidden_context_bound":
            check.need(hidden and role == "sampler" and state == "forward" and bound_workers is None,
                       "Unexpected observer context binding")
            phase = rows[0]["payload"]["phase"]
            expected_context = {"forward_start_receipt": forward["receipt"], "forward_start_sequence": forward["sequence"],
                                "plan": check.digest(plan), "phase": phase, "checkpoint": forward["payload"]["checkpoint"],
                                "policy_version": forward["payload"]["policy_version"], "case_id": forward["payload"]["case_id"],
                                "mode": plan["phases"][phase]["mode"]}
            bound_workers = [{"rank": w["rank"], "generation": w["generation"], "forward_context": expected_context}
                             for w in loaded["payload"]["workers"]]
            check.need(sorted(row["payload"]["workers"], key=lambda w: w["rank"])
                       == sorted(bound_workers, key=lambda w: w["rank"]), "Observer binding differs from the native request/workers")
        elif event == "hidden_context_cleared":
            check.need(role == "sampler" and state == "scored" and record_count > 0 and bound_workers is not None,
                       "Unexpected observer context clearing")
            expected = [{**w, "forward_context": None} for w in bound_workers]
            check.need(sorted(row["payload"]["workers"], key=lambda w: w["rank"])
                       == sorted(expected, key=lambda w: w["rank"]), "Incomplete observer context clearing")
            bound_workers = None
        elif event == "phase_closed":
            check.need(role == "sampler" and state == "scored" and record_count > 0, "Premature phase close")
            check.need(bound_workers is None, "Observer context was not cleared before phase close")
            state = "sealed"
        elif event == "forward_end":
            check.need(state == "forward", "Native forward completion without start")
            check.need(not hidden or role != "sampler" or bound_workers is not None, "Missing observer context binding")
            state = "scored"
        elif event == role + "_record":
            check.need(state == "scored", "Native token export outside completed forward")
            record_count += 1
        elif event == "optimizer_step_lr_zero":
            check.need(role == "trainer" and state == "scored" and record_count > 0
                       and row["payload"]["learning_rates"] and all(x == 0 for x in row["payload"]["learning_rates"]),
                       "Unexpected nonzero/native optimizer boundary")
            state = "optimizer"
        elif event == "optimizer_step_completed":
            check.need(state == "optimizer", "Missing native optimizer start")
            state = "finished"
        else:
            raise check.ParityError("Unknown native journal event: " + event)
    check.need(bound_workers is None, "Native capture ended with an active observer context")
    check.need((role == "sampler" and state in ("scored", "sealed") and record_count > 0) or (role == "trainer" and state == "finished"),
               "Unfinished native capture operation")
    if diagnostic is not None:
        shared_fa2.validate(rows, role, plan)
    if role == "trainer":
        blas_controls.trainer(rows, plan)


def one(rows, event):
    values = [row for row in rows if row["event"] == event]
    check.need(len(values) == 1, f"Require exactly one {event} event")
    return values[0]


def context(rows, value, checkpoint, version, plan=None):
    start, end = rows[value["sequence_start"] - 1], rows[value["sequence_end"] - 1]
    ack = one(rows, "loaded")
    check.need(start["event"] == "forward_start" and end["event"] == "forward_end"
               and end["payload"]["start_sequence"] == start["sequence"]
               and start["payload"]["ack_sequence"] == ack["sequence"] == value["ack_sequence"]
               and start["payload"]["checkpoint"] == end["payload"]["checkpoint"] == value["forward_checkpoint"] == checkpoint
               and start["payload"]["policy_version"] == end["payload"]["policy_version"] == value["version_start"] == value["version_end"] == version,
               "Record does not bind actual native forward boundaries")
    if rows[0]["payload"]["role"] == "sampler":
        observations = rows[start["sequence"]:end["sequence"] - 1]
        events = [r["event"] for r in observations]
        diagnostic = shared_fa2.options(plan) if plan is not None else None
        expected = ["worker_state_start", "worker_state_end"] if diagnostic is None else shared_fa2.SAMPLER_EVENTS
        hidden = expected.index("worker_state_end")
        check.need(events in (expected, [*expected[:hidden], "hidden_context_bound", *expected[hidden:]])
                   and all(r["payload"]["workers"] == ack["payload"]["workers"] for r in observations
                           if r["event"] in ("worker_state_start", "worker_state_end")),
                   "Actual worker weights changed during native decode")
    return start


def acknowledgment(rows, role, engine, checkpoint, version, plan):
    load, ack = one(rows, "load_start"), one(rows, "loaded")
    payload = ack["payload"]
    check.need(load["sequence"] < ack["sequence"] and payload["checkpoint"] == checkpoint and payload["policy_version"] == version,
               "Native load differs from checkpoint/version plan")
    if role == "sampler":
        workers = payload["workers"]
        expected = plan["sampler_worker_ranks"]
        check.need(payload["cache_reset"] is True and len(workers) == len(expected)
                   and sorted(w["rank"] for w in workers) == sorted(expected), "Missing worker/cache completion")
        for worker in workers:
            check.need(worker["kind"] == "prime_rl_parity_worker_loaded" and worker["load_completed"] is True
                       and worker["checkpoint"] == checkpoint and worker["policy_version"] == version
                       and worker["plan"] == check.digest(plan) and worker["phase"] == rows[0]["payload"]["phase"]
                       and worker["load_nonce"] == load["receipt"] and type(worker["generation"]) is int and worker["generation"] > 0,
                       "Worker did not acknowledge these checkpoint bytes")
            native = worker["native"]
            check.need(native == workers[0]["native"] and native["tp_size"] == len(expected), "Worker runtime disagreement")
            effective = plan["runtime"][role]["effective_config"]
            check.need(native["logprobs_mode"] in ("raw_logprobs", "processed_logprobs"), "Native sampler returned logits instead of logprobs")
            check.need(all(native[key] == effective[key] for key in ("dtype", "quantization", "tp_size", "prefix_caching", "kv_cache_dtype")),
                       "Observed sampler configuration differs from reviewed runtime")
    else:
        check.need(payload["native_load_completed"] is True and payload["cache_reset"] is None, "Missing native trainer load completion")
        config = load["payload"]["native_config"]
        check.need(config["max_steps"] == 1 and config["max_concurrent_runs"] == 1 and config["enable_token_export"] is True
                   and config["optim"]["lr"] == 0 and config["model"]["cp"] == 1 and not config["model"]["lora"]
                   and not config["model"]["debug"]["random_init"] and config["weight_broadcast"]["type"] == "filesystem"
                   and (not config["ckpt"] or config["ckpt"]["resume_step"] is None), "Unsupported native trainer qualification configuration")
        effective = plan["runtime"][role]["effective_config"]
        observed_model = payload["native_model_config"]
        check.need(effective["native_model_config"] == observed_model, "Observed trainer model configuration differs from reviewed runtime")
        finished = one(rows, "optimizer_step_completed")
        check.need(finished["payload"] == {"learning_rate": 0, "captures_precede_step": True}, "Missing zero-learning-rate phase completion")
        check.need(all(row["sequence"] < finished["sequence"] for row in rows if row["event"] in ("trainer_record", "forward_start", "forward_end")),
                   "Trainer captured observations after the qualification optimizer step")
    return {"engine_id": engine, "requested_checkpoint": checkpoint, "loaded_checkpoint": checkpoint,
            "policy_version": version, "cache_policy_version": version if role == "sampler" else None,
            "sequence": ack["sequence"], "receipt": ack["receipt"]}


def sampler_records(rows, spec, checkpoint, plan=None):
    records = []
    expected = {p["case_id"]: p for p in spec["probes"]}
    for row in rows:
        if row["event"] != "sampler_record":
            continue
        raw = row["payload"]
        start = context(rows, raw["weight_context"], checkpoint, spec["policy_version"], plan)
        check.need(row["sequence"] > raw["weight_context"]["sequence_end"], "Sampler record precedes forward completion")
        case = raw["case_id"]
        check.need(case in expected and start["payload"]["case_id"] == case and start["receipt"] == raw["request_receipt"], "Unknown native sampler probe")
        params = raw["sampling_params"]
        check.need(params == start["payload"]["sampling_params"] and params["temperature"] == 1
                   and params["top_k"] in (0, -1) and params["n"] == 1, "Native sampling parameters changed")
        resolved = {key: params[key] for key in ("top_p", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty", "min_tokens", "allowed_token_ids")}
        resolved.update(top_k=None, logit_bias=params["logit_bias"] or {}, bad_words=params["bad_words"] or [],
                        guided_decoding=params["structured_outputs"], other_processors=[])
        check.unwarped(resolved, "native sampling")
        check.need(all(not params[key] for key in ("extra_args", "thinking_token_budget", "repetition_detection", "stop", "logprob_token_ids")), "Unsupported native sampling processors")
        prompt = expected[case]["prompt_token_ids"]
        tokens = raw["token_ids"]
        check.need(start["payload"]["token_ids"] == prompt and tokens[:len(prompt)] == prompt, "Actual sampler prompt differs from planned tokens")
        fixed = spec["mode"] == "fixed_score"
        check.need((fixed and tokens == prompt) or (not fixed and len(tokens) > len(prompt)), "Unexpected native continuation")
        generation = None if fixed else {"temperature": params["temperature"], "resolved_processors": resolved, "request_receipt": raw["request_receipt"]}
        records.append({"case_id": case, "token_ids": tokens, "position_ids": list(range(len(tokens))),
                        "scoring": {"normalization": "full_vocabulary", "temperatures": [1.0] * len(tokens), "resolved_processors": resolved},
                        "generation": generation, "engine_id": "sampler-0", "logprobs": raw["logprobs"],
                        "scored_mask": [value is not None for value in raw["logprobs"]], "weight_context": raw["weight_context"],
                        "logprob_path": "prompt" if fixed else "sample"})
    return records


def trainer_records(rows, engine, sampler, checkpoint, version, plan=None):
    by_case = {r["case_id"]: r for r in sampler}
    records = []
    for row in rows:
        if row["event"] != "trainer_record":
            continue
        raw, value = row["payload"], row["payload"]["export"]
        start = context(rows, raw["weight_context"], checkpoint, version, plan)
        check.need(start["payload"]["step"] == value["step"] and start["payload"]["micro_step"] == value["micro_step"], "Exporter does not bind actual trainer forward")
        check.need(row["sequence"] > raw["weight_context"]["sequence_end"] and len(start["payload"]["sequence_lengths"]) == 1,
                   "Packed or unfinished trainer forward unsupported")
        case = value["env_name"]
        # TokenExporter emits one env_name per sequence and removes the internal
        # per-token env_names column when it slices the final JSONL record.
        check.need(case in by_case, "Missing unique native probe env_name")
        other = by_case[case]
        check.need(value["token_ids"] == other["token_ids"] and value["position_ids"] == other["position_ids"]
                   and raw["temperatures"] == other["scoring"]["temperatures"], "Native trainer received different tokens/positions/temperatures")
        records.append({**{key: other[key] for key in check.INPUT_FIELDS}, "engine_id": engine,
                        "logprobs": value["trainer_logprobs"], "sampling_logprobs": value["inference_logprobs"],
                        "sampling_logprob_cast": "float32", "loss_mask": value["loss_mask"], "weight_context": raw["weight_context"]})
    return records


def worker_continuity(before, after):
    old_workers = {w["rank"]: w for w in one(before, "loaded")["payload"]["workers"]}
    new_workers = {w["rank"]: w for w in one(after, "loaded")["payload"]["workers"]}
    check.need(set(old_workers) == set(new_workers) and all(
        (old_workers[rank]["host"], old_workers[rank]["pid"]) == (new_workers[rank]["host"], new_workers[rank]["pid"])
        and new_workers[rank]["generation"] == old_workers[rank]["generation"] + 1 for rank in old_workers),
        "Reload must update the same workers with consecutive load generations")


def phase_inputs(plan, root, phase):
    """Convert complete phase journals; caller validates their population contract."""
    spec = plan["phases"][phase]
    checkpoint = check.digest(plan["checkpoints"][spec["checkpoint"]]["files"])
    srows = read_journal(root / f"{phase}.sampler.sampler-0.jsonl", plan, phase, "sampler", "sampler-0")
    sr = sampler_records(srows, spec, checkpoint, plan)
    sa = acknowledgment(srows, "sampler", "sampler-0", checkpoint, spec["policy_version"], plan)
    tr, ta = [], []
    for rank in plan["trainer_ranks"]:
        engine = f"trainer-{rank}"
        rows = read_journal(root / f"{phase}.trainer.{engine}.jsonl", plan, phase, "trainer", engine)
        tr.extend(trainer_records(rows, engine, sr, checkpoint, spec["policy_version"], plan))
        ta.append(acknowledgment(rows, "trainer", engine, checkpoint, spec["policy_version"], plan))
    identity = {"checkpoint": checkpoint, "policy_version": spec["policy_version"], "tokenizer": plan["tokenizer"],
                "chat_template": plan["chat_template"], "inputs": check.input_digest(sr)}
    captures = {}
    for role, records, acks in (("trainer", tr, ta), ("sampler", sr, [sa])):
        captures[role] = {"schema_version": 1, "kind": "prime_rl_parity_capture", "role": role, "mode": spec["mode"],
                          "simulation": plan["simulation"], "alignment": check.ALIGNMENT, "identity": identity,
                          "runtime": copy.deepcopy(plan["runtime"][role]), "load_acknowledgments": acks, "records": records}
    cases = []
    for probe in spec["probes"]:
        if spec["mode"] == "fixed_score":
            loss, comparison = probe["loss_mask"], probe["comparison_mask"]
        else:
            check.need(probe["mask_policy"] == "generated_suffix", "Unsupported independent rollout mask policy")
            record = next(r for r in sr if r["case_id"] == probe["case_id"])
            loss = comparison = [False] * len(probe["prompt_token_ids"]) + [True] * (len(record["token_ids"]) - len(probe["prompt_token_ids"]))
        cases.append({"case_id": probe["case_id"], "loss_mask": loss, "comparison_mask": comparison})
    probes = {"schema_version": 1, "kind": "prime_rl_parity_probes", "cases": cases}
    return captures, probes, srows


def sampler_continuity(plan, sampler_journals):
    check.need(len({(h["host"], h["pid"]) for h in (rows[0]["payload"] for rows in sampler_journals)}) == 1, "Reload must be exercised in the same sampler process")
    for before, after in zip(sampler_journals, sampler_journals[1:]):
        worker_continuity(before, after)
        if shared_fa2.options(plan) is not None:
            shared_fa2.continuity(before, after)
        check.need(before[-1]["event"] == "phase_closed"
                   and before[-1]["payload"] == {"next_phase": after[0]["payload"]["phase"], "receipt": before[-2]["receipt"]}
                   and after[0]["payload"]["prior_phase"] == {"phase": before[0]["payload"]["phase"], "receipt": before[-2]["receipt"]},
                   "Broken native sampler phase chain")


def assemble(plan, root):
    check.need("cohort" not in plan and "deployment" not in plan
               and all(runtime["effective_config"]["distributed_layout"].get("nodes", 1) == 1
                       for runtime in plan["runtime"].values()),
               "Multi-node/cohort capture requires the authenticated replicated collector")
    check.need(plan["schema_version"] == 1 and plan["kind"] == "prime_rl_parity_plan" and type(plan["simulation"]) is bool, "Unsupported native capture plan")
    check.need(set(plan["phases"]) == {"fixed", "reloaded", "rollout"}, "Require fixed, reloaded and rollout phases")
    artifacts, sampler_journals = {}, []
    bundle = {"schema_version": 1, "kind": "prime_rl_environment_parity", "profile": plan["profile"],
              "pairs": {}, "reload": {"before": "fixed", "after": "reloaded"}}
    for phase in ("fixed", "reloaded", "rollout"):
        spec = plan["phases"][phase]
        captures, probes, srows = phase_inputs(plan, root, phase)
        sampler_journals.append(srows)
        for role, capture in captures.items():
            check.validate(capture, role)
        limits = spec["tolerance"]
        check.need(limits["review_reference"].strip(), "A reviewed tolerance profile reference is required")
        tolerance = {"schema_version": 1, "kind": "prime_rl_parity_tolerance", "scope": check.scope_of(captures["trainer"], captures["sampler"], probes),
                     **{key: limits[key] for key in ("limits", "min_cases", "min_tokens_per_case", "logprob_floor")},
                     "rationale": limits["rationale"] + " Review: " + limits["review_reference"]}
        check.compare(captures["trainer"], captures["sampler"], probes, tolerance)
        bundle["pairs"][phase] = {}
        for name, value in {**captures, "probes": probes, "tolerance": tolerance}.items():
            filename = f"{phase}-{name}.json"
            bundle["pairs"][phase][name] = filename
            artifacts[filename] = value
    sampler_continuity(plan, sampler_journals)
    artifacts["bundle.json"] = bundle
    return artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("journals", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plan = json.loads(args.plan.read_text())
        artifacts = assemble(plan, args.journals)
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in artifacts.items():
            (args.output / name).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"bundle": str(args.output / "bundle.json"), "simulation": plan["simulation"], "status": "assembled"}))
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
