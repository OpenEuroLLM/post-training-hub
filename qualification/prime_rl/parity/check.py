"""Compare identified Prime trainer/sampler captures; no engine execution or inferred identities."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct


class ParityError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise ParityError(message)


def fields(value, expected, where):
    need(isinstance(value, dict) and set(value) == set(expected), f"{where}: require exactly {sorted(expected)}")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"sha256:[a-f0-9]{64}", value) is not None


def digest(value):
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


ALIGNMENT = "logp[i]=log p(token_ids[i]|token_ids[:i])"
INPUT_FIELDS = ("case_id", "token_ids", "position_ids", "scoring", "generation")
IDENTITY_FIELDS = ("checkpoint", "tokenizer", "chat_template", "inputs", "policy_version")
RUNTIME_FIELDS = ("environment_manifest", "producer_revision", "capture_code", "site", "container", "engine", "effective_config", "engine_ids")
EFFECTIVE_FIELDS = {"dtype", "quantization", "kv_cache_dtype", "attention_backend", "tp_size", "prefix_caching", "chunked_prefill", "cuda_graphs", "compile", "logprob_kernel", "hardware", "distributed_layout"}
PARAM_FIELDS = ("top_k", "top_p", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty", "min_tokens", "logit_bias", "allowed_token_ids", "bad_words", "guided_decoding", "other_processors")
UNWARPED = {"top_k": None, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0,
            "frequency_penalty": 0.0, "presence_penalty": 0.0, "min_tokens": 0,
            "logit_bias": {}, "allowed_token_ids": None, "bad_words": [], "guided_decoding": None, "other_processors": []}


def input_digest(records):
    return digest(sorted(({key: row[key] for key in INPUT_FIELDS} for row in records), key=lambda row: row["case_id"]))


def unwarped(value, where):
    fields(value, PARAM_FIELDS, where)
    need(value == UNWARPED and all(type(value[key]) in (int, float) for key in (
        "top_p", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty"))
        and type(value["min_tokens"]) is int,
        f"{where}: warped support or history/EOS processors unsupported; capture resolved full-vocabulary scores")


def validate(capture, role):
    fields(capture, ("schema_version", "kind", "role", "mode", "simulation", "alignment", "identity", "runtime", "load_acknowledgments", "records"), role)
    need(type(capture["schema_version"]) is int and capture["schema_version"] == 1
         and capture["kind"] == "prime_rl_parity_capture" and capture["role"] == role, f"{role}: unsupported capture schema/kind/role")
    need(capture["mode"] in ("fixed_score", "rollout") and type(capture["simulation"]) is bool, f"{role}: declare fixed_score/rollout and simulation boolean")
    need(capture["alignment"] == ALIGNMENT, f"{role}: incompatible logprob alignment")
    identity, runtime = capture["identity"], capture["runtime"]
    fields(identity, IDENTITY_FIELDS, role + ".identity")
    need(all(sha(identity[key]) for key in IDENTITY_FIELDS if key != "policy_version"), f"{role}: content hashes required for checkpoint, tokenizer, template and inputs")
    need(type(identity["policy_version"]) is int and identity["policy_version"] >= 0, f"{role}: invalid policy version")
    fields(runtime, RUNTIME_FIELDS, role + ".runtime")
    need(sha(runtime["environment_manifest"]) and sha(runtime["capture_code"]), f"{role}: pin environment manifest and capture code")
    need(isinstance(runtime["producer_revision"], str) and re.fullmatch(r"[a-f0-9]{40}", runtime["producer_revision"]), f"{role}: pin exact producer revision")
    need(isinstance(runtime["engine"], str) and runtime["engine"].strip(), f"{role}: declare runtime engine")
    need(isinstance(runtime["effective_config"], dict) and EFFECTIVE_FIELDS <= runtime["effective_config"].keys(), f"{role}: capture resolved dtype, kernel, cache and parallelism configuration")
    need(isinstance(runtime["site"], str) and runtime["site"].strip() and sha(runtime["container"]), f"{role}: identify site and exact container")
    effective = runtime["effective_config"]
    need(all(isinstance(effective[key], str) and effective[key].strip() for key in ("dtype", "attention_backend", "logprob_kernel"))
         and all(isinstance(effective[key], dict) and effective[key] for key in ("hardware", "distributed_layout"))
         and type(effective["tp_size"]) is int and effective["tp_size"] > 0, f"{role}: missing effective hardware, layout, precision or kernel identity")
    engines = runtime["engine_ids"]
    need(isinstance(engines, list) and engines and all(isinstance(x, str) and x for x in engines)
         and len(set(engines)) == len(engines), f"{role}: require distinct engine IDs")
    acks = capture["load_acknowledgments"]
    need(isinstance(acks, list) and len(acks) == len(engines), f"{role}: require an acknowledgment for every engine")
    acknowledged = {}
    for ack in acks:
        fields(ack, ("engine_id", "requested_checkpoint", "loaded_checkpoint", "policy_version", "cache_policy_version", "sequence", "receipt"), role + ".load_acknowledgment")
        engine = ack["engine_id"]
        need(isinstance(engine, str) and engine in engines and engine not in acknowledged, f"{role}: missing/duplicate engine acknowledgment")
        need(ack["requested_checkpoint"] == ack["loaded_checkpoint"] == identity["checkpoint"]
             and type(ack["policy_version"]) is int and ack["policy_version"] == identity["policy_version"]
             and type(ack["sequence"]) is int and ack["sequence"] >= 0 and sha(ack["receipt"]), f"{role}: stale or missing checkpoint load/update acknowledgment")
        need((role == "trainer" and ack["cache_policy_version"] is None)
             or (role == "sampler" and type(ack["cache_policy_version"]) is int
                 and ack["cache_policy_version"] == identity["policy_version"]), f"{role}: sampler prefix-cache version must acknowledge the current policy")
        acknowledged[engine] = ack
    records = capture["records"]
    need(isinstance(records, list) and records, f"{role}: no captured records")
    ids, observed_engines = set(), set()
    role_fields = ("loss_mask", "sampling_logprobs", "sampling_logprob_cast") if role == "trainer" else ("scored_mask", "logprob_path")
    for row in records:
        fields(row, (*INPUT_FIELDS, "engine_id", "logprobs", "weight_context", *role_fields), role + ".record")
        case = row["case_id"]
        need(isinstance(case, str) and case and case not in ids, f"{role}: missing or duplicate case ID")
        ids.add(case)
        need(row["engine_id"] in engines, f"{role}/{case}: unknown engine")
        observed_engines.add(row["engine_id"])
        ack = acknowledged[row["engine_id"]]
        context = row["weight_context"]
        fields(context, ("forward_checkpoint", "version_start", "version_end", "ack_sequence", "sequence_start", "sequence_end"), role + ".weight_context")
        need(context["forward_checkpoint"] == identity["checkpoint"]
             and all(type(context[key]) is int for key in ("version_start", "version_end", "ack_sequence", "sequence_start", "sequence_end"))
             and context["version_start"] == context["version_end"] == identity["policy_version"]
             and context["ack_sequence"] == ack["sequence"] < context["sequence_start"] <= context["sequence_end"],
             f"{role}/{case}: stale/mixed in-flight policy or forward weights not bound to the load acknowledgment")
        tokens = row["token_ids"]
        need(isinstance(tokens, list) and tokens and all(type(x) is int and x >= 0 for x in tokens), f"{role}/{case}: invalid token IDs")
        mask_name = "loss_mask" if role == "trainer" else "scored_mask"
        for name in ("position_ids", mask_name, "logprobs", *(("sampling_logprobs",) if role == "trainer" else ())):
            need(isinstance(row[name], list) and len(row[name]) == len(tokens), f"{role}/{case}: {name} shape mismatch")
        need(all(type(x) is bool for x in row[mask_name]), f"{role}/{case}: masks must contain booleans")
        positions = row["position_ids"]
        need(all(type(x) is int and x >= 0 for x in positions) and positions[0] == 0
             and all(p == 0 or p == previous + 1 for previous, p in zip(positions, positions[1:])), f"{role}/{case}: invalid packed positions")
        for key in ("logprobs", *(("sampling_logprobs",) if role == "trainer" else ())):
            for index, (selected, logprob) in enumerate(zip(row[mask_name], row[key], strict=True)):
                need((logprob is None and not selected) or (number(logprob) and logprob <= 0), f"{role}/{case}:{index}: missing, nonfinite or positive {key}")
        if role == "trainer":
            need(row["sampling_logprob_cast"] in ("float32", "float64"), f"{role}/{case}: declare supported sampling-logprob transport cast")
        else:
            need(row["logprob_path"] == ("prompt" if capture["mode"] == "fixed_score" else "sample"), f"{role}/{case}: prompt scoring is not sampling-time rollout evidence")
        scoring = row["scoring"]
        fields(scoring, ("normalization", "temperatures", "resolved_processors"), role + ".scoring")
        need(scoring["normalization"] == "full_vocabulary", f"{role}/{case}: warped score normalization unsupported")
        unwarped(scoring["resolved_processors"], role + ".scoring.resolved_processors")
        temperatures = scoring["temperatures"]
        need(isinstance(temperatures, list) and len(temperatures) == len(tokens)
             and all(number(x) and x > 0 for x in temperatures), f"{role}/{case}: specify positive per-token score temperatures")
        if capture["mode"] == "fixed_score":
            need(row["generation"] is None and all(x == 1 for x in temperatures), f"{role}/{case}: fixed prompt-logprob scoring supports temperature 1 only")
        else:
            generation = row["generation"]
            fields(generation, ("temperature", "resolved_processors", "request_receipt"), role + ".generation")
            need(number(generation["temperature"]) and generation["temperature"] > 0
                 and sha(generation["request_receipt"]), f"{role}/{case}: actual rollout distribution/receipt must be explicit")
            unwarped(generation["resolved_processors"], role + ".generation.resolved_processors")
            need(all(temperature == generation["temperature"] for temperature, selected in zip(temperatures, row[mask_name]) if selected), f"{role}/{case}: rollout and score temperatures disagree")
    need(observed_engines == set(engines), f"{role}: no captured records for an expected engine")
    need(input_digest(records) == identity["inputs"], f"{role}: inputs differ from their declared content identity")


def scope_of(trainer, sampler, probes):
    return {"identity": trainer["identity"], "mode": trainer["mode"], "probe_spec": digest(probes),
            "trainer_runtime": trainer["runtime"], "sampler_runtime": sampler["runtime"]}


def k3_name(mode):
    return "mean_pointwise_k3_fp64" if mode == "fixed_score" else "mean_sampled_action_k3_fp64"


def metrics(tokens, mode):
    differences = sorted(abs(row["delta_logprob"]) for row in tokens)
    ratios = [row["importance_ratio"] for row in tokens]
    return {"tokens": len(tokens), "signed_mean_delta": statistics.mean(row["delta_logprob"] for row in tokens),
            "mean_abs_delta": statistics.mean(differences),
            **{f"p{p}_abs_delta": differences[math.ceil(len(differences) * p / 100) - 1] for p in (50, 95, 99)},
            "max_abs_delta": max(differences), "importance_ratio_mean": statistics.mean(ratios),
            "importance_ratio_population_std": statistics.pstdev(ratios),
            "importance_ratio_min": min(ratios), "importance_ratio_max": max(ratios),
            k3_name(mode): statistics.mean(row["k3_fp64_recomputed"] for row in tokens)}


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def compare(trainer, sampler, probes, tolerance):
    validate(trainer, "trainer")
    validate(sampler, "sampler")
    need(trainer["identity"] == sampler["identity"], "Trainer and sampler checkpoint/tokenizer/template/input/policy identities differ")
    need(trainer["mode"] == sampler["mode"], "Fixed scoring cannot stand in for actual rollout scoring")
    fields(probes, ("schema_version", "kind", "cases"), "probes")
    need(type(probes["schema_version"]) is int and probes["schema_version"] == 1 and probes["kind"] == "prime_rl_parity_probes", "Unsupported probe spec schema")
    need(isinstance(probes["cases"], list) and probes["cases"], "No expected probe cases")
    expected = {}
    for probe in probes["cases"]:
        fields(probe, ("case_id", "loss_mask", "comparison_mask"), "probe")
        need(isinstance(probe["case_id"], str) and probe["case_id"] and probe["case_id"] not in expected, "Duplicate or invalid expected case")
        expected[probe["case_id"]] = probe
    fields(tolerance, ("schema_version", "kind", "scope", "limits", "min_cases", "min_tokens_per_case", "logprob_floor", "rationale"), "tolerance")
    need(type(tolerance["schema_version"]) is int and tolerance["schema_version"] == 1
         and tolerance["kind"] == "prime_rl_parity_tolerance", "Unsupported tolerance schema")
    need(tolerance["scope"] == scope_of(trainer, sampler, probes), "Tolerance scope differs; review tolerances for these exact inputs, checkpoint and environments")
    need(isinstance(tolerance["rationale"], str) and tolerance["rationale"].strip(), "Document the tolerance rationale")
    fields(tolerance["limits"], ("mean_abs_delta", "p99_abs_delta", "max_abs_delta", k3_name(trainer["mode"])), "tolerance.limits")
    need(all(number(x) and x >= 0 for x in tolerance["limits"].values()), "Tolerances must be finite nonnegative values")
    need(all(type(tolerance[key]) is int and tolerance[key] > 0 for key in ("min_cases", "min_tokens_per_case")), "Minimum case/token coverage must be positive")
    need(number(tolerance["logprob_floor"]) and tolerance["logprob_floor"] < 0, "Declare a finite negative sentinel-detection floor")
    other = {row["case_id"]: row for row in sampler["records"]}
    need(set(expected) == set(other) == {row["case_id"] for row in trainer["records"]}
         and len(expected) >= tolerance["min_cases"], "Capture/expected case sets differ or minimum coverage is unmet")
    tokens, cases, groups = [], {}, {}
    for left in trainer["records"]:
        case = left["case_id"]
        right, probe = other[case], expected[case]
        need(all(left[key] == right[key] for key in INPUT_FIELDS), f"{case}: tokens, positions or score/sampling semantics differ")
        mask = probe["comparison_mask"]
        need(isinstance(mask, list) and len(mask) == len(left["token_ids"])
             and all(type(x) is bool for x in mask) and isinstance(probe["loss_mask"], list)
             and all(type(x) is bool for x in probe["loss_mask"])
             and probe["loss_mask"] == left["loss_mask"], f"{case}: probe/loss/comparison mask mismatch")
        need(sum(mask) >= tolerance["min_tokens_per_case"], f"{case}: minimum compared-token coverage unmet")
        pair = (left["engine_id"], right["engine_id"])
        for index, selected in enumerate(mask):
            if not selected:
                continue
            need(left["loss_mask"][index] and right["scored_mask"][index] and left["position_ids"][index] > 0,
                 f"{case}:{index}: comparison includes untrained, unscored or context-first token")
            a, b = left["logprobs"][index], right["logprobs"][index]
            need(a >= tolerance["logprob_floor"] and b >= tolerance["logprob_floor"], f"{case}:{index}: logprob sentinel/floor violation")
            transported = float32(b) if left["sampling_logprob_cast"] == "float32" else b
            need(left["sampling_logprobs"][index] == transported, f"{case}:{index}: sampling-logprob transport differs from the declared cast")
            delta = a - b
            try:
                ratio, k3 = math.exp(delta), math.expm1(delta) - delta
            except OverflowError as error:
                raise ParityError("Probability ratio overflow; captures cannot establish parity") from error
            need(all(math.isfinite(x) for x in (delta, ratio, k3)) and ratio > 0, "Nonfinite or underflowed probability ratio")
            token = {"case_id": case, "token_index": index, "token_id": left["token_ids"][index],
                     "delta_logprob": delta, "importance_ratio": ratio, "k3_fp64_recomputed": k3}
            tokens.append(token)
            cases.setdefault(case, []).append(token)
            groups.setdefault(pair, []).append(token)
    overall = metrics(tokens, trainer["mode"])
    by_case = [{"case_id": case, **metrics(rows, trainer["mode"])} for case, rows in sorted(cases.items())]
    by_engine = [{"trainer_engine": pair[0], "sampler_engine": pair[1], **metrics(rows, trainer["mode"])} for pair, rows in sorted(groups.items())]
    summaries = [("all", overall), *[(row["case_id"], row) for row in by_case],
                 *[(f"{r['trainer_engine']} / {r['sampler_engine']}", r) for r in by_engine]]
    failures = [{"group": group, "metric": name, "observed": value[name], "limit": limit}
                for group, value in summaries for name, limit in tolerance["limits"].items() if value[name] > limit]
    simulation = trainer["simulation"] or sampler["simulation"]
    return {"schema_version": 1, "kind": "prime_rl_parity_report", "status": "failed" if failures else "passed",
            "simulation": simulation, "evidence_scope": "Synthetic lineage; actual execution requires separate evidence" if simulation else "identified native captures only",
            "mode": trainer["mode"], "scope": tolerance["scope"], "limits": tolerance["limits"],
            "metric_definition": "delta=trainer_logp-sampler_logp; ratio=exp(delta); k3_fp64_recomputed=expm1(delta)-delta. Algebra follows Prime's mismatch diagnostic; fp64 recomputation is not its fp32 arithmetic. Fixed-score k3 is pointwise; rollout k3 is an empirical sampled-action diagnostic, never exact KL.",
            "aggregation": "Unweighted token pooling; nearest-rank percentiles; population standard deviation. Limits also apply per case and engine pair.",
            "metrics": overall, "case_metrics": by_case, "engine_metrics": by_engine,
            "failures": failures, "token_deltas": tokens, "transport": "exact_after_declared_cast",
            "verified_identities": ["capture input content", "probe content", "cross-capture equality", "ack/forward versions and ordering"],
            "asserted_identities": ["live loaded checkpoint", "runtime environment", "resolved engine parameters", "producer capture provenance"],
            "tolerance_preregistration": "not_verified",
            "limitations": "Offline capture checks cannot inspect live engine memory, establish complete training stability, exact distribution KL or release quality."}


def trainer_record_from_prime_export(export, *, case_id, engine_id, scoring, generation, weight_context, sampling_logprob_cast):
    """Retain native arrays; independent sampler records and producer context remain mandatory."""
    return {"case_id": case_id, "engine_id": engine_id, "token_ids": export["token_ids"],
            "position_ids": export["position_ids"], "loss_mask": export["loss_mask"],
            "logprobs": export["trainer_logprobs"], "sampling_logprobs": export["inference_logprobs"],
            "scoring": scoring, "generation": generation, "weight_context": weight_context,
            "sampling_logprob_cast": sampling_logprob_cast}


def _pairs(pairs):
    value = {}
    for key, item in pairs:
        need(key not in value, "Duplicate JSON key: " + key)
        value[key] = item
    return value


def read_json(path):
    raw = path.read_bytes()
    def finite_float(value):
        parsed = float(value)
        need(math.isfinite(parsed), "Nonfinite JSON number: " + value)
        return parsed
    return json.loads(raw, object_pairs_hook=_pairs, parse_float=finite_float,
                      parse_constant=finite_float), "sha256:" + hashlib.sha256(raw).hexdigest()


def bundle_report(path):
    bundle, bundle_pin = read_json(path)
    fields(bundle, ("schema_version", "kind", "profile", "pairs", "reload"), "bundle")
    need(type(bundle["schema_version"]) is int and bundle["schema_version"] == 1
         and bundle["kind"] == "prime_rl_environment_parity"
         and bundle["profile"] in ("smoke", "verification"), "Unsupported environment parity bundle")
    need(isinstance(bundle["pairs"], dict) and bundle["pairs"], "Bundle needs named capture pairs")
    documents, reports = {}, {}
    for name, references in bundle["pairs"].items():
        need(isinstance(name, str) and name, "Bundle pair needs a name")
        fields(references, ("trainer", "sampler", "probes", "tolerance"), name)
        inputs, pins = [], {}
        for key in ("trainer", "sampler", "probes", "tolerance"):
            reference = references[key]
            need(isinstance(reference, str) and reference and not Path(reference).is_absolute(), "Bundle references must be relative files")
            target = (path.parent / reference).resolve()
            need(target.is_relative_to(path.parent.resolve()), "Bundle references must remain in the bundle directory")
            value, pins[key] = read_json(target)
            inputs.append(value)
        reports[name] = {**compare(*inputs), "input_pins": pins}
        documents[name] = inputs
    reload = bundle["reload"]
    fields(reload, ("before", "after"), "reload")
    before, after = reload["before"], reload["after"]
    need(isinstance(before, str) and isinstance(after, str) and before != after
         and before in documents and after in documents, "Reload must name distinct captured before/after pairs")
    old, new = documents[before], documents[after]
    need(old[0]["mode"] == new[0]["mode"] == "fixed_score", "Reload comparison requires the same fixed score probes")
    need(old[0]["identity"]["checkpoint"] != new[0]["identity"]["checkpoint"]
         and old[0]["identity"]["policy_version"] < new[0]["identity"]["policy_version"], "Reload must identify a changed checkpoint and newer policy version")
    for role in (0, 1):
        need(old[role]["runtime"] == new[role]["runtime"], "Reload must isolate the checkpoint change within the same runtime")
        need(all(old[role]["identity"][key] == new[role]["identity"][key] for key in ("inputs", "tokenizer", "chat_template")), "Reload must reuse exact fixed tokens, tokenizer and template")
        old_acks = {ack["engine_id"]: ack for ack in old[role]["load_acknowledgments"]}
        need(all(ack["receipt"] != old_acks[ack["engine_id"]]["receipt"] for ack in new[role]["load_acknowledgments"]), "Reload requires fresh load/update receipts")
    previous = {(token["case_id"], token["token_index"]): token for token in reports[before]["token_deltas"]}
    need(set(previous) == {(token["case_id"], token["token_index"]) for token in reports[after]["token_deltas"]}, "Reload comparison masks must be identical")
    old_scores = {row["case_id"]: row["logprobs"] for row in old[1]["records"]}
    new_scores = {row["case_id"]: row["logprobs"] for row in new[1]["records"]}
    changed = sum(old_scores[case][index] != new_scores[case][index] for case, index in previous)
    need(changed > 0, "Reload probe observes no changed policy scores; choose probes that expose the weight update")
    rollouts = [value for value in documents.values() if value[0]["mode"] == "rollout"]
    need(rollouts, "Environment verification also needs a tiny actual-rollout capture pair")
    for value in rollouts:
        need(all(value[role]["runtime"] == new[role]["runtime"] for role in (0, 1))
             and all(value[0]["identity"][key] == new[0]["identity"][key] for key in ("checkpoint", "tokenizer", "chat_template", "policy_version")),
             "Rollout must exercise the reloaded policy in the same runtime pair")
    return {"schema_version": 1, "kind": "prime_rl_environment_parity_report",
            "status": "passed" if all(value["status"] == "passed" for value in reports.values()) else "failed",
            "profile": bundle["profile"], "bundle_pin": bundle_pin,
            "simulation": any(value["simulation"] for value in reports.values()), "pairs": reports,
            "reload": {**reload, "changed_score_tokens": changed, "load_receipts": "fresh"},
            "scope": "Named captured probes for this exact site/trainer/sampler/container/hardware/layout pair. Rerun on material runtime or sampling changes; not universal numerical equivalence."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = bundle_report(args.bundle)
    except (ParityError, ValueError, TypeError, KeyError, OverflowError, OSError) as error:
        report = {"schema_version": 1, "kind": "prime_rl_environment_parity_report", "status": "invalid", "error": str(error)}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("status", "error") if key in report}))
    return {"passed": 0, "failed": 1, "invalid": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
