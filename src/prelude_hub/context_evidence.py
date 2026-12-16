"""Reference CPU tokenization and bounded context diagnostics, never model capability.

The private capture retains text bindings and exact token IDs. Public tables expose
counts, typed generator controls and hashes; they do not contain text or token arrays.
"""
from copy import deepcopy
import random

from .errors import HubError
from .identity import canonical_json, digest
from .preparation import build_tokenizer


COLUMNS = {"context_diagnostics": (
    "evaluation_id", "attempt_id", "status", "protocol_digest", "tokenizer_digest", "requested_tokenizer_digest",
    "tokenizer_kind", "tokenizer_limit", "position_limit", "position_limit_basis", "generator_digest",
    "generator_variant", "generation_seed", "nominal_input_length", "nominal_generated_length", "nominal_length_unit",
    "actual_input_tokens", "actual_generated_tokens", "delivered_input_tokens", "bos_token_id", "eos_token_id",
    "bos_policy", "eos_policy", "first_generated_token", "eos_first", "needle_digest", "needle_requested_position",
    "needle_token_start", "needle_token_end", "input_token_digest", "generation_token_digest", "rendered_input_hash",
    "generation_hash", "simulation")}
GENERATOR_FIELDS = {"identity", "variant", "seed", "input_length", "generated_length", "length_unit", "needle"}


def _need(condition, message):
    if not condition:
        raise HubError("CONTEXT_EVIDENCE", message, "evaluation.context_evidence",
                       "Retain exact CPU-tokenizer facts and generator controls; generation changes require a new evaluation.")


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value <= 65536


def _tokenizer():
    tokenizer = build_tokenizer()
    # Use the preparation receipt's exact representation so report rows can join.
    return tokenizer, {"kind": "reference-cpu-byte-bpe", "digest": digest(tokenizer.backend_tokenizer.to_str()),
        "model_max_length": tokenizer.model_max_length, "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id, "bos_policy": "none", "eos_policy": "as-generated",
        "upstream_qualified": False}


def token_fixture(input_length, generated_length, *, seed=42, needle=None):
    """Generate a reproducible tiny fixed-token or needle fixture before evaluation.

    ASCII is deliberate: each character is one reference BPE token. This fixture
    is capped at 64 Ki tokens and has no relationship to a model's context limit.
    """
    _need(_integer(input_length, 1) and _integer(generated_length, 1)
          and type(seed) is int and seed >= 0, "Fixture lengths must be positive bounded integers and seed nonnegative.")
    _need(needle is None or (isinstance(needle, dict) and set(needle) == {"text", "position"}
          and isinstance(needle["text"], str) and 0 < len(needle["text"]) <= 256 and needle["text"].isascii()
          and all(char.isalnum() or char in " _.,:;!?-" for char in needle["text"])
          and _integer(needle["position"]) and needle["position"] + len(needle["text"]) <= input_length),
          "Needle placement needs bounded plain ASCII text without special-token markers and an in-range token position.")
    rng = random.Random(seed)
    prompt = "".join(rng.choice("abcdefghijklmnop") for _ in range(input_length))
    expected = "".join(rng.choice("qrstuvwxyz") for _ in range(generated_length))
    if needle is not None:
        start = needle["position"]
        prompt = prompt[:start] + needle["text"] + prompt[start + len(needle["text"]):]
    generator = {"identity": "reference-token-fixture@1", "variant": "needle" if needle is not None else "fixed-token",
        "seed": seed, "input_length": input_length, "generated_length": generated_length,
        "length_unit": "tokens", "needle": deepcopy(needle)}
    return {"prompt": prompt, "expected": expected, "generator": generator}


def _generator(value, attempt, item, protocol):
    _need(isinstance(value, dict) and set(value) == GENERATOR_FIELDS
          and type(value["seed"]) is int and value["seed"] >= 0,
          "Generator controls need an explicit identity, variant, lengths, units, placement and nonnegative data-generation seed.")
    if value["variant"] == "fixed-text":
        expected = {"identity": "reference-fixed-text@1", "variant": "fixed-text", "seed": protocol["seed"],
            "input_length": len(attempt["rendered_input"]), "generated_length": len(item["expected"]),
            "length_unit": "unicode_codepoints", "needle": None}
        _need(value == expected and all(type(value[key]) is int for key in ("input_length", "generated_length")),
              "Fixed-text nominal lengths count requested Unicode codepoints, not observed tokens.")
        return None
    generated = token_fixture(value["input_length"], value["generated_length"], seed=value["seed"], needle=value["needle"])
    _need(value == generated["generator"] and generated["prompt"] == attempt["rendered_input"]
          and generated["expected"] == item["expected"], "Fixed-token generator controls differ from retained input/reference bytes.")
    needle = value["needle"]
    return [needle["position"], needle["position"] + len(needle["text"])] if needle is not None else None


def _record(attempt, item, generator, tokenizer, protocol):
    needle = _generator(generator, attempt, item, protocol)
    inputs = tokenizer.encode(attempt["rendered_input"], add_special_tokens=False)
    outputs = tokenizer.encode(attempt["raw_output"], add_special_tokens=False)
    requested_output = tokenizer.encode(item["expected"], add_special_tokens=False)
    supported = (len(inputs) <= protocol["max_input_tokens"] and len(requested_output) <= protocol["max_output_tokens"]
                 and len(inputs) + len(requested_output) <= min(protocol["context_tokens"], tokenizer.model_max_length))
    return {"attempt_id": attempt["attempt_id"], "input_hash": digest(attempt["rendered_input"]),
        "generation_hash": digest(attempt["raw_output"]), "generator": deepcopy(generator), "input_ids": inputs,
        "generation_ids": outputs, "needle_span": needle, "status": "captured" if supported else "unsupported",
        "eos_first": outputs[0] == tokenizer.eos_token_id if outputs else None}


def reference_capture(bundle, generators=None):
    """Run actual CPU tokenization; unsupported fixtures retain a failed attempt.

    Input IDs for unsupported attempts are preflight observations. No input is
    delivered and no output is generated; their runtime counts remain zero.
    """
    protocol = bundle["effective"]["protocol"]
    tokenizer, descriptor = _tokenizer()
    items = {item["id"]: item for item in protocol["items"]}
    _need(generators is None or (isinstance(generators, dict)
          and set(generators) == {a["attempt_id"] for a in bundle["attempts"]}),
          "Explicit generator requests must cover every attempt exactly.")
    records = []
    for attempt in bundle["attempts"]:
        item = items[attempt["item_id"]]
        generator = generators[attempt["attempt_id"]] if generators is not None else {
            "identity": "reference-fixed-text@1", "variant": "fixed-text", "seed": protocol["seed"],
            "input_length": len(attempt["rendered_input"]), "generated_length": len(item["expected"]),
            "length_unit": "unicode_codepoints", "needle": None}
        record = _record(attempt, item, generator, tokenizer, protocol)
        if record["status"] == "unsupported":
            attempt.update(raw_output="", channels={"reasoning": "", "final": "", "tools": []},
                status="failed", finish_reason="error", score=None, verdict=None, error={"code": "CONTEXT_UNSUPPORTED"})
            record = _record(attempt, item, generator, tokenizer, protocol)
        count = len(record["input_ids"]) if record["status"] == "captured" else 0
        attempt["token_counts"] = {"input": count, "input_untruncated": count,
                                   "output": len(record["generation_ids"]), "reasoning": 0}
        attempt.update(input_hash=record["input_hash"],
                       output_hash=digest({"raw": attempt["raw_output"], "channels": attempt["channels"]}),
                       view_hash=digest(attempt["channels"][protocol["scored_channel"]]))
        records.append(record)
    return {"schema_version": 1, "producer": "reference-context-tokenizer@1", "simulation": True,
        "protocol_digest": digest(protocol), "checkpoint_id": bundle["checkpoint_id"], "lock_id": bundle["lock_id"],
        "tokenizer": descriptor, "requested_tokenizer_digest": digest(protocol["tokenizer"]),
        "position_limit": protocol["context_tokens"], "position_limit_basis": "declared-reference-budget",
        "real_model_capability": False, "records": records}


def validate_capture(value, bundle):
    protocol = bundle["effective"]["protocol"]
    tokenizer, descriptor = _tokenizer()
    keys = {"schema_version", "producer", "simulation", "protocol_digest", "checkpoint_id", "lock_id", "tokenizer",
            "requested_tokenizer_digest", "position_limit", "position_limit_basis", "real_model_capability", "records"}
    _need(isinstance(value, dict) and set(value) == keys and type(value["schema_version"]) is int and value["schema_version"] == 1
          and value["producer"] == "reference-context-tokenizer@1" and value["simulation"] is True and bundle["simulation"] is True
          and value["protocol_digest"] == digest(protocol) and value["checkpoint_id"] == bundle["checkpoint_id"]
          and value["lock_id"] == bundle["lock_id"] and canonical_json(value["tokenizer"]) == canonical_json(descriptor)
          and value["requested_tokenizer_digest"] == digest(protocol["tokenizer"])
          and type(value["position_limit"]) is int and value["position_limit"] == protocol["context_tokens"]
          and value["position_limit_basis"] == "declared-reference-budget" and value["real_model_capability"] is False,
          "Context capture must bind exact reference tokenizer, declared budgets, immutable inputs and simulation.")
    attempts = {attempt["attempt_id"]: attempt for attempt in bundle["attempts"]}
    items = {item["id"]: item for item in protocol["items"]}
    _need(isinstance(value["records"], list) and len(value["records"]) == len(attempts), "Retain context facts for every expected attempt.")
    seen = set()
    for record in value["records"]:
        _need(isinstance(record, dict) and isinstance(record.get("attempt_id"), str)
              and record["attempt_id"] in attempts and record["attempt_id"] not in seen and "generator" in record,
              "Context attempts must be distinct and match the retained population.")
        attempt = attempts[record["attempt_id"]]
        seen.add(record["attempt_id"])
        expected = _record(attempt, items[attempt["item_id"]], record["generator"], tokenizer, protocol)
        _need(canonical_json(record) == canonical_json(expected),
              "Context token IDs, placement, text hashes, support status or EOS-first observation differ from retained bytes.")
        if record["status"] == "unsupported":
            _need(attempt["status"] == "failed" and attempt["error"] == {"code": "CONTEXT_UNSUPPORTED"}
                  and not attempt["raw_output"] and attempt["score"] is None and attempt["verdict"] is None,
                  "Unsupported context is unavailable evidence, never a zero-score successful measurement.")
        count = len(record["input_ids"]) if record["status"] == "captured" else 0
        _need(attempt["token_counts"]["input"] == attempt["token_counts"]["input_untruncated"] == count
              and attempt["token_counts"]["output"] == len(record["generation_ids"]),
              "Runtime counts differ from actual CPU tokenization or unsupported preflight delivery.")
    return value


def rebind_capture(value, bundle):
    result = deepcopy(value)
    result["protocol_digest"] = digest(bundle["effective"]["protocol"])
    validate_capture(result, bundle)
    return result


def append_context(evaluation_id, bundle, tables):
    value = bundle.get("context_evidence")
    if value is None:
        tables["availability"].append({"subject": evaluation_id, "requirement_id": "R21", "measure": "context_diagnostics",
            "status": "unavailable", "reason": "This producer retained no typed context generator or CPU tokenizer capture."})
        return
    validate_capture(value, bundle)
    descriptor = value["tokenizer"]
    attempts = {attempt["attempt_id"]: attempt for attempt in bundle["attempts"]}
    for record in value["records"]:
        generator, needle = record["generator"], record["generator"]["needle"]
        tables["context_diagnostics"].append({"evaluation_id": evaluation_id, "attempt_id": record["attempt_id"],
            "status": record["status"], "protocol_digest": value["protocol_digest"], "tokenizer_digest": descriptor["digest"],
            "requested_tokenizer_digest": value["requested_tokenizer_digest"], "tokenizer_kind": descriptor["kind"],
            "tokenizer_limit": descriptor["model_max_length"], "position_limit": value["position_limit"],
            "position_limit_basis": value["position_limit_basis"], "generator_digest": digest(generator),
            "generator_variant": generator["variant"], "generation_seed": generator["seed"],
            "nominal_input_length": generator["input_length"], "nominal_generated_length": generator["generated_length"],
            "nominal_length_unit": generator["length_unit"], "actual_input_tokens": len(record["input_ids"]),
            "actual_generated_tokens": len(record["generation_ids"]),
            "delivered_input_tokens": attempts[record["attempt_id"]]["token_counts"]["input"],
            "bos_token_id": descriptor["bos_token_id"], "eos_token_id": descriptor["eos_token_id"],
            "bos_policy": descriptor["bos_policy"], "eos_policy": descriptor["eos_policy"],
            "first_generated_token": record["generation_ids"][0] if record["generation_ids"] else None,
            "eos_first": record["eos_first"], "needle_digest": digest(needle["text"]) if needle is not None else None,
            "needle_requested_position": needle["position"] if needle is not None else None,
            "needle_token_start": record["needle_span"][0] if needle is not None else None,
            "needle_token_end": record["needle_span"][1] if needle is not None else None,
            "input_token_digest": digest(record["input_ids"]), "generation_token_digest": digest(record["generation_ids"]),
            "rendered_input_hash": record["input_hash"], "generation_hash": record["generation_hash"], "simulation": True})
        if record["status"] == "unsupported":
            tables["availability"].append({"subject": record["attempt_id"], "requirement_id": "R21", "measure": "context_diagnostics",
                "status": "unavailable", "reason": "Requested fixture exceeds the declared reference budget; no model input was delivered or output generated."})
