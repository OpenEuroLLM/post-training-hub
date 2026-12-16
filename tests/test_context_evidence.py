"""Real CPU token IDs, synthetic context controls and private evidence boundaries."""
from copy import deepcopy
import json

import pytest

from prelude_hub import context_evidence as context
from prelude_hub.errors import HubError
from prelude_hub.evaluation import _schedule, _seal, make_protocol, replay, shim_bundle, validate_bundle
from prelude_hub.evaluation_provenance import reference_protocol
from prelude_hub.identity import digest


def protocol(prompt="Étude 🧪", expected="Réponse", **changes):
    return reference_protocol({"items": [{"id": "context-1", "language": "fr", "task": "fixture",
        "prompt": prompt, "expected": expected}], "metrics": {"fixture": {"name": "exact", "units": "fraction"}}, **changes})


def bundle(value=None, generators=None):
    return shim_bundle({"lock_id": "lock", "checkpoint_id": "checkpoint", "data_build": "data",
                        "protocol": value or protocol(), "context_generators": generators})


def tables():
    return {name: [] for name in (*context.COLUMNS, "availability")}


def generated(needle=None, input_length=40, generated_length=10, **controls):
    fixture = context.token_fixture(input_length, generated_length, seed=42, needle=needle)
    value = protocol(fixture["prompt"], fixture["expected"], **controls)
    generators = {entry[3]: fixture["generator"] for entry in _schedule(value)}
    return bundle(value, generators)


def test_actual_bpe_lengths_are_distinct_from_nominal_unicode_lengths():
    evidence = bundle()
    capture = evidence["context_evidence"]
    assert validate_bundle(evidence)["eligible"]
    assert capture["real_model_capability"] is False
    assert capture["position_limit_basis"] == "declared-reference-budget"
    assert capture["tokenizer"]["upstream_qualified"] is False
    record = capture["records"][0]
    assert record["generator"]["length_unit"] == "unicode_codepoints"
    assert len(record["input_ids"]) > record["generator"]["input_length"]
    assert len(record["generation_ids"]) > record["generator"]["generated_length"]
    tokenizer = context.build_tokenizer()
    attempt = evidence["attempts"][0]
    assert record["input_ids"] == tokenizer.encode(attempt["rendered_input"], add_special_tokens=False)
    assert attempt["token_counts"]["input"] == len(record["input_ids"])
    assert attempt["token_counts"]["output"] == len(record["generation_ids"])


def test_context_report_rows_join_actual_training_preparation_by_tokenizer_digest():
    from prelude_hub.data import canonicalize
    from prelude_hub.preparation import prepare
    value = protocol()
    item = value["items"][0]
    prepared = prepare(canonicalize([{"messages": [
        {"role": "user", "content": item["prompt"]},
        {"role": "assistant", "content": item["expected"]},
    ]}]))
    evidence = bundle(value)
    exported = tables()
    context.append_context("evaluation", evidence, exported)
    assert {row["tokenizer_digest"] for row in exported["context_diagnostics"]} == {
        prepared["receipt"]["tokenizer_digest"]}
    assert evidence["context_evidence"]["tokenizer"]["digest"] == prepared["receipt"]["tokenizer_digest"]


@pytest.mark.parametrize("needle", [None, {"text": "NEEDLE", "position": 0}, {"text": "SECRET", "position": 34}])
def test_fixed_token_requests_and_needle_positions_reproduce_private_bytes(needle):
    evidence = generated(needle)
    assert validate_bundle(evidence)["eligible"]
    record = evidence["context_evidence"]["records"][0]
    assert len(record["input_ids"]) == 40 and len(record["generation_ids"]) == 10
    assert record["generator"]["length_unit"] == "tokens"
    assert context.token_fixture(40, 10) == context.token_fixture(40, 10)
    assert context.token_fixture(40, 10, seed=43)["prompt"] != context.token_fixture(40, 10)["prompt"]
    exported = tables()
    context.append_context("evaluation", evidence, exported)
    row = exported["context_diagnostics"][0]
    assert set(row) == set(context.COLUMNS["context_diagnostics"])
    assert row["needle_token_start"] == (needle["position"] if needle else None)
    assert row["needle_token_end"] == (needle["position"] + len(needle["text"]) if needle else None)
    assert row["needle_digest"] == (digest(needle["text"]) if needle else None)
    encoded = json.dumps(exported)
    assert evidence["attempts"][0]["rendered_input"] not in encoded
    assert evidence["attempts"][0]["raw_output"] not in encoded
    assert "input_ids" not in encoded and "generation_ids" not in encoded
    if needle:
        assert needle["text"] not in encoded


@pytest.mark.parametrize("changes", [
    {"input_length": 0}, {"input_length": True}, {"input_length": 65537}, {"input_length": float("nan")},
    {"generated_length": -1}, {"generated_length": 2.5}, {"seed": False}, {"seed": -1},
    {"needle": {}}, {"needle": "needle"}, {"needle": {"text": "", "position": 0}},
    {"needle": {"text": "é", "position": 0}}, {"needle": {"text": "x" * 257, "position": 0}},
    {"needle": {"text": "<|im_end|>", "position": 0}},
    {"needle": {"text": "N", "position": True}}, {"needle": {"text": "TOO-LONG", "position": 39}},
])
def test_bounded_generator_rejects_invalid_lengths_seeds_and_placement(changes):
    with pytest.raises(HubError, match="CONTEXT_EVIDENCE"):
        context.token_fixture(**{"input_length": 40, "generated_length": 10, **changes})


@pytest.mark.parametrize("controls", [
    {"max_input_tokens": 10}, {"max_output_tokens": 2, "max_reasoning_tokens": 0},
])
def test_unsupported_requested_lengths_retain_missing_measurements_not_zero_scores(controls):
    evidence = generated({"text": "N", "position": 20}, **controls)
    assert not validate_bundle(evidence)["eligible"]
    attempt = evidence["attempts"][0]
    assert attempt["status"] == "failed" and attempt["score"] is None and attempt["verdict"] is None
    assert attempt["raw_output"] == "" and attempt["token_counts"] == {"input": 0, "input_untruncated": 0, "output": 0, "reasoning": 0}
    record = evidence["context_evidence"]["records"][0]
    assert record["status"] == "unsupported" and len(record["input_ids"]) == 40
    assert record["generation_ids"] == [] and record["eos_first"] is None
    output = tables()
    context.append_context("evaluation", evidence, output)
    assert output["context_diagnostics"][0]["delivered_input_tokens"] == 0
    assert output["context_diagnostics"][0]["actual_input_tokens"] == 40
    assert output["availability"][0]["status"] == "unavailable"


def test_reference_tokenizer_limit_is_observed_without_claiming_model_support(monkeypatch):
    build = context.build_tokenizer
    def small_tokenizer():
        value = build()
        value.model_max_length = 45
        return value
    monkeypatch.setattr(context, "build_tokenizer", small_tokenizer)
    evidence = generated()
    assert not validate_bundle(evidence)["eligible"]
    assert evidence["context_evidence"]["tokenizer"]["model_max_length"] == 45
    assert evidence["context_evidence"]["position_limit"] == 4096


def test_unsupported_context_composes_with_optional_tool_profile():
    evidence = bundle(protocol("Too long for input", '{"turns":[{"op":"read","args":{}}]}',
                               max_input_tokens=2, sandbox="reference-tools-v1"))
    assert not validate_bundle(evidence)["eligible"]
    assert evidence["attempts"][0]["error"]["code"] == "CONTEXT_UNSUPPORTED"
    assert not evidence["tool_evidence"]["records"][0]["success"]


def test_eos_first_is_derived_from_actual_generation_tokens_and_explicit_special_policy():
    evidence = bundle(protocol(expected="<|im_end|>answer"))
    capture = evidence["context_evidence"]
    record = capture["records"][0]
    assert record["eos_first"] is True
    assert record["generation_ids"][0] == capture["tokenizer"]["eos_token_id"]
    assert capture["tokenizer"]["bos_token_id"] is None and capture["tokenizer"]["bos_policy"] == "none"
    output = tables()
    context.append_context("evaluation", evidence, output)
    assert output["context_diagnostics"][0]["eos_first"] is True
    assert output["context_diagnostics"][0]["first_generated_token"] == capture["tokenizer"]["eos_token_id"]


@pytest.mark.parametrize("mutation", [
    lambda c: c.update(extra=1), lambda c: c.update(schema_version=True), lambda c: c.update(schema_version=2),
    lambda c: c.update(producer="upstream"), lambda c: c.update(simulation=False),
    lambda c: c.update(protocol_digest=digest("other")), lambda c: c.update(checkpoint_id="other"),
    lambda c: c.update(lock_id="other"), lambda c: c.update(requested_tokenizer_digest=digest("other")),
    lambda c: c.update(position_limit=float("nan")), lambda c: c.update(position_limit_basis="measured-real-model"),
    lambda c: c.update(real_model_capability=True), lambda c: c["tokenizer"].update(bos_policy="insert"),
    lambda c: c["tokenizer"].update(eos_token_id=999), lambda c: c["tokenizer"].update(upstream_qualified=0),
    lambda c: c["tokenizer"].update(eos_token_id=258.0), lambda c: c["tokenizer"].update(model_max_length=1000000.0),
    lambda c: c.update(records=None), lambda c: c["records"].clear(),
    lambda c: c["records"][0].update(attempt_id="other"), lambda c: c["records"][0].pop("generator"),
    lambda c: c["records"][0].update(input_hash=digest("other")),
    lambda c: c["records"][0].update(generation_hash=digest("other")),
    lambda c: c["records"][0]["input_ids"].append(1),
    lambda c: c["records"][0]["generation_ids"].clear(),
    lambda c: c["records"][0].update(eos_first=True),
    lambda c: c["records"][0].update(eos_first=0),
    lambda c: c["records"][0].update(status="unsupported"),
    lambda c: c["records"][0]["generator"].update(seed=43),
    lambda c: c["records"][0]["generator"].update(length_unit="tokens"),
    lambda c: c["records"][0]["generator"].update(input_length=1.5),
    lambda c: c["records"][0]["generator"].update(extra="unknown"),
])
def test_stale_missing_malformed_or_overclaimed_capture_is_rejected(mutation):
    evidence = bundle()
    mutation(evidence["context_evidence"])
    with pytest.raises(HubError, match="CONTEXT_EVIDENCE"):
        context.validate_capture(evidence["context_evidence"], evidence)


def test_duplicate_attempts_and_bool_token_positions_cannot_pass_numeric_equality():
    evidence = bundle(protocol(samples_per_item=2, sampling={"temperature": 1, "top_p": 1}))
    evidence["context_evidence"]["records"][1] = deepcopy(evidence["context_evidence"]["records"][0])
    with pytest.raises(HubError, match="distinct"):
        context.validate_capture(evidence["context_evidence"], evidence)
    evidence = generated({"text": "N", "position": 0})
    evidence["context_evidence"]["records"][0]["needle_span"][0] = False
    with pytest.raises(HubError, match="positions|placement"):
        context.validate_capture(evidence["context_evidence"], evidence)


def test_generator_receipts_must_match_retained_bytes_and_cover_all_attempts():
    evidence = generated()
    evidence["context_evidence"]["records"][0]["generator"]["input_length"] = 39
    with pytest.raises(HubError, match="differ from retained"):
        context.validate_capture(evidence["context_evidence"], evidence)
    with pytest.raises(HubError, match="cover every attempt"):
        bundle(generators={})
    with pytest.raises(HubError, match="eval_context_capture"):
        bundle(make_protocol(), generators={})


def test_data_generation_seed_is_independent_of_repeated_decoding_seeds():
    evidence = generated({"text": "N", "position": 12}, seed=7, samples_per_item=2,
                         sampling={"temperature": 1, "top_p": 1})
    assert validate_bundle(evidence)["eligible"]
    assert [attempt["seed"] for attempt in evidence["attempts"]] == [7, 8]
    records = evidence["context_evidence"]["records"]
    assert [record["generator"]["seed"] for record in records] == [42, 42]
    assert records[0]["input_ids"] == records[1]["input_ids"]
    default = bundle(protocol(seed=7, samples_per_item=2, sampling={"temperature": 1, "top_p": 1}))
    assert [record["generator"]["seed"] for record in default["context_evidence"]["records"]] == [7, 7]


def test_unsupported_cannot_claim_success_and_actual_counts_cannot_be_rounded():
    evidence = generated(max_input_tokens=10)
    evidence["attempts"][0]["score"] = 0
    with pytest.raises(HubError, match="unavailable evidence"):
        context.validate_capture(evidence["context_evidence"], evidence)
    evidence = bundle()
    evidence["attempts"][0]["token_counts"]["input"] -= 1
    with pytest.raises(HubError, match="Runtime counts"):
        context.validate_capture(evidence["context_evidence"], evidence)


@pytest.mark.parametrize("repair,changes", [("numeric", {"scorer": "revised-scorer"}),
    ("extraction", {"extractor": "revised-extractor"}), ("judge", {"judge": "revised-judge"})])
def test_repairs_rebind_only_protocol_and_preserve_generation_capture(repair, changes):
    evidence = generated({"text": "N", "position": 3})
    original = deepcopy(evidence)
    repaired = replay(evidence, repair, changes=changes,
        extractor=lambda attempt: {"reasoning": "", "final": "changed", "tools": []})
    assert evidence == original and repaired["bundle_id"] != evidence["bundle_id"]
    old = {k: v for k, v in evidence["context_evidence"].items() if k != "protocol_digest"}
    new = {k: v for k, v in repaired["context_evidence"].items() if k != "protocol_digest"}
    assert old == new
    assert repaired["context_evidence"]["protocol_digest"] == digest(repaired["effective"]["protocol"])
    assert validate_bundle(repaired)["eligible"]


def test_failed_attempts_survive_repairs_and_old_producers_remain_explicitly_unavailable():
    evidence = generated(max_input_tokens=2)
    repaired = replay(evidence, "numeric", changes={"scorer": "revised-scorer"})
    assert repaired["context_evidence"]["records"] == evidence["context_evidence"]["records"]
    output = tables()
    old = bundle(make_protocol())
    assert "context_evidence" not in old
    context.append_context("old", old, output)
    assert output["context_diagnostics"] == [] and output["availability"][0]["status"] == "unavailable"
    del repaired["context_evidence"]
    assert validate_bundle(_seal(repaired))["eligible"] is False


def test_raw_generation_changes_fail_even_after_attempt_hashes_are_resealed():
    evidence = bundle()
    attempt = evidence["attempts"][0]
    attempt["raw_output"] = "Other"
    attempt["output_hash"] = digest({"raw": attempt["raw_output"], "channels": attempt["channels"]})
    with pytest.raises(HubError, match="CONTEXT_EVIDENCE"):
        context.validate_capture(evidence["context_evidence"], _seal(evidence))
    with pytest.raises(HubError):
        validate_bundle(_seal(evidence))


def test_repair_generation_facts_bind_even_semantically_valid_capture_changes():
    from prelude_hub.review import _generation_facts
    evidence = generated()
    changed = deepcopy(evidence)
    changed["context_evidence"] = context.reference_capture(changed)  # Same text, a different generator contract.
    assert validate_bundle(_seal(changed))["eligible"]
    assert _generation_facts(evidence) != _generation_facts(changed)
    changed = deepcopy(evidence)
    changed["context_evidence"]["protocol_digest"] = digest("rebound protocol")
    assert _generation_facts(evidence) == _generation_facts(changed)
