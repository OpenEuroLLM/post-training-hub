from copy import deepcopy
import json

import pytest

from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.reporting_data import COLUMNS, append_data_evidence, append_source_exposure
from prelude_hub.service import Hub


def tables():
    return {name: [] for name in [*COLUMNS, "availability"]}


def prepared(record, *, variant=None, spans=True):
    result = {"record_id": record, "source_record_id": record, "variant_id": variant or digest(record),
              "input_ids": [1, 2, 3], "labels": [-100, 2, 3]}
    if spans:
        result["token_spans"] = [{"message_index": 0, "channel": "user", "token_start": 0, "token_end": 1, "input_tokens": 1, "supervised_tokens": 0},
                                 {"message_index": 1, "channel": "assistant_answer", "token_start": 1, "token_end": 3, "input_tokens": 2, "supervised_tokens": 2}]
    return result


def population(tmp_path, *, dimension=True, spans=True, empty=False):
    hub = Hub(tmp_path)
    source = hub.store.put("source", {})
    record = {"record_id": "private row identifier"}
    if dimension:
        record["dimensions"] = {"schema_version": 1, "component": {"value": "/private/component", "basis": "source_metadata", "field": "private_column"},
                                "answer_language": {"value": "fi", "basis": "declared_constant", "field": None}}
    rejected = {"record_id": "rejected", "record": {"record_id": "rejected"}}
    canonical = hub.store.put("canonical", {"source": source, "records": [] if empty else [record], "rejected": [rejected]})
    examples = [] if empty else [prepared(record["record_id"], spans=spans)]
    build = {"population": canonical, "records": [] if empty else [record], "preparation": {"examples": examples, "receipt": {"tokenizer_digest": digest("tokenizer")}}}
    return hub, source, build


def test_typed_dimensions_exact_spans_and_private_identifiers(tmp_path):
    hub, source, build = population(tmp_path)
    output = tables()
    selection = hub.store.put("selection", build)
    append_data_evidence(hub, selection, output)
    dimensions = output["source_dimensions"]
    assert {row["dimension"] for row in dimensions} == {"component", "answer_language"}
    assert next(row for row in dimensions if row["dimension"] == "answer_language")["value"] == "fi"
    assert all(row["source_id"] == source for row in dimensions)
    serialized = json.dumps(output)
    assert "/private/" not in serialized and "private row identifier" not in serialized and "private_column" not in serialized
    spans = output["preparation_spans"]
    assert sum(row["input_tokens"] for row in spans) == 3
    assert sum(row["supervised_tokens"] for row in spans) == 2
    capacity = output["mixture_capacity"][0]
    assert capacity["unique_rows"] == 1 and capacity["input_token_share"] == 1.0
    assert any(row["measure"] == "typed_source_dimensions" for row in output["availability"])


def test_missing_capture_and_empty_capacity_are_not_measurements(tmp_path):
    hub, _, build = population(tmp_path, dimension=False, spans=False)
    output = tables()
    append_data_evidence(hub, hub.store.put("selection", build), output)
    assert not output["preparation_spans"] and not output["source_dimensions"]
    assert {row["status"] for row in output["availability"]} == {"missing_capture_contract"}
    _, _, empty = population(tmp_path, empty=True)
    output = tables()
    append_data_evidence(hub, hub.store.put("selection", empty), output)
    assert output["mixture_capacity"][0]["row_share"] is None


def test_fully_typed_empty_population_has_no_missing_dimension_warning(tmp_path):
    hub, _, build = population(tmp_path, empty=True)
    canonical = hub.store.get(build["population"])["payload"]
    canonical["rejected"] = []
    build["population"] = hub.store.put("canonical", canonical)
    output = tables()
    append_data_evidence(hub, hub.store.put("selection", build), output)
    assert not output["availability"]


@pytest.mark.parametrize("change", [{"token_start": 1}, {"token_end": 0}, {"token_end": 7}, {"token_end": "2"}, {"channel": "private"}, {"input_tokens": 9}, {"supervised_tokens": 1}, {"message_index": -1}, {"message_index": "x"}])
def test_token_span_accounting_rejects_wrong_capture(tmp_path, change):
    hub, _, build = population(tmp_path)
    build["preparation"]["examples"][0]["token_spans"][0].update(change)
    with pytest.raises(HubError, match="REPORT_TOKEN_SPANS"):
        append_data_evidence(hub, hub.store.put("selection", build), tables())


def test_token_spans_must_cover_all_input(tmp_path):
    hub, _, build = population(tmp_path)
    build["preparation"]["examples"][0]["token_spans"].pop()
    with pytest.raises(HubError, match="REPORT_TOKEN_SPANS"):
        append_data_evidence(hub, hub.store.put("selection", build), tables())


def test_untyped_dimension_is_rejected(tmp_path):
    hub, _, build = population(tmp_path)
    canonical = hub.store.get(build["population"])["payload"]
    canonical["records"][0]["dimensions"]["component"]["value"] = 1
    build["population"] = hub.store.put("canonical", canonical)
    with pytest.raises(HubError, match="REPORT_DIMENSIONS"):
        append_data_evidence(hub, hub.store.put("selection", build), tables())


def test_weighted_mixture_capacity_and_realized_exposure_remain_distinct(tmp_path):
    hub, first, build = population(tmp_path)
    second = hub.store.put("source", {"other": True})
    second_record = {"record_id": digest("other source row")}
    second_population = hub.store.put("canonical", {"source": second, "records": [second_record], "rejected": []})
    records = build["records"] + [second_record]
    mixed_population = hub.store.put("canonical", {"operation": "mix", "sources": [first, second], "inputs": [build["population"], second_population], "records": records, "rejected": []})
    examples = [prepared(records[0]["record_id"], variant=digest("draw1")), prepared(records[0]["record_id"], variant=digest("draw2")), prepared(second_record["record_id"])]
    examples[-1]["token_spans"][0]["message_index"] = None
    selection = hub.store.put("selection", {"population": mixed_population, "records": records, "preparation": {"examples": examples, "receipt": build["preparation"]["receipt"]}})
    output = tables()
    append_data_evidence(hub, selection, output)
    capacity = {row["source_id"]: row for row in output["mixture_capacity"]}
    assert capacity[first]["row_share"] == capacity[second]["row_share"] == 0.5
    assert capacity[first]["prepared_occurrences"] == 2
    assert capacity[first]["input_token_share"] == 2 / 3
    occurrences = [{"record_id": example["source_record_id"], "variant_id": example["variant_id"], "occurrence_id": str(index)} for index, example in enumerate(examples)]
    consumption = {"granularity": "row", "delivered_occurrences": occurrences, "committed_occurrences": occurrences[:1]}
    append_source_exposure(hub, selection, "checkpoint", "run", consumption, output)
    exposure = {row["source_id"]: row for row in output["source_exposure"]}
    assert exposure[first]["delivered_occurrences"] == 2 and exposure[first]["committed_occurrences"] == 1
    assert exposure[second]["committed_occurrences"] == 0
    assert exposure[first]["committed_input_tokens"] == 3 and exposure[first]["committed_unique_rows"] == 1
    consumption.update(granularity="checkpoint", committed_occurrences=None)
    unknown = tables()
    append_source_exposure(hub, selection, "checkpoint", "run", consumption, unknown)
    assert all(row["committed_input_tokens"] is None for row in unknown["source_exposure"])
    assert unknown["availability"][0]["status"] == "measurement_not_observed"


@pytest.mark.parametrize("change", [{"variant_id": "unknown"}, {"record_id": "wrong"}])
def test_exposure_rejects_unjoinable_occurrences(tmp_path, change):
    hub, _, build = population(tmp_path)
    example = build["preparation"]["examples"][0]
    occurrence = {"occurrence_id": "1", "record_id": example["record_id"], "variant_id": example["variant_id"], **deepcopy(change)}
    consumption = {"granularity": "row", "delivered_occurrences": [occurrence], "committed_occurrences": []}
    with pytest.raises(HubError, match="REPORT_SOURCE_EXPOSURE"):
        append_source_exposure(hub, hub.store.put("selection", build), "checkpoint", "run", consumption, tables())


def test_complete_typed_component_task_capture_does_not_emit_obsolete_gap(tmp_path):
    from prelude_hub.reporting import COLUMNS as REPORT_COLUMNS, _data_rows

    hub = Hub(tmp_path)
    path = tmp_path / "typed.json"
    path.write_text(json.dumps([{"id": "typed", "component": "fixture-component", "task": "instruction", "messages": [
        {"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]}]))
    mapping = {"retain": {"component": "component", "task": "task"}, "dimensions": {"component": {"metadata": "component"}, "task": {"metadata": "task"}}}
    built = hub.build(path, "openai", mapping=mapping)
    selection = hub.select(built["canonical"], "judge-a", threshold=1)
    output = {name: [] for name in REPORT_COLUMNS}
    _data_rows(hub, selection, output, set())
    assert {row["dimension"] for row in output["source_dimensions"]} == {"component", "task"}
    assert not any(row["measure"] == "component_task_dimensions" for row in output["availability"])
