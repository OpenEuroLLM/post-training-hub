from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from prelude_hub.data import annotate, canonicalize, select
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.judging import BUILTINS, judge_annotations, judge_descriptor, parse_verdict, repair_judgment, shim_producer
from prelude_hub.store import ArtifactStore


def population(store, suffix=""):
    records = canonicalize([{"id": "1" + suffix, "messages": [
        {"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]}])
    return records, store.put("canonical", {"records": records})


def recipe(**changes):
    return {**deepcopy(BUILTINS["judge-a"]), "id": "curation@2", "rubric": "Prefer complete answers.", **changes}


def test_reselection_reuses_raw_observations_and_rebuild_is_identical(tmp_path):
    store = ArtifactStore(tmp_path)
    records, build = population(store)
    calls = []

    def producer(record, judge):
        calls.append((record, judge))
        return shim_producer(record, judge)

    first = judge_annotations(store, records, build_id=build, judge=recipe(), producer=producer)
    second = judge_annotations(store, records, build_id=build, judge=recipe(), producer=producer)
    assert first["calls"] == 1 and second["calls"] == 0 and second["reused"] == 1
    assert first["annotation"] == second["annotation"] and len(calls) == 1
    assert select(records, [first["sidecar"]], build_id=build, policy={"min_score": 1})["records"] == records
    assert not select(records, [second["sidecar"]], build_id=build, policy={"min_score": 6})["records"]
    raw = store.get(store.get(first["annotation"])["payload"]["observations"][0])["payload"]
    assert raw["invocation"]["calls"] == 1
    assert raw["request"]["judge"]["rubric"] == recipe()["rubric"]
    # Row ID and cleaning build change; the exact canonical judge view does not.
    others, other_build = population(store, "new-source")
    reused = judge_annotations(store, others, build_id=other_build, judge=recipe(), producer=producer)
    assert reused["calls"] == 0 and reused["sidecar"]["rows"][0]["record_id"] == others[0]["record_id"]
    changed = judge_annotations(store, records, build_id=build, judge=recipe(prompt="A revised prompt."), producer=producer)
    assert changed["calls"] == 1 and changed["annotation"] != first["annotation"]


def test_raw_parser_failure_is_repaired_without_inference(tmp_path):
    store = ArtifactStore(tmp_path)
    records, build = population(store)
    descriptor = recipe(response_format="fenced_json")
    failed = judge_annotations(store, records, build_id=build, judge=descriptor)
    assert failed["sidecar"]["rows"][0]["status"] == "error"
    with pytest.raises(HubError, match="selection.unknown"):
        select(records, [failed["sidecar"]], build_id=build, policy={"min_score": 1})
    repaired = repair_judgment(store, failed["annotation"], "fenced-json-score@1")
    assert repaired["calls"] == 0 and repaired["sidecar"]["rows"][0]["status"] == "ok"
    payload = store.get(repaired["annotation"])["payload"]
    assert payload["parent_annotation"] == failed["annotation"]
    assert len(store.list("judge_observation")) == 1
    implicit = judge_annotations(store, records, build_id=build, judge={**descriptor, "parser": "fenced-json-score@1"})
    assert implicit["calls"] == 0 and implicit["sidecar"] == repaired["sidecar"]
    with pytest.raises(HubError, match="JUDGE_REPAIR"):
        repair_judgment(store, build, "json-score@1")


def test_builtin_scores_and_concurrent_reuse(tmp_path):
    store = ArtifactStore(tmp_path)
    records, build = population(store)
    for judge in ("judge-a", "judge-b"):
        old = annotate(records, build_id=build, kind=judge)["rows"][0]["score"]
        result = judge_annotations(store, records, build_id=build, judge=judge)
        assert result["sidecar"]["rows"][0]["score"] == old
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(judge_annotations, store, records, build_id=build, judge=recipe()) for _ in range(2)]
        results = [future.result() for future in futures]
    assert sorted(result["calls"] for result in results) == [0, 1]
    assert results[0]["annotation"] == results[1]["annotation"]


@pytest.mark.parametrize("raw", ['{"score":true}', '{"score":7}', '{"score":2,"reason":4}', '{"score":2,"extra":1}', '[]', '{"score":NaN}', '{"score":2,"score":3}', '{"score":1e999}', 'oops'])
def test_parser_rejects_malformed_raw(raw):
    assert parse_verdict(raw, "json-score@1")["status"] == "error"


def test_parser_accepts_plain_and_fenced_and_rejects_unknown():
    assert parse_verdict('{"score":2}', "fenced-json-score@1") == {"status": "ok", "score": 2.0}
    with pytest.raises(HubError, match="JUDGE_PARSER"):
        parse_verdict("{}", "magic")


@pytest.mark.parametrize("judge", ["no", [], recipe(schema_version=True), recipe(id="unversioned"), recipe(model=""), recipe(prompt=3), recipe(adapter="live@1"), recipe(response_format="xml"), recipe(parser="magic"), recipe(parser=[])])
def test_bad_judge_descriptor(judge):
    with pytest.raises(HubError):
        judge_descriptor(judge)


def test_default_descriptor_fields_and_producer_boundary(tmp_path):
    descriptor = recipe()
    del descriptor["parser"]
    del descriptor["response_format"]
    assert judge_descriptor(descriptor) == recipe()
    store = ArtifactStore(tmp_path)
    records, build = population(store)
    with pytest.raises(HubError, match="JUDGE_PRODUCER"):
        judge_annotations(store, records, build_id=build, judge=descriptor, producer=lambda *_: {})
    empty_build = store.put("canonical", {"records": []})
    empty = judge_annotations(store, [], build_id=empty_build, judge=descriptor)
    assert empty["calls"] == 0 and empty["reused"] == 0


def test_forged_or_ambiguous_raw_cannot_enter_selection(tmp_path):
    store = ArtifactStore(tmp_path)
    records, build = population(store)
    result = judge_annotations(store, records, build_id=build, judge=recipe())
    annotation = store.get(result["annotation"])["payload"]
    raw_id = annotation["observations"][0]
    raw = store.get(raw_id)["payload"]
    bad = deepcopy(raw)
    bad["raw_verdict"] = "tampered alternate result"
    store.put("judge_observation", bad)
    with pytest.raises(HubError, match="JUDGE_OBSERVATION"):
        judge_annotations(store, records, build_id=build, judge=recipe())
    # A repair checks the retained invocation rather than trusting an arbitrary artifact pin.
    bad["request_id"] = digest("wrong request")
    annotation["observations"] = [store.put("judge_observation", bad)]
    broken = store.put("annotation", annotation)
    with pytest.raises(HubError, match="JUDGE_OBSERVATION"):
        repair_judgment(store, broken, "json-score@1")


def test_duplicate_views_share_one_call(tmp_path):
    store = ArtifactStore(tmp_path)
    records, _ = population(store)
    second = deepcopy(records[0])
    second["record_id"] = digest("second")
    records.append(second)
    build = store.put("canonical", {"records": records})
    result = judge_annotations(store, records, build_id=build, judge=recipe())
    assert result["calls"] == result["reused"] == 1
    assert json.loads(result["sidecar"]["rows"][0]["raw_verdict"])["score"] >= 1


def test_judge_input_must_match_actual_canonical_artifact(tmp_path):
    store = ArtifactStore(tmp_path)
    records, build = population(store)
    with pytest.raises(HubError, match="JUDGE_POPULATION"):
        judge_annotations(store, [], build_id=build, judge="judge-a")
    other = store.put("source", {"records": records})
    with pytest.raises(HubError, match="JUDGE_POPULATION"):
        judge_annotations(store, records, build_id=other, judge="judge-a")


def test_cache_scans_once_per_population_and_recovers_interrupted_index(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path)
    records = canonicalize([{"id": str(index), "messages": [{"role": "assistant", "content": "Answer " + str(index)}]} for index in range(20)])
    build = store.put("canonical", {"records": records})
    original_list = store.list
    calls = []

    def counted(kind=None):
        calls.append(kind)
        return original_list(kind)

    monkeypatch.setattr(store, "list", counted)
    result = judge_annotations(store, records, build_id=build, judge="judge-a")
    assert result["calls"] == 20 and calls == ["judge_observation"]
    second = judge_annotations(store, records, build_id=build, judge="judge-a")
    assert second["calls"] == 0 and len(calls) == 2
    # Emulate a concurrent publication after initial indexing and before lock acquisition.
    for path in (store.root / "judge-requests").glob("*.json"):
        path.unlink()
    count = 0

    def stale_first(kind=None):
        nonlocal count
        count += 1
        return [] if count == 1 else original_list(kind)

    monkeypatch.setattr(store, "list", stale_first)
    assert judge_annotations(store, records, build_id=build, judge="judge-a")["calls"] == 0
    assert count == 21  # exceptional recovery only; ordinary lookup stayed one scan


def test_malformed_cache_index_is_never_authoritative_evidence(tmp_path):
    store = ArtifactStore(tmp_path)
    records, build = population(store)
    judge_annotations(store, records, build_id=build, judge="judge-a")
    pointer = next((store.root / "judge-requests").glob("*.json"))
    pointer.write_text('[]')
    with pytest.raises(HubError, match="JUDGE_OBSERVATION"):
        judge_annotations(store, records, build_id=build, judge="judge-a")
