"""Protocol source pins and demonstration order survive producer/reviewer handoff."""
from copy import deepcopy
import json
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub.evaluation import CommandEvaluationAdapter, _seal, compare_bundles, make_protocol, replay, shim_bundle, validate_bundle, validate_protocol
from prelude_hub.evaluation_provenance import COLUMNS, append_population, fixture_population, reference_protocol, rendered_input, validate_population
from prelude_hub.identity import digest
from prelude_hub.registration import registered_payload


def bundle(protocol):
    return shim_bundle({"lock_id": "lock", "checkpoint_id": "checkpoint", "data_build": "data", "protocol": protocol})


def test_v2_keeps_bounded_sources_and_exact_ordered_fewshot_content():
    protocol = reference_protocol({"fewshot": 2})
    validate_protocol(protocol)
    evidence = bundle(protocol)
    assert validate_bundle(evidence)["eligible"]
    source = protocol["population_provenance"]["sources"][0]
    assert source["simulation"] and source["revision"] == source["content_digest"]
    row = protocol["population_provenance"]["items"][0]
    text = evidence["attempts"][0]["rendered_input"]
    assert text.index(row["fewshot"][0]["prompt"]) < text.index(row["fewshot"][1]["prompt"]) < text.index(protocol["items"][0]["prompt"])
    changed = deepcopy(protocol)
    changed["population_provenance"]["items"][0]["fewshot"].reverse()
    validate_protocol(changed)  # same population bytes, different frozen order
    assert rendered_input(changed["items"][0], changed) != text
    with pytest.raises(HubError):
        compare_bundles(evidence, bundle(changed))
    pinned = deepcopy(protocol)
    pinned["population_provenance"]["sources"][0]["revision"] = "a" * 40
    with pytest.raises(HubError):
        compare_bundles(evidence, bundle(pinned))


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(extra=1), lambda v: v.update(schema_version=True),
    lambda v: v.update(sources=[]), lambda v: v.update(sources=None),
    lambda v: v["sources"].append(deepcopy(v["sources"][0])),
    lambda v: v["sources"][0].update(repository=""),
    lambda v: v["sources"][0].update(revision="main"),
    lambda v: v["sources"][0].update(revision=1),
    lambda v: v["sources"][0].update(simulation="true"),
    lambda v: v["sources"][0].update(content_digest="a" * 64),
    lambda v: v["sources"][0].update(content_digest="sha256:" + "f" * 64),
    lambda v: v.update(items=None), lambda v: v["items"].pop(),
    lambda v: v["items"].append(deepcopy(v["items"][0])),
    lambda v: v["items"][0].update(item_id="other"),
    lambda v: v["items"][0].update(prompt_hash=digest("wrong")),
    lambda v: v["items"][0].update(expected_hash=digest("wrong")),
    lambda v: v["items"][0].update(source="absent"),
    lambda v: v["items"][0].update(row_id=""),
    lambda v: v["items"][0].update(fewshot=None),
    lambda v: v["items"][0]["fewshot"].pop(),
    lambda v: v["items"][0]["fewshot"][1].update(v["items"][0]["fewshot"][0]),
    lambda v: v["items"][0]["fewshot"][0].update(prompt=""),
    lambda v: v["items"][1].update(row_id=v["items"][0]["row_id"]),
])
def test_malformed_missing_cross_population_and_stale_source_facts_fail(mutation):
    protocol = reference_protocol({"fewshot": 2})
    mutation(protocol["population_provenance"])
    with pytest.raises(HubError, match="eval_population_provenance"):
        validate_protocol(protocol)


def test_unused_source_and_target_leak_in_demonstration_are_rejected():
    protocol = reference_protocol({"fewshot": 1})
    provenance = protocol["population_provenance"]
    unused = {**provenance["sources"][0], "id": "unused"}
    provenance["sources"].append(unused)
    with pytest.raises(HubError, match="unused sources"):
        validate_protocol(protocol)
    provenance["sources"].pop()
    row = provenance["items"][0]
    item = protocol["items"][0]
    row["fewshot"] = [{"source": row["source"], "row_id": row["row_id"], "prompt": item["prompt"], "expected": item["expected"]}]
    with pytest.raises(HubError, match="evaluated target"):
        validate_protocol(protocol)


def test_synthetic_sources_cannot_be_relabeled_as_real_evaluation():
    evidence = bundle(reference_protocol())
    evidence["simulation"] = evidence["effective"]["simulation"] = False
    with pytest.raises(HubError, match="eval_simulation"):
        validate_bundle(_seal(evidence))


def test_source_fact_tables_are_text_free_and_old_protocol_is_explicitly_unavailable():
    protocol = reference_protocol({"fewshot": 2})
    tables = {name: [] for name in (*COLUMNS, "availability")}
    append_population("evaluation", bundle(protocol), tables)
    assert len(tables["evaluation_sources"]) == 1 and len(tables["evaluation_population"]) == 4
    assert [row["position"] for row in tables["evaluation_fewshot"]] == [0, 1] * 4
    assert tables["availability"] == []
    encoded = json.dumps(tables)
    assert "Synthetic demonstration" not in encoded and "Say a greeting" not in encoded
    append_population("old", bundle(make_protocol()), tables)
    assert tables["availability"][0]["status"] == "unavailable"
    assert rendered_input(protocol["items"][0], make_protocol()) == protocol["items"][0]["prompt"]


def test_report_suite_registration_is_explicit_and_other_defaults_stay_v1():
    authored = {"schema_version": 1, "name": "report suite", "preset": "reference-report-v2", "overrides": {"fewshot": 1}}
    value = registered_payload("suite", authored)
    assert value["protocol"]["schema_version"] == 2
    assert value["authored_config"] == authored
    assert make_protocol()["schema_version"] == 1
    with pytest.raises(HubError, match="owns its provenance"):
        reference_protocol({"population_provenance": {}})
    with pytest.raises(HubError, match="eval_version"):
        make_protocol({"population_provenance": fixture_population(make_protocol())})


def test_external_pins_accept_shared_shots_and_validate_bounded_content():
    protocol = reference_protocol({"fewshot": 1})
    provenance = protocol["population_provenance"]
    for source in provenance["sources"]:
        source.update(revision="b" * 40, simulation=False)
    shared = deepcopy(provenance["items"][0]["fewshot"][0])
    for row in provenance["items"]:
        row["fewshot"] = [deepcopy(shared)]
    records = [{"row_id": item["id"], "prompt": item["prompt"], "expected": item["expected"]} for item in protocol["items"]]
    records.append({key: shared[key] for key in ("row_id", "prompt", "expected")})
    provenance["sources"][0]["content_digest"] = digest(sorted(records, key=lambda row: row["row_id"]))
    assert validate_population(provenance, protocol) == provenance


def _repin_retained_sources(protocol):
    provenance = protocol["population_provenance"]
    records = {source["id"]: {} for source in provenance["sources"]}
    items = {item["id"]: item for item in protocol["items"]}
    for row in provenance["items"]:
        item = items[row["item_id"]]
        records[row["source"]][row["row_id"]] = {
            "row_id": row["row_id"], "prompt": item["prompt"], "expected": item["expected"]}
        for shot in row["fewshot"]:
            records[shot["source"]][shot["row_id"]] = {
                key: shot[key] for key in ("row_id", "prompt", "expected")}
    for source in provenance["sources"]:
        rows = records[source["id"]]
        source["content_digest"] = source["revision"] = digest([rows[key] for key in sorted(rows)])


@pytest.mark.parametrize("other_source", [False, True])
def test_target_answer_cannot_be_a_shot_under_another_retained_identity(other_source):
    protocol = reference_protocol({"fewshot": 1})
    provenance = protocol["population_provenance"]
    target, row = protocol["items"][0], provenance["items"][0]
    source = row["source"]
    if other_source:
        source = "mirrored-source"
        provenance["sources"].append({**provenance["sources"][0], "id": source})
    row["fewshot"] = [{"source": source, "row_id": "renamed-target",
                       "prompt": target["prompt"], "expected": target["expected"]}]
    _repin_retained_sources(protocol)
    with pytest.raises(HubError, match="evaluated target"):
        validate_protocol(protocol)


def _runtime_adapter(tmp_path, mode):
    path = tmp_path / "evaluation-worker.py"
    path.write_text('''import argparse
from copy import deepcopy
import json
from pathlib import Path
from prelude_hub.context_evidence import reference_capture as capture_context
from prelude_hub.evaluation import _seal, _trace_hashes, shim_bundle
from prelude_hub.evaluation_provenance import rendered_input
from prelude_hub.identity import canonical_json
from prelude_hub.producer_evidence import reference_capture as capture_metrics

p = argparse.ArgumentParser()
p.add_argument("mode")
p.add_argument("--request", type=Path)
p.add_argument("--output", type=Path)
a = p.parse_args()
request = json.loads(a.request.read_text())
result = shim_bundle(request)
protocol = result["effective"]["protocol"]
items = {item["id"]: item for item in protocol["items"]}
for attempt in result["attempts"]:
    item = items[attempt["item_id"]]
    if a.mode == "strip":
        attempt["rendered_input"] = item["prompt"]
    elif a.mode in {"reorder", "substitute"}:
        changed = deepcopy(protocol)
        row = next(row for row in changed["population_provenance"]["items"] if row["item_id"] == item["id"])
        if a.mode == "reorder":
            row["fewshot"].reverse()
        else:
            row["fewshot"][0]["expected"] = "Substituted demonstration answer."
        attempt["rendered_input"] = rendered_input(item, changed)
    elif a.mode == "legacy-wrapper":
        attempt["rendered_input"] = "Legacy input wrapper\\n" + item["prompt"]
        count = len(attempt["rendered_input"].split())
        attempt["token_counts"].update(input=count, input_untruncated=count)
    _trace_hashes(attempt, protocol)
if protocol["schema_version"] == 2:
    result["context_evidence"] = capture_context(result)
result["metric_evidence"] = capture_metrics(result)
a.output.write_bytes(canonical_json(_seal(result)))
''')
    return CommandEvaluationAdapter((sys.executable, str(path), mode), simulation=True)


@pytest.mark.parametrize("mode", ["strip", "reorder", "substitute"])
def test_runtime_fewshot_drift_fails_even_with_recaptured_context_and_resealed_bundle(tmp_path, mode):
    from prelude_hub.context_evidence import validate_capture as validate_context
    from prelude_hub.producer_evidence import validate_capture as validate_metrics

    protocol = reference_protocol({"fewshot": 2})
    adapter = _runtime_adapter(tmp_path, mode)
    with pytest.raises(HubError, match="eval_rendered_input"):
        adapter.run({"lock_id": "lock", "data_build": "data"}, {"checkpoint_id": "checkpoint"},
                    tmp_path / "attempts", protocol=protocol)
    retained = json.loads(next((tmp_path / "attempts").glob("eval-*/result.json")).read_text())
    execution = json.loads(next((tmp_path / "attempts").glob("eval-*/execution.json")).read_text())
    assert execution["state"] == "completed"
    assert retained["bundle_id"] == _seal(retained)["bundle_id"]
    assert retained["submitted"]["protocol"] == retained["effective"]["protocol"] == protocol
    validate_protocol(protocol)
    validate_context(retained["context_evidence"], retained)
    validate_metrics(retained["metric_evidence"], retained)
    for attempt, item in zip(retained["attempts"], protocol["items"]):
        assert attempt["input_hash"] == digest(attempt["rendered_input"])
        assert attempt["rendered_input"] != rendered_input(item, protocol)
    with pytest.raises(HubError, match="eval_rendered_input"):
        replay(retained, "numeric", changes={"scorer": "corrected-scorer"})


@pytest.mark.parametrize("legacy", [False, True])
def test_runtime_matching_v2_input_and_original_v1_rendering_semantics_pass(tmp_path, legacy):
    protocol = make_protocol({"fewshot": 2}) if legacy else reference_protocol({"fewshot": 2})
    adapter = _runtime_adapter(tmp_path, "legacy-wrapper" if legacy else "unchanged")
    evidence = adapter.run({"lock_id": "lock", "data_build": "data"}, {"checkpoint_id": "checkpoint"},
                           tmp_path / "attempts", protocol=protocol)
    assert validate_bundle(evidence)["eligible"]
    for attempt, item in zip(evidence["attempts"], protocol["items"]):
        if legacy:
            assert attempt["rendered_input"] == "Legacy input wrapper\n" + item["prompt"]
        else:
            assert attempt["rendered_input"] == rendered_input(item, protocol)
    repaired = replay(evidence, "numeric", changes={"scorer": "corrected-scorer"})
    assert validate_bundle(repaired)["eligible"]
    assert [a["rendered_input"] for a in repaired["attempts"]] == [a["rendered_input"] for a in evidence["attempts"]]


def test_report_protocol_reproduces_from_private_packet_and_exact_snapshot(tmp_path):
    from prelude_hub.cli import dispatch, parser
    from prelude_hub.config import load_config
    from prelude_hub.reporting import generate_report, verify_report
    from prelude_hub.review import import_review, prepare_review
    from prelude_hub.service import Hub, initialize

    info = initialize(tmp_path / "author")
    hub = Hub(info["workspace"])
    suite = hub.register("suite", {"schema_version": 1, "name": "report-fixture",
        "preset": "reference-report-v2", "overrides": {"fewshot": 2}})
    spec = load_config(info["experiment"])
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        spec[arm]["eval_suite"] = suite
        spec[arm]["data_build"] = hub.select(info["canonical"], judge, suite=suite)
    frozen = hub.freeze(spec)
    runs = [hub.run(frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))["comparison"]
    prepare_review(hub, comparison, tmp_path / "packet")
    reviewer = Hub(tmp_path / "reader")
    import_review(reviewer, tmp_path / "packet")
    first = generate_report(hub, comparison, tmp_path / "report-a", packet=tmp_path / "packet")
    second = generate_report(reviewer, comparison, tmp_path / "report-b", packet=tmp_path / "packet")
    assert first["report_id"] == second["report_id"]
    for name in first["files"]:
        assert (tmp_path / "report-a" / name).read_bytes() == (tmp_path / "report-b" / name).read_bytes()
    report = json.loads((tmp_path / "report-a/report.json").read_text())
    assert report["schema_version"] == 3
    assert len(report["tables"]["evaluation_population"]) == 8
    assert len(report["tables"]["evaluation_fewshot"]) == 16
    assert len(report["tables"]["context_diagnostics"]) == 8
    assert all(row["tokenizer_kind"] == "reference-cpu-byte-bpe" and row["actual_input_tokens"] > 0
               for row in report["tables"]["context_diagnostics"])
    encoded = json.dumps(report)
    assert "Synthetic demonstration" not in encoded and "Say a greeting" not in encoded
    assert "input_ids" not in encoded and "generation_ids" not in encoded
    assert all(row["telemetry_version"] == 2 for row in report["tables"]["training_curve"])
    assert verify_report(tmp_path / "report-a")["verified"]
    args = parser().parse_args(["report", "--snapshot", str(tmp_path / "report-a"), "--packet", str(tmp_path / "packet"), "--output", str(tmp_path / "snapshot")])
    repeated = dispatch(args, reviewer)
    assert repeated["report_id"] == first["report_id"]
