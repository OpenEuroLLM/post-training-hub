from copy import deepcopy
import json
import runpy
import sys

import pytest

from prelude_hub.data_capture import (PRODUCER, capture_from_spec, capture_generation, capture_replacement,
                                    main, run_generation_shim, verify_data_capture)
from prelude_hub.errors import HubError
from prelude_hub.execution import LocalBackend
from prelude_hub.identity import canonical_json, digest
from prelude_hub.registration import SCHEMAS
from prelude_hub.reporting_data import COLUMNS, append_capture_evidence
from prelude_hub.service import Hub


@pytest.fixture
def capture(tmp_path):
    hub = Hub(tmp_path)
    rows = [{"id": name, "messages": [{"role": "user", "content": "Prompt " + name}, {"role": "assistant", "content": text}]}
            for name, text in (("keep", "Good answer"), ("replace", "Old answer"), ("remove", "Broken <unused8> answer"))]
    path = tmp_path / "before.json"
    path.write_bytes(canonical_json(rows))
    namespace = "fixture/captured@" + "a" * 40 + "/default/train"
    before = hub.build(path, "openai", namespace=namespace, cleaning={"reject_unused_tokens": True})["canonical"]
    population = hub.store.get(before)["payload"]
    original = population["records"] + [item["record"] for item in population["rejected"]]
    model = hub.register("model", SCHEMAS["model"])
    candidates = [{"id": record["source_locator"]["key"], "record_id": record["record_id"], "prompt_messages": record["messages"][:-1],
                   "tools": record["tools"], "raw_response": canonical_json(record["messages"][-1]).decode(), "status": "generated"} for record in original]
    candidates.append({"id": "failed-attempt", "record_id": None, "prompt_messages": [], "tools": [], "raw_response": None, "status": "failed"})
    spec = {"schema_version": 1, "producer": {**PRODUCER, "weights": model}, "candidates": candidates,
            "scans": [{"id": "screen@1", "passed": ["keep", "replace", "remove"], "rejected": [], "unknown": []},
                      {"id": "review@1", "passed": ["keep"], "rejected": ["remove"], "unknown": ["replace"]}],
            "eligible": ["keep"], "delivered": ["keep", "keep"]}
    after_rows = [rows[0], {"id": "new", "messages": [{"role": "user", "content": "Prompt changed"}, {"role": "assistant", "content": "A longer rewritten answer 🌈"}]}]
    path = tmp_path / "after.json"
    path.write_bytes(canonical_json(after_rows))
    after = hub.build(path, "openai", namespace=namespace)["canonical"]
    old = {record["source_locator"]["key"]: record["record_id"] for record in population["records"]}
    new = {record["source_locator"]["key"]: record["record_id"] for record in hub.store.get(after)["payload"]["records"]}
    edges = [{"operation": "retain", "before": [old["keep"]], "after": [new["keep"]]},
             {"operation": "replace", "before": [old["replace"]], "after": [new["new"]]}]
    return hub, before, after, spec, edges


def test_imported_generation_counts_explicit_denominators_and_no_false_commitment(capture):
    hub, before, _, spec, _ = capture
    artifact = capture_generation(hub, before, spec)
    payload = verify_data_capture(hub, artifact)
    assert payload["counts"] == {"input_candidates": 4, "generated": 3, "failed": 1, "scanned_unique": 3,
                                "eligible_unique": 1, "delivered_occurrences": 2, "delivered_unique": 1}
    assert payload["scope"] == "retained_bounded_candidates" and payload["denominator"] == "candidate_attempts"
    assert payload["scan_counts"][1] == {"id": "review@1", "input_candidates": 3, "passed": 1, "rejected": 1, "unknown": 1}
    assert payload["authored_config"] == spec and "execution" not in payload
    assert capture_from_spec(hub, "generation", {"canonical": before, **spec}) == artifact
    no_scan = {**spec, "scans": [], "eligible": [], "delivered": []}
    assert verify_data_capture(hub, capture_generation(hub, before, no_scan))["counts"]["scanned_unique"] == 0


@pytest.mark.parametrize("path,value", [
    (("schema_version",), True), (("producer", "id"), "unversioned"), (("producer", "prompt_template"), ""),
    (("producer", "weights"), "model:short"), (("candidates",), None), (("candidates", 0, "id"), "replace"),
    (("candidates", 0, "prompt_messages"), {}), (("candidates", 0, "record_id"), "unknown"),
    (("candidates", 0, "raw_response"), '{}'), (("candidates", 0, "prompt_messages"), []),
    (("candidates", 3, "raw_response"), "claimed failed output"), (("candidates",), []),
    (("scans",), None), (("scans", 1, "id"), "screen@1"), (("scans", 0, "passed"), ["keep", "keep"]),
    (("scans", 0, "rejected"), ["keep"]), (("scans", 0, "passed"), ["failed-attempt"]),
    (("eligible",), ["replace"]), (("eligible",), ["remove"]), (("eligible",), ["unknown"]),
    (("delivered",), ["replace"]), (("delivered",), [1]), (("scans",), []),
])
def test_generation_rejects_inconsistent_or_ambiguous_capture(capture, path, value):
    hub, before, _, spec, _ = capture
    target = spec
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(HubError):
        capture_generation(hub, before, spec)


def test_capture_weights_and_cleaning_are_not_inferred(capture):
    hub, before, _, spec, _ = capture
    spec["producer"]["weights"] = before
    with pytest.raises(HubError, match="DATA_CAPTURE"):
        capture_generation(hub, before, spec)
    spec["producer"]["weights"] = hub.register("model", SCHEMAS["model"])
    spec["scans"] = spec["scans"][:1]
    spec["eligible"] = ["remove"]
    with pytest.raises(HubError, match="DATA_CAPTURE"):
        capture_generation(hub, before, spec)


def test_replacement_edges_preserve_actual_tokens_and_gross_changes(capture):
    hub, before, after, _, edges = capture
    artifact = capture_replacement(hub, before, after, edges)
    payload = verify_data_capture(hub, artifact)
    retained, replaced = payload["edges"]
    assert retained["before_input_tokens"] == retained["after_input_tokens"]
    assert retained["gross_removed_input_tokens"] == retained["gross_added_input_tokens"] == 0
    assert replaced["gross_removed_input_tokens"] == replaced["before_input_tokens"] > 0
    assert replaced["gross_added_input_tokens"] == replaced["after_input_tokens"] > replaced["before_input_tokens"]
    assert payload["receipts"]["before"]["input_tokens"] == sum(edge["before_input_tokens"] for edge in payload["edges"])
    spec = {"schema_version": 1, "before": before, "after": after, "edges": edges, "preparation": {}, "recipe": "replacement@1"}
    assert capture_from_spec(hub, "replacement", spec) == artifact
    separate = [edges[0], {"operation": "remove", "before": edges[1]["before"], "after": []},
                {"operation": "add", "before": [], "after": edges[1]["after"]}]
    added = verify_data_capture(hub, capture_replacement(hub, before, after, separate))
    assert added["edges"][1]["after_input_tokens"] == added["edges"][2]["before_input_tokens"] == 0
    for bad in ({**spec, "schema_version": 2}, spec):
        with pytest.raises(HubError, match="DATA_CAPTURE"):
            capture_from_spec(hub, "replacement", bad, shim=True)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "wrong_side", "wrong_operation", "false_retain", "unversioned"])
def test_replacement_rejects_incomplete_or_false_edges(capture, mutation):
    hub, before, after, _, edges = capture
    recipe = "replacement@1"
    if mutation == "missing":
        edges.pop()
    elif mutation == "duplicate":
        edges.append(deepcopy(edges[0]))
    elif mutation == "wrong_side":
        edges[0]["before"] = ["unknown-row"]
    elif mutation == "wrong_operation":
        edges[0]["operation"] = "add"
    elif mutation == "false_retain":
        edges[1]["operation"] = "retain"
    else:
        recipe = "unspecified"
    with pytest.raises(HubError, match="DATA_CAPTURE"):
        capture_replacement(hub, before, after, edges, recipe=recipe)


def test_capture_verification_rederives_generated_and_transformed_evidence(capture):
    hub, before, after, spec, edges = capture
    for kind, artifact in (("data_generation", capture_generation(hub, before, spec)),
                           ("data_transformation", capture_replacement(hub, before, after, edges))):
        payload = hub.store.get(artifact)["payload"]
        if kind == "data_generation":
            payload["counts"]["generated"] += 1
        else:
            payload["edges"][1]["gross_added_input_tokens"] += 1
        with pytest.raises(HubError, match="DATA_CAPTURE"):
            verify_data_capture(hub, hub.store.put(kind, payload))
    with pytest.raises(HubError, match="DATA_CAPTURE_KIND"):
        verify_data_capture(hub, before)
    with pytest.raises(HubError, match="DATA_CAPTURE_KIND"):
        capture_from_spec(hub, "unknown", {})


def test_text_free_report_projection_preserves_bounded_denominators_and_edges(capture):
    hub, before, after, spec, edges = capture
    tables = {name: [] for name in COLUMNS}
    for artifact in (capture_generation(hub, before, spec), capture_replacement(hub, before, after, edges)):
        append_capture_evidence(hub, artifact, tables)
    assert tables["generation_counts"][0]["input_candidates"] == 4
    assert tables["generation_candidates"][-1]["response_digest"] is None
    assert sum(row["delivered_occurrences"] for row in tables["generation_candidates"]) == 2
    assert tables["replacement_edges"][1]["before_rows"] == edges[1]["before"][0]
    assert tables["replacement_edges"][1]["gross_added_input_tokens"] > 0
    assert "Good answer" not in json.dumps(tables) and "Prompt keep" not in json.dumps(tables)


def test_real_cpu_generator_crosses_process_boundary_and_retains_contract(capture):
    hub, before, _, spec, _ = capture
    artifact = capture_from_spec(hub, "generation", {"canonical": before, **spec}, shim=True)
    payload = verify_data_capture(hub, artifact)
    assert payload["execution"]["state"] == "completed" and payload["execution"]["resources"]["gpus"] == 0
    assert payload["execution"]["input_ids"] == [before, spec["producer"]["weights"]]
    result = json.loads(hub.store.read_file(artifact, "result.json"))
    assert result["request_digest"] == digest(spec) and result["candidates"] == spec["candidates"]
    # Independently forged execution/result claims cannot replace retained bytes.
    files = {name: hub.store.read_file(artifact, name) for name in ("request.json", "result.json")}
    changed = deepcopy(payload)
    changed["execution"]["state"] = "failed"
    with pytest.raises(HubError, match="DATA_CAPTURE"):
        verify_data_capture(hub, hub.store.put("data_generation", changed, files=files))
    files["result.json"] = b'{}'
    with pytest.raises(HubError, match="DATA_CAPTURE"):
        verify_data_capture(hub, hub.store.put("data_generation", payload, files=files))


@pytest.mark.parametrize("fault", ["failed", "wrong-output"])
def test_generation_exit_or_output_mismatch_cannot_become_success(capture, monkeypatch, fault):
    hub, before, _, spec, _ = capture
    original = LocalBackend.run

    def broken(self, job):
        if fault == "failed":
            return {"state": "failed"}
        result = original(self, job)
        (job.cwd / "result.json").write_text('{}')
        return result

    monkeypatch.setattr(LocalBackend, "run", broken)
    with pytest.raises(HubError, match="DATA_CAPTURE"):
        run_generation_shim(hub, before, spec)
    assert not hub.store.list("data_generation")


def test_worker_entry_points(tmp_path, monkeypatch):
    request, output = tmp_path / "request.json", tmp_path / "output.json"
    request.write_text('{"candidates":[]}')
    arguments = ["--request", str(request), "--output", str(output)]
    assert main(arguments) == 0
    assert json.loads(output.read_text())["candidates"] == []
    monkeypatch.setattr(sys, "argv", ["data_capture", *arguments])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("prelude_hub.data_capture", run_name="__main__")
    assert stopped.value.code == 0


def test_generation_schema_cli_shows_candidate_failures_and_scan_fields(tmp_path,capsys):
    from prelude_hub.cli import main
    assert main(['inspect','--schema','generation','--workspace',str(tmp_path),'--json'])==0
    example=json.loads(capsys.readouterr().out)['result']
    assert example['canonical']=='sha256:<canonical-artifact-id>'
    assert example['producer']['weights']=='sha256:<model-or-checkpoint-artifact-id>'
    generated,failed=example['candidates']
    assert set(generated)==set(failed)=={'id','record_id','prompt_messages','tools','raw_response','status'}
    assert generated['status']=='generated' and generated['prompt_messages']
    assert json.loads(generated['raw_response'])['role']=='assistant'
    assert failed['status']=='failed' and failed['record_id'] is None and failed['raw_response'] is None
    assert example['scans']==[{'id':'quality-screen@1','passed':[generated['id']],'rejected':[],'unknown':[]}]
    assert example['eligible']==example['delivered']==[generated['id']]
    assert PRODUCER['weights']=='sha256:'+'0'*64  # Inspecting examples cannot alter adapter defaults.
