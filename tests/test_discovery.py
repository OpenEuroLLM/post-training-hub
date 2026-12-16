from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from prelude_hub.discovery import inspect_summary, list_scopes, status
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.service import Hub


def entry(kind, payload):
    return {"id": digest({"kind": kind, "payload": payload}), "kind": kind, "payload": payload}


def fake_hub(items, pointers=None):
    pointers = {scope: {"previous": None, **value} for scope, value in (pointers or {}).items()}
    return SimpleNamespace(workspace=Path("/nonexistent-discovery-test-workspace"),
                           store=SimpleNamespace(list=lambda: items, recommendation=lambda scope: pointers.get(scope)))


def test_status_pages_200_attempts_across_two_users_and_releases(tmp_path, record_property):
    hub = Hub(tmp_path)
    expected = []
    for release in ("v1", "v2"):
        for user in ("alice", "bob"):
            lock = hub.store.put("lock", {"model_home": "prelude/" + release,
                "experiment_id": user + "-pilot", "arm": "baseline", "simulation": True})
            for index in range(50):
                stamp = (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=index)).isoformat()
                request = hub.store.put("run_request", {"lock": lock, "request_id": user + release + str(index), "created_at": stamp})
                state = "failed" if index in {0, 7} else "incomplete" if index == 8 else "succeeded"
                run = hub.store.put("run", {"request": request, "lock": lock, "state": state,
                    "training": {"execution": {"started_at": stamp, "finished_at": stamp}}, "simulation": True})
                if release == "v2" and user == "alice":
                    expected.append((stamp, run))
            hub.store.put("run_request", {"lock": lock, "request_id": user + release + "unresolved", "created_at": "2026-03-01T00:00:00+00:00"})
    result = status(hub, release="prelude/v2", experiment="alice-pilot", limit=5)
    assert result["page"] == {"offset": 0, "limit": 5, "total": 51, "next_offset": 5}
    assert result["items"][0]["state"] == "unresolved"
    assert [item["id"] for item in result["runs"]] == [ref for _, ref in sorted(expected, reverse=True)[:4]]
    assert result["summary"] == {"failed": 2, "incomplete": 1, "succeeded": 47, "unknown": 0, "unresolved": 1, "total": 51, "timestamps_unavailable": 0}
    assert result["attention"]["failed"] == {"total": 2, "outside_page": 2}
    assert result["attention"]["unresolved"] == {"total": 1, "outside_page": 0}
    second = status(hub, release="prelude/v2", experiment="alice-pilot", limit=5, offset=5)
    assert not set(item["id"] for item in result["items"]) & set(item["id"] for item in second["items"])
    all_seen = []
    offset = 0
    while offset is not None:
        page = status(hub, release="prelude/v2", experiment="alice-pilot", limit=17, offset=offset)
        all_seen.extend(item["id"] for item in page["items"])
        offset = page["page"]["next_offset"]
    assert len(all_seen) == len(set(all_seen)) == 51
    failures = status(hub, release="prelude/v2", experiment="alice-pilot", outcome="failed")
    assert len(failures["runs"]) == 2
    assert failures["attention"]["unresolved"]["outside_page"] == 1
    unknown = status(hub, outcome="unresolved", limit=2)
    assert len(unknown["unresolved_requests"]) == 2 and unknown["page"]["total"] == 4
    assert status(hub, offset=999)["items"] == []
    record_property("scan_artifacts", result["scan"]["artifacts"])
    record_property("scan_seconds", result["scan"]["seconds"])
    assert result["scan"]["artifacts"] == 408
    # A generous local-CPU regression budget, not a two-year scale claim.
    record_property("scan_budget_seconds", 2.0)
    assert 0 <= result["scan"]["seconds"] < 2.0


def test_undated_corrupt_missing_locks_and_unknown_states_remain_explicit():
    lock = entry("lock", {"model_home": "prelude/v1", "experiment_id": "one", "arm": "treatment"})
    known = entry("run", {"lock": lock["id"], "state": "succeeded", "execution": {"finished_at": "bad", "started_at": "2026-01-01T00:00:00Z"}})
    undated = entry("run", {"lock": "missing", "state": "future", "created_at": "2026-01-01T00:00:00"})
    default = entry("run", {"lock": lock["id"], "created_at": 100, "execution": [], "training": "malformed"})
    corrupt = entry("corrupt", {"error": "unreadable bytes"})
    result = status(fake_hub([lock, undated, corrupt, default, known]))
    assert result["items"][0]["id"] == known["id"]
    assert result["summary"]["unknown"] == 2 and result["summary"]["timestamps_unavailable"] == 2
    assert result["corrupt_artifacts"] == [corrupt["id"]]
    assert next(item for item in result["items"] if item["id"] == undated["id"])["model_home"] is None
    assert result["attention"]["unscoped"]["total"] == 1
    assert result["attention"]["unscoped"]["outside_page"] == 0
    for options in ({"release": "prelude/v1"}, {"experiment": "one"}, {"outcome": "succeeded"}, {"limit": 1}):
        filtered = status(fake_hub([lock, undated, default, known]), **options)
        assert filtered["attention"]["unscoped"]["total"] == filtered["attention"]["unscoped"]["outside_page"] == 1
    assert status(fake_hub([lock, known]), release="prelude/no-such-release")["page"]["total"] == 0
    assert status(fake_hub([]))["page"]["next_offset"] is None


def test_failed_worker_uses_its_retained_request_time_when_no_execution_started():
    request = entry("run_request", {"created_at": "2026-12-01T00:00:00Z"})
    failed = entry("run", {"request": request["id"], "state": "failed", "error": {"code": "execution_start"}})
    old = entry("run", {"state": "succeeded", "execution": {"finished_at": "2026-01-01T00:00:00Z"}})
    result = status(fake_hub([request, failed, old]), limit=1)
    assert result["runs"][0]["id"] == failed["id"]
    assert result["runs"][0]["timestamp"] == request["payload"]["created_at"]
    assert result["summary"]["unresolved"] == 0
    assert result["attention"]["failed"] == {"total": 1, "outside_page": 0}


def test_status_tracks_real_evaluations_merges_failures_and_unresolved_requests(tmp_path, monkeypatch, capsys):
    import json
    import shutil
    import sys
    from dataclasses import replace
    from prelude_hub.cli import main
    from prelude_hub.execution import LocalBackend, Site
    from prelude_hub.merging import merge_checkpoints

    corpus = Path(__file__).parent / "fixtures/compatibility/v1-7fc6822"
    shutil.copytree(corpus / "store", tmp_path / ".hub")
    hub = Hub(tmp_path)
    meta = json.loads((corpus / "fixture.json").read_bytes())
    parents = [run["checkpoint"] for run in meta["runs"].values()]
    lock = hub.store.get(meta["locks"]["baseline"])["payload"]
    suite = lock["eval_suite"]
    native = hub.evaluate(parents[0], suite)
    merged = merge_checkpoints(hub, parents)
    site = Site("second-site", hub.store.root / "second-site", hub.store.root, scheduler="slurm-shim")
    nested = merge_checkpoints(hub, [merged["checkpoint"], parents[0]], site=site)
    observed = hub.evaluate(nested["checkpoint"], suite)
    base = hub.evaluate(lock["base_model"], suite)

    evaluate = hub.evaluator.run
    with monkeypatch.context() as patch:
        patch.setattr(hub.evaluator, "run", lambda *args, **kwargs: evaluate(*args, **kwargs, fault="exit"))
        with pytest.raises(HubError, match="eval_execution"):
            hub.evaluate(parents[0], suite)
    failed_eval = next(item for item in hub.store.list("evaluation_run") if item["payload"]["state"] == "failed")
    execute = LocalBackend.run
    with monkeypatch.context() as patch:
        # Actually execute a failing subprocess at the same execution boundary.
        patch.setattr(LocalBackend, "run", lambda self, job: execute(self, replace(job, argv=(sys.executable, "-c", "raise SystemExit(7)"))))
        with pytest.raises(HubError, match="ADAPTER_EXECUTION"):
            merge_checkpoints(hub, parents)
    failed_merge = next(item for item in hub.store.list("merge_run") if item["payload"]["state"] == "failed")

    waiting = []
    for terminal in (failed_eval, failed_merge):
        request = hub.store.get(terminal["payload"]["request"])
        waiting.append(hub.store.put(request["kind"], {**request["payload"], "request_id": "unresolved"}))
    result = status(hub)
    rows = {row["id"]: row for row in result["items"]}
    assert result["summary"] == {"succeeded": 7, "failed": 2, "incomplete": 0, "unknown": 0,
                                 "unresolved": 2, "total": 11, "timestamps_unavailable": 2}
    assert len(result["runs"]) == 9 and set(result["unresolved_requests"]) == set(waiting)
    assert rows[native["evaluation_run"]]["lock"] == meta["locks"]["baseline"]
    assert rows[native["evaluation_run"]]["arm"] == "baseline"
    for ref in (merged["merge_run"], nested["merge_run"], observed["evaluation_run"], failed_merge["id"], *waiting):
        assert rows[ref]["model_home"] == lock["model_home"]
        assert rows[ref]["experiment_id"] == lock["experiment_id"]
    for ref in (merged["merge_run"], nested["merge_run"], observed["evaluation_run"]):
        assert rows[ref]["lock"] is None and rows[ref]["arm"] is None
    assert rows[base["evaluation_run"]]["model_home"] is None
    assert rows[failed_eval["id"]]["timestamp"] is None
    assert rows[failed_merge["id"]]["timestamp"] == failed_merge["payload"]["execution"]["finished_at"]
    assert rows[native["evaluation_run"]]["timestamp"] == hub.store.get(native["evaluation"])["payload"]["bundle"]["execution"]["finished_at"]
    assert rows[nested["merge_run"]]["timestamp"] == hub.store.get(nested["checkpoint"])["payload"]["merge_execution"]["finished_at"]
    filtered = status(hub, release=lock["model_home"], experiment=lock["experiment_id"], outcome="succeeded", limit=1)
    assert filtered["summary"]["total"] == 10 and filtered["page"]["total"] == 6
    assert filtered["attention"]["failed"] == {"total": 2, "outside_page": 2}
    assert filtered["attention"]["unresolved"] == {"total": 2, "outside_page": 2}
    assert filtered["attention"]["unscoped"] == {"total": 1, "outside_page": 1,
        "scope": "all retained attempts; remove release/experiment filters to inspect"}
    assert main(["status", "--workspace", str(tmp_path)]) == 0
    human = capsys.readouterr().out
    for kind, reference in (("eval-run", native["evaluation_run"]), ("eval-run", failed_eval["id"]),
                            ("merge-run", merged["merge_run"]), ("merge-run", failed_merge["id"])):
        alias = kind + ":" + reference[7:19]
        assert alias in human
        assert main(["inspect", alias, "--workspace", str(tmp_path), "--json"]) == 0
        inspected = json.loads(capsys.readouterr().out)["result"]
        assert inspected["id"] == reference and inspected["labels"]["state"] == rows[reference]["state"]
    for kind, reference in zip(("eval-request", "merge-request"), waiting, strict=True):
        alias = kind + ":" + reference[7:19]
        assert alias in human
        assert main(["inspect", alias, "--workspace", str(tmp_path), "--json"]) == 0
        inspected = json.loads(capsys.readouterr().out)["result"]
        assert inspected["id"] == reference and inspected["labels"]


def test_request_resolution_and_time_fallback_require_the_matching_terminal_kind():
    kinds = ("run", "evaluation_run", "merge_run")
    requests = [entry(kind, {"created_at": f"2026-01-0{i + 1}T00:00:00Z"})
                for i, kind in enumerate(("run_request", "evaluation_request", "merge_request"))]
    wrong = [entry(kind, {"state": "failed", "request": requests[(i + 1) % 3]["id"]}) for i, kind in enumerate(kinds)]
    hub = fake_hub([*requests, *wrong])
    result = status(hub)
    assert result["summary"]["unresolved"] == result["summary"]["failed"] == 3
    assert set(result["unresolved_requests"]) == {request["id"] for request in requests}
    assert all(row["timestamp"] is None for row in result["runs"])
    correct = [entry(kind, {"state": "failed", "request": request["id"]}) for kind, request in zip(kinds, requests, strict=True)]
    result = status(fake_hub([*requests, *wrong, *correct]))
    assert result["summary"]["unresolved"] == 0
    assert [row["timestamp"] for row in result["runs"][:3]] == [request["payload"]["created_at"] for request in reversed(requests)]


@pytest.mark.parametrize("other_scope", [{"model_home": "prelude/v2", "experiment_id": "pilot"},
                                         {"model_home": "prelude/v1", "experiment_id": "other"},
                                         {"model_home": "prelude/v1"}])
def test_merge_and_observation_do_not_guess_across_ambiguous_or_missing_scopes(other_scope):
    first = entry("lock", {"model_home": "prelude/v1", "experiment_id": "pilot", "arm": "baseline"})
    second = entry("lock", other_scope)
    parents = [entry("checkpoint", {"checkpoint": {"lock_id": lock["id"]}}) for lock in (first, second)]
    merged = entry("checkpoint", {"parents": [item["id"] for item in parents]})
    merge = entry("merge_request", {"parents": [item["id"] for item in parents]})
    spec = entry("evaluation_spec", {"subject": merged["id"]})
    request = entry("evaluation_request", {"evaluation_spec": spec["id"]})
    result = status(fake_hub([first, second, *parents, merged, merge, spec, request]), release="prelude/v1")
    assert result["items"] == [] and result["attention"]["unscoped"]["total"] == 2


def test_unreadable_checkpoint_lineage_stays_visible_without_inventing_scope():
    model = entry("model", {"home": "prelude/v1"})
    broken = [entry("checkpoint", {"checkpoint": {"lock_id": []}}),
              entry("checkpoint", {"parents": "not-a-parent-list"}),
              entry("checkpoint", {"parents": []}),
              entry("checkpoint", {"parents": ["missing"]}),
              {"id": "cycle-a", "kind": "checkpoint", "payload": {"parents": ["cycle-b"]}},
              {"id": "cycle-b", "kind": "checkpoint", "payload": {"parents": ["cycle-a"]}}]
    requests = [entry("merge_request", {"parents": [item["id"]]}) for item in [model, *broken]]
    requests.extend([entry("merge_request", {"parents": "bad"}), entry("merge_request", {}),
                     entry("evaluation_request", {"evaluation_spec": model["id"]})])
    result = status(fake_hub([model, *broken, *requests]))
    assert result["summary"]["unresolved"] == len(requests)
    assert result["attention"]["unscoped"]["total"] == len(requests)
    assert all(row["model_home"] is None and row["lock"] is None for row in result["items"])


def test_evaluation_uses_retained_request_spec_and_same_arm_merge_keeps_arm():
    lock = entry("lock", {"model_home": "prelude/v1", "experiment_id": "pilot", "arm": "baseline"})
    parent = entry("checkpoint", {"checkpoint": {"lock_id": lock["id"]}})
    merged = entry("checkpoint", {"parents": [parent["id"], parent["id"]]})
    spec = entry("evaluation_spec", {"subject": merged["id"]})
    request = entry("evaluation_request", {"evaluation_spec": spec["id"]})
    failed = entry("evaluation_run", {"request": request["id"], "state": "failed"})
    result = status(fake_hub([lock, parent, merged, spec, request, failed]))
    assert len(result["runs"]) == 1 and result["runs"][0]["lock"] == lock["id"]
    assert result["runs"][0]["arm"] == "baseline" and result["summary"]["unresolved"] == 0


@pytest.mark.parametrize("options", [{"release": ""}, {"experiment": 7}, {"outcome": "gone"}, {"outcome": []}, {"limit": 0},
                                     {"limit": 501}, {"limit": True}, {"offset": -1}, {"offset": True}])
def test_invalid_queries_are_actionable(options):
    with pytest.raises(HubError, match="STATUS_QUERY"):
        status(fake_hub([]), **options)


def test_scopes_list_published_and_imported_histories_and_notes_without_writes():
    scope = "simulation/prelude/v1/sft"
    decided = entry("decision", {"scope": scope, "target": "winning-arm"})
    imported = entry("decision", {"scope": "simulation/prelude/v2/sft", "target": "other"})
    note = entry("note", {"scope": scope, "decision": "defer"})
    malformed = entry("note", {"scope": None})
    unrelated = entry("source", {})
    hub = fake_hub([decided, imported, note, malformed, unrelated], {scope: {"decision_id": decided["id"], "target": "winning-arm"}})
    assert list_scopes(hub) == [{"scope": scope, "decisions": 1, "notes": 1, "current": decided["id"], "target": "winning-arm", "source": "local_proposal", "local_proposal_differs": False},
                              {"scope": "simulation/prelude/v2/sft", "decisions": 1, "notes": 0, "current": None, "target": None, "source": "local_proposal", "local_proposal_differs": False}]
    assert len(list_scopes(hub, "simulation/prelude/v1/")) == 1
    with pytest.raises(HubError, match="STATUS_QUERY"):
        list_scopes(hub, " ")


def test_git_only_scope_is_discoverable_and_deduplicates_locally_imported_history(tmp_path):
    import json
    import shutil
    from prelude_hub.identity import canonical_json
    corpus = Path(__file__).parent / "fixtures/compatibility/v1-7fc6822"
    meta = json.loads((corpus / "fixture.json").read_bytes())
    original = Hub(corpus, state=corpus / "store")
    document = {"schema_version": 1, "scope": meta["scope"], "decision_id": meta["decisions"][-1],
                "history": [{"id": ref, **original.store.get(ref)["payload"]} for ref in meta["decisions"]]}
    hub = Hub(tmp_path / "third-checkout")
    target = hub.workspace / "models/prelude/reference/release/decisions/sft.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(canonical_json(document))
    found = list_scopes(hub)
    assert len(found) == 1 and found[0]["decisions"] == 2 and found[0]["source"] == "git_record"
    assert found[0]["current"] == meta["decisions"][-1] and found[0]["local_proposal_differs"] is False
    assert list_scopes(hub, "simulation/other/") == []
    assert hub.store.list() == []  # Merely discovering a Git outcome never imports it.
    shutil.copytree(corpus / "store", hub.store.root, dirs_exist_ok=True)
    assert list_scopes(hub)[0]["decisions"] == 2
    pointer = next((hub.store.root / "recommendations").glob("*.json"))
    pointer.write_bytes(canonical_json({"id": meta["decisions"][0]}))
    assert list_scopes(hub)[0]["current"] == meta["decisions"][-1]
    assert list_scopes(hub)[0]["local_proposal_differs"] is True


def test_compact_inspection_never_dumps_source_rows_or_raw_model_outputs():
    artifact = entry("run", {"state": "succeeded", "lock": "frozen", "inputs": ["frozen"], "simulation": True,
                             "training": {"private": "raw-trace-canary"}})
    assert inspect_summary(artifact) == {"id": artifact["id"], "kind": "run", "simulation": True,
        "labels": {"state": "succeeded", "lock": "frozen"}, "inputs": ["frozen"]}
    for kind in ("source", "canonical", "evaluation", "future-kind"):
        assert "private-canary" not in str(inspect_summary(entry(kind, {"rows": ["private-canary"]})))


def test_checkpoint_summary_explains_progress_and_merge_without_dumping_runtime_state():
    trained = entry("checkpoint", {"planned_steps": 4, "complete": False, "parents": ["parent"],
        "checkpoint": {"lock_id": "original-lock", "private_native_state": "private-canary"},
        "total_consumption": {"committed_steps": 3}})
    assert inspect_summary(trained)["labels"] == {"parents": ["parent"], "planned_steps": 4,
        "complete": False, "lock": "original-lock", "committed_steps": 3}
    merged = entry("checkpoint", {"operation": "weight_merge_simulation", "parents": ["one", "two"],
        "merge_receipt": {"coefficients": [0.25, 0.75], "raw_output": "private-canary"}})
    assert inspect_summary(merged)["labels"] == {"parents": ["one", "two"], "operation": "weight_merge_simulation", "coefficients": [0.25, 0.75]}
    assert inspect_summary(entry("checkpoint", {}))["labels"] == {}


def test_data_summary_names_judge_counts_and_final_eligibility_without_rows():
    selection = entry("selection", {"population": "retained-population", "judge": {"id": "curation@2", "prompt": "private-canary"},
        "records": [{"content": "private-canary"}], "selection": {"rejected_count": 2, "policy": {"min_score": 0.5}},
        "admission": {"final_candidate": False}})
    assert inspect_summary(selection)["labels"] == {"population": "retained-population", "judge": "curation@2", "threshold": 0.5,
                                                   "rows": 1, "rejected_rows": 2, "final_candidate": False}
    canonical = entry("canonical", {"source": "retained-source", "records": [{}], "rejected": [{}, {}]})
    assert inspect_summary(canonical)["labels"] == {"source": "retained-source", "rows": 1, "rejected_rows": 2}
    assert inspect_summary(entry("selection", {"judge": "legacy-a"}))["labels"] == {"judge": "legacy-a", "rows": 0, "rejected_rows": None}
