"""A team decision has one Git path even when execution stores differ."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess

import pytest

from prelude_hub.config import load_config
from prelude_hub.decisions import export_decision, recommendation, read_team_decision, decision_root
from prelude_hub.errors import HubError
from prelude_hub.service import Hub, initialize

SCOPE = "simulation/prelude/reference/sft"


@pytest.fixture
def pair(tmp_path):
    info = initialize(tmp_path / "team")
    author = Hub(info["workspace"])
    locks = author.freeze(load_config(info["experiment"]))["locks"]
    runs = [author.run(locks[name]) for name in ("baseline", "treatment")]
    comparison = author.compare(*(r["evaluation"] for r in runs))["comparison"]
    reviewer = Hub(author.workspace, tmp_path / "cluster-b")
    from prelude_hub.review import prepare_review, import_review
    packet = tmp_path / "packet"
    prepare_review(author, comparison, packet)
    import_review(reviewer, packet)
    decisions = [hub.recommend(SCOPE, run["checkpoint"], [comparison], "Independent shim decision")
                 for hub, run in zip((author, reviewer), runs)]
    return author, reviewer, decisions, comparison, runs


def test_two_cluster_stores_serialize_same_git_path_and_preserve_local_histories(pair):
    author, reviewer, decisions, comparison, runs = pair
    first = export_decision(author, SCOPE)
    path = Path(first["path"])
    assert path.relative_to(author.workspace).as_posix() == "models/prelude/reference/release/decisions/sft.json"
    assert json.loads(path.read_text())["history"][0]["selected_arm"]["arm"] == "baseline"
    assert export_decision(author, SCOPE)["unchanged"]
    with pytest.raises(HubError, match="STALE_TEAM_DECISION"):
        export_decision(reviewer, SCOPE)
    with pytest.raises(HubError, match="DECISION_RECONCILIATION"):
        export_decision(reviewer, SCOPE, expected=decisions[0])
    second = export_decision(reviewer, SCOPE, expected="decision:" + decisions[0][7:19], reconcile=True)
    assert second["decision"] == decisions[1]
    assert author.store.recommendation(SCOPE)["decision_id"] == decisions[0]
    assert reviewer.store.recommendation(SCOPE)["decision_id"] == decisions[1]
    # Updating one local proposal preserves its earlier decision and both evidence pins.
    next_id = reviewer.recommend(SCOPE, runs[0]["checkpoint"], [comparison], "Backtrack after review",
                                 expected=decisions[1], action="supersede")
    export_decision(reviewer, SCOPE, expected=decisions[1])
    assert [d["id"] for d in json.loads(path.read_text())["history"]] == [*decisions, next_id]
    assert recommendation(author, SCOPE)["current"]["decision_id"] == next_id
    assert recommendation(author, SCOPE)["local_proposal_differs"]
    third = Hub(author.workspace, author.workspace.parent / "third-state")
    assert recommendation(third, SCOPE)["current"]["decision_id"] == next_id
    assert recommendation(third, SCOPE)["local_proposal"] is None
    with pytest.raises(HubError, match="DECISION_EVIDENCE_MISSING"):
        decision_root(third, SCOPE)
    assert decision_root(reviewer, SCOPE) == next_id
    assert recommendation(third, "simulation/prelude/reference/data")["current"] is None


def test_concurrent_exports_one_wins_and_the_other_has_actionable_conflict(pair):
    author, reviewer, _, _, _ = pair
    def attempt(hub):
        try:
            return export_decision(hub, SCOPE)
        except HubError as exc:
            return exc.code
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(attempt, (author, reviewer)))
    assert sum(isinstance(result, dict) for result in results) == 1
    assert "STALE_TEAM_DECISION" in results


def test_independent_git_branches_conflict_on_same_scope(pair):
    author, reviewer, _, _, _ = pair
    root = author.workspace
    def git(*args, check=True):
        return subprocess.run(["git", "-C", str(root), *args], check=check, capture_output=True, text=True)
    git("init", "-b", "main")
    git("config", "user.name", "Synthetic Test")
    git("config", "user.email", "fixture@example.invalid")
    git("add", ".")
    git("commit", "-m", "Campaign")
    git("branch", "cluster-b")
    path = Path(export_decision(author, SCOPE)["path"]).relative_to(root)
    git("add", str(path))
    git("commit", "-m", "Cluster A decision")
    git("checkout", "cluster-b")
    export_decision(reviewer, SCOPE)
    git("add", str(path))
    git("commit", "-m", "Cluster B decision")
    git("checkout", "main")
    merged = git("merge", "cluster-b", check=False)
    assert merged.returncode != 0 and "CONFLICT" in merged.stdout


def test_invalid_and_missing_scope_and_expected_file_are_explicit(pair):
    author, _, _, _, _ = pair
    with pytest.raises(HubError, match="UNKNOWN_SCOPE"):
        export_decision(author, "../escape")
    with pytest.raises(HubError, match="MISSING_DECISION"):
        export_decision(author, "simulation/prelude/reference/data")
    with pytest.raises(HubError, match="STALE_TEAM_DECISION"):
        export_decision(author, SCOPE, expected="sha256:" + "0" * 64)
    path = author.workspace / "models/prelude/reference/release/decisions/sft.json"
    path.parent.mkdir(parents=True)
    path.write_text("broken")
    with pytest.raises(HubError, match="DECISION_FILE"):
        export_decision(author, SCOPE)
    path.unlink()
    path.symlink_to(author.workspace / "elsewhere")
    with pytest.raises(HubError, match="DECISION_PATH"):
        export_decision(author, SCOPE)


def test_local_proposal_chain_is_visible_without_git_record(pair):
    author, _, decisions, comparison, runs = pair
    assert decision_root(author, SCOPE) == decisions[0]
    assert decision_root(author, "simulation/prelude/reference/data") is None
    newest = author.recommend(SCOPE, runs[1]["checkpoint"], [comparison], "Second proposal", expected=decisions[0])
    current = recommendation(author, SCOPE)
    assert current["source"] == "local_proposal" and not current["local_proposal_differs"]
    assert [item["decision_id"] for item in current["history"]] == [newest, decisions[0]]


@pytest.mark.parametrize("fault", ["list", "schema", "scope", "empty", "entry", "identity", "duplicate", "previous", "chosen"])
def test_git_reader_rejects_invalid_histories(pair, fault):
    from prelude_hub.identity import digest
    author, _, _, _, _ = pair
    path = Path(export_decision(author, SCOPE)["path"])
    document = json.loads(path.read_text())
    if fault == "list":
        document = []
    elif fault in {"schema", "scope"}:
        document[{"schema": "schema_version", "scope": "scope"}[fault]] = "invalid"
    elif fault == "empty":
        document["history"] = []
    elif fault == "entry":
        document["history"] = [None]
    elif fault == "identity":
        document["history"][0]["rationale"] = "changed"
    elif fault == "duplicate":
        document["history"] *= 2
    elif fault == "previous":
        entry = document["history"][0]
        entry["previous"] = "sha256:" + "0" * 64
        entry["id"] = digest({"schema_version": 1, "kind": "decision", "payload": {k: v for k, v in entry.items() if k != "id"}, "files": {}})
    else:
        document["decision_id"] = "sha256:" + "0" * 64
    path.write_text(json.dumps(document))
    with pytest.raises(HubError, match="DECISION_FILE"):
        read_team_decision(author, SCOPE)


@pytest.mark.parametrize("fault", ["empty_evidence", "cycle", "wrong_kind", "noncomparison", "wrong_arity"])
def test_export_rejects_malformed_imported_history(pair, monkeypatch, fault):
    author, _, decisions, comparison, _ = pair
    original = author.store.get
    def changed(reference, **kwargs):
        value = deepcopy(original(reference, **kwargs))
        if reference == decisions[0]:
            if fault == "empty_evidence":
                value["payload"]["evidence"] = []
            elif fault == "cycle":
                value["payload"]["previous"] = reference
            elif fault == "wrong_kind":
                value["kind"] = "note"
        if reference == comparison:
            if fault == "noncomparison":
                value["kind"] = "note"
            elif fault == "wrong_arity":
                value["payload"]["inputs"] = []
        return value
    monkeypatch.setattr(author.store, "get", changed)
    with pytest.raises(HubError, match="MISSING_EVIDENCE|DECISION_HISTORY|INELIGIBLE_EVIDENCE"):
        export_decision(author, SCOPE)


@pytest.mark.parametrize("fault", ["scope", "candidate", "comparison"])
def test_export_rechecks_retained_evidence_instead_of_trusting_pointer(pair, monkeypatch, fault):
    author, _, _, comparison, _ = pair
    original = author.store.get
    def changed(reference, **kwargs):
        value = deepcopy(original(reference, **kwargs))
        if value["kind"] == "decision" and fault != "comparison":
            value["payload"]["scope" if fault == "scope" else "candidate"] = "wrong"
        if reference == comparison and fault == "comparison":
            value["payload"]["model_home"] = "other/release"
        return value
    monkeypatch.setattr(author.store, "get", changed)
    with pytest.raises(HubError, match="DECISION_HISTORY|UNRELATED_EVIDENCE|INELIGIBLE_EVIDENCE"):
        export_decision(author, SCOPE)
