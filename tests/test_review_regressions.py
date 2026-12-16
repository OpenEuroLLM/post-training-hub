"""Review-driven regressions for recovery, release scoping and public authoring."""
import json
from functools import partial

import pytest
import yaml

from prelude_hub.cli import main
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.registration import SCHEMAS
from prelude_hub.service import Hub, initialize


@pytest.fixture(scope="module")
def recovered_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("recovered")
    initialized = initialize(root / "campaign")
    hub = Hub(initialized["workspace"])
    locks = hub.freeze(load_config(initialized["experiment"]))["locks"]
    partial = hub.run(locks["baseline"], fault="uncommitted")
    baseline = hub.run(locks["baseline"], parent=partial["checkpoint"], continuation="resume")
    treatment = hub.run(locks["treatment"])
    return hub, locks, partial, baseline, treatment


def test_resumed_partial_matches_fresh_arm_at_exact_cumulative_target(recovered_pair):
    hub, locks, partial, baseline, treatment = recovered_pair
    assert partial["state"] == "incomplete"
    old = hub.store.get(partial["checkpoint"])["payload"]
    checkpoint = hub.store.get(baseline["checkpoint"])["payload"]
    assert old["total_consumption"]["committed_steps"] == 3
    assert checkpoint["consumption"]["committed_steps"] == 1
    assert checkpoint["total_consumption"]["committed_steps"] == 4
    assert checkpoint["checkpoint"]["full_state"]["optimizer"]["steps"] == 4
    assert checkpoint["checkpoint"]["full_state"]["sampler"]["position"] == 4
    compared = hub.compare(baseline["evaluation"], treatment["evaluation"])
    assert compared["eligible"] and compared["starting_state"] == old["origin"]
    repairs = [hub.replay(run["evaluation"], "extraction")["evaluation"] for run in (baseline, treatment)]
    assert hub.compare(*repairs)["eligible"]
    assert hub.store.get(repairs[0])["payload"]["origin"] == checkpoint["origin"]
    with pytest.raises(HubError, match="resume_complete"):
        hub.run(locks["baseline"], parent=baseline["checkpoint"], continuation="resume")


def test_recommendation_recomputes_evidence_and_binds_model_release(recovered_pair):
    hub, _, _, baseline, treatment = recovered_pair
    comparison = hub.compare(baseline["evaluation"], treatment["evaluation"])
    target = comparison["data_builds"][1]
    scope = "simulation/prelude/reference/sft"
    for bad in ("prelude/reference/sft", "simulation/prelude/reference", "simulation/prelude/reference/unknown"):
        with pytest.raises(HubError, match="UNKNOWN_SCOPE"):
            hub.recommend(bad, target, [comparison["comparison"]], "bad scope")
    with pytest.raises(HubError, match="EVIDENCE_OUT_OF_SCOPE"):
        hub.recommend("simulation/prelude/reference-next/sft", target, [comparison["comparison"]], "wrong release")
    for forged in ({"eligible": True}, {**hub.store.get(comparison["comparison"])["payload"], "spec_digest": "fake"}):
        artifact = hub.store.put("comparison", forged)
        with pytest.raises(HubError, match="INELIGIBLE_EVIDENCE"):
            hub.recommend(scope, target, [artifact], "unverified")
    decision = hub.recommend(scope, "build:" + target[7:19], ["compare:" + comparison["comparison"][7:19]], "Recovered both arms")
    assert hub.store.recommendation(scope)["decision_id"] == decision
    retained = hub.recommend(scope, target, [comparison["comparison"]], "Preserve accepted history", expected="decision:" + decision[7:19], action="retain")
    assert hub.store.get(retained)["payload"]["previous"] == decision


def test_extraction_cannot_claim_an_unregistered_implementation(recovered_pair):
    hub, _, _, baseline, _ = recovered_pair
    with pytest.raises(HubError, match="EXTRACTOR_UNAVAILABLE"):
        hub.replay(baseline["evaluation"], "extraction", {"extractor": "made-up@9"})
    repaired = hub.replay(baseline["evaluation"], "extraction")
    assert hub.store.get(repaired["evaluation"])["payload"]["bundle"]["repair"]["adapter"] == "fixture-channel-parser-v1"


def test_cli_register_namespace_and_decision_history(tmp_path, capsys, recovered_pair):
    for kind, spec in SCHEMAS.items():
        path = tmp_path / f"{kind}.yaml"
        path.write_text(yaml.safe_dump(spec))
        assert main(["register", kind, str(path), "--workspace", str(tmp_path), "--json"]) == 0
        result = json.loads(capsys.readouterr().out)["result"]
        assert Hub(tmp_path).store.get(result[kind])["payload"]["authored_config"] == spec
        assert main(["inspect", "--schema", kind, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["result"] == spec
    source = tmp_path / "sample.json"
    source.write_text(json.dumps([{"prompt": "Hi", "response": "Hello"}]))
    namespace = "org/dataset@" + "a" * 40 + "/default/train"
    assert main(["build", str(source), "--adapter", "prompt-response", "--namespace", namespace,
                 "--key-policy", "content", "--workspace", str(tmp_path), "--json"]) == 0
    built = json.loads(capsys.readouterr().out)["result"]
    assert Hub(tmp_path).store.get(built["source"])["payload"]["namespace"]["declared"] == namespace
    hub, _, _, baseline, treatment = recovered_pair
    comparison = hub.compare(baseline["evaluation"], treatment["evaluation"])
    scope = "simulation/prelude/reference/eval"
    first = hub.recommend(scope, comparison["data_builds"][1], [comparison["comparison"]], "First decision")
    hub.recommend(scope, comparison["data_builds"][1], [comparison["comparison"]], "Reviewed", expected=first, action="retain")
    assert main(["recommendation", scope, "--workspace", str(hub.workspace), "--json"]) == 0
    decision = json.loads(capsys.readouterr().out)["result"]
    assert len(decision["history"]) == 2
    assert decision["history"][0]["previous"] == decision["history"][1]["decision_id"]
    note = hub.note("simulation/prelude/reference/sft", "observation", "Recovery qualified")
    assert hub.resolve("note:" + note["note"][7:19]) == note["note"]


@pytest.mark.parametrize("location", ["manifest", "file", "recommendation", "worker"])
def test_named_pipes_cannot_hang_evidence_readers(tmp_path, location):
    import os
    import signal
    from prelude_hub.identity import digest
    from prelude_hub.store import ArtifactStore
    from prelude_hub.training import _read_result

    store = ArtifactStore(tmp_path / "store")
    artifact = store.put("source", {}, {"data": b"valid"})
    if location == "worker":
        path = tmp_path / "result.json"
        read = partial(_read_result, path)
    elif location == "recommendation":
        scope = "simulation/line/release/sft"
        path = store.root / "recommendations" / (digest(scope)[7:] + ".json")
        path.parent.mkdir()
        read = partial(store.recommendation, scope)
    else:
        path = store.path(artifact) / ("manifest.json" if location == "manifest" else "data")
        path.unlink()
        read = partial(store.get, artifact)
    os.mkfifo(path)
    def timeout(*args):
        raise AssertionError("Evidence reader waited on a named pipe")
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(3)
    try:
        with pytest.raises(HubError, match="UNSAFE_PATH|invalid_worker_output"):
            read()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_new_lock_cannot_resume_old_code_but_can_fork_same_model(recovered_pair):
    hub, locks, partial_run, _, _ = recovered_pair
    old_lock = hub.store.get(locks["baseline"])["payload"]
    new_lock = hub.store.put("lock", {**old_lock, "experiment_id": "new-code-ablation"})
    with pytest.raises(HubError, match="resume_lock_mismatch"):
        hub.run(new_lock, parent=partial_run["checkpoint"], continuation="resume")
    fork = hub.run(new_lock, parent=partial_run["checkpoint"], continuation="fork")
    assert hub.store.get(fork["checkpoint"])["payload"]["checkpoint"]["full_state"]["optimizer"]["steps"] == 4
    different = hub.register("model", {**SCHEMAS["model"], "name": "different-family"})
    spec = load_config(hub.workspace / "models/prelude/reference/experiments/judge-ab.yaml")
    spec["experiment_id"] = "different-model-family"
    spec["baseline"]["base_model"] = different
    changed = hub.freeze(spec)["locks"]["baseline"]
    with pytest.raises(HubError, match="FORK_MODEL_MISMATCH"):
        hub.run(changed, parent=partial_run["checkpoint"], continuation="fork")


@pytest.mark.parametrize("repair,field", [("judge", "judge"), ("numeric", "scorer"), ("extraction", "judge")])
def test_replays_cannot_claim_unregistered_judges_or_scorers(recovered_pair, repair, field):
    hub, _, _, baseline, _ = recovered_pair
    with pytest.raises(HubError, match="REPAIR_ADAPTER_UNAVAILABLE"):
        hub.replay(baseline["evaluation"], repair, {field: "made-up@9"})


def test_versioned_casefold_judge_actually_rejudges(recovered_pair):
    hub, _, _, baseline, _ = recovered_pair
    fixed = hub.replay(baseline["evaluation"], "judge", {"judge": "fixture-judge-v2"})
    bundle = hub.store.get(fixed["evaluation"])["payload"]["bundle"]
    assert bundle["repair"]["adapter"] == "fixture-judge-v2" and bundle["repair"]["rejudged"]


def test_experiment_home_can_reuse_existing_base_model_without_relabeling_it(tmp_path):
    initialized = initialize(tmp_path / "research")
    hub = Hub(initialized["workspace"])
    spec = load_config(initialized["experiment"])
    model_before = hub.store.get(spec["baseline"]["base_model"])
    target = hub.workspace / "models/prelude/next/experiments/ablation.yaml"
    frozen = hub.freeze(spec, spec_path=target)
    assert hub.store.get(frozen["locks"]["baseline"])["payload"]["model_home"] == "prelude/next"
    assert hub.store.get(spec["baseline"]["base_model"]) == model_before
    for path in (tmp_path / "elsewhere.yaml", hub.workspace / "models/prelude/next/wrong/file.yaml"):
        with pytest.raises(HubError, match="MODEL_HOME"):
            hub.freeze(spec, spec_path=path)
    bad_model = hub.store.put("model", {**model_before["payload"], "home": "invalid"})
    spec["baseline"]["base_model"] = bad_model
    with pytest.raises(HubError, match="MODEL_HOME"):
        hub.freeze(spec)


def test_human_data_authoring_and_decision_outputs_are_short(tmp_path, capsys):
    from prelude_hub.cli import human_summary
    identifier = "sha256:" + "a" * 64
    scenarios = [
        ("register", {"model": identifier}),
        ("build", {"source": identifier, "canonical": identifier, "rows": 3,
                   "rejected_rows": 1, "rejection_reasons": {"empty": 1}, "identity_scope": "dataset"}),
        ("select", {"build": identifier, "selected_rows": 2, "rejected_rows": 1, "admission": {"final_candidate": False}}),
        ("note", {"note": identifier, "scope": "s", "decision": "defer", "next": "inspect"}),
        ("recommend", {"decision": identifier}),
        ("recommendation", {"scope": "s", "current": None}),
        ("recommendation", {"scope": "s", "current": {"target": identifier, "decision_id": identifier, "action": "promote"}, "history": [1], "next": "Inspect retained evidence"}),
        ("recommendation", {"scope": "s", "current": {"target": None, "decision_id": identifier, "action": "defer"}, "history": [1], "next": "Inspect retained evidence"}),
        ("remaining", {"status": "unknown", "reason": "Mixed source identities", "hint": "Use a pinned namespace"}),
    ]
    for command, result in scenarios:
        output = human_summary(command, result, tmp_path)
        assert len(output.splitlines()) <= 6 and identifier not in output
    assert "Use a pinned namespace" in human_summary(*scenarios[-1], tmp_path)
    for report in (None, "coverage.md"):
        output = human_summary("sample", {"datasets": [{"status": "blocked"}, {"status": "sampled"}],
            "propella_subsources": [{"status": "sampled"}], "results_path": "samples/catalog-results.json", "report_path": report}, tmp_path)
        assert "1/2 catalog" in output and "1/1 Propella" in output and len(output.splitlines()) < 8


@pytest.mark.parametrize("purpose", ["release", None, [], True])
def test_experiment_purpose_never_silently_defaults_on_invalid_input(tmp_path, purpose):
    from prelude_hub.config import resolve_experiment
    from prelude_hub.cli import SCHEMAS as CLI_SCHEMAS
    spec = {**CLI_SCHEMAS["experiment"], "purpose": purpose}
    with pytest.raises(HubError, match="EXPERIMENT_PURPOSE"):
        resolve_experiment(spec)


def test_unreviewed_data_cannot_enter_final_training(tmp_path):
    initialized = initialize(tmp_path / "campaign")
    hub = Hub(initialized["workspace"])
    spec = load_config(initialized["experiment"])
    assert hub.plan(spec)["purpose"] == "ablation"
    assert all(not item["final_candidate"] for item in hub.plan(spec)["data_admission"].values())
    with pytest.raises(HubError, match="FINAL_DATA_INELIGIBLE"):
        hub.freeze({**spec, "purpose": "final_training"})


@pytest.mark.parametrize("ignore_text", [None, "local-secret.txt", "/.hub/\n/samples/\n"])
def test_existing_developer_checkout_can_add_a_starter_without_losing_work(tmp_path, capsys, ignore_text):
    (tmp_path / "README.md").write_text("Existing team project")
    (tmp_path / "models/another/release").mkdir(parents=True)
    if ignore_text is not None:
        (tmp_path / ".gitignore").write_text(ignore_text)
    assert main(["init", str(tmp_path), "--in-place", "--json"]) == 0
    initialized = json.loads(capsys.readouterr().out)["result"]
    assert (tmp_path / "README.md").read_text() == "Existing team project"
    assert "/.hub/\n" in (tmp_path / ".gitignore").read_text()
    if ignore_text:
        assert (tmp_path / ".gitignore").read_text().startswith(ignore_text)
    assert Hub(tmp_path).plan(load_config(initialized["experiment"]))["changes"] == ["data_build"]


@pytest.mark.parametrize("obstacle", ["fixture", "symlink"])
def test_inplace_init_detects_conflicts_before_writing(tmp_path, obstacle):
    if obstacle == "fixture":
        (tmp_path / "fixtures").mkdir()
        (tmp_path / "fixtures/conversations.jsonl").write_text("Keep my data")
    else:
        (tmp_path / "models").symlink_to(tmp_path.parent)
    before = {str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")}
    with pytest.raises(HubError, match="WORKSPACE_CONFLICT"):
        initialize(tmp_path, in_place=True)
    assert {str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")} == before


def test_nested_real_bundle_cannot_enter_cpu_repair_registry(recovered_pair):
    hub, _, _, baseline, _ = recovered_pair
    payload = hub.store.get(baseline["evaluation"])["payload"]
    payload["bundle"]["simulation"] = False
    imported = hub.store.put("evaluation", payload)
    with pytest.raises(HubError, match="UNQUALIFIED_PRODUCER"):
        hub.replay(imported, "numeric")


def test_human_replay_returns_usable_typed_ids(tmp_path):
    from prelude_hub.cli import human_summary
    output = human_summary("replay", {"repair": "extraction", "evaluation": "sha256:" + "a" * 64,
        "parent": "sha256:" + "b" * 64}, tmp_path)
    assert "eval:aaaaaaaaaaaa" in output and "eval:bbbbbbbbbbbb" in output
    assert len(output.splitlines()) == 3
