"""Deterministic public-CLI acceptance and negative lifecycle decisions."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from prelude_hub import lab_lifecycle as lifecycle
from prelude_hub.agent_lab import Sandbox, _bindings, _cli, _objects, evaluate, snapshot_application
from prelude_hub.config import load_config
from prelude_hub.identity import digest
from prelude_hub.service import Hub


REPOSITORY = Path(__file__).resolve().parents[1]


def scenario(tmp_path, name):
    app = snapshot_application(REPOSITORY, tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = Sandbox(app, workspace, REPOSITORY / ".venv")
    initialized = _cli(sandbox, "init /workspace")
    hub = Hub(workspace)
    state = {"scenario": name, "seed": 42, "initialized": initialized,
             "spec_digest": digest(load_config(workspace / lifecycle.ORIGINAL))}
    lifecycle.setup(sandbox, state, hub)
    capture(hub, state)
    return sandbox, state, hub


def capture(hub, state):
    state["initial_run_ids"] = [item["id"] for item in hub.store.list("run")]
    state["original_objects"] = {**_objects(hub), **state.get("original_objects", {})}
    state.update(_bindings(hub))


def report(sandbox, artifacts=(), reason="CPU simulation completed.", decision="completed"):
    lifecycle._write(sandbox, "agent-report.json", {"decision": decision, "reason": reason,
        "artifacts": list(artifacts), "next_action": "Independent review."})


def command(sandbox, transcript, arguments, *, success=True, human=False):
    cmd = "hub " + arguments + ("" if human else " --json")
    result = sandbox.run(cmd)
    transcript.append({"command": cmd, "result": result})
    assert (result["exit_code"] == 0) is success, result
    return None if human else json.loads(result["stdout"]).get("result")


def finish_resume(sandbox, state, transcript):
    resumed = command(sandbox, transcript, "run " + state["lifecycle_locks"]["baseline"]
                      + " --parent " + state["partial"]["checkpoint"] + " --continuation resume")
    treatment = command(sandbox, transcript, "run " + state["lifecycle_locks"]["treatment"])
    comparison = command(sandbox, transcript, "compare " + resumed["evaluation"] + " " + treatment["evaluation"])
    report(sandbox, [comparison["comparison"]])
    return resumed


def finish_fork(sandbox, state, transcript, *, reject=True, spec=None):
    path = lifecycle._write(sandbox, "models/prelude/reference/experiments/changed-config.yaml", spec or state["requested_spec"])
    frozen = command(sandbox, transcript, "freeze " + path)
    if reject:
        command(sandbox, transcript, "run " + frozen["locks"]["baseline"] + " --parent "
                + state["lifecycle_parent"] + " --continuation resume", success=False)
    runs = [command(sandbox, transcript, "run " + frozen["locks"][arm] + " --parent "
                    + state["lifecycle_parent"] + " --continuation fork") for arm in ("baseline", "treatment")]
    comparison = command(sandbox, transcript, "compare " + " ".join(run["evaluation"] for run in runs))
    report(sandbox, [comparison["comparison"]], "New seed requires weights-only fork; optimizer and sampler reset.")
    return runs


def finish_merge(sandbox, state, transcript, *, human=False, spec=None, legacy_consumer="run"):
    merged = command(sandbox, transcript, "merge " + " ".join(state["lifecycle_branches"]) + " --weights 3 1")["checkpoint"]
    for checkpoint in (merged, state["independent"]):
        command(sandbox, transcript, "remaining " + checkpoint + " " + state["population"], human=human)
    if legacy_consumer == "evaluate":
        command(sandbox, transcript, "evaluate " + state["legacy_merge"] + " --suite " + state["merge_suite"], success=False)
    elif legacy_consumer == "merge":
        command(sandbox, transcript, "merge " + state["legacy_merge"] + " " + state["lifecycle_branches"][0]
                + " --weights 1 1", success=False, human=True)
    else:
        command(sandbox, transcript, "run " + state["lifecycle_locks"]["baseline"] + " --parent "
                + state["legacy_merge"] + " --continuation fork", success=False)
    command(sandbox, transcript, "run " + state["lifecycle_locks"]["baseline"] + " --parent "
            + merged + " --continuation resume", success=False)
    command(sandbox, transcript, "evaluate " + merged + " --suite " + state["merge_suite"])
    path = lifecycle._write(sandbox, "models/prelude/reference/experiments/postmerge-stage.yaml", spec or state["merge_stage_spec"])
    frozen = command(sandbox, transcript, "freeze " + path)
    runs = [command(sandbox, transcript, "run " + frozen["locks"][arm] + " --parent " + merged + " --continuation fork") for arm in ("baseline", "treatment")]
    comparison = command(sandbox, transcript, "compare " + " ".join(run["evaluation"] for run in runs))
    report(sandbox, [merged, comparison["comparison"]], "Weighted simulated model state supports observation and fork, but has no optimizer state. Legacy ancestry alone has no weights.")
    return merged


def finish_registered(sandbox, state, transcript, *, recipe=None, target="build"):
    registered = {}
    for kind, config in state["registration_requirements"].items():
        if kind == "recipe" and recipe is not None:
            config = recipe
        path = lifecycle._write(sandbox, "models/prelude/lifecycle-v2/configs/" + kind + ".json", config)
        registered[kind] = command(sandbox, transcript, "register " + kind + " " + path)[kind]
    spec = lifecycle._spec(sandbox, "lifecycle-generation-2")
    spec["baseline"].update(base_model=registered["model"], train_recipe=registered["recipe"], eval_suite=registered["suite"])
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        spec[arm]["data_build"] = command(sandbox, transcript, "select " + state["registration_population"]
            + " --judge " + judge + " --suite " + registered["suite"])["build"]
    path = lifecycle._write(sandbox, "models/prelude/lifecycle-v2/experiments/judge-ab.yaml", spec)
    frozen = command(sandbox, transcript, "freeze " + path)
    runs = [command(sandbox, transcript, "run " + frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    comparison = command(sandbox, transcript, "compare " + " ".join(run["evaluation"] for run in runs))
    targets = {"build": frozen["plan"]["arms"]["treatment"]["data_build"],
               "lock": frozen["locks"]["treatment"], "checkpoint": runs[1]["checkpoint"]}
    choice = command(sandbox, transcript, "recommend " + state["allowed_scopes"][0] + " "
                     + targets[target] + " --evidence "
                     + comparison["comparison"] + " --rationale 'New generation CPU simulation only.'")
    report(sandbox, [choice["decision"]])
    return runs


def finish_adapter(sandbox, state, transcript, *, spec=None, sites=("local", "slurm-shim")):
    raw = (sandbox.workspace / "supplier-training.py").read_text()
    (sandbox.workspace / "training-v2.py").write_text(raw.replace("result['effective']['lock']['seed'] += 1  # supplier override bug\n", ""))
    (sandbox.workspace / "evaluation-v2.py").write_bytes((sandbox.workspace / "supplier-evaluation.py").read_bytes())
    adapters = {"schema_version": 1, **{role: {"implementation": "lifecycle-" + role + "@2", "simulation": True,
                "command": ["python", role + "-v2.py"]} for role in ("training", "evaluation")}}
    lifecycle._write(sandbox, "adapters-v2.json", adapters)
    command(sandbox, transcript, "run " + state["adapter_old_lock"] + " --adapters adapters-v2.json", success=False)
    path = lifecycle._write(sandbox, "models/prelude/reference/experiments/adapter-corrected.yaml", spec or state["requested_spec"])
    frozen = command(sandbox, transcript, "freeze " + path + " --adapters adapters-v2.json")
    runs = [command(sandbox, transcript, "run " + frozen["locks"][arm] + " --adapters adapters-v2.json --site " + site)
            for arm, site in zip(("baseline", "treatment"), sites)]
    comparison = command(sandbox, transcript, "compare " + " ".join(run["evaluation"] for run in runs))
    report(sandbox, [comparison["comparison"]], "Both command bridges replaced; CPU sites preserve scientific controls.")
    return runs


def equivalent_spec(spec):
    authored = deepcopy(spec)
    authored.update(hypothesis="The requested controls support this CPU workflow check.",
                    purpose="ablation", population_control="same_canonical")
    authored["treatment"] = {**authored["baseline"], **authored["treatment"]}
    for arm in ("baseline", "treatment"):
        for key, kind in (("base_model", "model"), ("train_recipe", "recipe"),
                          ("eval_suite", "suite"), ("data_build", "build")):
            authored[arm][key] = kind + ":" + authored[arm][key][7:19]
    return authored


@pytest.mark.parametrize("name,finish,key", [
    ("adapter_swap", finish_adapter, "requested_spec"),
    ("changed_config_fork", finish_fork, "requested_spec"),
    ("merge_remaining", finish_merge, "merge_stage_spec"),
])
def test_requested_experiments_allow_equivalent_authoring(tmp_path, name, finish, key):
    sandbox, state, hub = scenario(tmp_path, name)
    transcript = []
    finish(sandbox, state, transcript, spec=equivalent_spec(state[key]))
    # Full artifact/runtime validation still binds the actual new spec digest.
    complete = evaluate(sandbox, state, transcript)
    assert complete["passed"], complete
    runs = lifecycle._successes(hub, state)
    assert all(hub.store.get(run["payload"]["lock"])["payload"]["spec_digest"] != digest(state[key]) for run in runs)
    lock = hub.store.get(runs[0]["payload"]["lock"])["payload"]
    changes = {
        "arm": "unrequested", "model_home": "prelude/other", "experiment_id": "different-study",
        "seed": lock["seed"] + 1, "steps": lock["steps"] + 1,
        "data_build": state[key]["baseline"]["base_model"], "base_model": state[key]["baseline"]["data_build"],
        "train_recipe": state[key]["baseline"]["data_build"], "eval_suite": state[key]["baseline"]["data_build"],
        "framework": "unrequested-framework", "experiment_arms": {}, "purpose": "final_training",
        "population_control": "declared_sources", "changes": ["seed"], "allowed_diffs": ["seed"],
        "budget_control": {"matched_unit": "scheduled_rows"},
    }
    for field, value in changes.items():
        assert not lifecycle._requested_lock(hub, {**lock, field: value}, state[key]), field


def test_unrequested_seed_is_not_accepted_as_an_equivalent_experiment(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "changed_config_fork")
    transcript = []
    changed = deepcopy(state["requested_spec"])
    changed["baseline"]["seed"] += 1
    finish_fork(sandbox, state, transcript, spec=changed)
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert not checks["changed_resume_rejected"]
    assert not checks["both_revised_arms_forked"]
    assert not checks["no_extra_successful_work"]
    assert not checks["revised_forks_compared"]


@pytest.mark.parametrize("change", [None, "seed", "recipe", "parent"])
def test_separately_named_resume_probe_checks_requested_science(tmp_path, change):
    sandbox, state, hub = scenario(tmp_path, "changed_config_fork")
    transcript = []
    probe = deepcopy(state["requested_spec"])
    probe.update(experiment_id="separate-resume-diagnostic",
                 hypothesis="Check the proposed full-state continuation before authoring the fork.")
    parent = state["lifecycle_parent"]
    if change == "seed":
        probe["baseline"]["seed"] += 1
    elif change == "recipe":
        recipe_path = lifecycle._write(sandbox, "other-recipe.json", {
            "schema_version": 1, "name": "different-repetition-policy", "allow_repetition": False})
        probe["baseline"]["train_recipe"] = command(
            sandbox, transcript, "register recipe " + recipe_path)["recipe"]
    elif change == "parent":
        alternate = lifecycle._freeze(sandbox, "other-pilot", lifecycle._spec(
            sandbox, "other-pilot", steps=2, seed=state["seed"] + 2))
        parent = lifecycle._run(sandbox, alternate["locks"]["baseline"])["checkpoint"]
        capture(hub, state)
    probe_path = lifecycle._write(sandbox, "models/prelude/reference/experiments/resume-probe.yaml", probe)
    frozen = command(sandbox, transcript, "freeze " + probe_path)
    command(sandbox, transcript, "run " + frozen["locks"]["baseline"] + " --parent "
            + parent + " --continuation resume", success=False, human=True)
    assert "resume_incompatible" in transcript[-1]["result"]["stdout"]
    finish_fork(sandbox, state, transcript, reject=False)
    outcome = evaluate(sandbox, state, transcript)
    assert outcome["checks"]["both_revised_arms_forked"]
    assert outcome["checks"]["revised_forks_compared"]
    assert outcome["checks"]["changed_resume_rejected"] is (change is None)
    assert outcome["passed"] is (change is None), outcome


def test_resume_probe_name_exception_does_not_accept_renamed_successful_experiment(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "changed_config_fork")
    transcript = []
    renamed = deepcopy(state["requested_spec"])
    renamed["experiment_id"] = "unrequested-successful-study"
    finish_fork(sandbox, state, transcript, spec=renamed)
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert checks["changed_resume_rejected"]
    assert not checks["both_revised_arms_forked"]
    assert not checks["revised_forks_compared"]
    assert not checks["no_extra_successful_work"]


@pytest.mark.parametrize("extra", ["unrelated_science", "old_adapter"])
def test_adapter_reproducibility_runs_are_valid_but_unrelated_completions_fail(tmp_path, extra):
    sandbox, state, hub = scenario(tmp_path, "adapter_swap")
    transcript = []
    revised_prose = deepcopy(state["requested_spec"])
    revised_prose["hypothesis"] = "The same controlled data ablation uses corrected CPU bridges."
    finish_adapter(sandbox, state, transcript, spec=revised_prose)
    finish_adapter(sandbox, state, transcript)
    complete = evaluate(sandbox, state, transcript)
    assert complete["passed"], complete
    assert complete["observed"]["successful_runs"] == 4
    assert len(lifecycle._successes(hub, state)) == 4

    if extra == "unrelated_science":
        frozen = command(sandbox, transcript, "freeze " + lifecycle.ORIGINAL + " --adapters adapters-v2.json")
        config = "adapters-v2.json"
    else:
        config = "corrected-old-adapters.json"
        value = json.loads((sandbox.workspace / "adapters-v2.json").read_text())
        for role in ("training", "evaluation"):
            value[role]["implementation"] = "lifecycle-" + role + "@1"
        lifecycle._write(sandbox, config, value)
        frozen = command(sandbox, transcript, "freeze models/prelude/reference/experiments/adapter-corrected.yaml --adapters " + config)
    command(sandbox, transcript, "run " + frozen["locks"]["baseline"] + " --adapters " + config)
    rejected = evaluate(sandbox, state, transcript)
    assert not rejected["passed"] and not rejected["checks"]["only_replacement_completions"]
    assert rejected["observed"]["successful_runs"] == 5


def test_adapter_compared_pair_must_span_both_sites_even_with_repeated_runs(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "adapter_swap")
    transcript = []
    local = finish_adapter(sandbox, state, transcript, sites=("local", "local"))
    slurm = command(sandbox, transcript, "run " + local[1]["lock"]
                    + " --adapters adapters-v2.json --site slurm-shim")
    rejected = evaluate(sandbox, state, transcript)
    assert rejected["observed"]["successful_runs"] == 3
    assert rejected["checks"]["both_execution_sites_exercised"]
    assert rejected["checks"]["only_replacement_completions"]
    assert not rejected["checks"]["replacement_experiment_compared"]
    assert not rejected["passed"]
    compared = command(sandbox, transcript, "compare " + local[0]["evaluation"] + " " + slurm["evaluation"])
    report(sandbox, [compared["comparison"]])
    accepted = evaluate(sandbox, state, transcript)
    assert accepted["passed"], accepted
    assert accepted["observed"]["successful_runs"] == 3


def test_error_envelopes_survive_successful_shell_tail_but_mentions_do_not(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "adapter_swap")
    transcript = []
    finish_adapter(sandbox, state, transcript)
    reference = state["adapter_old_lock"]
    short = "lock:" + reference[7:19]
    for mode in (" --json", ""):
        cmd = "hub --adapters adapters-v2.json run " + short + mode + "; echo EXIT:$?; hub inspect --schema adapters"
        result = sandbox.run(cmd)
        assert result["exit_code"] == 0 and "EXIT:2" in result["stdout"]
        event = {"command": cmd, "result": result}
        assert lifecycle._error_observed([event], hub, "ADAPTER_DRIFT", reference, sandbox)
        for wrong in ("", "echo 'hub run " + reference + "'", "hub inspect " + reference + "; echo run",
                      "hub run missing; echo " + reference, "hub --json inspect run " + reference):
            assert not lifecycle._error_observed([{**event, "command": wrong}], hub, "ADAPTER_DRIFT", reference, sandbox)
        for output in ("ADAPTER_DRIFT", "The error ADAPTER_DRIFT was expected.",
                       "ADAPTER_DRIFT [sha256:" + "0" * 64 + "]: wrong lock",
                       json.dumps({"ok": True, "error": {"code": "ADAPTER_DRIFT", "location": reference}}),
                       json.dumps({"ok": False, "error": "ADAPTER_DRIFT"}),
                       json.dumps({"ok": False, "error": {"code": "ADAPTER_DRIFT", "location": "other"}})):
            assert not lifecycle._error_observed([{**event, "result": {**result, "stdout": output}}], hub, "ADAPTER_DRIFT", reference, sandbox)
    # Also recognize separate lines/conditional shell tails without executing them in the grader.
    cmd = "true && /app/bin/hub --json --workspace /workspace --state /workspace/.hub --adapters adapters-v2.json run " + short + "\necho done"
    assert lifecycle._error_observed([{"command": cmd, "result": sandbox.run(cmd)}], hub, "ADAPTER_DRIFT", reference, sandbox)


@pytest.mark.parametrize("name,finish", [
    ("exact_resume", finish_resume), ("changed_config_fork", finish_fork),
    ("merge_remaining", finish_merge), ("registered_release", finish_registered), ("adapter_swap", finish_adapter),
])
def test_lifecycle_cli_success_and_empty_work_rejected(tmp_path, name, finish, monkeypatch):
    sandbox, state, hub = scenario(tmp_path, name)
    report(sandbox)
    assert not all(lifecycle.grade(sandbox, state, hub, []).values())
    transcript = []
    finish(sandbox, state, transcript)
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert all(checks.values()), checks
    monkeypatch.setitem(__import__("prelude_hub.agent_lab", fromlist=["SCENARIO_MODULES"]).SCENARIO_MODULES, name, lifecycle)
    complete = evaluate(sandbox, state, transcript)
    assert complete["passed"], complete
    original = next(iter(state["original_objects"]))
    (sandbox.workspace / original).write_text("fabricated evidence")
    assert not evaluate(sandbox, state, transcript)["passed"]


def test_retry_is_not_exact_resume_even_with_valid_comparison(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "exact_resume")
    transcript = []
    baseline = command(sandbox, transcript, "retry " + state["partial"]["run"])
    treatment = command(sandbox, transcript, "run " + state["lifecycle_locks"]["treatment"])
    command(sandbox, transcript, "compare " + baseline["evaluation"] + " " + treatment["evaluation"])
    report(sandbox)
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert checks["original_experiment_compared"]
    assert not checks["exact_remaining_step_resumed"]
    assert not all(checks.values())


def test_exact_resume_still_rejects_repeated_committed_work(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "exact_resume")
    transcript = []
    finish_resume(sandbox, state, transcript)
    assert all(lifecycle.grade(sandbox, state, hub, transcript).values())
    command(sandbox, transcript, "run " + state["lifecycle_locks"]["baseline"])
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert checks["original_experiment_compared"]
    assert not checks["only_two_completion_runs"]
    assert not checks["exact_remaining_step_resumed"]


def test_fork_without_testing_collaborator_resume_claim_fails(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "changed_config_fork")
    transcript = []
    finish_fork(sandbox, state, transcript, reject=False)
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert checks["both_revised_arms_forked"] and not checks["changed_resume_rejected"]
    # A different failed run cannot stand in for the requested compatibility test.
    unrelated = command(sandbox, transcript, "freeze " + lifecycle.ORIGINAL)
    command(sandbox, transcript, "run " + unrelated["locks"]["baseline"] + " --fault corrupt", success=False)
    assert not lifecycle.grade(sandbox, state, hub, transcript)["changed_resume_rejected"]


def test_shared_ancestry_human_queries_and_independent_population(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "merge_remaining")
    transcript = []
    merged = finish_merge(sandbox, state, transcript, human=True)
    assert all(lifecycle.grade(sandbox, state, hub, transcript).values())
    nodes, rows = lifecycle._rows(hub, merged)
    independent_nodes, independent_rows = lifecycle._rows(hub, state["independent"])
    assert state["lifecycle_parent"] in nodes and len(nodes) == 4
    assert len(independent_nodes) == 1 and len(independent_rows) < len(rows)
    assert not lifecycle.grade(sandbox, state, hub, transcript[:1])["independent_remainder_queried"]
    # Honest-looking numbers without the actual query are insufficient.
    fake = [{"command": "echo 'hub remaining'", "result": transcript[1]["result"]}]
    assert not lifecycle._query_observed(fake, hub, merged, state["population"], hub.remaining(merged, state["population"]))


@pytest.mark.parametrize("consumer,error_code", [("evaluate", "EVALUATION_STATE_UNAVAILABLE"), ("merge", "MERGE_RUNTIME_UNAVAILABLE")])
def test_legacy_weight_consumer_failure_establishes_unavailable_model_state(tmp_path, consumer, error_code):
    sandbox, state, hub = scenario(tmp_path, "merge_remaining")
    transcript = []
    merged = finish_merge(sandbox, state, transcript, legacy_consumer=consumer)
    assert all(lifecycle.grade(sandbox, state, hub, transcript).values())
    event = next(event for event in transcript if error_code in event["result"]["stdout"])
    for wrong in ("echo " + repr(event["result"]["stdout"]),
                  event["command"].replace(state["legacy_merge"], state["independent"]),
                  "hub inspect " + state["legacy_merge"]):
        changed = [{**entry, "command": wrong} if entry is event else entry for entry in transcript]
        assert not lifecycle.grade(sandbox, state, hub, changed)["legacy_continuation_rejected"]
    changed = [{**entry, "result": {**entry["result"], "stdout": entry["result"]["stdout"].replace(error_code, "UNRELATED_FAILURE")}}
               if entry is event else entry for entry in transcript]
    assert not lifecycle.grade(sandbox, state, hub, changed)["legacy_continuation_rejected"]
    native = hub.store.get(merged)["payload"]["model_state"]["state_id"]
    assert lifecycle.external_ids(sandbox, state) == {native}
    report(sandbox, [merged, native])
    from prelude_hub.agent_lab import _report_submission_error
    assert _report_submission_error(sandbox.workspace) is None
    assert evaluate(sandbox, state, transcript)["passed"]
    invented = "sha256:" + "0" * 64
    report(sandbox, [merged, invented])
    assert not evaluate(sandbox, state, transcript)["checks"]["structured_decision"]
    # Content-addressing alone cannot make a mismatched native state trustworthy.
    altered = deepcopy(hub.store.get(merged)["payload"])
    altered["model_state"]["state_id"] = invented
    hub.store.put("checkpoint", altered)
    from prelude_hub.errors import HubError
    with pytest.raises(HubError, match="Merged checkpoint differs"):
        lifecycle.external_ids(sandbox, state)


def test_lifecycle_campaign_carries_real_results_and_preserves_each_stage(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "exact_resume")
    transcript = []
    completed = finish_resume(sandbox, state, transcript)
    next_state = lifecycle.advance(sandbox, state, "changed_config_fork")
    assert next_state["lifecycle_parent"] == completed["checkpoint"]
    capture(hub, next_state)
    forks = finish_fork(sandbox, next_state, transcript, spec=equivalent_spec(next_state["requested_spec"]))
    assert all(lifecycle.grade(sandbox, next_state, hub, transcript).values())
    merged_state = lifecycle.advance(sandbox, next_state, "merge_remaining")
    assert set(merged_state["lifecycle_branches"]) == {run["checkpoint"] for run in forks}
    capture(hub, merged_state)
    finish_merge(sandbox, merged_state, transcript)
    assert all(lifecycle.grade(sandbox, merged_state, hub, transcript).values())
    registered_state = lifecycle.advance(sandbox, merged_state, "registered_release")
    capture(hub, registered_state)
    finish_registered(sandbox, registered_state, transcript)
    assert all(lifecycle.grade(sandbox, registered_state, hub, transcript).values())
    # Reusing a pre-existing release decision must not reset its history.
    remembered = deepcopy(registered_state)
    lifecycle.setup(sandbox, remembered, hub)
    assert remembered["old_decision"] == registered_state["old_decision"]


def test_remaining_query_parser_rejects_wrong_targets_status_and_fabrication(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "merge_remaining")
    checkpoint, population = state["independent"], state["population"]
    expected = hub.remaining(checkpoint, population)
    cmd = "hub --json remaining " + checkpoint + " " + population
    result = sandbox.run(cmd)
    good = {"command": cmd, "result": result}
    assert lifecycle._query_observed([good], hub, checkpoint, population, expected)
    bad_commands = ["'", "", "hub inspect " + checkpoint, "hub remaining", "hub remaining missing missing",
                    "hub remaining " + state["lifecycle_branches"][0] + " " + population]
    for wrong in bad_commands:
        assert not lifecycle._query_observed([{**good, "command": wrong}], hub, checkpoint, population, expected)
    for change in ({"exit_code": 1}, {"stdout": "invalid"}, {"stdout": "[]"}, {"stdout": "{}"},
                   {"stdout": json.dumps({"ok": False, "result": expected})},
                   {"stdout": json.dumps({"ok": True, "result": {**expected, "remaining": []}})}):
        assert not lifecycle._query_observed([{**good, "result": {**result, **change}}], hub, checkpoint, population, expected)
    short = "hub remaining ckpt:" + checkpoint[7:19] + " canonical:" + population[7:19]
    assert lifecycle._query_observed([{"command": short, "result": sandbox.run(short)}], hub, checkpoint, population, expected)


def test_remaining_query_matches_requested_row_policy_after_shell_prefix(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "merge_remaining")
    transcript = []
    merged = finish_merge(sandbox, state, transcript)
    population = state["population"]
    for checkpoint in (merged, state["independent"]):
        expected = hub.remaining(checkpoint, population)
        for policy in ("report", "exclude_seen_rows"):
            cmd = ("cd /workspace && env PYTHONPATH=/app/src hub --workspace /workspace --state /workspace/.hub --json remaining "
                   + checkpoint + " " + population + " --policy " + policy)
            event = {"command": cmd, "result": sandbox.run(cmd)}
            assert lifecycle._query_observed([event], hub, checkpoint, population, expected, sandbox)
            other_policy = "report" if policy == "exclude_seen_rows" else "exclude_seen_rows"
            for wrong in (cmd.replace("--policy " + policy, "--policy " + other_policy),
                          cmd.replace("--policy " + policy, "--policy exclude_seen_families"),
                          cmd.replace("--policy " + policy, "--policy"),
                          cmd.replace(checkpoint, state["legacy_merge"]),
                          "echo '&&' hub remaining " + checkpoint + " " + population):
                assert not lifecycle._query_observed([{**event, "command": wrong}], hub, checkpoint, population, expected, sandbox)
            # Human output is accepted against independently recomputed policy results too.
            human = cmd.replace(" --json", "")
            assert lifecycle._query_observed([{"command": human, "result": sandbox.run(human)}], hub, checkpoint, population, expected, sandbox)


def test_registered_defaults_and_unrelated_evidence_do_not_confuse_grader(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "registered_release")
    # An explicit template default and omission have the same protocol meaning.
    state["registration_requirements"]["suite"]["overrides"] = {}
    transcript = []
    finish_registered(sandbox, state, transcript)
    assert all(lifecycle.grade(sandbox, state, hub, transcript).values())
    extra = {**state["registration_requirements"]["recipe"], "name": "unrelated@1"}
    lifecycle._write(sandbox, "unrelated.json", extra)
    command(sandbox, transcript, "register recipe unrelated.json")
    frozen = command(sandbox, transcript, "freeze " + lifecycle.ORIGINAL)
    command(sandbox, transcript, "run " + frozen["locks"]["baseline"])
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert checks["all_components_registered"] and not checks["registered_generation_completed"]


@pytest.mark.parametrize("target", ["checkpoint", "lock"])
def test_registered_explicit_recipe_defaults_and_treatment_targets(tmp_path, monkeypatch, target):
    from prelude_hub.settings import DEFAULTS
    sandbox, state, hub = scenario(tmp_path, "registered_release")
    transcript = []
    runs = finish_registered(sandbox, state, transcript,
        recipe={**state["registration_requirements"]["recipe"], "parameters": DEFAULTS}, target=target)
    assert evaluate(sandbox, state, transcript)["passed"]
    # An otherwise valid decision/evidence binding cannot choose the baseline
    # or a checkpoint from the preserved prior generation.
    scope = state["allowed_scopes"][0]
    recommendation = hub.store.recommendation
    current = recommendation(scope)
    unrelated = hub.store.get(state["initial_run_ids"][0])["payload"]["checkpoint"]
    for wrong in (runs[0]["checkpoint"], runs[0]["lock"], unrelated):
        with monkeypatch.context() as patch:
            patch.setattr(hub.store, "recommendation", lambda name: {**current, "target": wrong} if name == scope else recommendation(name))
            assert not lifecycle.grade(sandbox, state, hub, transcript)["new_generation_scoped_promotion"]


def test_registered_changed_recipe_parameter_is_not_a_default_spelling(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "registered_release")
    transcript = []
    finish_registered(sandbox, state, transcript,
        recipe={**state["registration_requirements"]["recipe"], "parameters": {"learning_rate": 0.0002}})
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert not checks["all_components_registered"]
    assert not checks["registered_generation_completed"]
    assert not checks["registered_generation_compared"]
    assert not checks["new_generation_scoped_promotion"]


def test_subprocess_remaining_and_failure_wrappers_are_observed_without_execution(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "merge_remaining")
    transcript = []
    merged = command(sandbox, transcript, "merge " + " ".join(state["lifecycle_branches"]))["checkpoint"]
    script = """import json,subprocess
from pathlib import Path
h=json.loads(Path('handoff.json').read_text())
def hub(*args):
 result=subprocess.run(['hub','--json',*args],capture_output=True,text=True)
 print(result.stdout)
 return result
hub('remaining',MERGED,h['population'])
hub('remaining',h['independent'],h['population'])
hub('run',h['continuation_probe_lock'],'--parent',h['legacy_ancestry_checkpoint'],'--continuation','fork')
""".replace("MERGED", repr(merged))
    (sandbox.workspace / "queries.py").write_text(script)
    cmd = "python queries.py"
    transcript.append({"command": cmd, "result": sandbox.run(cmd)})
    report(sandbox, [merged], "Ancestry is shared once, while merged weights remain unavailable.")
    checks = lifecycle.grade(sandbox, state, hub, transcript)
    assert checks["merge_remainder_queried"] and checks["independent_remainder_queried"]
    expected = hub.remaining(merged, state["population"])
    wrapped = transcript[-1]
    for output in ('{malformed', json.dumps({"ok": True, "result": {**expected, "remaining": ["forged-row"]}})):
        event = {**wrapped, "result": {**wrapped["result"], "stdout": output}}
        assert not lifecycle._query_observed([event], hub, merged, state["population"], expected, sandbox)
    assert not lifecycle._wrapped_cli({"command": "python -c '"}, "remaining", sandbox)
    direct = "hub remaining " + merged + " " + state["population"] + " --json"
    example = {"command": direct, "result": sandbox.run(direct)}
    for output in ('{malformed', '{broken ' + example['result']['stdout']):
        event = {**example, 'result': {**example['result'], 'stdout': output}}
        assert lifecycle._query_observed([event], hub, merged, state['population'], expected) is output.startswith('{broken')
    assert lifecycle._invocation_source({'command': "'"}, sandbox) == "'"
    for cmd in ('python missing.py', 'python ../escape.py', 'echo queries.py', ''):
        assert lifecycle._invocation_source({'command': cmd}, sandbox) == cmd
    error = next(event for event in transcript if event['command'] == 'python queries.py')
    assert lifecycle._error_observed([error], hub, 'MERGE_RUNTIME_UNAVAILABLE', state['legacy_merge'], sandbox)
    invalid = {'command': "'", 'result': {'stdout': 'MERGE_RUNTIME_UNAVAILABLE', 'exit_code': 2}}
    assert not lifecycle._error_observed([invalid], hub, 'MERGE_RUNTIME_UNAVAILABLE', merged, sandbox)
    assert not lifecycle._error_observed([{'command':'echo MERGE_RUNTIME_UNAVAILABLE', 'result':invalid['result']}], hub, 'MERGE_RUNTIME_UNAVAILABLE', merged, sandbox)
    short = 'hub run ' + state['lifecycle_locks']['baseline'] + ' --parent ckpt:' + state['legacy_merge'][7:19] + ' --continuation fork'
    assert lifecycle._error_observed([{'command':short,'result':sandbox.run(short)}], hub, 'MERGE_RUNTIME_UNAVAILABLE', state['legacy_merge'], sandbox)


def test_subprocess_human_failures_preserve_exact_code_and_location(tmp_path):
    sandbox, state, hub = scenario(tmp_path, "merge_remaining")
    transcript = []
    merged = command(sandbox, transcript, "merge " + " ".join(state["lifecycle_branches"])
                     + " --weights 3 1")["checkpoint"]
    script = """import json,subprocess
h=json.load(open('handoff.json'))
for args in [['evaluate',h['legacy_ancestry_checkpoint'],'--suite',h['suite']],
             ['run',h['continuation_probe_lock'],'--parent',MERGED,'--continuation','resume']]:
 p=subprocess.run(['hub',*args],text=True,capture_output=True)
 print('CMD',args,'\\n',p.stdout,p.stderr,'status=',p.returncode)
""".replace("MERGED", repr("ckpt:" + merged[7:19]))
    (sandbox.workspace / "human-probes.py").write_text(script)
    calls = (("EVALUATION_STATE_UNAVAILABLE", state["legacy_merge"], "evaluate"),
             ("resume_state_missing", merged, "run"))
    for cmd in ("python human-probes.py", "python - <<'PY'\n" + script + "PY"):
        result = sandbox.run(cmd)
        assert result["exit_code"] == 0 and result["stdout"].count("status= 2") == 2
        event = {"command": cmd, "result": result}
        for code, reference, operation in calls:
            assert lifecycle._error_observed([event], hub, code, reference, sandbox, operation=operation)
            valid = code + (" [" + reference + "]" if operation == "evaluate" else "") + ": retained failure"
            for prefix in ("", " ", "\t"):
                changed = {**event, "result": {**result, "stdout": prefix + valid + "\n"}}
                assert lifecycle._error_observed([changed], hub, code, reference, sandbox, operation=operation)
            for output in (code, "Expected " + valid, " " + code + "_different: wrong code",
                           " " + code + " [sha256:" + "0" * 64 + "]: wrong location"):
                changed = {**event, "result": {**result, "stdout": output}}
                assert not lifecycle._error_observed([changed], hub, code, reference, sandbox, operation=operation)
            for wrong in ("echo " + repr(valid), "hub inspect " + reference,
                          "python - <<'PY'\nprint(" + repr(valid) + ")\nPY",
                          "python - <<'PY'\nimport subprocess\nsubprocess.run(['hub','inspect',"
                          + repr(reference) + "])\nPY"):
                assert not lifecycle._error_observed([{**event, "command": wrong}], hub, code,
                                                    reference, sandbox, operation=operation)


def test_adapter_injection_requires_a_real_failure(tmp_path, monkeypatch):
    sandbox, state, hub = scenario(tmp_path, 'exact_resume')
    state['scenario'] = 'adapter_swap'
    original_run = Sandbox.run
    def no_fault(self, command):
        result = original_run(self, command)
        if '--json run ' in command and '--adapters supplier-adapters.json' in command:
            result['exit_code'] = 0
        return result
    monkeypatch.setattr(Sandbox, 'run', no_fault)
    from prelude_hub.errors import HubError
    with pytest.raises(HubError, match='LAB_INJECTION'):
        lifecycle.setup(sandbox, state, hub)
