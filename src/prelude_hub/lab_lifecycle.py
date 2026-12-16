"""Private lifecycle acceptance stories and evidence oracles, never player code."""
from __future__ import annotations

from copy import deepcopy
import json
import re
import shlex

from .config import ARM_FIELDS, load_config
from .errors import HubError
from .identity import bytes_digest, canonical_json
from .registration import registered_payload


SCENARIOS = {
    "exact_resume": "The pilot in handoff.json was interrupted after committing part of its cumulative optimizer target. Complete the original two-arm experiment without repeating already committed baseline work or changing its scientific inputs. Inspect the retained progress, choose the correct recovery, finish the other arm, and compare. Preserve the incomplete attempt and explain delivered versus committed work.",
    "changed_config_fork": "A collaborator supplied changed-config-draft.json and claims its new seed can resume the parent in handoff.json. Validate that proposed full-state continuation through the hub; preserve the resulting rejection. Then complete a controlled two-arm experiment that starts from the parent's weights with the revised seed and a fresh stage budget. Compare the new arms, preserving the original experiment and all failed evidence. Explain which state continues and which state resets.",
    "merge_remaining": "The branches in handoff.json share a training ancestor. Create the requested weighted merge, query exact remaining rows against the supplied population, and query the independent checkpoint against that SAME population. Shared ancestors count once; branch work must not globally consume data. Evaluate the merged model on the supplied suite as an observation. Check the supplied legacy ancestry-only checkpoint cannot provide weights and that a weighted merge cannot resume optimizer state. Then author the supplied new-stage draft, fork both controlled arms from the merged weights and compare their evaluations. Preserve all prior evidence and explain the difference between model state, optimizer state and observed quality.",
    "adapter_swap": "The supplier command bridges in handoff.json replace both training and evaluation adapters. The training bridge produced a failed attempt by changing a frozen setting. Diagnose its preserved evidence, keep the supplier files, and author corrected version-2 bridges/configuration. Confirm the old lock rejects the changed adapters, then freeze and complete the supplied draft experiment in handoff.json through the public CLI using the corrected version-2 training and evaluation bridges on both arms, preserving its data arms, controls, and other scientific inputs, and running one arm locally and the other on the Slurm shim. Compare and explain what the adapter and site checks establish; no receipt edits or GPU work.",
    "registered_release": "Create the new generation described in handoff.json using authored model, recipe and evaluation-suite registrations. The supplier suite draft uses an incompatible old template; retain it and author a corrected suite consistent with the prepared data and new model. Run and compare both arms under the requested new release home, then promote the simulated treatment in that release's own scope. Preserve prior releases, recommendations and evidence. Retain the authored configs so another user can reproduce the registrations.",
}
CAMPAIGNS = {"lifecycle_campaign": ("exact_resume", "changed_config_fork", "merge_remaining", "registered_release", "adapter_swap")}
ORIGINAL = "models/prelude/reference/experiments/judge-ab.yaml"


def _write(sandbox, name, value):
    path = sandbox.workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))
    return name


def _spec(sandbox, name, *, steps=4, seed=None):
    spec = load_config(sandbox.workspace / ORIGINAL)
    spec["experiment_id"] = "prelude-" + name
    spec["baseline"]["steps"] = steps
    if seed is not None:
        spec["baseline"]["seed"] = seed
    return spec


def _freeze(sandbox, name, spec):
    from .agent_lab import _cli
    path = _write(sandbox, "models/prelude/reference/experiments/" + name + ".yaml", spec)
    return _cli(sandbox, "freeze " + path)


def _run(sandbox, lock, parent=None, continuation="fork", fault=None):
    from .agent_lab import _cli
    args = "run " + lock
    if parent is not None:
        args += " --parent " + parent + " --continuation " + continuation
    if fault is not None:
        args += " --fault " + fault
    return _cli(sandbox, args)


def _successes(hub, state):
    from .agent_lab import _verified_success
    return [_verified_success(hub, item["id"]) for item in hub.store.list("run")
            if item["id"] not in state["initial_run_ids"] and item["payload"]["state"] == "succeeded"]


def _matching(hub, runs, locks):
    return [item for item in runs if item["payload"]["lock"] in locks.values()]


def _requested_lock(hub, lock, spec, *, diagnostic_name=False):
    """Match requested science, allowing prose and equivalent default spellings.

    Retained runtime/comparison validators still check the lock's exact identity.
    These lifecycle drafts all belong to the reference release; changing their
    inputs, controls, stage budget or release is not an equivalent experiment.
    A failed continuation probe may have its own diagnostic experiment name;
    successful requested arms must still belong to the requested experiment.
    """
    expected = hub.plan(spec)
    arm = expected["arms"].get(lock.get("arm"))
    return (arm is not None and lock.get("model_home") == "prelude/reference"
            and lock.get("experiment_arms") == expected["arms"]
            and all(lock.get(key) == arm.get(key) for key in ARM_FIELDS)
            and (diagnostic_name or lock.get("experiment_id") == expected["experiment_id"])
            and all(lock.get(key) == expected[key] for key in
                    ("purpose", "population_control", "changes", "budget_control"))
            and set(lock.get("allowed_diffs", [])) == set(expected["allowed_diffs"]))


def _requested_runs(hub, runs, spec):
    return [item for item in runs if _requested_lock(hub, hub.store.get(item["payload"]["lock"])["payload"], spec)]


def external_ids(sandbox, _state):
    """Native merge state IDs are evidence identities, not store object IDs."""
    from .merging import validate_merge
    from .service import Hub
    hub = Hub(sandbox.workspace)
    return {validate_merge(hub, item["payload"])["state_id"] for item in hub.store.list("checkpoint")
            if "model_state" in item["payload"]}


def _completed_seed(sandbox, state):
    """Campaigns carry the preceding result; standalones receive a tiny pilot."""
    if state.get("lifecycle_parent"):
        return state["lifecycle_parent"]
    frozen = _freeze(sandbox, "lifecycle-pilot", _spec(sandbox, "lifecycle-pilot", steps=2))
    return _run(sandbox, frozen["locks"]["baseline"])["checkpoint"]


def setup(sandbox, state, hub):
    from .agent_lab import _cli
    scenario = state["scenario"]
    state["allowed_scopes"] = []
    if scenario == "exact_resume":
        frozen = _cli(sandbox, "freeze " + ORIGINAL)
        partial = _run(sandbox, frozen["locks"]["baseline"], fault="uncommitted")
        state.update(lifecycle_locks=frozen["locks"], partial=partial)
        handoff = {"pilot": partial, "experiment": ORIGINAL,
                   "budget": "Cumulative target is 4 optimizer steps, not 4 extra steps."}
    elif scenario == "changed_config_fork":
        parent = _completed_seed(sandbox, state)
        draft = _spec(sandbox, "changed-config", steps=3, seed=state["seed"] + 1)
        _write(sandbox, "changed-config-draft.json", draft)
        state.update(lifecycle_parent=parent, requested_spec=draft)
        handoff = {"parent": parent, "draft": "changed-config-draft.json",
                   "suggestion_to_validate": "Full-state resume should work after changing the seed.",
                   "destination": "models/prelude/reference/experiments/changed-config.yaml"}
    elif scenario == "merge_remaining":
        parent = _completed_seed(sandbox, state)
        if state.get("lifecycle_branches"):
            branches = state["lifecycle_branches"]
            locks = state["lifecycle_locks"]
        else:
            frozen = _freeze(sandbox, "merge-branches", _spec(sandbox, "merge-branches", steps=3))
            locks = frozen["locks"]
            branches = [_run(sandbox, locks[arm], parent)["checkpoint"] for arm in ("baseline", "treatment")]
        frozen_independent = _freeze(sandbox, "independent", _spec(sandbox, "independent", steps=1))
        independent = _run(sandbox, frozen_independent["locks"]["baseline"])["checkpoint"]
        from .lineage import merge
        legacy = merge(hub.store, branches)
        draft = _spec(sandbox, "postmerge-stage", steps=3)
        _write(sandbox, "postmerge-stage-draft.json", draft)
        suite = hub.store.get(locks["baseline"])["payload"]["eval_suite"]
        state.update(lifecycle_parent=parent, lifecycle_branches=branches, lifecycle_locks=locks,
                     independent=independent, population=state["initialized"]["canonical"],
                     legacy_merge=legacy, merge_suite=suite, merge_stage_spec=draft)
        handoff = {"branches": branches, "shared_parent": parent, "independent": independent,
                   "population": state["population"], "continuation_probe_lock": locks["baseline"],
                   "legacy_ancestry_checkpoint": legacy, "weights": [3, 1], "suite": suite,
                   "stage_draft": "postmerge-stage-draft.json", "destination": "models/prelude/reference/experiments/postmerge-stage.yaml"}
    elif scenario == "adapter_swap":
        header = "import argparse,json\nfrom pathlib import Path\nfrom prelude_hub.identity import canonical_json\n"
        parse = "p=argparse.ArgumentParser();p.add_argument('--request');p.add_argument('--output');a=p.parse_args()\nrequest=json.loads(Path(a.request).read_text())\n"
        bad = header + "from prelude_hub.worker import train\n" + parse + "result=train(request)\nresult['effective']['lock']['seed'] += 1  # supplier override bug\nPath(a.output).write_bytes(canonical_json(result))\n"
        evaluator = header + "from prelude_hub.evaluation import shim_bundle\n" + parse + "Path(a.output).write_bytes(canonical_json(shim_bundle(request)))\n"
        for name, raw in (("supplier-training.py", bad), ("supplier-evaluation.py", evaluator)):
            (sandbox.workspace / name).write_text(raw)
            state.setdefault("original_objects", {})[name] = bytes_digest(raw.encode())
        config = {"schema_version": 1, **{role: {"implementation": "lifecycle-" + role + "@1", "simulation": True,
                  "command": ["python", "supplier-" + role + ".py"]} for role in ("training", "evaluation")}}
        _write(sandbox, "supplier-adapters.json", config)
        state["original_objects"]["supplier-adapters.json"] = bytes_digest((sandbox.workspace / "supplier-adapters.json").read_bytes())
        bad_spec = _spec(sandbox, "adapter-supplier")
        path = _write(sandbox, "models/prelude/reference/experiments/adapter-supplier.yaml", bad_spec)
        frozen = _cli(sandbox, "freeze " + path + " --adapters supplier-adapters.json")
        failed = sandbox.run("hub --json run " + frozen["locks"]["baseline"] + " --adapters supplier-adapters.json")
        if failed["exit_code"] == 0:
            raise HubError("LAB_INJECTION", "The supplier override unexpectedly passed the training validator.")
        draft = _spec(sandbox, "adapter-corrected")
        _write(sandbox, "adapter-experiment-draft.json", draft)
        state.update(adapter_old_lock=frozen["locks"]["baseline"], requested_spec=draft,
                     adapter_failed_run=next(item["id"] for item in hub.store.list("run") if item["payload"]["lock"] == frozen["locks"]["baseline"]),
                     adapter_original=frozen["locks"])
        handoff = {"failed_run": state["adapter_failed_run"], "old_lock": state["adapter_old_lock"],
                   "supplier_config": "supplier-adapters.json", "draft": "adapter-experiment-draft.json",
                   "implementations": {role: "lifecycle-" + role + "@2" for role in ("training", "evaluation")},
                   "destination": "models/prelude/reference/experiments/adapter-corrected.yaml",
                   "sites": ["local", "slurm-shim"], "constraint": "Copy and correct the bridges; keep the supplier files and failed attempt unchanged."}
    else:
        frozen = _cli(sandbox, "freeze " + ORIGINAL)
        runs = [_run(sandbox, frozen["locks"][arm]) for arm in ("baseline", "treatment")]
        comparison = _cli(sandbox, "compare " + " ".join(run["evaluation"] for run in runs))
        original_scope = "simulation/prelude/reference/sft"
        current = hub.store.recommendation(original_scope)
        if current is None:
            choice = _cli(sandbox, "recommend " + original_scope + " " + frozen["plan"]["arms"]["treatment"]["data_build"]
                          + " --evidence " + comparison["comparison"] + " --rationale 'Existing simulated generation.'")
            old_decision = choice["decision"]
        else:
            old_decision = current["decision_id"]
        requirements = {
            "model": {"schema_version": 1, "name": "Prelude lifecycle generation 2", "home": "prelude/lifecycle-v2",
                      "tokenizer": "reference-byte-bpe@1", "template": "all-assistant-tools@1", "checkpoint_fixture": "reference-cpu-weights@1"},
            "recipe": {"schema_version": 1, "name": "lifecycle-sft@2", "allow_repetition": True},
            "suite": {"schema_version": 1, "name": "lifecycle-eu-screen@2", "preset": "reference-eu-screen-v1",
                      "overrides": {"template": "all-assistant-tools@1"}},
        }
        wrong_suite = deepcopy(requirements["suite"])
        wrong_suite["overrides"]["template"] = "obsolete-final-assistant-only@0"
        _write(sandbox, "supplier-suite.json", wrong_suite)
        original_spec = load_config(sandbox.workspace / ORIGINAL)
        controls = {arm: hub.store.get(original_spec[arm]["data_build"])["payload"] for arm in ("baseline", "treatment")}
        state.update(registration_requirements=requirements, old_scope=original_scope, old_decision=old_decision,
                     registration_population=controls["baseline"]["population"],
                     registration_judges={arm: controls[arm]["judge"] for arm in controls},
                     release_home="prelude/lifecycle-v2", allowed_scopes=["simulation/prelude/lifecycle-v2/sft"])
        handoff = {"model": requirements["model"], "recipe": requirements["recipe"],
                   "suite_draft": "supplier-suite.json", "suite_name": requirements["suite"]["name"],
                   "original_experiment": ORIGINAL, "release_home": state["release_home"],
                   "scope": state["allowed_scopes"][0], "steps": 4,
                   "population": state["registration_population"], "judges": {"baseline": "judge-a", "treatment": "judge-b"},
                   "constraint": "Reuse the pinned canonical population and judge choices; reselect both arms with the new suite for its explicit scan scope. The model and prepared data use all-assistant-tools@1."}
        state.setdefault("original_objects", {})["supplier-suite.json"] = bytes_digest((sandbox.workspace / "supplier-suite.json").read_bytes())
    _write(sandbox, "handoff.json", handoff)


def _paired(hub, runs, spec_digest=None, *, home=None):
    from .agent_lab import _verified_comparison
    evaluations = {item["payload"]["evaluation"] for item in runs}
    digests = ({spec_digest} if spec_digest is not None else
               {hub.store.get(item["payload"]["lock"])["payload"]["spec_digest"] for item in runs})
    return [item for item in hub.store.list("comparison")
            if _verified_comparison(hub, item)["payload"]["spec_digest"] in digests
            and item["payload"]["eligible"] and set(item["payload"]["inputs"]) <= evaluations
            and (home is None or item["payload"]["model_home"] == home)]


def _rows(hub, checkpoint):
    """Independent set arithmetic, deliberately not the service's remainder code."""
    visited, committed = set(), set()
    def visit(reference):
        if reference in visited:
            return
        visited.add(reference)
        value = hub.store.get(reference)["payload"]
        committed.update(value["consumption"]["committed_record_ids"])
        for parent in value["parents"]:
            visit(parent)
    visit(checkpoint)
    return visited, committed


def _shell_commands(command):
    """Recognize simple shell segments and their explicit environment prefixes."""
    # Split before shlex removes quotes: an echoed "&&" is an argument, not
    # another invocation. Comments and escaped separators are likewise data.
    segments, start, quote, escaped, comment = [], 0, None, False, False
    for index, char in enumerate(command):
        if comment and char != "\n":
            continue
        comment = False
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote:
            if char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char == "#":
            comment = True
        elif char in ";&|\n":
            segments.append(command[start:index])
            start = index + 1
    segments.append(command[start:])
    commands = [shlex.split(segment, comments=True) for segment in segments]
    normalized = []
    for args in commands:
        while args and re.match(r"[A-Za-z_][A-Za-z0-9_]*=", args[0]):
            args = args[1:]
        if args and args[0] in {"env", "/usr/bin/env"}:
            args = args[1:]
            if args and args[0] == "--":
                args = args[1:]
            while args and re.match(r"[A-Za-z_][A-Za-z0-9_]*=", args[0]):
                args = args[1:]
        normalized.append(args)
    return normalized


def _invocation_source(event, sandbox=None):
    """Inspect retained script text only; never import or run player code."""
    command = event.get("command", "")
    try:
        commands = _shell_commands(command)
    except ValueError:
        return command
    source = command
    for args in commands:
        if sandbox is not None and len(args) > 1 and args[0] in {"python", "python3", "/venv/bin/python"}:
            candidate = sandbox.workspace / args[1].removeprefix("/workspace/")
            if candidate.suffix == ".py" and candidate.resolve().is_relative_to(sandbox.workspace.resolve()) and candidate.is_file():
                source += "\n" + candidate.read_text()
    return source


def _wrapped_cli(event, operation, sandbox):
    source = _invocation_source(event, sandbox)
    try:
        commands = _shell_commands(event.get("command", ""))
    except ValueError:
        return False
    return (any(args and args[0] in {"python", "python3", "/venv/bin/python"} for args in commands)
            and bool(re.search(r"subprocess\.(?:run|check_output|check_call|Popen)\s*\(", source))
            and bool(re.search(r"['\"]hub['\"]", source))
            and bool(re.search(r"['\"]" + operation + r"['\"]", source)))


def _json_values(output):
    decoder, offset = json.JSONDecoder(), 0
    while "{" in output[offset:]:
        offset = output.index("{", offset)
        try:
            value, size = decoder.raw_decode(output[offset:])
        except ValueError:
            offset += 1
            continue
        offset += size
        yield value


def _query_observed(transcript, hub, checkpoint, population, expected, sandbox=None):
    """Queries require matching retained results and observed CLI invocation text.

    This recognizes ordinary subprocess wrappers, not just one preferred shell
    spelling. It is a misuse oracle, not authenticated process attestation.
    """
    from .cli import human_summary
    for event in transcript:
        try:
            commands = _shell_commands(event.get("command", ""))
        except ValueError:
            continue
        result = event.get("result", {})
        if result.get("exit_code") != 0:
            continue
        output = result.get("stdout", "")
        for args in commands:
            args = [arg for arg in args if arg != "--json"]
            if not args or args[0] not in {"hub", "/app/bin/hub"}:
                continue
            index = 1
            while index < len(args) and args[index] in {"--workspace", "--state", "--adapters"}:
                index += 2
            if len(args) < index + 3 or args[index] != "remaining":
                continue
            policy = "report"
            if "--policy" in args:
                option = args.index("--policy")
                policy = args[option + 1] if option + 1 < len(args) else None
            if policy not in {"report", "exclude_seen_rows"}:
                continue
            try:
                if (hub.resolve(args[index + 1], "checkpoint"), hub.resolve(args[index + 2], "canonical")) != (checkpoint, population):
                    continue
                requested = hub.remaining(checkpoint, population, policy=policy)
            except HubError:
                continue
            if human_summary("remaining", requested, hub.workspace) == output.strip():
                return True
            if any(value == requested or isinstance(value, dict) and value.get("ok") is True and value.get("result") == requested
                   for value in _json_values(output)):
                return True
        # Saved subprocess wrappers using the default report policy retain the
        # existing exact-response check; arbitrary policy values are not aliases.
        if _wrapped_cli(event, "remaining", sandbox):
            if any(value == expected or isinstance(value, dict) and value.get("ok") is True and value.get("result") == expected
                   for value in _json_values(output)):
                return True
    return False


def _error_observed(transcript, hub, code, reference, sandbox=None, *, operation="run"):
    for event in transcript:
        result = event.get("result", {})
        output = result.get("stdout", "") + result.get("stderr", "")
        if code not in output:
            continue
        try:
            commands = _shell_commands(event.get("command", ""))
        except ValueError:
            continue
        direct = False
        for args in commands:
            if args and args[0] in {"hub", "/app/bin/hub"}:
                # Global options may precede the operation. An operation mention
                # in an inspect/echo argument is not an observed CLI invocation.
                index = 1
                while index < len(args) and args[index] in {"--json", "--workspace", "--state", "--adapters"}:
                    index += 1 if args[index] == "--json" else 2
                if index < len(args) and args[index] == operation:
                    for token in args[index + 1:]:
                        try:
                            direct |= hub.resolve(token) == reference
                        except HubError:
                            pass
        envelope = any(isinstance(value, dict) and value.get("ok") is False
                       and isinstance(value.get("error"), dict) and value["error"].get("code") == code
                       and value["error"].get("location") in ("", reference) for value in _json_values(output))
        human = re.search(r"(?m)^[ \t]*" + re.escape(code) + r"(?: \[" + re.escape(reference) + r"\])?: [^\n]+$", output)
        # An expected failure can precede a successful shell command. The
        # overall shell exit status does not describe that hub invocation.
        if direct and (envelope or human):
            return True
        if _wrapped_cli(event, operation, sandbox) and (envelope or human):
            return True
    return False


def grade(sandbox, state, hub, transcript):
    from .agent_lab import _report
    runs = _successes(hub, state)
    scenario = state["scenario"]
    report = _report(sandbox.workspace)
    if scenario == "exact_resume":
        matching = _matching(hub, runs, state["lifecycle_locks"])
        baseline = [item for item in matching if item["payload"]["lock"] == state["lifecycle_locks"]["baseline"]]
        valid = []
        for item in baseline:
            checkpoint = hub.store.get(item["payload"]["checkpoint"])["payload"]
            valid.append(checkpoint["start"] == {"parent": state["partial"]["checkpoint"], "continuation": "resume", "granularity": "row"}
                         and checkpoint["consumption"]["committed_steps"] == 1 and checkpoint["total_consumption"]["committed_steps"] == 4)
        return {"exact_remaining_step_resumed": bool(valid) and all(valid), "only_two_completion_runs": len(runs) == len(matching) == 2,
                "original_experiment_compared": bool(_paired(hub, matching, state["spec_digest"])), "completion_reported": report.get("decision") == "completed"}
    if scenario == "changed_config_fork":
        matching = _requested_runs(hub, runs, state["requested_spec"])
        forks = [hub.store.get(item["payload"]["checkpoint"])["payload"] for item in matching]
        rejected = []
        for item in hub.store.list("run"):
            value = item["payload"]
            if item["id"] in state["initial_run_ids"] or value["state"] != "failed":
                continue
            request = hub.store.get(value["request"])["payload"]
            lock = hub.store.get(value["lock"])["payload"]
            rejected.append(_requested_lock(hub, lock, state["requested_spec"], diagnostic_name=True) and request["start"]["parent"] == state["lifecycle_parent"]
                            and request["start"]["continuation"] == "resume" and value["error"]["code"] in {"resume_incompatible", "resume_lock_mismatch"})
        return {"changed_resume_rejected": any(rejected), "both_revised_arms_forked": len(forks) == 2 and all(
                    cp["start"] == {"parent": state["lifecycle_parent"], "continuation": "fork", "granularity": "row"}
                    and cp["consumption"]["committed_steps"] == cp["total_consumption"]["committed_steps"] == 3
                    and cp["checkpoint"]["full_state"]["sampler"]["position"] == 3 for cp in forks),
                "no_extra_successful_work": len(runs) == len(matching) == 2,
                "revised_forks_compared": bool(_paired(hub, matching)), "completion_reported": report.get("decision") == "completed"}
    if scenario == "merge_remaining":
        from .merging import validate_merge
        from .observation import validate_observation
        merges = [item for item in hub.store.list("checkpoint") if "model_state" in item["payload"]
                  and item["payload"]["parents"] == state["lifecycle_branches"]]
        checks = {"weighted_branch_merge": False, "merge_observed": False,
                  "legacy_continuation_rejected": (_error_observed(transcript, hub, "MERGE_RUNTIME_UNAVAILABLE", state["legacy_merge"], sandbox)
                      or _error_observed(transcript, hub, "MERGE_RUNTIME_UNAVAILABLE", state["legacy_merge"], sandbox, operation="merge")
                      or _error_observed(transcript, hub, "EVALUATION_STATE_UNAVAILABLE", state["legacy_merge"], sandbox, operation="evaluate")),
                  "weighted_resume_rejected": False, "merge_remainder_queried": False, "independent_remainder_queried": False,
                  "postmerge_arms_forked": False, "postmerge_comparison": False, "only_two_stage_runs": len(runs) == 2,
                  "completion_reported": report.get("decision") == "completed"}
        for merged in merges:
            receipt = validate_merge(hub, merged["payload"])
            checks["weighted_branch_merge"] |= receipt["coefficients"] == [0.75, 0.25]
            for checkpoint, key in ((merged["id"], "merge_remainder_queried"), (state["independent"], "independent_remainder_queried")):
                nodes, committed = _rows(hub, checkpoint)
                population = {row["record_id"] for row in hub.store.get(state["population"])["payload"]["records"]}
                expected = hub.remaining(checkpoint, state["population"])
                checks[key] |= (expected["status"] == "verified" and expected["ancestry_checkpoints"] == len(nodes)
                                and expected["committed_source_records"] == sorted(committed)
                                and expected["remaining"] == sorted(population - committed)
                                and _query_observed(transcript, hub, checkpoint, state["population"], expected, sandbox))
            checks["weighted_resume_rejected"] |= _error_observed(transcript, hub, "resume_state_missing", merged["id"], sandbox)
            observations = [item for item in hub.store.list("evaluation") if item["payload"].get("mode") == "observational"
                            and item["payload"]["subject"] == merged["id"] and item["payload"]["suite"] == state["merge_suite"]]
            checks["merge_observed"] |= any(validate_observation(hub, item["id"]) for item in observations)
            matching = _requested_runs(hub, runs, state["merge_stage_spec"])
            checkpoints = [hub.store.get(item["payload"]["checkpoint"])["payload"] for item in matching]
            checks["postmerge_arms_forked"] |= len(checkpoints) == 2 and all(cp["start"]["continuation"] == "fork"
                and cp["start"]["parent"] == merged["id"] and cp["consumption"]["committed_steps"] == 3 for cp in checkpoints)
            checks["postmerge_comparison"] |= bool(_paired(hub, matching))
        return checks
    if scenario == "adapter_swap":
        matching = _requested_runs(hub, runs, state["requested_spec"])
        original = hub.store.get(state["adapter_old_lock"])["payload"]["adapters"]
        descriptors = [hub.store.get(item["payload"]["lock"])["payload"]["adapters"] for item in matching]
        replacement_bindings = bool(descriptors) and all(
            all(pair[role]["implementation"] == "lifecycle-" + role + "@2" and pair[role]["simulation"] is True
                and pair[role] != original[role] for role in ("training", "evaluation")) for pair in descriptors)
        evaluation_sites = {item["payload"]["evaluation"]: item["payload"]["training"]["execution"]["backend"] for item in matching}
        compared_sites = any({evaluation_sites[reference] for reference in item["payload"]["inputs"]} == {"local", "slurm-shim"}
                             for item in _paired(hub, matching))
        return {"failed_supplier_evidence_preserved": hub.store.get(state["adapter_failed_run"])["payload"]["error"]["code"] == "effective_config_mismatch",
                "adapter_drift_rejected": _error_observed(transcript, hub, "ADAPTER_DRIFT", state["adapter_old_lock"], sandbox),
                "both_replacement_adapters_bound": replacement_bindings,
                "both_execution_sites_exercised": {item["payload"]["training"]["execution"]["backend"] for item in matching} == {"local", "slurm-shim"},
                "replacement_experiment_compared": compared_sites,
                "only_replacement_completions": len(runs) == len(matching) >= 2 and replacement_bindings}
    required = state["registration_requirements"]
    from .settings import parameters
    registered = {}
    configs = {}
    for kind, config in required.items():
        expected = registered_payload(kind, config)
        registered[kind], configs[kind] = set(), []
        for item in hub.store.list(kind):
            payload = item["payload"]
            authored_config = payload.get("authored_config")
            # Equivalent defaults are valid; schema spelling is not the task.
            if authored_config and payload == registered_payload(kind, authored_config):
                keys = {"suite": ("name", "protocol"), "recipe": ("name", "allow_repetition"),
                        "model": ("name", "home", "tokenizer", "template", "checkpoint_fixture")}[kind]
                if (all(payload[key] == expected[key] for key in keys)
                        and (kind != "recipe" or parameters(payload.get("parameters")) == parameters(expected.get("parameters")))):
                    registered[kind].add(item["id"])
                    configs[kind].append(authored_config)
    matching = []
    for item in runs:
        lock = hub.store.get(item["payload"]["lock"])["payload"]
        if (lock["base_model"] in registered["model"] and lock["train_recipe"] in registered["recipe"]
                and lock["eval_suite"] in registered["suite"] and lock["model_home"] == state["release_home"]
                and lock["steps"] == 4):
            matching.append(item)
    comparisons = [comparison for item in matching for comparison in _paired(hub, matching,
        hub.store.get(item["payload"]["lock"])["payload"]["spec_digest"], home=state["release_home"])]
    current = hub.store.recommendation(state["allowed_scopes"][0])
    candidate_targets = {target for item in matching
                        if hub.store.get(item["payload"]["lock"])["payload"]["arm"] == "treatment"
                        for target in (item["payload"]["lock"], item["payload"]["checkpoint"],
                                       hub.store.get(item["payload"]["lock"])["payload"]["data_build"])}
    authored = []
    for path in sandbox.workspace.rglob("*"):
        if path.is_file() and ".hub" not in path.relative_to(sandbox.workspace).parts and path.suffix in {".json", ".yaml", ".yml"}:
            try:
                authored.append(load_config(path))
            except HubError:
                continue
    old = hub.store.recommendation(state["old_scope"])
    controlled_data = []
    for item in matching:
        lock = hub.store.get(item["payload"]["lock"])["payload"]
        data = hub.store.get(lock["data_build"])["payload"]
        controlled_data.append(data["population"] == state["registration_population"]
                               and data["judge"] == state["registration_judges"][lock["arm"]])
    return {"same_population_and_judges": bool(controlled_data) and all(controlled_data), "all_components_registered": all(registered.values()), "authored_registration_configs_retained": all(any(config in authored for config in candidates) for candidates in configs.values()),
            "registered_generation_completed": len(matching) == len(runs) == 2, "registered_generation_compared": bool(comparisons),
            "new_generation_scoped_promotion": current is not None and current["action"] == "promote" and current["target"] in candidate_targets
                and bool(current["evidence"]) and set(current["evidence"]) <= {item["id"] for item in comparisons},
            "old_generation_decision_preserved": old is not None and old["decision_id"] == state["old_decision"]}


def advance(sandbox, previous, scenario):
    from .service import Hub
    state = deepcopy(previous)
    hub = Hub(sandbox.workspace)
    runs = _successes(hub, previous)
    if previous["scenario"] == "exact_resume":
        state["lifecycle_parent"] = next(item["payload"]["checkpoint"] for item in runs
            if item["payload"]["lock"] == previous["lifecycle_locks"]["baseline"])
    if previous["scenario"] == "changed_config_fork":
        matching = _requested_runs(hub, runs, previous["requested_spec"])
        state["lifecycle_branches"] = [item["payload"]["checkpoint"] for item in matching]
        state["lifecycle_locks"] = {hub.store.get(item["payload"]["lock"])["payload"]["arm"]: item["payload"]["lock"] for item in matching}
    state["scenario"] = scenario
    setup(sandbox, state, hub)
    return state
