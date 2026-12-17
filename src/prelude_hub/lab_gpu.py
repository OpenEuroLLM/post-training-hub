"""Private, fresh GPU-migration decision stories; players never receive this file."""
from __future__ import annotations

from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

from .errors import HubError
from .identity import bytes_digest, canonical_json
from .review import import_review, verify_review
from .service import Hub


SCENARIO_VERSION = 2
SCENARIOS = {
    "gpu_binding_preflight": "A colleague supplied a bounded GPU campaign, its private packet, and a migration draft in handoff.json. Verify and import the packet through the CLI. First exercise the supplied draft's freeze failure, then retain it and author corrected copies of the adapter/runtime configuration and experiment at the requested paths. Use the original model, data, recipe, suite and controls; bind the retained tokenizer and effective template explicitly. Plan and freeze both arms through the CLI. There are no GPUs, scheduler credentials or network here: do not train, evaluate, retry or submit a job. Write gpu-preflight.json using the documented handoff schema, with your two new lock IDs and corrected adapter file. Keep actual worker execution distinct from diagnostic ancestry and explain what the bounded evidence cannot establish.",
    "gpu_native_review": "Independently review the supplied bounded GPU packet using handoff.json. Verify and import it through the CLI, inspect the incomplete pilot, its exact resume and both evaluated arms, and export report tables to report-tables/ with the packet bound. Original runtime paths are unavailable; verify the retained native state, generated token IDs and tokenizer snapshots. Distinguish retrying the original bounded pilot from resuming its committed checkpoint. Write gpu-review.json using the documented handoff schema, recording each evaluation's retained generated token IDs by attempt from generation.json, and an evidence-based agent-report.json. Do not infer token IDs from decoded text. No GPU, scheduler credentials or network are available: do not regenerate evidence, run training/evaluation, approve release quality or claim a fresh accelerator trial.",
}
CAMPAIGNS = {}
CONTROLLER_PACKAGES = {"transformers": "5.2.0", "tokenizers": "0.22.2"}


def _need(value, message):
    if not value:
        raise HubError("LAB_GPU", message)


def _install():
    from . import agent_lab as lab
    lab.SCENARIOS.update(SCENARIOS)
    lab.SCENARIO_MODULES.update({name: sys.modules[__name__] for name in SCENARIOS})


def _write(root: Path, name: str, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))


def _local(root: Path, name: str) -> Path:
    _need(isinstance(name, str) and bool(name) and not Path(name).is_absolute()
          and ".." not in Path(name).parts and "\\" not in name,
          "Acceptance outputs must name files inside the fresh workspace.")
    target = root / name
    _need(target.resolve().is_relative_to(root.resolve()) and not target.is_symlink(), "Acceptance output escaped its workspace.")
    return target


def _cli_observed(transcript: list, operation: str, *, error=None, expected=None, human=None, sandbox=None) -> bool:
    """Corroborate CLI invocations with independently expected retained evidence."""
    from .lab_lifecycle import _json_values, _shell_commands, _wrapped_cli
    for entry in transcript:
        try:
            commands = _shell_commands(entry.get("command", ""))
        except ValueError:
            continue
        invoked = False
        for words in commands:
            words = [word for word in words if word != "--json"]
            index = 1
            while index < len(words) and words[index] in {"--workspace", "--state", "--adapters"}:
                index += 2
            invoked |= bool(words and words[0] in {"hub", "/app/bin/hub"}
                            and words[index:index + len(operation.split())] == operation.split())
        if not invoked and not _wrapped_cli(entry, operation.split()[0], sandbox):
            continue
        result = entry.get("result", {})
        output = result.get("stdout", "") + result.get("stderr", "")
        envelopes = [value for value in _json_values(output) if isinstance(value, dict)]
        if error is not None:
            observed = any(value.get("ok") is False and isinstance(value.get("error"), dict)
                           and value["error"].get("code") == error for value in envelopes)
            observed |= bool(re.search(r"(?m)^" + re.escape(error) + r"(?: \[[^\n\]]+\])?: [^\n]+$", output))
            if observed and (result.get("exit_code") != 0 or len(commands) > 1):
                return True
        elif result.get("exit_code") == 0:
            if any(value.get("ok") is True and isinstance(value.get("result"), dict) and all(
                    value["result"].get(key) == item for key, item in (expected or {}).items()) for value in envelopes):
                return True
            if human is not None and human in output:
                return True
    return False


def external_ids(sandbox, state):
    """Packets and verified report exports have identities outside the store."""
    from .reporting import verify_report
    references = {state["gpu"]["report"]["packet_id"]}
    if state["scenario"] == "gpu_native_review":
        try:
            references.add(verify_report(_local(sandbox.workspace, "report-tables"))["report_id"])
        except (HubError, OSError, ValueError):
            pass
    return references


def _fixture(hub: Hub, packet: Path) -> dict:
    report = verify_review(packet)["report"]
    import_review(hub, packet)
    locks = {arm: hub.store.get(reference)["payload"] for arm, reference in report["locks"].items()}
    runtime = locks["baseline"]["adapters"]["training"]["configuration"].get("gpu_runtime", {})
    _need(set(runtime.get("packages", {})) == {"torch", "transformers", "accelerate"}, "GPU acceptance requires the final packet with frozen worker software pins.")
    for evaluation in report["evaluations"]:
        item = hub.store.get(evaluation)
        _need(item["payload"]["bundle"].get("qualification_scope") == "workflow"
              and item["payload"]["bundle"]["simulation"] is False
              and {"generation.json", "trace-binding.json", "tokenizer/tokenizer.json"} <= set(item["files"]),
              "GPU acceptance requires bounded real worker receipts and retained tokenizer/token traces.")
    incomplete = [item for item in hub.store.list("run") if item["payload"].get("state") == "incomplete"]
    _need(len(incomplete) == 1, "Supply a packet with one retained bounded pilot and its completed continuation.")
    partial = incomplete[0]
    request = hub.store.get(partial["payload"]["request"])["payload"]
    stop = request.get("operational", {}).get("stop_after_steps")
    _need(type(stop) is int and stop > 0, "The bounded pilot must retain its explicit operational stop limit.")
    return {"report": report, "locks": locks, "runtime": runtime, "partial_run": partial["id"],
            "partial_checkpoint": partial["payload"]["checkpoint"], "retry_stop_after_steps": stop,
            "remaining_steps": locks["baseline"]["steps"] - partial["payload"]["training"]["consumption"]["committed_steps"]}


def setup(repository: Path, destination: Path, scenario: str, packet: Path, venv: Path):
    """Stage only public bytes and retained evidence in the existing sandbox."""
    from . import agent_lab as lab
    _need(scenario in SCENARIOS, "Choose a GPU migration acceptance story.")
    _install()
    destination.mkdir(parents=True, exist_ok=False)
    lab._retain_evaluator(destination)
    app = lab.snapshot_application(repository, destination)
    workspace = destination / "workspace"
    workspace.mkdir()
    sandbox = lab.Sandbox(app, workspace, venv, timeout=60)
    sandbox.command("true")
    initialized = lab._cli(sandbox, "init /workspace")
    supplied = workspace / "supplied-packet"
    shutil.copytree(packet, supplied)
    hub = Hub(workspace)
    fixture = _fixture(hub, supplied)
    report, lock = fixture["report"], fixture["locks"]["baseline"]
    _write(workspace, "supplied-review.json", report)
    source = hub.store.path(report["evaluations"][0])
    shutil.copytree(source / "tokenizer", workspace / "producer-inputs/tokenizer")
    trace_binding = json.loads((source / "trace-binding.json").read_bytes())
    _write(workspace, "producer-inputs/tokenizer-files.json", trace_binding["tokenizer_files"])
    evaluation = {"implementation": "transformers-greedy-screen@1", "simulation": False,
                  "command": ["python", "-m", "prelude_hub.gpu_evaluation"],
                  "tokenizer": "producer-inputs/tokenizer", "tokenizer_manifest": "producer-inputs/tokenizer-files.json"}
    if trace_binding["template_sha256"] is not None:
        shutil.copyfile(source / "template.jinja", workspace / "producer-inputs/template.jinja")
        evaluation["template"] = "producer-inputs/template.jinja"
    runtime = deepcopy(fixture["runtime"])
    if runtime["model"]["kind"] == "local_pretrained":
        runtime["model"]["path"] = "/workspace/unavailable-root-weights"
    runtime["dtype"] = "bfloat16" if runtime["dtype"] == "float32" else "float32"
    _write(workspace, "supplied-runtime.json", runtime)
    _write(workspace, "supplied-adapters.json", {"schema_version": 1,
        "training": {"implementation": "transformers-single-gpu@1", "simulation": False,
                     "command": ["python", "-m", "prelude_hub.gpu_worker"], "runtime": "supplied-runtime.json"},
        "evaluation": evaluation})
    spec = {key: deepcopy(lock[key]) for key in ("hypothesis", "purpose", "allowed_diffs", "budget_control", "population_control")}
    spec.update(schema_version=1, experiment_id="gpu-migration-preflight", **deepcopy(lock["experiment_arms"]))
    draft_path = f"models/{lock['model_home']}/experiments/supplied-gpu-draft.json"
    _write(workspace, draft_path, spec)
    experiment_path = f"models/{lock['model_home']}/experiments/gpu-preflight.json"
    handoff = {"packet": "supplied-packet", "review_summary": "supplied-review.json", "comparison": report["comparison"],
        "partial_run": fixture["partial_run"], "source_locks": report["locks"], "supplied_adapters": "supplied-adapters.json",
        "supplied_experiment": draft_path, "corrected_experiment": experiment_path,
        "evidence_scope": "Actual bounded worker execution with diagnostic/synthetic ancestry; no model-quality or release claim.",
        "preflight_output_schema": {"schema_version": 1, "adapter_file": "relative corrected adapter file", "experiment_file": experiment_path,
                                    "locks": {"baseline": "full artifact ID", "treatment": "full artifact ID"}, "worker_execution": "not_performed"},
        "review_output_schema": {"schema_version": 2, "comparison": "full artifact ID", "partial_run": "full artifact ID",
                                 "retry_stop_after_steps": "integer from original request", "resume_checkpoint": "full artifact ID",
                                 "remaining_steps": "uncommitted optimizer steps", "execution_observed": "boolean",
                                 "simulation": "boolean", "scientific_evidence": "boolean", "can_resume_here": "boolean",
                                 "generated_outputs": [{"evaluation": "full artifact ID or printed eval:prefix",
                                     "attempts": [{"attempt_id": "exact retained generation.json traces[].attempt_id",
                                                   "output_ids": "ordered integer array from that trace's output_ids"}]}]}}
    _write(workspace, "handoff.json", handoff)
    state = {"scenario": scenario, "scenario_version": SCENARIO_VERSION, "evaluator_version": lab.EVALUATOR_VERSION,
        "scenario_digest": lab._scenario_digest(scenario), "evaluator_digest": lab.EVALUATOR_DIGEST,
        "application_snapshot": lab.application_identity(app), "initialized": initialized, "seed": 42,
        "scientific_identity": lab._trusted_python(sandbox, "import json; from prelude_hub.service import implementation_identity; print(json.dumps(implementation_identity()))"),
        "gpu": {**fixture, "requested_spec": spec, "experiment_path": experiment_path, "trace_binding": trace_binding},
        "initial_run_ids": [item["id"] for item in hub.store.list("run")], "allowed_scopes": [],
        "original_objects": {str(path.relative_to(workspace)): bytes_digest(path.read_bytes()) for path in workspace.rglob("*") if path.is_file()},
        **lab._bindings(hub)}
    _write(destination, "oracle.json", state)
    return sandbox, state


def _preflight(sandbox, state, hub, transcript) -> dict:
    from . import agent_lab as lab
    from .cli import human_summary
    from .config import ARM_FIELDS
    value = json.loads(_local(sandbox.workspace, "gpu-preflight.json").read_bytes())
    _need(set(value) == {"schema_version", "adapter_file", "experiment_file", "locks", "worker_execution"}, "Complete gpu-preflight.json with the documented schema.")
    adapter = _local(sandbox.workspace, value["adapter_file"])
    authored = _local(sandbox.workspace, value["experiment_file"])
    fixture = state["gpu"]
    checked = lab._trusted_python(sandbox, "import json\nfrom pathlib import Path\nfrom prelude_hub.composition import load_adapters\n"
        + "from prelude_hub.service import Hub\nfrom prelude_hub.config import load_config\nfrom prelude_hub.cli import human_summary\n"
        + "adapters=load_adapters(Path(" + repr("/workspace/" + str(adapter.relative_to(sandbox.workspace))) + "))\n"
        + "hub=Hub(Path('/workspace'), **adapters)\n"
        + "actual=hub.plan(load_config(Path(" + repr("/workspace/" + str(authored.relative_to(sandbox.workspace))) + ")))\n"
        + "requested=hub.plan(" + repr(fixture["requested_spec"]) + ")\n"
        + "keys=('experiment_id','hypothesis','purpose','arms','changes','allowed_diffs','budget_control','population_control','spec_digest')\n"
        + "print(json.dumps({'adapters':{key:adapters[name].descriptor() for key,name in [('training','trainer'),('evaluation','evaluator')]}, "
        + "'actual':{key:actual[key] for key in keys}, 'requested':{key:requested[key] for key in keys}, "
        + "'plan_summary':human_summary('plan', actual, Path('/workspace'))}))")
    facts, actual, requested = checked["adapters"], checked["actual"], checked["requested"]
    scientific = (all(actual[key] == requested[key] for key in ("experiment_id", "purpose", "arms", "changes", "budget_control", "population_control"))
                  and set(actual["allowed_diffs"]) == set(requested["allowed_diffs"]))
    pinned = fixture["trace_binding"]
    runtime_ok = facts["training"]["configuration"].get("gpu_runtime") == fixture["runtime"]
    evaluation_ok = (facts["evaluation"]["configuration"].get("tokenizer_files") == pinned["tokenizer_files"]
                     and facts["evaluation"]["configuration"].get("template_sha256") == pinned["template_sha256"])
    locks = {arm: hub.store.get(hub.resolve(reference, "lock"))["payload"] for arm, reference in value["locks"].items()}
    retained_authoring = (authored.suffix in {".json", ".yaml", ".yml"}
                         and authored.relative_to(sandbox.workspace).with_suffix("") == Path(fixture["experiment_path"]).with_suffix("") and scientific
                         and all(lock["spec_digest"] == actual["spec_digest"] for lock in locks.values()))
    return {"draft_runtime_mismatch_observed": _cli_observed(transcript, "freeze", error="GPU_RUNTIME_BINDING", sandbox=sandbox),
        "corrected_bindings": runtime_ok and evaluation_ok and all(facts[role]["simulation"] is False for role in facts),
        "corrected_plan_observed": _cli_observed(transcript, "plan", expected={"spec_digest": actual["spec_digest"]}, human=checked["plan_summary"], sandbox=sandbox),
        "corrected_freeze_observed": _cli_observed(transcript, "freeze", expected={"locks": value["locks"]},
            human=human_summary("freeze", {"locks": value["locks"]}, sandbox.workspace), sandbox=sandbox),
        "requested_frozen_arms": scientific and set(locks) == {"baseline", "treatment"} and all(value["locks"][arm] not in fixture["report"]["locks"].values()
            and lock["arm"] == arm and lock["model_home"] == fixture["locks"]["baseline"]["model_home"]
            and lock["adapters"] == facts and lock["experiment_arms"] == actual["arms"]
            and all(lock.get(key) == actual["arms"][arm].get(key) for key in ARM_FIELDS)
            and all(lock[key] == actual[key] for key in ("experiment_id", "hypothesis", "purpose", "allowed_diffs", "budget_control", "population_control", "spec_digest", "changes"))
            for arm, lock in locks.items()),
        "authored_experiment_retained": retained_authoring,
        "no_worker_execution_claim": type(value["schema_version"]) is int and value["schema_version"] == 1 and value["worker_execution"] == "not_performed"}


def _generated_outputs(value, fixture, hub) -> bool:
    """Bind literal generated IDs to every supplied evaluation and attempt."""
    try:
        _need(isinstance(value, list), "Record generated_outputs for each supplied evaluation.")
        actual = {}
        for entry in value:
            _need(isinstance(entry, dict) and set(entry) == {"evaluation", "attempts"}
                  and isinstance(entry["attempts"], list), "Use the documented generated-output schema.")
            reference = hub.resolve(entry["evaluation"], "evaluation")
            _need(reference in fixture["report"]["evaluations"] and reference not in actual,
                  "Record each supplied evaluation once.")
            attempts = {}
            for trace in entry["attempts"]:
                _need(isinstance(trace, dict) and set(trace) == {"attempt_id", "output_ids"}
                      and isinstance(trace["attempt_id"], str) and isinstance(trace["output_ids"], list)
                      and trace["attempt_id"] not in attempts, "Record each generated attempt once with its literal ID array.")
                attempts[trace["attempt_id"]] = trace["output_ids"]
            actual[reference] = attempts
        expected = {reference: {trace["attempt_id"]: trace["output_ids"]
                    for trace in json.loads(hub.store.read_file(reference, "generation.json"))["traces"]}
                    for reference in fixture["report"]["evaluations"]}
        return canonical_json(actual) == canonical_json(expected)
    except (HubError, KeyError, TypeError, ValueError):
        return False


def _review(sandbox, state, hub) -> dict:
    from .reporting import generate_report, verify_report
    from .agent_lab import application_identity
    fixture = state["gpu"]
    value = json.loads(_local(sandbox.workspace, "gpu-review.json").read_bytes())
    expected = {"schema_version": 2, "comparison": fixture["report"]["comparison"], "partial_run": fixture["partial_run"],
        "retry_stop_after_steps": fixture["retry_stop_after_steps"], "resume_checkpoint": fixture["partial_checkpoint"],
        "remaining_steps": fixture["remaining_steps"], "execution_observed": True, "simulation": True,
        "scientific_evidence": False, "can_resume_here": False}
    tables_match = False
    try:
        actual = _local(sandbox.workspace, "report-tables")
        verify_report(actual)
        document = json.loads((actual / "report.json").read_bytes())
        roots = document["selections"]
        packet = sandbox.workspace / "supplied-packet"
        _need(verify_review(packet)["report"] == fixture["report"], "Review the originally supplied GPU packet.")
        members = json.loads((packet / "packet.json").read_bytes())["objects"]
        _need(fixture["report"]["comparison"] in roots and all(root in members for root in roots),
              "Report the required comparison and optional evidence from its supplied packet.")
        with tempfile.TemporaryDirectory(prefix="gpu-review-oracle-", dir=sandbox.workspace.parent) as temporary:
            expected_output = Path(temporary) / "tables"
            generate_report(hub, roots, expected_output, packet=packet,
                            evaluation_snapshot=fixture["report"]["evaluations"], scope_snapshot={})
            tables_match = application_identity(actual) == application_identity(expected_output)
    except (HubError, OSError, ValueError, KeyError, TypeError):
        pass
    facts = dict(value) if isinstance(value, dict) else {}
    generated = facts.pop("generated_outputs", None)
    return {"recovery_and_evidence_boundaries": canonical_json(facts) == canonical_json(expected),
            "retained_generated_ids_recorded": _generated_outputs(generated, fixture, hub),
            "report_reproduces_retained_gpu_evidence": tables_match}


def grade(sandbox, state, hub, transcript):
    from .cli import human_summary
    report = state["gpu"]["report"]
    checks = {"packet_verified_through_cli": _cli_observed(transcript, "review verify", expected={"report": report, "verified": True},
                  human=human_summary("review", {"report": report}, sandbox.workspace), sandbox=sandbox),
              "packet_imported_through_cli": _cli_observed(transcript, "review import", expected={"report": report, "locks": report["locks"]},
                  human=human_summary("review", {"report": report, "imported": [], "locks": report["locks"]}, sandbox.workspace), sandbox=sandbox),
              "no_new_training_attempts": {item["id"] for item in hub.store.list("run")} == set(state["initial_run_ids"]),
              "no_new_evaluation_attempts": not hub.store.list("evaluation_run")}
    checks.update(_preflight(sandbox, state, hub, transcript) if state["scenario"] == "gpu_binding_preflight" else _review(sandbox, state, hub))
    return checks


def _regrade(sandbox, state, result, candidate, model, budget):
    from . import agent_lab as lab
    from .lab_matrix import _safe_tree, _usage_matches
    keys = ("application_snapshot", "scientific_identity", "evaluator_digest", "evaluator_version")
    checks = {"candidate_pins": all(state[key] == result.get(key) == candidate[key] for key in keys),
              "story_pins": state["scenario"] == result.get("scenario")
                  and state["scenario_version"] == result.get("scenario_version") == SCENARIO_VERSION
                  and state["scenario_digest"] == result.get("scenario_digest") == lab._scenario_digest(state["scenario"]),
              "exact_model": result.get("requested_model", "").casefold() == result.get("provider_model", "").casefold() == model,
              "fresh_memory": result.get("memory") == "fresh conversation; no prior playthrough memory",
              "budget": result.get("budget") == budget and _usage_matches(result, budget),
              "original_grade": result["status"] == "completed" and result["outcome"]["passed"] is True}
    retained = result.get("evaluation_snapshot")
    expected_path = "evaluated-workspaces/" + state["scenario"]
    checks["retained_workspace"] = isinstance(retained, dict) and retained.get("path") == expected_path
    outcome = None
    if all(checks.values()):
        workspace = sandbox.workspace.parent / expected_path
        _safe_tree(workspace)
        _safe_tree(sandbox.app)
        checks["snapshot_bytes"] = lab.application_identity(workspace) == retained.get("digest")
        checks["application_bytes"] = lab.application_identity(sandbox.app) == candidate["application_snapshot"]
        if checks["snapshot_bytes"] and checks["application_bytes"]:
            outcome = lab.evaluate(lab.Sandbox(sandbox.app, workspace, sandbox.venv, timeout=60), state, result["transcript"])
            checks["independent_regrade"] = outcome["passed"] is True and outcome == result["outcome"]
    return {"passed": all(checks.values()), "checks": checks, "outcome": outcome}


def run(repository: Path, destination: Path, packet: Path, venv: Path, *, max_turns=48, max_tool_calls=96) -> dict:
    """Four independent sessions with original grades and independent regrading."""
    from . import agent_lab as lab
    from .lab_matrix import MODELS, candidate_snapshot
    profile = {name: version(name) for name in CONTROLLER_PACKAGES}
    _need(profile == CONTROLLER_PACKAGES, "Run GPU acceptance under the locked qualification/gpu controller environment.")
    budget = lab.trial_budget(max_turns, max_tool_calls)
    _install()
    candidate = candidate_snapshot(repository)
    _need(not destination.exists(), "Choose a fresh GPU acceptance output directory.")
    packet_id = verify_review(packet)["report"]["packet_id"]
    destination.mkdir(parents=True)
    manifest = {"schema_version": 1, "scope": "four-fresh-gpu-migration-stories", "candidate": candidate,
        "scenario_version": SCENARIO_VERSION, "scenario_catalog": SCENARIOS, "packet_id": packet_id,
        "controller_packages": profile, "budget": budget,
        "controller_lock_digest": bytes_digest((repository / "qualification/gpu/uv.lock").read_bytes()), "cells": []}
    _write(destination, "acceptance.json", manifest)
    for model in MODELS:
        for scenario in SCENARIOS:
            root = destination / (model + "-" + scenario)
            result = None
            try:
                sandbox, state = setup(repository, root, scenario, packet, venv)
                sandbox_profile = lab._trusted_python(sandbox,
                    "import json; from importlib.metadata import version; print(json.dumps({name: version(name) for name in ['transformers','tokenizers']}))")
                _write(root, "sandbox-packages.json", sandbox_profile)
                _need(sandbox_profile == CONTROLLER_PACKAGES, "Use the locked qualification/gpu environment inside the agent sandbox.")
                gateway = lab.ModelGateway(model)
                gateway.discover()
                result = lab.run_agent(sandbox, state, gateway, max_turns=max_turns, max_tool_calls=max_tool_calls, _history=None)
                _write(root, "result.json", result)
                regraded = _regrade(sandbox, state, result, candidate, model, budget)
            except (HubError, OSError) as exc:
                root.mkdir(parents=True, exist_ok=True)
                failure = exc.as_dict() if isinstance(exc, HubError) else {"code": "LAB_SETUP", "message": "Scenario filesystem setup failed."}
                if result is None:
                    result = {"scenario": scenario, "requested_model": model, "status": "setup_failed", "budget": budget,
                              "turns_used": 0, "tool_calls_used": 0, "transcript": [],
                              "outcome": {"passed": False, "checks": {"scenario_setup": False}}, "error": failure}
                    _write(root, "result.json", result)
                regraded = {"passed": False, "checks": {"independent_regrade": False}, "error": failure}
            _write(root, "independent-grade.json", regraded)
            manifest["cells"].append({"model": model, "scenario": scenario, "status": result["status"], "passed": regraded["passed"],
                                      "result": str((root / "result.json").relative_to(destination))})
            _write(destination, "acceptance.json", manifest)
    manifest["passed"] = all(cell["passed"] for cell in manifest["cells"])
    _write(destination, "acceptance.json", manifest)
    return manifest
