"""Complete, fixed-candidate live acceptance; never infer it from partial trials."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import stat
import subprocess
import tempfile
from uuid import uuid4

from . import agent_lab as lab
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .service import implementation_identity
from .store import _read_regular


MODELS = ("gpt-6-luna", "gpt-6.1-terra")


def _need(value: bool, message: str, code: str = "LAB_MATRIX") -> None:
    if not value:
        raise HubError(code, message)


def _safe_tree(root: Path) -> None:
    _need(root.is_dir() and not root.is_symlink(), "Acceptance evidence needs a regular directory.", "LAB_MATRIX_PATH")
    _need(all(stat.S_ISREG(path.lstat().st_mode) or stat.S_ISDIR(path.lstat().st_mode)
              for path in root.rglob("*")), "Acceptance evidence contains a link, pipe or device.", "LAB_MATRIX_PATH")


def _json(path: Path) -> dict:
    try:
        value = json.loads(_read_regular(path))
    except (OSError, ValueError) as exc:
        raise HubError("LAB_MATRIX_READ", "Missing or invalid acceptance JSON.", path.name) from exc
    _need(isinstance(value, dict), "Acceptance JSON must be a mapping.")
    return value


def catalog() -> dict:
    return {"scenario_version": lab.SCENARIO_VERSION, "evaluator_version": lab.EVALUATOR_VERSION,
            "scenarios": dict(sorted(lab.SCENARIOS.items())),
            "standalone": sorted(lab.STANDALONE_SCENARIOS),
            "campaigns": {"release_campaign": list(lab.CAMPAIGN_ACTS),
                          **{name: list(acts) for name, acts in sorted(lab.EXTENSION_CAMPAIGNS.items())}}}


def required_cells(seeds: list[int]) -> list[dict]:
    _need(isinstance(seeds, list) and bool(seeds) and all(type(seed) is int and 0 <= seed <= 2**31 - 1 for seed in seeds)
          and len(set(seeds)) == len(seeds), "Choose distinct integer task seeds between 0 and 2147483647.")
    scenarios = sorted((set(lab.STANDALONE_SCENARIOS) - {"review_author"}) | set(catalog()["campaigns"]))
    cells = []
    for seed in sorted(seeds):
        for index, model in enumerate(MODELS):
            for scenario in [*scenarios, "review_handoff"]:
                cell = {"model": model, "scenario": scenario, "seed": seed,
                        "reviewer_model": MODELS[1 - index] if scenario == "review_handoff" else None}
                cells.append({"id": digest(cell), **cell})
    return cells


def candidate_snapshot(repository: Path) -> dict:
    """Pin material inputs; a later evidence-only Git commit need not change them."""
    try:
        commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True, timeout=10).strip()
        dirty = subprocess.check_output(["git", "-C", str(repository), "status", "--porcelain"], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HubError("LAB_CANDIDATE_GIT", "Freeze acceptance from a committed Git checkout.") from exc
    _need(not dirty, "Commit the candidate before live acceptance; its checkout has changes.", "LAB_CANDIDATE_DIRTY")
    current_evaluator = digest({path.name: bytes_digest(path.read_bytes())
        for path in sorted(Path(lab.__file__).parent.glob("*.py"))
        if path.name == "agent_lab.py" or path.name.startswith("lab_")})
    _need(current_evaluator == lab.EVALUATOR_DIGEST, "The evaluator changed after loading; restart from the frozen candidate.", "LAB_CANDIDATE_DRIFT")
    with tempfile.TemporaryDirectory(prefix="prelude-candidate-") as temporary:
        root = Path(temporary)
        app = lab.snapshot_application(repository, root)
        workspace = root / "workspace"
        workspace.mkdir()
        sandbox = lab.Sandbox(app, workspace, repository / ".venv")
        science = lab._trusted_python(sandbox,
            "import json; from prelude_hub.service import implementation_identity; print(json.dumps(implementation_identity()))")
        _need(science == implementation_identity(), "The grader runtime differs from the candidate runtime.", "LAB_CANDIDATE_DRIFT")
        material = {"application_snapshot": lab.application_identity(app), "scientific_identity": science,
                    "evaluator_digest": current_evaluator, "catalog_digest": digest(catalog()),
                    "scenario_version": lab.SCENARIO_VERSION, "evaluator_version": lab.EVALUATOR_VERSION}
    return {"candidate_id": digest(material), "source_commit": commit, **material}


def _pins(value: dict, candidate: dict, seed: int) -> bool:
    keys = ("application_snapshot", "scientific_identity", "evaluator_digest", "scenario_version", "evaluator_version")
    return type(value.get("seed")) is int and value["seed"] == seed and all(value.get(key) == candidate[key] for key in keys)


def _passed(report: dict) -> bool:
    outcome = report.get("outcome", {})
    checks = outcome.get("checks", {})
    return (report.get("status") == "completed" and outcome.get("passed") is True
            and bool(checks) and all(value is True for value in checks.values()))


def _valid_budget(value: object) -> bool:
    return (isinstance(value, dict) and set(value) == {"max_turns", "max_tool_calls"}
            and all(type(limit) is int and limit > 0 for limit in value.values()))


def _usage_matches(report: dict, budget: dict) -> bool:
    """Count retained provider attempts and tool attempts, including failures."""
    transcript = report.get("transcript")
    if not isinstance(transcript, list):
        return False
    turns, calls = [], 0
    feedback_turns = set()
    last_model = {}
    for entry in transcript:
        if not isinstance(entry, dict):
            return False
        if "model_turn" in entry:
            if (turns and last_model.get("status") == "completed" and turns[-1][0] == 0
                    and len(turns) not in feedback_turns):
                return False
            if type(entry["model_turn"]) is not int or entry["model_turn"] != len(turns) + 1:
                return False
            if set(entry) == {"model_turn", "model_error"}:
                requested = 0
            elif (set(entry) == {"model_turn", "tool_calls_requested", "status"}
                  and type(entry["tool_calls_requested"]) is int and entry["tool_calls_requested"] >= 0):
                requested = entry["tool_calls_requested"]
            else:
                return False
            turns.append([requested, 0])
            last_model = entry
        elif set(entry) == {"turn", "submission_feedback"}:
            feedback = entry["submission_feedback"]
            if (not turns or type(entry["turn"]) is not int or entry["turn"] != len(turns)
                    or len(turns) in feedback_turns or turns[-1][0] != 0 or last_model.get("status") != "completed"
                    or not isinstance(feedback, dict) or set(feedback) != {"code", "message", "location", "hint"}
                    or feedback["code"] != "LAB_REPORT_FORMAT"
                    or not all(isinstance(value, str) and bool(value.strip()) for value in feedback.values())
                    or not (feedback["location"] == "agent-report.json" or feedback["location"].startswith("agent-report.json."))):
                return False
            feedback_turns.add(len(turns))
        elif (set(entry) in ({"turn", "command", "result"}, {"turn", "tool_error"})
              and turns and type(entry["turn"]) is int and entry["turn"] == len(turns)):
            turns[-1][1] += 1
            calls += 1
        else:
            return False
    if len(turns) in feedback_turns:
        if report.get("status") != "report_invalid" or len(turns) != budget["max_turns"]:
            return False
    elif report.get("status") == "report_invalid":
        return False
    return (type(report.get("turns_used")) is int and report["turns_used"] == len(turns)
            and 1 <= len(turns) <= budget["max_turns"]
            and type(report.get("tool_calls_used")) is int and report["tool_calls_used"] == calls <= budget["max_tool_calls"]
            and all(requested == used or (index == len(turns) - 1 and requested > used
                    and report.get("status") == "tool_limit" and calls == budget["max_tool_calls"])
                    for index, (requested, used) in enumerate(turns)))


def _actor_checks(base: Path, oracle_name: str, report: dict, scenario: str, model: str,
                  seed: int, candidate: dict, repository: Path, budget: dict | None = None) -> dict[str, bool]:
    state = _json(base / oracle_name)
    checks = {"pins": _pins(report, candidate, seed) and _pins(state, candidate, seed),
              "scenario": state.get("scenario") == report.get("scenario") == scenario,
              "scenario_digest": state.get("scenario_digest") == report.get("scenario_digest") == lab._scenario_digest(scenario),
              "model": report.get("requested_model", "").casefold() == model
                       and report.get("provider_model", "").casefold() == model,
              "original_grade": _passed(report)}
    if budget is not None:
        checks["budget"] = _valid_budget(report.get("budget")) and report["budget"] == budget
        checks["transcript_usage"] = _usage_matches(report, budget)
    expected_path = "evaluated-workspaces/" + scenario
    retained = report.get("evaluation_snapshot")
    checks["retained_stage"] = isinstance(retained, dict) and retained.get("path") == expected_path
    if not all(checks.values()):
        return checks
    workspace = base / expected_path
    checks["snapshot_bytes"] = lab.application_identity(workspace) == retained.get("digest")
    checks["application_bytes"] = lab.application_identity(base / "app") == candidate["application_snapshot"]
    if checks["snapshot_bytes"] and checks["application_bytes"]:
        outcome = lab.evaluate(lab.Sandbox(base / "app", workspace, repository / ".venv"), state, report.get("transcript", []))
        checks["independent_regrade"] = outcome.get("passed") is True and outcome == report["outcome"]
    return checks


def _cell_checks(root: Path, cell: dict, candidate: dict, repository: Path, budget: dict | None = None) -> dict[str, bool]:
    directory = root / "cells" / cell["id"][7:]
    report = _json(directory / "report.json")
    scenario, model, seed = cell["scenario"], cell["model"], cell["seed"]
    checks = {"candidate": _pins(report, candidate, seed), "scenario": report.get("scenario") == scenario,
              "model": report.get("requested_model", "").casefold() == model and report.get("provider_model", "").casefold() == model,
              "completion": _passed(report)}
    if scenario == "review_handoff":
        actors = report.get("actors", [])
        checks["actor_count"] = len(actors) == 2
        checks["scenario_digest"] = report.get("scenario_digest") == digest([lab._scenario_digest("review_author"), lab._scenario_digest("review_reviewer")])
        checks["reviewer_model"] = (report.get("reviewer_requested_model", "").casefold() == cell["reviewer_model"]
                                    and report.get("reviewer_provider_model", "").casefold() == cell["reviewer_model"])
        for index, (role, actor_scenario, actor_model) in enumerate((
            ("author", "review_author", model), ("reviewer", "review_reviewer", cell["reviewer_model"]))):
            if index < len(actors):
                child = _json(directory / (role + "-report.json"))
                checks[role + ".retained_report"] = child == actors[index]
                checks.update({role + "." + key: value for key, value in _actor_checks(
                    directory / role, "oracle.json", child, actor_scenario, actor_model, seed, candidate, repository, budget).items()})
    elif scenario in catalog()["campaigns"]:
        sequence = catalog()["campaigns"][scenario]
        acts = report.get("acts", [])
        checks["act_count"] = len(acts) == len(sequence)
        checks["scenario_digest"] = report.get("scenario_digest") == digest({"acts": [lab._scenario_digest(name) for name in sequence]})
        for index, name in enumerate(sequence):
            if index < len(acts):
                child = _json(directory / f"act-{index + 1}-report.json")
                checks[f"act{index + 1}.retained_report"] = child == acts[index]
                checks.update({f"act{index + 1}." + key: value for key, value in _actor_checks(
                    directory, f"act-{index + 1}-oracle.json", child, name, model, seed, candidate, repository, budget).items()})
    else:
        checks.update(_actor_checks(directory, "oracle.json", report, scenario, model, seed, candidate, repository, budget))
    return checks


def verify_matrix(repository: Path, root: Path) -> dict:
    """Recheck the complete inventory and every retained stage, without inference."""
    _safe_tree(root)
    manifest = _json(root / "matrix.json")
    schema = manifest.get("schema_version")
    keys = {"schema_version", "candidate", "seeds", "cells", "matrix_id"}
    _need(type(schema) is int and schema in {1, 2} and set(manifest) == keys | ({"budget"} if schema == 2 else set()),
          "Unsupported acceptance matrix schema.")
    budget = manifest.get("budget")
    _need(_valid_budget(budget) if schema == 2 else manifest["candidate"]["evaluator_version"] < 5,
          "Matrices from evaluator version 5 onward must retain explicit positive turn and tool-call limits.")
    cells = required_cells(manifest["seeds"])
    _need(cells == manifest["cells"], "The matrix omits, duplicates or changes required model/scenario cells.")
    _need(manifest["matrix_id"] == digest({key: value for key, value in manifest.items() if key != "matrix_id"}), "Matrix identity does not match its retained plan.")
    current = candidate_snapshot(repository)
    _need({key: value for key, value in manifest["candidate"].items() if key != "source_commit"}
          == {key: value for key, value in current.items() if key != "source_commit"},
          "Matrix and current candidate differ; run a complete new matrix.", "LAB_CANDIDATE_DRIFT")
    expected_directories = {cell["id"][7:] for cell in cells}
    actual_directories = {path.name for path in (root / "cells").glob("*")}
    _need(actual_directories <= expected_directories, "The matrix contains unplanned or duplicate trial directories.")
    results = []
    for cell in cells:
        try:
            checks = _cell_checks(root, cell, current, repository, budget)
            result = {"id": cell["id"], "model": cell["model"], "scenario": cell["scenario"], "seed": cell["seed"],
                      "passed": bool(checks) and all(checks.values()), "checks": checks}
        except (HubError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            result = {"id": cell["id"], "model": cell["model"], "scenario": cell["scenario"], "seed": cell["seed"],
                      "passed": False, "checks": {"readable_complete_evidence": False}, "error": type(exc).__name__}
        results.append(result)
    return {"matrix_id": manifest["matrix_id"], "candidate_id": current["candidate_id"], "required_cells": len(cells),
            "passed_cells": sum(result["passed"] for result in results), "all_passed": all(result["passed"] for result in results),
            "results": results, "inference_repeated": False, "provider_seeded_determinism": False}


def run_matrix(repository: Path, output: Path, *, seeds: list[int] | None = None,
               max_turns: int = lab.DEFAULT_MAX_TURNS, max_tool_calls: int = lab.DEFAULT_MAX_TOOL_CALLS, workers: int = 2) -> dict:
    """One new complete playthrough matrix; failed cells are never overwritten."""
    budget = {"max_turns": max_turns, "max_tool_calls": max_tool_calls}
    _need(type(workers) is int and 1 <= workers <= 8 and _valid_budget(budget),
          "Use 1–8 workers and positive integer turn and tool-call limits.")
    seeds = [42] if seeds is None else seeds
    cells = required_cells(seeds)
    candidate = candidate_snapshot(repository)
    root = output / ("matrix-" + uuid4().hex)
    root.mkdir(parents=True)
    manifest = {"schema_version": 2, "candidate": candidate, "seeds": sorted(seeds), "cells": cells, "budget": budget}
    manifest["matrix_id"] = digest(manifest)
    (root / "matrix.json").write_bytes(canonical_json(manifest))

    def run_cell(cell: dict) -> None:
        destination = root / "cells" / cell["id"][7:]
        scenario, seed = cell["scenario"], cell["seed"]
        try:
            if scenario == "review_handoff":
                report = lab.review_handoff(repository, destination, lab.ModelGateway(cell["model"]),
                    lab.ModelGateway(cell["reviewer_model"]), max_turns=max_turns, max_tool_calls=max_tool_calls, seed=seed)
            elif scenario in catalog()["campaigns"]:
                report = lab.release_campaign(repository, destination, lab.ModelGateway(cell["model"]),
                    max_turns=max_turns, max_tool_calls=max_tool_calls, seed=seed, campaign_name=scenario)
            else:
                sandbox, state = lab.setup_scenario(repository, destination, scenario, seed=seed)
                report = lab.run_agent(sandbox, state, lab.ModelGateway(cell["model"]), max_turns=max_turns, max_tool_calls=max_tool_calls)
        except (HubError, OSError) as exc:
            destination.mkdir(parents=True, exist_ok=True)
            report = {"scenario": scenario, "seed": seed, "requested_model": cell["model"], "status": "setup_failed",
                      "budget": budget, "turns_used": 0, "tool_calls_used": 0, "transcript": [],
                      "outcome": {"passed": False, "checks": {"scenario_setup": False}},
                      "error": exc.as_dict() if isinstance(exc, HubError) else {"code": "LAB_SETUP", "message": "Scenario filesystem setup failed."}}
        (destination / "report.json").write_bytes(canonical_json(report))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_cell, cells))
    result = {"matrix": str(root), "completed_at": datetime.now(timezone.utc).isoformat(), **verify_matrix(repository, root)}
    (root / "summary.json").write_bytes(canonical_json(result))
    return result
