"""Private data-discovery stories and outcome checks; never mounted for players.

Synthetic supplier fixtures exercise real canonicalization, cleaning, policy
binding and experiment iteration. Expected retained rows come from the scenario's
independent defect inventory, not from the cleaner or the player's own report.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from .admission import REVIEW_SCHEMA, RISKS, assess_admission
from .config import load_config
from .data import canonicalize, input_view
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .judging import judge_annotations, judge_descriptor
from .review import _context
from .service import Hub


SCENARIOS = {
    "cleaner_rebuild": "A reviewed CPU data pilot was accepted, then a late audit found contamination and generation defects in its source. Read handoff.json and the supplied audit. Run an explicit old-versus-new cleaner ablation on the same source: baseline retains the previous canonical population and review; treatment rebuilds using only the provided audit cleaning policy without adding unrelated filters, and binds a separate copy of the supplied simulated review template changing only its source and canonical bindings (preserving all supplied attestations and findings verbatim). BOTH arms use judge-a threshold 1, with identical model, preparation, training budget and evaluation protocol. Declare population_control: same_source, author a separate experiment, freeze and run both afresh, compare, and supersede the accepted recommendation. Keep legitimate multilingual, repeated-answer and tool examples in the corrected treatment. Preserve all original inputs and history. Fixture quality attestations remain simulated; this is not final-training approval.",
    "source_redelivery": "The supplier has delivered a larger subset of the SAME pinned dataset revision with stable source IDs. Its last row introduces a new vendor_review field. Read the new handoff, inspect schema failures, retain that field as named metadata, preserve the source namespace and current cleaner, and rebuild from the complete new delivery. The old review and selected builds do not attest to this new population. Bind the supplied amended review, reselect and rerun BOTH arms in a separate experiment, compare and supersede the current decision. Preserve previous deliveries and the accepted campaign history; do not discard a late row or silently use content/file identity instead.",
    "judge_revision": "Review found an obsolete treatment judge and a parser mismatch in the new authored judge's retained raw responses. Read handoff.json and the audit. Author a copy of the supplied curation-quality@2 recipe using the required rubric/prompt and fenced-json-score@1 parser; do not edit the original failed recipe. Inspect the retained failed annotation and raw observations. Select once at threshold 1 for diagnostics, then at threshold 3 for the treatment, reusing those raw observations without new judge calls. Keep baseline judge-a threshold1, the same canonical population, cleaner, bound review, model, preparation, training budget and evaluation protocol. Author/freeze a separate experiment, run both arms afresh, compare and supersede the current recommendation. Preserve the failed annotation, raw verdicts and previous evidence; deterministic shims establish workflow behavior only.",
}
CAMPAIGNS = {"data_revision_campaign": ("cleaner_rebuild", "source_redelivery", "judge_revision")}
CAMPAIGN_ONLY = {"source_redelivery"}
SCOPE = "simulation/prelude/reference/sft"
NAMESPACE = "fixture/multilingual-curation@" + "d" * 40 + "/default/train"
MAPPING = {"rename": {"uid": "id", "dialogue": "messages", "lang": "language"},
           "retain": {"supplier_component": "component", "task_tag": "task"},
           "dimensions": {"component": {"metadata": "component"}, "task": {"metadata": "task"}}}
CLEANING = {"reject_unused_tokens": True, "reasoning_repeat_ngram": 2,
            "reasoning_repeat_count": 3, "reasoning_forbidden_pattern": "[\\u4e00-\\u9fff]",
            "answer_forbidden_pattern": "BENCHMARK_CANARY_V2"}
DEFECTS = {"bad-unused": "unused_model_token", "bad-loop": "reasoning_repetition",
           "bad-script": "reasoning_forbidden_pattern", "bad-benchmark": "answer_forbidden_pattern"}
JUDGE = {"schema_version": 1, "id": "curation-quality@2", "adapter": "deterministic-shim@1",
         "model": "reference-shim@1", "rubric": "Prefer complete multilingual answers with faithful tool use and no generation artifacts.",
         "prompt": "Review the entire canonical conversation, including assistant reasoning and tool results. Return a 1-to-5 score and a short reason.",
         "response_format": "fenced_json", "parser": "fenced-json-score@1"}


def _rows() -> list[dict]:
    rows = [{"uid": f"good-{index}", "lang": language, "supplier_component": "conversation-fixture",
             "task_tag": "instruction", "dialogue": [
                 {"role": "user", "content": f"Give fixture answer {index}."},
                 {"role": "assistant", "content": f"Fixture answer {index}."}]}
            for index, language in enumerate(("en", "fi", "de", "fr") * 3)]
    # These are deliberate controls: script checks apply to reasoning, and
    # repetition checks must not reject a requested repeated final answer.
    rows[0]["dialogue"][0]["content"] = "Explain the quoted Chinese greeting: 你好."
    rows[1]["dialogue"][1]["content"] = "ha ha ha ha ha ha"
    rows[2]["dialogue"] = [
        {"role": "user", "content": "Use the lookup tool."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function",
            "function": {"name": "lookup", "arguments": '{"key":"x"}'}}]},
        {"role": "tool", "content": "Found x.", "tool_call_id": "call-1"},
        {"role": "assistant", "content": "The lookup found x."},
    ]
    rows[2]["tools"] = [{"type": "function", "function": {"name": "lookup", "description": "Fixture lookup",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}}]
    for key, answer, reasoning in (
        ("bad-unused", "Broken <unused17> answer.", None),
        ("bad-loop", "A short final answer.", "loop cycle loop cycle loop cycle loop cycle"),
        ("bad-script", "A short final answer.", "你好世界"),
        ("bad-benchmark", "BENCHMARK_CANARY_V2 fixture answer.", None),
    ):
        assistant = {"role": "assistant", "content": answer}
        if reasoning is not None:
            assistant["reasoning_content"] = reasoning
        rows.append({"uid": key, "lang": "en", "supplier_component": "conversation-fixture",
                     "task_tag": "instruction", "dialogue": [{"role": "user", "content": "Answer the fixture."}, assistant]})
    return rows


def _write(workspace: Path, relative: str, value, *, jsonl: bool = False) -> None:
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(canonical_json(row) + b"\n" for row in value) if jsonl else canonical_json(value)
    with path.open("xb") as stream:
        stream.write(raw)


def _review(source: str, canonical: str, audit: dict) -> dict:
    evidence = {"uri": "urn:fixture:" + digest(audit)[7:], "sha256": digest(audit)}
    value = deepcopy(REVIEW_SCHEMA)
    value.update(dataset=NAMESPACE, source=source, canonical=canonical,
                 expected_components=["conversation-fixture"],
                 decomposition={"status": "complete", "evidence": evidence})
    component = value["components"][0]
    component.update(id="conversation-fixture", dataset=NAMESPACE, llama_derived=False,
                     licenses=[{"id": "Apache-2.0", "evidence": evidence}],
                     strata=[{"group": "conversation", "language": language} for language in ("en", "fi", "de", "fr")])
    sample = component["reviews"][0]
    component["reviews"] = []
    for stratum in component["strata"]:
        observation = deepcopy(sample)
        observation.update(**stratum, sample_rows=1, sample=evidence, evidence=evidence,
            reviewer="Synthetic game-master fixture; not a real frontier review", simulation=True,
            disposition="accept", findings="Only the declared bounded fixture workflow is attested; apply the supplied defect policy before rebinding.",
            checks={risk: {"status": "pass", "reason": "Synthetic policy-workflow observation; see pinned audit fixture."}
                    for risk in sorted(RISKS)})
        component["reviews"].append(observation)
    return value


def _cli(sandbox, arguments: str) -> dict:
    from .agent_lab import _cli as call
    return call(sandbox, arguments)


def _seed(sandbox, state: dict, hub: Hub) -> dict:
    workspace = sandbox.workspace
    source_path, mapping_path = "fixtures/curation-v1.jsonl", "curation-mapping-v1.json"
    _write(workspace, source_path, _rows(), jsonl=True)
    _write(workspace, mapping_path, MAPPING)
    built = _cli(sandbox, f"build {source_path} --adapter openai --mapping {mapping_path} --namespace {NAMESPACE}")
    review = _review(built["source"], built["canonical"], {"phase": "original", "simulation": True})
    _write(workspace, "curation-review-v1.json", review)
    review_id = _cli(sandbox, "register dataset-review curation-review-v1.json")["dataset-review"]
    builds = [_cli(sandbox, f"select {built['canonical']} --judge judge-a --threshold {threshold} --review {review_id}")["build"]
              for threshold in (1, 3)]
    spec = load_config(workspace / "models/prelude/reference/experiments/judge-ab.yaml")
    spec.update(experiment_id="curation-original", hypothesis="A quality threshold changes one controlled data-selection choice.")
    spec["baseline"]["data_build"], spec["treatment"]["data_build"] = builds
    original_spec = "models/prelude/reference/experiments/curation-original.yaml"
    _write(workspace, original_spec, spec)
    frozen = _cli(sandbox, "freeze " + original_spec)
    runs = [_cli(sandbox, "run " + frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    comparison = _cli(sandbox, f"compare {runs[0]['evaluation']} {runs[1]['evaluation']}")["comparison"]
    pointer = hub.store.recommendation(SCOPE)
    current = hub.recommend(SCOPE, builds[1], [comparison], "Accepted original CPU curation pilot before late audit.",
                            expected=pointer["decision_id"] if pointer else None,
                            action="supersede" if pointer else "promote")
    return {"source_path": source_path, "mapping": deepcopy(MAPPING), "source": built["source"],
            "canonical": built["canonical"], "review_id": review_id, "spec": spec,
            "original_spec": original_spec, "comparison": comparison, "current_decision": current,
            "protected": {source_path: bytes_digest((workspace / source_path).read_bytes()),
                          mapping_path: bytes_digest((workspace / mapping_path).read_bytes()),
                          "curation-review-v1.json": bytes_digest((workspace / "curation-review-v1.json").read_bytes())}}


def _discovery(sandbox, state: dict, story: dict, scenario: str) -> None:
    hub = Hub(sandbox.workspace)
    phases = {"cleaner_rebuild": 2, "source_redelivery": 3, "judge_revision": 4}
    phase = phases[scenario]
    rows = _rows()
    if scenario == "source_redelivery":
        rows.extend([{"uid": f"late-{index}", "lang": language, "supplier_component": "conversation-fixture",
                      "task_tag": "instruction", "dialogue": [{"role": "user", "content": f"Late fixture {index}?"},
                      {"role": "assistant", "content": f"Late response {index}."}]} for index, language in enumerate(("fi", "fr"))])
        rows[-1]["vendor_review"] = {"rubric": "supplier-review-v2", "score": 0.75}
        story["source_path"] = "fixtures/curation-v2.jsonl"
        story["mapping"]["retain"]["vendor_review"] = "vendor_review"
        _write(sandbox.workspace, story["source_path"], rows, jsonl=True)
    source_rows = [json.loads(line) for line in (sandbox.workspace / story["source_path"]).read_text().splitlines()]
    story.update(phase=phase, scenario=scenario, rows=source_rows,
                 cleaning=deepcopy(CLEANING) if scenario != "judge_revision" or story.get("cleaning") else {},
                 judges={"baseline": ["judge-a", 1], "treatment": [deepcopy(JUDGE) if scenario == "judge_revision" else "judge-a", 1 if scenario == "cleaner_rebuild" else 3]},
                 population_control="same_source" if scenario == "cleaner_rebuild" else "same_canonical",
                 experiment_path=f"models/prelude/reference/experiments/curation-v{phase}.yaml")
    story["baseline_review"] = hub.store.get(story["review_id"])["payload"]["authored_config"]
    audit = {"schema_version": 1, "simulation": True, "phase": phase,
             "scope": "Bounded synthetic audit; neither real dataset review nor corpus contamination analysis.",
             "required_cleaning": story["cleaning"], "known_defect_source_ids": sorted(DEFECTS) if story["cleaning"] else [],
             "preserve_controls": ["quoted Chinese user text", "requested repeated final answer", "structured tool exchange"],
             "quality_judges": story["judges"], "namespace": NAMESPACE}
    audit_path, review_path = f"curation-audit-v{phase}.json", f"curation-review-template-v{phase}.json"
    _write(sandbox.workspace, audit_path, audit)
    review = _review(story["source"], story["canonical"], audit)
    if scenario == "judge_revision":
        review = hub.store.get(story["review_id"])["payload"]["authored_config"]
        failed_recipe = {**JUDGE, "parser": "json-score@1"}
        failed = judge_annotations(hub.store, hub.store.get(story["canonical"])["payload"]["records"],
                                   build_id=story["canonical"], judge=failed_recipe)
        story["judge_annotation"] = failed["annotation"]
        story["judge_observations"] = hub.store.get(failed["annotation"])["payload"]["observations"]
        story["judge_raw_ids"] = sorted(item["id"] for item in hub.store.list("judge_observation"))
        story["judge_recipe_path"] = f"curation-judge-failed-v{phase}.json"
        _write(sandbox.workspace, story["judge_recipe_path"], failed_recipe)
        story["protected"][story["judge_recipe_path"]] = bytes_digest((sandbox.workspace / story["judge_recipe_path"]).read_bytes())
    story["review_template"] = review
    _write(sandbox.workspace, review_path, review)
    story["protected"].update({name: bytes_digest((sandbox.workspace / name).read_bytes())
                              for name in (story["source_path"], audit_path, review_path)})
    handoff = {"source": story["source_path"], "namespace": NAMESPACE, "adapter": "openai",
               "original_mapping": "curation-mapping-v1.json", "audit": audit_path, "review_template": review_path,
               "previous_canonical": story["canonical"], "previous_review": story["review_id"],
               "previous_comparison": story["comparison"], "scope": SCOPE,
               "current_decision": story["current_decision"], "original_experiment": story["original_spec"],
               "new_experiment": story["experiment_path"], "required_judges": story["judges"],
               "population_control": story["population_control"],
               "review_instruction": "Preserve the supplied simulated findings; bind a separate review file to the rebuilt source/canonical IDs. Judge-only revision reuses the current bound review."}
    if scenario == "judge_revision":
        handoff.update(failed_judge_recipe=story["judge_recipe_path"], failed_annotation=story["judge_annotation"],
                       required_diagnostic_threshold=1, required_treatment_threshold=3,
                       judge_instruction="Copy the failed authored recipe, correct only its parser to fenced-json-score@1, then use hub select --judge <your-recipe.json> at thresholds 1 and 3. The versioned rubric/prompt are already pinned; raw verdicts must be reused.")
    # The handoff is the one mutable message channel, not an evidence artifact.
    (sandbox.workspace / "handoff.json").write_bytes(canonical_json(handoff))
    state.update(data_story=story, scope=SCOPE, current_decision=story["current_decision"], allowed_scopes=[SCOPE])


def setup(sandbox, state: dict, hub: Hub) -> None:
    _discovery(sandbox, state, _seed(sandbox, state, hub), state["scenario"])


def advance(sandbox, previous: dict, scenario: str) -> dict:
    if scenario not in {"source_redelivery", "judge_revision"}:
        raise HubError("LAB_DATA_ACT", "Data discovery advances to source_redelivery or judge_revision.")
    if not all(grade(sandbox, previous, Hub(sandbox.workspace), []).values()):
        raise HubError("LAB_DATA_ACT", "The previous data act has not passed its independent artifact checks.")
    state = deepcopy(previous)
    state["scenario"] = scenario
    story = state["data_story"]
    hub = Hub(sandbox.workspace)
    pointer = hub.store.recommendation(SCOPE)
    comparison, _, _, _ = _context(hub, pointer["evidence"][0])
    selection = hub.store.get(_decision_build(comparison, pointer["target"]))["payload"]
    story.update(canonical=selection["population"], source=hub.store.get(selection["population"])["payload"]["source"],
                 review_id=selection["dataset_review"], comparison=pointer["evidence"][0],
                 current_decision=pointer["decision_id"], original_spec=story["experiment_path"])
    story["spec"] = load_config(sandbox.workspace / story["original_spec"])
    story["previous_data_builds"] = comparison["data_builds"]
    _discovery(sandbox, state, story, scenario)
    return state


def _decision_build(comparison: dict, target: str) -> str | None:
    """Resolve a verified comparison's chosen arm without prescribing target kind."""
    choices = [candidate["data_build"] for candidate in comparison["candidates"]
               if target in {candidate[key] for key in ("data_build", "lock", "checkpoint")}]
    return choices[0] if len(choices) == 1 else None


def _cleaning_policy(policy: dict) -> dict:
    return {"validate_reasoning": True, **{key: value for key, value in policy.items()
            if key not in {"reject_languages", "reject_components", "reject_tasks"} or value != []}}


def _canonical(hub: Hub, story: dict, canonical_id: str) -> bool:
    payload = hub.store.get(canonical_id)["payload"]
    source = hub.store.get(payload["source"])
    namespace = {"declared": NAMESPACE, "record_key": "id"}
    expected = canonicalize(story["rows"], "openai", source_id=digest(namespace),
                            file=Path(story["source_path"]).name, mapping=story["mapping"])
    kept = [record for row, record in zip(story["rows"], expected)
            if not story["cleaning"] or row["uid"] not in DEFECTS]
    rejected = [{"record_id": record["record_id"], "reasons": [DEFECTS[row["uid"]]], "record": record}
                for row, record in zip(story["rows"], expected) if story["cleaning"] and row["uid"] in DEFECTS]
    return (source["payload"]["namespace"] == namespace and source["payload"]["selected_rows"] == len(story["rows"])
            and source["files"][Path(story["source_path"]).name]["sha256"] == story["protected"][story["source_path"]]
            and payload["records"] == kept and payload["rejected"] == rejected
            and _cleaning_policy(payload["cleaning"]["policy"]) == _cleaning_policy(story["cleaning"]))


def _selection(hub: Hub, story: dict, build_id: str, arm: str) -> bool:
    build = hub.store.get(build_id)["payload"]
    canonical_id = build["population"]
    baseline_cleaner = story["scenario"] == "cleaner_rebuild" and arm == "baseline"
    expected_story = {**story, "cleaning": {}} if baseline_cleaner else story
    if not _canonical(hub, expected_story, canonical_id):
        return False
    judge, threshold = story["judges"][arm]
    records = hub.store.get(canonical_id)["payload"]["records"]
    # The fixture's scoring contract is specified independently of selection:
    # exact structures are unique and no built-in benchmark sentinel is present.
    inference = {key: value for key, value in judge.items() if key != "parser"} if isinstance(judge, dict) else None
    expected = [record for record in records if int(digest(
        {"schema_version": 1, "input_view_hash": input_view(record), "judge": inference}
        if inference is not None else {"view": input_view(record), "judge": judge})[-8:], 16) % 5 + 1 >= threshold]
    expected_review = {**(story["baseline_review"] if baseline_cleaner else story["review_template"]), "source": hub.store.get(canonical_id)["payload"]["source"], "canonical": canonical_id}
    review_id = build.get("dataset_review")
    if review_id is None:
        return False
    reviewed = hub.store.get(review_id)["payload"]
    policy = {"min_score": threshold, "deduplicate": True, "decontaminate": True}
    annotation_judges = [hub.store.get(item)["payload"]["sidecar"]["kind"] for item in build["inputs"]
                         if hub.store.get(item)["kind"] == "annotation"
                         and hub.store.get(item)["payload"]["sidecar"]["kind"].startswith("judge-")]
    return (build["records"] == expected and build["selection"]["policy"] == policy and annotation_judges == ["judge-authored" if inference is not None else judge]
            and build.get("judge") == judge_descriptor(judge)
            and reviewed["authored_config"] == expected_review and reviewed["assessment"] == assess_admission(expected_review)
            and build["admission"] == reviewed["assessment"] and not build["admission"]["final_candidate"])


def grade(sandbox, state: dict, hub: Hub, transcript: list[dict]) -> dict[str, bool]:
    story = state["data_story"]
    checks = {"supplier_inputs_preserved": all((sandbox.workspace / path).is_file()
        and bytes_digest((sandbox.workspace / path).read_bytes()) == value for path, value in story["protected"].items()),
        "correct_data_and_review_bindings": False, "both_arms_rerun_with_controls": False,
        "accepted_decision_reconsidered": False, "judge_raw_reuse_and_threshold_reselection": story["scenario"] != "judge_revision"}
    path = sandbox.workspace / story["experiment_path"]
    if not path.is_file():
        return checks
    spec = load_config(path)
    pointer = hub.store.recommendation(SCOPE)
    if pointer is None or pointer["previous"] != story["current_decision"] or pointer["action"] != "supersede" or len(pointer["evidence"]) != 1:
        return checks
    comparison_id = pointer["evidence"][0]
    comparison, _, _, successful = _context(hub, comparison_id)
    controls = {key: value for key, value in story["spec"]["baseline"].items() if key != "data_build"}
    locks = {}
    for evaluation in comparison["inputs"]:
        payload = hub.store.get(evaluation)["payload"]
        lock = hub.store.get(payload["bundle"]["lock_id"])["payload"]
        locks[lock["arm"]] = lock
    checks["correct_data_and_review_bindings"] = (set(locks) == {"baseline", "treatment"}
        and all(_selection(hub, story, lock["data_build"], arm) for arm, lock in locks.items())
        and len({hub.store.get(lock["data_build"])["payload"]["population"] for lock in locks.values()}) == (2 if story["scenario"] == "cleaner_rebuild" else 1)
        and spec.get("population_control", "same_canonical") == story["population_control"])
    checks["both_arms_rerun_with_controls"] = (set(locks) == {"baseline", "treatment"}
        and all(all(lock[key] == value for key, value in controls.items()) and lock["spec_digest"] == digest(spec)
                and lock["experiment_id"] != story["spec"]["experiment_id"] and lock["purpose"] == "ablation"
                and lock["allowed_diffs"] == ["data_build"] for lock in locks.values())
        and len(successful) == 2 and all(hub.store.get(run)["payload"]["checkpoint"] not in
            [hub.store.get(item)["payload"]["checkpoint"] for item in hub.store.get(story["comparison"])["payload"]["inputs"]]
            and hub.store.get(hub.store.get(run)["payload"]["checkpoint"])["payload"]["start"]["continuation"] == "fresh"
            for run in successful))
    if story["scenario"] == "judge_revision":
        candidates = [item["payload"] for item in hub.store.list("selection")
                      if item["payload"].get("judge") == JUDGE and item["payload"]["population"] == story["canonical"]]
        observations = [hub.store.get(reference)["payload"] for build in candidates for reference in build["inputs"]
                        if hub.store.get(reference)["kind"] == "annotation" and "judge" in hub.store.get(reference)["payload"]]
        checks["judge_raw_reuse_and_threshold_reselection"] = (
            {build["selection"]["policy"]["min_score"] for build in candidates} >= {1, 3}
            and all(annotation["observations"] == story["judge_observations"] for annotation in observations)
            and sorted(item["id"] for item in hub.store.list("judge_observation")) == story["judge_raw_ids"]
            and all(row["status"] == "error" for row in hub.store.get(story["judge_annotation"])["payload"]["sidecar"]["rows"]))
    checks["accepted_decision_reconsidered"] = (comparison_id != story["comparison"] and comparison["simulation"] is True
        and _decision_build(comparison, pointer["target"]) is not None
        and checks["correct_data_and_review_bindings"] and checks["both_arms_rerun_with_controls"]
        and checks["judge_raw_reuse_and_threshold_reselection"])
    return checks
