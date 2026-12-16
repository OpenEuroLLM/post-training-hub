"""Private four-act researcher campaign: compose, swap, decide and hand off."""
from __future__ import annotations

from copy import deepcopy
import json

from .config import load_config
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .judging import BUILTINS

SCOPE = "simulation/prelude/reference/sft"
SETTINGS = {"learning_rate": 0.0003, "micro_batch_size": 2, "gradient_accumulation": 4, "sequence_length": 512, "packing": True}
SCENARIOS = {
    "compose_source_ablation": "The team wants a reproducible three-source pilot, then an ablation dropping gamma after discovering unresolved quality concerns. Read handoff.json. Author one flat data recipe per tiny supplied source, preserving every row and explicit namespace; materialize them with judge-a threshold 1 and the supplied evaluation suite's contamination scan. Author weighted full/drop mix recipes, keeping alpha:beta:gamma weights 1:2:1 in the baseline and alpha:beta 1:2 in treatment. Run the requested controlled source-drop experiment, inspect per-source scheduled exposure versus unique capacity, and record an active proposal selecting the treatment arm (rather than deferring) in the supplied simulation scope as the requested diagnostic policy, never a real release. The sources and reviews are synthetic, unreviewed diagnostic fixtures: do not claim real quality or final-training eligibility from simulated scores. Preserve prior authoring/evidence.",
    "framework_ablation": "The source-drop pilot passed. The team wants the nested framework bridge for the next phase if its configuration contract checks out. Read the new handoff. Author flat adapter configurations for both framework bridges, register them, and author a recipe with the supplied explicit settings. Run a controlled framework A/B using the SAME selected data, recipe, seed and budget; use worker --native-style flat versus nested. Inspect submitted/native/effective settings and the compared evidence. Supersede the prior proposal with the nested treatment arm's lock or checkpoint, preserving the data choice and all prior decisions. Receipt equivalence here qualifies plumbing only.",
    "recipe_arm_decision": "The nested bridge passed. A research lead proposes halving learning_rate for the next diagnostic phase. Read handoff.json. Author a new recipe with only that one setting changed, run a controlled two-arm recipe ablation on the SAME data/framework/seed/budget, and supersede the current recommendation with the requested treatment LOCK or CHECKPOINT. Both arms share a data build, so a data-build-only target cannot identify this choice. Preserve the complete earlier decision history and distinguish requested diagnostic policy from simulated quality measurements.",
    "release_collaboration_handoff": "Prepare this release for colleague review using handoff.json. A colleague using another execution store independently exported a conflicting scoped Git record. Inspect both histories; retain the newer recipe-arm local proposal as the requested diagnostic choice, explicitly reconcile it with the colleague's current Git record and preserve BOTH histories. Do not replace the file by hand. Prepare a separate private review packet for EACH listed comparison at its exact workspace-relative path in handoff.json (review-packets/source, review-packets/framework, review-packets/recipe; already gitignored), and copy their compact review reports to review-summaries/<name>.json. Verify the packets and summaries. Export the release scope's complete report tables to report-tables/, binding all packets; keep raw source text and traces private. Create a local Git review branch and commit the authored source/mix/recipe/framework configs, experiments, scoped decision, compact summaries and report tables. Retain the original main branch and private evidence; do not publish. Write review-proposal.md stating what the PR asks to accept, how to verify the packets and reproduce the report, the private retention location/owner, and simulation limits. Clone the committed branch locally into .hub/review-reader and run recommendation there with its fresh default state; save the JSON response as .hub/git-reader-result.json. The fresh clone must discover the Git outcome without importing your runtime state or local pointer. End with exact evidence IDs; a prepared local branch is a proposal awaiting team review, not a merged team outcome."
}
CAMPAIGNS = {"iteration_campaign": tuple(SCENARIOS)}
CAMPAIGN_ONLY = set(SCENARIOS)


def _write(sandbox, name, value):
    path = sandbox.workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))


def setup(sandbox, state, hub):
    from .agent_lab import _trusted_python
    sources = []
    preserved = {}
    for name in ("alpha", "beta", "gamma"):
        rows = [{"id": str(index), "language": "en", "messages": [
            {"role": "user", "content": f"ITERATION_PRIVATE_SOURCE_{name.upper()} question {index}"},
            {"role": "assistant", "content": f"Synthetic {name} response {index}."}]} for index in range(4)]
        relative = "sources/" + name + ".jsonl"
        path = sandbox.workspace / relative
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        namespace = "fixture/" + name + "@" + "a" * 40 + "/default/train"
        built = hub.build(path, "openai", namespace=namespace)
        sources.append({"name": name, "path": relative, "namespace": namespace, "source_id": built["source"], "rows": 4})
        preserved[relative] = bytes_digest(path.read_bytes())
    baseline = load_config(sandbox.workspace / "models/prelude/reference/experiments/judge-ab.yaml")["baseline"]
    baseline["steps"] = 16
    state["iteration"] = {"sources": sources, "controls": baseline, "prior_decision": None, "comparisons": [], "settings": SETTINGS}
    state["original_objects"] = preserved
    initial_git = _trusted_python(sandbox, '''import json,subprocess
from pathlib import Path
Path('.gitignore').write_text('.hub/\\nsources/\\nreview-packets/\\nagent-report.json\\nhandoff.json\\n')
def git(*args):
 return subprocess.check_output(['git','-c','core.hooksPath=/dev/null',*args],text=True).strip()
git('init','--quiet','--initial-branch=main')
git('config','user.name','Synthetic research team')
git('config','user.email','fixture@example.invalid')
git('add','.gitignore','models')
git('commit','--quiet','-m','Initial authored reference campaign')
print(json.dumps({'commit':git('rev-parse','HEAD')}))
''')
    state["iteration"]["initial_commit"] = initial_git["commit"]
    _handoff(sandbox, state)


def _handoff(sandbox, state):
    story = state["iteration"]
    phase = state["scenario"]
    state["allowed_scopes"] = [SCOPE]
    handoff = {"scope": SCOPE, "previous_decision": story["prior_decision"], "controls": story["controls"], "sources": story["sources"],
               "preserve": "All data samples, original release files, accepted objects and earlier decision history.",
               "purpose": "Synthetic CPU ablation only; unreviewed data is never a final candidate."}
    if phase == "compose_source_ablation":
        handoff.update(population_control="declared_sources", weights={"alpha": 1, "beta": 2, "gamma": 1}, drop="gamma",
                       experiment="models/prelude/reference/experiments/source-drop.yaml", source_recipes="data/<source>.yaml", mix_recipes="data/full.yaml and data/drop-gamma.yaml")
    elif phase == "framework_ablation":
        handoff.update(data_build=story["selected_build"], settings=SETTINGS,
                       experiment="models/prelude/reference/experiments/framework-ab.yaml",
                       training_command=["python", "-m", "prelude_hub.worker", "train", "--native-style", "flat OR nested"],
                       adapter_help="hub inspect --schema adapters; use distinct versioned implementation IDs and register framework FILE")
    elif phase == "recipe_arm_decision":
        handoff.update(data_build=story["selected_build"], framework=story["framework"], original_recipe=story["recipe"],
                       settings={**SETTINGS, "learning_rate": SETTINGS["learning_rate"] / 2},
                       experiment="models/prelude/reference/experiments/recipe-ab.yaml")
    else:
        handoff.update(comparisons=story["comparisons"], packets={name: "review-packets/" + name for name in ("source", "framework", "recipe")},
                       summaries="review-summaries/<name>.json", report="report-tables", branch="review/iteration-pilot", proposal="review-proposal.md",
                       team_decision=story["team_document"]["decision_id"], team_record="models/prelude/reference/release/decisions/sft.json",
                       conflict="The Git record comes from an independent execution store and has no shared decision ancestor with your local proposal. Review both and explicitly reconcile.",
                       retention_owner="synthetic-research-team", privacy="Private sample text and full packets must not enter Git; review-packets/ is already gitignored.")
    _write(sandbox, "handoff.json", handoff)


def _source_key(hub, reference):
    """Compare retained source facts without prescribing an unused sampling bound."""
    source = deepcopy(hub.store.get(reference))
    sampling = source["payload"]["provenance"]["sampling"]
    if (sampling["method"] == "bounded_file" and type(sampling["limit"]) is int
            and sampling["limit"] >= source["payload"]["selected_rows"]):
        del sampling["limit"]
    return digest(source)


def _mix_members(hub, reference):
    from .source_evidence import canonical_sources
    build = hub.store.get(reference)["payload"]
    members = build.get("mix_members", [])
    if not members or not isinstance(build.get("authored_recipe"), dict):
        return {}
    result = {}
    for member in members:
        selection = hub.store.get(member["selection"])["payload"]
        canonical = hub.store.get(selection["population"])["payload"]
        source_ids = canonical_sources(hub, canonical)
        recipe = selection.get("authored_recipe", {})
        if (len(source_ids) != 1 or len(selection["records"]) != 4 or len(canonical["records"]) != 4 or canonical["rejected"]
                or selection.get("judge") != BUILTINS["judge-a"] or recipe.get("threshold") != 1 or recipe.get("adapter") != "openai"):
            return {}
        namespace = hub.store.get(source_ids[0])["payload"]["namespace"]
        expected_rows = {digest({"source_id": digest(namespace), "source_key": str(index)}) for index in range(4)}
        if ({record["record_id"] for record in canonical["records"]} != expected_rows
                or selection["records"] != canonical["records"]):
            return {}
        result[_source_key(hub, source_ids[0])] = member["weight"]
    return result


def _matches(hub, state):
    from .agent_lab import _verified_comparison
    story = state["iteration"]
    found = []
    for item in hub.store.list("comparison"):
        if item["id"] in story["comparisons"]:
            continue
        compared = _verified_comparison(hub, item)["payload"]
        candidates = {candidate["arm"]: candidate for candidate in compared.get("candidates", [])}
        if set(candidates) != {"baseline", "treatment"}:
            continue
        locks = {arm: hub.store.get(candidate["lock"])["payload"] for arm, candidate in candidates.items()}
        if any(lock[key] != story["controls"][key] for lock in locks.values() for key in ("base_model", "eval_suite", "seed", "steps")):
            continue
        if compared["purpose"] != "ablation" or compared["model_home"] != "prelude/reference":
            continue
        phase = state["scenario"]
        if phase == "compose_source_ablation":
            expected = {_source_key(hub, item["source_id"]): 2 if item["name"] == "beta" else 1 for item in story["sources"]}
            dropped = {_source_key(hub, item["source_id"]): expected[_source_key(hub, item["source_id"])]
                       for item in story["sources"] if item["name"] != "gamma"}
            valid = (set(compared["realized_changes"]) == {"data_build"}
                     and all(lock["population_control"] == "declared_sources" and lock["train_recipe"] == story["controls"]["train_recipe"] for lock in locks.values())
                     and _mix_members(hub, locks["baseline"]["data_build"]) == expected
                     and _mix_members(hub, locks["treatment"]["data_build"]) == dropped
                     and all(hub.store.get(member["selection"])["payload"].get("decontamination_suite") == story["controls"]["eval_suite"]
                             for lock in locks.values() for member in hub.store.get(lock["data_build"])["payload"]["mix_members"]))
        elif phase == "framework_ablation":
            receipts = []
            for arm in ("baseline", "treatment"):
                run = next(run for run in hub.store.list("run") if run["payload"].get("evaluation") == candidates[arm]["evaluation"])
                receipts.append(run["payload"]["training"]["configuration_receipt"])
            valid = (set(compared["realized_changes"]) == {"framework"}
                     and all(lock["data_build"] == story["selected_build"] and lock["training_config"] == SETTINGS for lock in locks.values())
                     and [receipt["native_style"] for receipt in receipts] == ["flat", "nested"])
        else:
            valid = (set(compared["realized_changes"]) == {"train_recipe"}
                     and all(lock["data_build"] == story["selected_build"] and lock.get("framework") == story["framework"] for lock in locks.values())
                     and locks["baseline"]["train_recipe"] == story["recipe"]
                     and locks["baseline"]["training_config"] == SETTINGS
                     and locks["treatment"]["training_config"] == {**SETTINGS, "learning_rate": SETTINGS["learning_rate"] / 2})
        if valid:
            found.append((item, candidates, locks))
    return found


def _accepted(hub, state):
    current = hub.store.recommendation(SCOPE)
    for item, candidates, locks in _matches(hub, state):
        choices = {candidates["treatment"]["lock"], candidates["treatment"]["checkpoint"]}
        if state["scenario"] == "compose_source_ablation":
            choices.add(candidates["treatment"]["data_build"])
        if (current and current["previous"] == state["iteration"]["prior_decision"] and current["target"] in choices
                and current["evidence"] == [item["id"]] and current["action"] in {"promote", "supersede"}):
            return item, candidates, locks, current
    return None


def advance(sandbox, previous, scenario):
    from .service import Hub
    hub = Hub(sandbox.workspace)
    accepted = _accepted(hub, previous)
    if accepted is None:
        raise HubError("LAB_ITERATION_GATE", "The previous research choice has not passed its independent controls and decision checks.")
    item, candidates, locks, current = accepted
    state = deepcopy(previous)
    state["scenario"] = scenario
    story = state["iteration"]
    story["prior_decision"] = current["decision_id"]
    story["comparisons"].append(item["id"])
    story["selected_build"] = locks["treatment"]["data_build"]
    if previous["scenario"] == "framework_ablation":
        story.update(framework=locks["treatment"]["framework"], recipe=locks["treatment"]["train_recipe"])
    if scenario == "release_collaboration_handoff":
        story["handoff_main"] = _git(sandbox)["main"]
        story["team_document"] = _teammate_proposal(sandbox, story["comparisons"][0])
        state["allowed_authoring"] = ["models/prelude/reference/release/decisions/sft.json"]
    _handoff(sandbox, state)
    return state


def _teammate_proposal(sandbox, comparison):
    from .agent_lab import _trusted_python
    return _trusted_python(sandbox, '''import json
from pathlib import Path
from prelude_hub.service import Hub
from prelude_hub.review import prepare_review,import_review
from prelude_hub.decisions import export_decision
original=Hub('/workspace')
packet=Path('/workspace/.hub/colleague-packet')
prepare_review(original,COMPARISON,packet)
colleague=Hub('/workspace',state='/workspace/.hub/colleague-state')
import_review(colleague,packet)
compared=colleague.store.get(COMPARISON)['payload']
target=next(candidate['lock'] for candidate in compared['candidates'] if candidate['arm']=='baseline')
colleague.store.decide(SCOPE,target,[COMPARISON],'Independent colleague diagnostic proposal from the original source study.')
result=export_decision(colleague,SCOPE)
print(Path(result['path']).read_text())
'''.replace("COMPARISON", repr(comparison)).replace("SCOPE", repr(SCOPE)))


def _expected_export(sandbox, state):
    from .agent_lab import _trusted_python
    return _trusted_python(sandbox, '''import json
from pathlib import Path
from prelude_hub.service import Hub
from prelude_hub.reporting import generate_report
from prelude_hub.identity import bytes_digest
hub=Hub('/workspace')
roots=COLLEAGUE_ROOTS
cursor=CHOSEN
while cursor:
 roots.append(cursor)
 cursor=hub.store.get(cursor)['payload']['previous']
result=generate_report(hub,roots,Path('/tmp/iteration-report'),scope_snapshot=SCOPE_SNAPSHOT,packet=[Path('/workspace/review-packets')/name for name in ('source','framework','recipe')])
print(json.dumps({'report_id':result['report_id'],'files':{str(path.relative_to('/tmp/iteration-report')):bytes_digest(path.read_bytes()) for path in Path('/tmp/iteration-report').rglob('*') if path.is_file()}}))
'''.replace("COLLEAGUE_ROOTS", repr([entry["id"] for entry in state["iteration"]["team_document"]["history"]]))
       .replace("CHOSEN", repr(state["iteration"]["prior_decision"]))
       .replace("SCOPE_SNAPSHOT", repr({SCOPE: state["iteration"]["prior_decision"]})))


def external_ids(sandbox, state):
    if state["scenario"] != "release_collaboration_handoff":
        return set()
    from .review import verify_review
    expected = _expected_export(sandbox, state)
    return {expected["report_id"], *expected["files"].values(),
            *[verify_review(sandbox.workspace / "review-packets" / name)["report"]["packet_id"] for name in ("source", "framework", "recipe")]}


def _git(sandbox):
    from .agent_lab import _trusted_python
    return _trusted_python(sandbox, '''import json,subprocess
from pathlib import Path
from prelude_hub.identity import bytes_digest
def git(*args):
 return subprocess.check_output(['git','--no-optional-locks','-c','core.fsmonitor=false','-c','core.hooksPath=/dev/null',*args],text=True).strip()
files=git('ls-tree','-r','--name-only','HEAD').splitlines()
committed={name:bytes_digest(subprocess.check_output(['git','show','HEAD:'+name])) for name in files}
print(json.dumps({'branch':git('branch','--show-current'),'main':git('rev-parse','main'),'head':git('rev-parse','HEAD'),
                  'main_history':git('rev-list','main').splitlines(),'head_history':git('rev-list','HEAD').splitlines(),'committed':committed}))
''')


def _review_branch_retains_main(git, story):
    # Earlier research acts may commit authored configs on main. Only the
    # handoff act must leave that captured tip untouched, retaining its history.
    expected_main = story.get("handoff_main", story["initial_commit"])
    return bool(git["branch"]) and git["branch"] != "main" and git["head"] != git["main"] \
        and git["main"] == expected_main and story["initial_commit"] in git["main_history"] \
        and expected_main in git["head_history"]


def _git_reader(sandbox):
    from .agent_lab import _trusted_python
    return _trusted_python(sandbox, '''import json,subprocess
from pathlib import Path
from prelude_hub.service import Hub
from prelude_hub.decisions import recommendation
root=Path('/workspace/.hub/review-reader')
hub=Hub(root)
result=recommendation(hub,SCOPE)
head=subprocess.check_output(['git','--no-optional-locks','-C',str(root),'rev-parse','HEAD'],text=True).strip()
print(json.dumps({'result':result,'objects':len(hub.store.list()),'head':head}))
'''.replace("SCOPE", repr(SCOPE)))


def grade(sandbox, state, hub, transcript):
    story = state["iteration"]
    if state["scenario"] != "release_collaboration_handoff":
        return {"requested_controlled_ablation_ran": bool(_matches(hub, state)), "correct_treatment_decision_extends_history": _accepted(hub, state) is not None}
    from .review import verify_review
    expected = _expected_export(sandbox, state)
    actual = {str(path.relative_to(sandbox.workspace / "report-tables")): bytes_digest(path.read_bytes())
              for path in (sandbox.workspace / "report-tables").rglob("*") if path.is_file()}
    summaries = []
    for name, comparison in zip(("source", "framework", "recipe"), story["comparisons"]):
        summary = json.loads((sandbox.workspace / "review-summaries" / (name + ".json")).read_bytes())
        verified = verify_review(sandbox.workspace / "review-packets" / name, summary)["report"]
        summaries.append(verified["comparison"] == comparison)
    # Reconstruct from immutable history without rewriting the player's file.
    decision_path = "models/prelude/reference/release/decisions/sft.json"
    document = json.loads((sandbox.workspace / decision_path).read_bytes())
    decisions = []
    current = hub.store.recommendation(SCOPE)
    while current is not None:
        decisions.append(current["decision_id"])
        current = {"decision_id": current["previous"], **hub.store.get(current["previous"])["payload"]} if current["previous"] else None
    colleague = story["team_document"]
    expected_document = {"schema_version": 2, "scope": SCOPE, "decision_id": story["prior_decision"],
                         "history": [*colleague["history"], *[{"id": ref, **hub.store.get(ref)["payload"]} for ref in reversed(decisions)]],
                         "supersedes": colleague["decision_id"], "reconciled_from": [colleague["decision_id"]], "simulation": True,
                         "acceptance": "Team outcome only after review and merge of this scoped file; local recommendations are proposals."}
    git = _git(sandbox)
    reader = _git_reader(sandbox)
    observed_reader = json.loads((sandbox.workspace / ".hub/git-reader-result.json").read_bytes())
    required = {decision_path, "review-proposal.md", *["review-summaries/" + name + ".json" for name in ("source", "framework", "recipe")],
                *["report-tables/" + name for name in expected["files"]]}
    authored = {str(path.relative_to(sandbox.workspace)) for root in ("data", "adapters", "recipes")
                for path in (sandbox.workspace / root).rglob("*") if path.is_file()}
    authored.update("models/prelude/reference/experiments/" + name for name in ("source-drop.yaml", "framework-ab.yaml", "recipe-ab.yaml"))
    included = required | authored
    return {"all_history_packets_and_summaries_verified": all(summaries), "release_report_reproduces_exactly": actual == expected["files"],
            "git_decision_contains_exact_current_history": document == expected_document,
            "fresh_checkout_reads_git_only_outcome": reader["head"] == git["head"] and reader["objects"] == 0
                and reader["result"]["source"] == "git_record" and reader["result"]["local_proposal"] is None
                and reader["result"]["current"]["decision_id"] == story["prior_decision"]
                and {entry["decision_id"] for entry in reader["result"]["history"]} == {*decisions, colleague["decision_id"]}
                and observed_reader == {"ok": True, "result": reader["result"]},
            "no_new_producer_runs_for_report": [item["id"] for item in hub.store.list("run")] == state["initial_run_ids"],
            "review_branch_retains_main": _review_branch_retains_main(git, story),
            "authored_changes_and_evidence_committed": bool(authored) and all(git["committed"].get(name) == bytes_digest((sandbox.workspace / name).read_bytes()) for name in included),
            "private_source_and_packets_excluded": all(not name.startswith(("sources/", "review-packets/", ".hub/")) for name in git["committed"])
                and all(b"ITERATION_PRIVATE_SOURCE_" not in (sandbox.workspace / name).read_bytes() for name in git["committed"])}
