"""Independent researcher journeys across new data, framework and decision layers."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from prelude_hub.cli import main
from prelude_hub.composition import SCHEMA as ADAPTER_SCHEMA
from prelude_hub.config import load_config
from prelude_hub.registration import SCHEMAS
from prelude_hub.service import Hub
from test_admission import valid_review, override


def cli(capsys, workspace, *args, error=None):
    status = main([*map(str, args), "--workspace", str(workspace), "--json"])
    result = json.loads(capsys.readouterr().out)
    assert status == (2 if error else 0), result
    assert result["ok"] is (error is None)
    if error:
        assert result["error"]["code"] == error, result
        return result["error"]
    return result["result"]


def author(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


@pytest.fixture
def campaign(tmp_path, capsys):
    workspace = tmp_path / "campaign"
    initialized = cli(capsys, workspace, "init", workspace)
    return workspace, initialized, load_config(Path(initialized["experiment"]))


def source(capsys, workspace, name, *, restricted=False, final_review=True):
    # Same invented IDs across independent source namespaces must never collapse.
    rows = [{"id": str(index), "language": "en", "messages": [
        {"role": "user", "content": name + " question " + str(index)},
        {"role": "assistant", "content": name + " useful answer " + str(index) + (" SYNTHETIC-2" if index == 5 else "")}]}
        for index in range(6)]
    path = workspace / "samples" / (name + ".jsonl")
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    namespace = "fixture/" + name + "@" + "a" * 40 + "/default/train"
    built = cli(capsys, workspace, "build", path, "--namespace", namespace)
    review = valid_review()
    review.update(source=built["source"], canonical=built["canonical"])
    review["components"][0]["reviews"][0]["simulation"] = not final_review
    if restricted:
        review["components"][0].update(llama_derived=True, licenses=[{**review["components"][0]["licenses"][0], "id": "Llama-3"}])
        review["experiment_override"] = override()
    review_path = author(workspace / "reviews" / (name + ".yaml"), review)
    reviewed = cli(capsys, workspace, "register", "dataset-review", review_path)["dataset-review"]
    suite = load_config(workspace / "models/prelude/reference/experiments/judge-ab.yaml")["baseline"]["eval_suite"]
    selected = cli(capsys, workspace, "select", built["canonical"], "--judge", "judge-a", "--threshold", "1", "--review", reviewed, "--suite", suite)["build"]
    return {**built, "selection": selected, "review": reviewed, "review_config": review, "path": path, "namespace": namespace}


def complete(capsys, workspace, spec, name, *, adapters=None):
    path = author(workspace / "models/prelude/reference/experiments" / (name + ".yaml"), spec)
    frozen = cli(capsys, workspace, "freeze", path)
    runs = {}
    for arm in ("baseline", "treatment"):
        options = ["--adapters", adapters[arm]] if adapters else []
        runs[arm] = cli(capsys, workspace, "run", frozen["locks"][arm], *options)
    compared = cli(capsys, workspace, "compare", runs["baseline"]["evaluation"], runs["treatment"]["evaluation"])
    assert compared["eligible"] and compared["simulation"]
    return frozen, runs, compared


def test_three_source_weighted_drop_ablation_retains_per_source_accounting_and_licenses(campaign, capsys):
    workspace, _, spec = campaign
    sources = [source(capsys, workspace, name, restricted=name == "third") for name in ("first", "second", "third")]
    members = [{"selection": item["selection"], "weight": weight} for item, weight in zip(sources, (1, 2, 3))]
    baseline = cli(capsys, workspace, "mix", author(workspace / "data/full.yaml", {"schema_version": 1, "members": members}))["selection"]
    treatment = cli(capsys, workspace, "mix", author(workspace / "data/drop-third.yaml", {"schema_version": 1, "members": members[:2]}))["selection"]
    spec.update(experiment_id="drop-third-source", population_control="declared_sources")
    spec["baseline"].update(data_build=baseline, steps=36)
    spec["treatment"] = {"data_build": treatment}
    frozen, runs, compared = complete(capsys, workspace, spec, "drop-third")
    baseline_stats = frozen["plan"]["statistics"]["baseline"]
    assert baseline_stats["selected_rows"] == 18
    assert baseline_stats["scheduled_rows"] == 36
    assert baseline_stats["scheduled_unique_rows"] == 18
    accounting = {item["source"]: item for item in baseline_stats["sources"]}
    assert [accounting[item["source"]]["scheduled_rows"] for item in sources] == [6, 12, 18]
    assert sum(item["input_tokens"] for item in accounting.values()) == baseline_stats["input_tokens"]
    assert sum(item["supervised_tokens"] for item in accounting.values()) == baseline_stats["supervised_tokens"]
    assert compared["final_data_candidate"] == [False, True]
    restricted = frozen["plan"]["data_admission"]["baseline"]
    assert restricted["eligible_experiment"] and not restricted["final_candidate"]
    for item in sources:
        remaining = cli(capsys, workspace, "remaining", runs["baseline"]["checkpoint"], item["canonical"])
        assert remaining["status"] == "verified" and remaining["remaining"] == []
        assert remaining["committed_outside_population_count"] == 12
    final_spec = {**spec, "purpose": "final_training"}
    final = author(workspace / "models/prelude/reference/experiments/final-mix.yaml", final_spec)
    cli(capsys, workspace, "freeze", final, error="FINAL_DATA_INELIGIBLE")
    # A new namespace cannot silently turn a source-drop study into a judge A/B.
    spec["population_control"] = "same_canonical"
    cli(capsys, workspace, "plan", author(workspace / "models/prelude/reference/experiments/invalid-judge.yaml", spec), error="DIFFERENT_POPULATIONS")


def test_cleaner_change_is_an_authored_same_source_ablation(campaign, capsys):
    workspace, _, spec = campaign
    original = source(capsys, workspace, "cleaner")
    recipe = {"schema_version": 1, "source": "../samples/cleaner.jsonl", "adapter": "openai", "namespace": original["namespace"],
              "judge": "judge-a", "threshold": 1, "suite": spec["baseline"]["eval_suite"], "cleaning": {"reject_synthetic_markers": True}}
    path = author(workspace / "data/cleaner.yaml", recipe)
    rebuilt = cli(capsys, workspace, "materialize", path)
    assert cli(capsys, workspace, "materialize", path)["selection"] == rebuilt["selection"]
    hub = Hub(workspace)
    revised = hub.store.get(rebuilt["canonical"])["payload"]
    assert revised["source"] == original["source"]
    assert len(revised["records"]) == 5 and len(revised["rejected"]) == 1
    review = {**original["review_config"], "canonical": rebuilt["canonical"]}
    reviewed = cli(capsys, workspace, "register", "dataset-review", author(workspace / "reviews/cleaner-v2.yaml", review))["dataset-review"]
    recipe["review"] = reviewed
    author(path, recipe)
    rebuilt = cli(capsys, workspace, "materialize", path)
    spec.update(experiment_id="cleaner-ab", population_control="same_source")
    spec["baseline"]["data_build"] = original["selection"]
    spec["treatment"] = {"data_build": rebuilt["selection"]}
    frozen, _, _ = complete(capsys, workspace, spec, "cleaner-ab")
    assert frozen["plan"]["sources"]["baseline"] == frozen["plan"]["sources"]["treatment"]
    assert len(frozen["plan"]["membership"]["baseline_only"]) == 1
    assert frozen["plan"]["statistics"]["baseline"]["selected_rows"] == 6
    assert frozen["plan"]["statistics"]["treatment"]["selected_rows"] == 5


def framework(capsys, workspace, style, *, wrapper=None):
    spec = deepcopy(ADAPTER_SCHEMA)
    spec["training"]["implementation"] = "synthetic-" + style + "@1"
    spec["training"]["command"] = ["python", "-m", "prelude_hub.worker", "train", "--native-style", style] if wrapper is None else ["python", wrapper]
    path = author(workspace / "adapters" / (style + ".yaml"), spec)
    return path, cli(capsys, workspace, "register", "framework", path)["framework"]


def test_framework_ablation_translates_identical_science_and_detects_adapter_drift(campaign, capsys):
    workspace, _, spec = campaign
    bindings = {style: framework(capsys, workspace, style) for style in ("flat", "nested")}
    recipe = {**SCHEMAS["recipe"], "name": "explicit-hyperparameters@1", "parameters": {
        "learning_rate": 0.0003, "micro_batch_size": 2, "gradient_accumulation": 4, "sequence_length": 512, "packing": True}}
    recipe_id = cli(capsys, workspace, "register", "recipe", author(workspace / "recipes/explicit.yaml", recipe))["recipe"]
    spec.update(experiment_id="framework-ab", allowed_diffs=["framework"])
    spec["baseline"].update(framework=bindings["flat"][1], train_recipe=recipe_id)
    spec["treatment"] = {"framework": bindings["nested"][1]}
    frozen, runs, compared = complete(capsys, workspace, spec, "framework-ab", adapters={"baseline": bindings["flat"][0], "treatment": bindings["nested"][0]})
    hub = Hub(workspace)
    receipts = {arm: hub.store.get(run["run"])["payload"]["training"]["configuration_receipt"] for arm, run in runs.items()}
    assert all(hub.store.get(run["run"])["payload"]["training"]["telemetry"]["series"][0]["learning_rate"] == recipe["parameters"]["learning_rate"] / 2 for run in runs.values())
    assert receipts["baseline"]["native"] == {"lr": 0.0003, "batch_size": 2, "accumulate": 4, "max_length": 512, "pack": True}
    assert receipts["treatment"]["native"] == {"optimizer": {"learning_rate": 0.0003}, "loader": {"micro_batch": 2, "accumulation": 4}, "tokens": {"limit": 512, "packing": True}}
    assert receipts["baseline"]["effective"] == receipts["treatment"]["effective"] == recipe["parameters"]
    assert compared["realized_changes"] == {"framework": {"baseline": bindings["flat"][1], "treatment": bindings["nested"][1]}}
    cli(capsys, workspace, "run", frozen["locks"]["baseline"], "--adapters", bindings["nested"][0], error="ADAPTER_DRIFT")


@pytest.mark.parametrize("mutation", ["clamped", "ignored"])
def test_framework_cannot_claim_success_after_clamping_or_ignoring_recipe(campaign, capsys, mutation):
    workspace, _, spec = campaign
    wrapper = workspace / "adapters/defective.py"
    wrapper.parent.mkdir(exist_ok=True)
    wrapper.write_text("""import argparse,json
from pathlib import Path
from prelude_hub.worker import train
from prelude_hub.identity import canonical_json
p=argparse.ArgumentParser();p.add_argument('--request');p.add_argument('--output');a=p.parse_args()
request=json.loads(Path(a.request).read_bytes())
""" + ("result=train(request, native_fault='clamp', native_path=Path(a.output).parent/'native-training.json')\n" if mutation == "clamped" else "result=train(request);result['configuration_receipt']['native'].pop('lr')\n")
        + "Path(a.output).write_bytes(canonical_json(result))\n")
    path, binding = framework(capsys, workspace, "flat", wrapper="defective.py")
    spec["baseline"]["framework"] = binding
    frozen = cli(capsys, workspace, "freeze", author(workspace / "models/prelude/reference/experiments/defective.yaml", spec))
    cli(capsys, workspace, "run", frozen["locks"]["baseline"], "--adapters", path, error="CONFIG_EFFECTIVE_MISMATCH")
    hub = Hub(workspace)
    failures = hub.store.list("run")
    assert len(failures) == 1 and failures[0]["payload"]["state"] == "failed"
    assert failures[0]["payload"]["error"]["code"] == "CONFIG_EFFECTIVE_MISMATCH"
    assert not hub.store.list("checkpoint")
    assert len(list((hub.store.root / "work").glob("attempt-*/result.json"))) == 1
    wrapper.write_text(wrapper.read_text() + "# Later supplier revision\n")
    cli(capsys, workspace, "run", frozen["locks"]["baseline"], "--adapters", path, error="ADAPTER_DRIFT")


@pytest.mark.parametrize("target_kind", ["lock", "checkpoint"])
def test_recipe_winner_names_treatment_when_both_arms_share_data(campaign, capsys, target_kind):
    workspace, _, spec = campaign
    recipe = {**SCHEMAS["recipe"], "name": "slower-lr@1", "parameters": {"learning_rate": 0.00005}}
    recipe_id = cli(capsys, workspace, "register", "recipe", author(workspace / "recipes/slower.yaml", recipe))["recipe"]
    spec.update(experiment_id="recipe-ab", allowed_diffs=["train_recipe"])
    spec["treatment"] = {"train_recipe": recipe_id}
    frozen, runs, compared = complete(capsys, workspace, spec, "recipe-ab")
    target = frozen["locks"]["treatment"] if target_kind == "lock" else runs["treatment"]["checkpoint"]
    scope = "simulation/prelude/reference/sft"
    decision = cli(capsys, workspace, "recommend", scope, target, "--evidence", compared["comparison"], "--rationale", "Select the treatment arm in this simulated recipe study.")
    history = cli(capsys, workspace, "recommendation", scope)
    assert history["current"]["target"] == target and history["current"]["decision_id"] == decision["decision"]
    candidates = compared["candidates"]
    assert candidates[0]["data_build"] == candidates[1]["data_build"]
    chosen = next(item for item in candidates if item[target_kind] == target)
    assert chosen["arm"] == "treatment" and chosen["lock"] == frozen["locks"]["treatment"]
    assert compared["realized_changes"]["train_recipe"]["treatment"] == recipe_id


def test_trained_llama_weights_cannot_be_registered_as_a_clean_base_or_forked_into_final(campaign, capsys):
    workspace, _, spec = campaign
    restricted = source(capsys, workspace, "restricted", restricted=True)
    clean = source(capsys, workspace, "allowlisted")
    spec.update(experiment_id="restricted-pilot", allowed_diffs=["seed"])
    spec["baseline"]["data_build"] = restricted["selection"]
    spec["treatment"] = {"seed": spec["baseline"]["seed"] + 1}
    _, runs, _ = complete(capsys, workspace, spec, "restricted-pilot")
    checkpoint = runs["baseline"]["checkpoint"]
    spec_model = {**SCHEMAS["model"], "checkpoint_fixture": checkpoint}
    cli(capsys, workspace, "register", "model", author(workspace / "models/prelude/v2/model.yaml", spec_model), error="MODEL_ANCESTRY")
    final = deepcopy(spec)
    final.update(experiment_id="clean-final", purpose="final_training")
    final["baseline"]["data_build"] = clean["selection"]
    frozen = cli(capsys, workspace, "freeze", author(workspace / "models/prelude/reference/experiments/final.yaml", final))
    cli(capsys, workspace, "run", frozen["locks"]["baseline"], "--parent", checkpoint, "--continuation", "fork", error="FINAL_ANCESTRY_INELIGIBLE")
    assert Hub(workspace).store.get(checkpoint)["payload"]["parents"] == []
