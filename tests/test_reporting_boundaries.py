"""Independent report review: lineage closure and adapter-owned identifiers."""

from copy import deepcopy
import json

from prelude_hub.config import load_config
from prelude_hub.identity import digest
from prelude_hub.reporting import build_report, generate_report
from prelude_hub.service import Hub, initialize
from prelude_hub.training import ShimTrainer


def test_fork_report_retains_ancestor_source_and_preparation_for_exposure_joins(tmp_path):
    created = initialize(tmp_path / "author")
    hub = Hub(created["workspace"])
    spec = load_config(created["experiment"])
    stage_one = hub.freeze(spec)
    parent = hub.run(stage_one["locks"]["baseline"])

    # A new generation uses another bounded population, keeping the same model
    # family. Its report must still explain the inherited source exposure.
    source = tmp_path / "generation-two.jsonl"
    source.write_text("\n".join(json.dumps({
        "id": "generation-two-" + str(index), "language": language,
        "messages": [{"role": "user", "content": "Name a number."},
                     {"role": "assistant", "content": str(index)}],
    }) for index, language in enumerate(("en", "fi", "de", "fr"))))
    canonical = hub.build(source, "openai")["canonical"]
    next_spec = deepcopy(spec)
    next_spec["experiment_id"] = "next-generation"
    next_spec["baseline"]["data_build"] = hub.select(canonical, "judge-a", threshold=1)
    next_spec["treatment"]["data_build"] = hub.select(canonical, "judge-b", threshold=1)
    stage_two = hub.freeze(next_spec)
    runs = [hub.run(stage_two["locks"][arm], parent=parent["checkpoint"], continuation="fork")
            for arm in ("baseline", "treatment")]
    compared = hub.compare(*(run["evaluation"] for run in runs))
    tables = build_report(hub, compared["comparison"])["tables"]

    training_builds = {row["data_build"] for row in tables["training"]}
    assert spec["baseline"]["data_build"] in training_builds
    assert training_builds <= {row["data_build"] for row in tables["preparation"]}
    assert training_builds <= {row["data_build"] for row in tables["data_records"]}
    committed = [row for row in tables["consumption"] if row["committed"]]
    assert len(committed) == 12  # shared ancestor once, then four steps in each fork
    assert len({row["occurrence_id"] for row in committed}) == 12
    assert sum(row["run_id"] == parent["run"] for row in committed) == 4
    variants = {row["variant_id"] for row in tables["preparation"]}
    assert {row["variant_id"] for row in committed} <= variants


PRIVATE_ATTEMPT = "/private/project/subject-name/training/job"


class PathNamedAttemptTrainer(ShimTrainer):
    """A framework may use a path as its opaque runtime attempt identifier."""

    def run(self, *args, **kwargs):
        result = super().run(*args, **kwargs)
        old = result["attempt_id"]
        result["attempt_id"] = PRIVATE_ATTEMPT + "/" + old
        for key in ("delivered_occurrences", "committed_occurrences"):
            result["consumption"][key] = [
                {**row, "occurrence_id": row["occurrence_id"].replace(old, result["attempt_id"], 1)}
                for row in result["consumption"][key]
            ]
        checkpoint = result["checkpoint"]
        checkpoint["consumption"] = deepcopy(result["consumption"])
        checkpoint["checkpoint_id"] = digest({key: value for key, value in checkpoint.items() if key != "checkpoint_id"})
        return result


def test_framework_attempt_identifiers_do_not_leak_into_committable_reports(tmp_path):
    created = initialize(tmp_path / "author")
    hub = Hub(created["workspace"], trainer=PathNamedAttemptTrainer())
    frozen = hub.freeze(load_config(created["experiment"]))
    runs = [hub.run(frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    compared = hub.compare(*(run["evaluation"] for run in runs))
    output = tmp_path / "committable-report"
    result = generate_report(hub, compared["comparison"], output)

    # Full accepted receipts still retain the opaque identifier for debugging.
    assert PRIVATE_ATTEMPT in hub.store.get(runs[0]["run"])["payload"]["training"]["attempt_id"]
    for name in result["files"]:
        assert PRIVATE_ATTEMPT.encode() not in (output / name).read_bytes(), name


def test_identical_item_ids_in_distinct_thinking_modes_stay_in_separate_panels(tmp_path):
    created = initialize(tmp_path / "author")
    hub = Hub(created["workspace"])
    spec = load_config(created["experiment"])
    comparisons = []
    for mode in ("no_think", "think"):
        configured = deepcopy(spec)
        configured["experiment_id"] = "mode-" + mode
        suite = deepcopy(hub.store.get(spec["baseline"]["eval_suite"])["payload"])
        suite["protocol"].update(mode=mode, max_reasoning_tokens=0 if mode == "no_think" else 32)
        configured["baseline"]["eval_suite"] = hub.store.put("suite", suite)
        for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
            canonical = hub.store.get(spec[arm]["data_build"])["payload"]["population"]
            configured[arm]["data_build"] = hub.select(canonical, judge, suite=configured["baseline"]["eval_suite"])
        locks = hub.freeze(configured)["locks"]
        runs = [hub.run(locks[arm]) for arm in ("baseline", "treatment")]
        comparisons.append(hub.compare(*(run["evaluation"] for run in runs))["comparison"])

    tables = build_report(hub, [*comparisons, comparisons[0]])["tables"]
    assert len(tables["evaluations"]) == 4
    panels = {row["panel_id"] for row in tables["evaluations"]}
    assert len(panels) == 2
    assert len(tables["attempts"]) == 16
    assert len({row["attempt_id"] for row in tables["attempts"]}) == 4
    for panel in panels:
        evaluations = [row for row in tables["evaluations"] if row["panel_id"] == panel]
        assert len({row["mode"] for row in evaluations}) == 1
        assert len(evaluations) == 2
        assert sum(row["panel_id"] == panel for row in tables["attempts"]) == 8
    for aggregate in tables["metrics"]:
        attempts = [row for row in tables["attempts"]
                    if row["evaluation_id"] == aggregate["evaluation_id"]
                    and row["task"] == aggregate["task"]
                    and (aggregate["language"] is None or row["language"] == aggregate["language"])]
        assert len(attempts) == aggregate["denominator"]
        assert {row["panel_id"] for row in attempts} == {aggregate["panel_id"]}
