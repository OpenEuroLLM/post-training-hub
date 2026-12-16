"""Raw curve facts follow actual committed labels, including interrupted resumes."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path

import pytest

from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.training import ShimTrainer, _request, validate_telemetry, validate_training_result
from prelude_hub.worker import train


def prepared():
    examples = [
        {"record_id": "a", "input_ids": [10, 11, 12, 13], "labels": [-100, 11, 12, 13]},
        {"record_id": "b", "input_ids": [20, 21, 22], "labels": [-100, -100, 22]},
        {"record_id": "c", "input_ids": [30, 31, 32, 33], "labels": [-100, -100, 32, 33]},
    ]
    return {"receipt": {"schema_version": 1, "examples_digest": digest(examples)}, "examples": examples}


def request(*, fault=None, parent=None):
    return _request({"steps": 4}, prepared(), "raw-curve", "row", parent,
                    "resume" if parent else "fresh", fault, True)


def test_subprocess_partial_resume_retains_reproducible_raw_loss_counts_and_clock(tmp_path):
    trainer = ShimTrainer()
    lock = {"steps": 4}
    interrupted = trainer.run(lock, prepared(), tmp_path, fault="uncommitted")
    resumed = trainer.run(lock, prepared(), tmp_path, parent=interrupted["checkpoint"], continuation="resume")
    first, second = interrupted["telemetry"], resumed["telemetry"]
    assert first["schema_version"] == second["schema_version"] == 2
    assert first["smoothing"] == second["smoothing"] == {"method": "none"}
    assert first["observation_clock"] == second["observation_clock"] == "synthetic_optimizer_step"
    points = first["series"] + second["series"]
    assert [p["optimizer_step"] for p in points] == [1, 2, 3, 4]
    assert [p["loss_denominator"] for p in points] == [3, 1, 2, 3]
    assert [p["attempt_supervised_tokens"] for p in points] == [3, 4, 6, 3]
    assert [p["loss_numerator"] for p in points] == pytest.approx([3, 2 / 3, 1, 1.2])
    assert [p["loss"] for p in points] == pytest.approx([1, 2 / 3, 0.5, 0.4])
    assert sum(p["loss_numerator"] for p in points) / sum(p["loss_denominator"] for p in points) == pytest.approx(88 / 135)
    times = [datetime.fromisoformat(p["observed_at"]) for p in points]
    assert all(p.utcoffset().total_seconds() == 0 for p in times)
    assert all(left < right for left, right in zip(times, times[1:]))
    assert times[0].year == 2000 and first["simulation"] is second["simulation"] is True
    for result in (interrupted, resumed):
        root = Path(result["attempt_directory"])
        original = json.loads((root / "request.json").read_text())
        retained = json.loads((root / "result.json").read_text())
        validate_training_result(original, retained)
        assert retained["telemetry"] == result["telemetry"]
    assert len(interrupted["consumption"]["delivered_occurrences"]) == 4
    assert len(first["series"]) == interrupted["consumption"]["committed_steps"] == 3


def test_v1_raw_facts_stay_absent_and_original_semantics_are_preserved():
    wanted = request()
    result = train(wanted)
    telemetry = result["telemetry"]
    telemetry["schema_version"] = 1
    telemetry.pop("smoothing")
    telemetry.pop("observation_clock")
    for point in telemetry["series"]:
        for key in ("loss_numerator", "loss_denominator", "observed_at"):
            point.pop(key)
    telemetry["series"][0]["loss"] = 123  # V1 retains its finite-value contract.
    before = deepcopy(telemetry)
    validate_training_result(wanted, result)
    assert telemetry == before
    telemetry["series"][0]["loss_denominator"] = 3
    with pytest.raises(HubError, match="training_telemetry"):
        validate_training_result(wanted, result)


@pytest.mark.parametrize("change", [
    lambda v: v.update(schema_version=3),
    lambda v: v.pop("smoothing"),
    lambda v: v.update(smoothing={"method": "ema", "alpha": 0.1}),
    lambda v: v.update(smoothing={"method": "none", "window": 1}),
    lambda v: v.update(observation_clock="inferred"),
    lambda v: v.update(observation_clock=None),
    lambda v: v["series"][0].pop("loss_numerator"),
    lambda v: v["series"][0].update(loss_denominator=True),
    lambda v: v["series"][0].update(loss_denominator=3.0),
    lambda v: v["series"][0].update(loss_denominator=4),  # Input tokens include a masked prompt.
    lambda v: v["series"][1].update(loss_denominator=4),  # Cumulative count is not this step.
    lambda v: v["series"][0].update(loss_denominator=0),
    lambda v: v["series"][0].update(loss_numerator=True),
    lambda v: v["series"][0].update(loss_numerator="3"),
    lambda v: v["series"][0].update(loss_numerator=float("nan")),
    lambda v: v["series"][0].update(loss_numerator=float("inf")),
    lambda v: v["series"][0].update(loss_numerator=-1),
    lambda v: v["series"][0].update(loss_numerator=10 ** 1000),
    lambda v: v["series"][0].update(loss=10 ** 1000),
    lambda v: v["series"][0].update(learning_rate=10 ** 1000),
    lambda v: v["series"][0].update(loss_numerator=4),
    lambda v: v["series"][0].update(loss=1.01),
    lambda v: v["series"][0].update(observed_at=None),
    lambda v: v["series"][0].update(observed_at=42),
    lambda v: v["series"][0].update(observed_at="not-a-time"),
    lambda v: v["series"][0].update(observed_at="2000-01-01T00:00:01"),
    lambda v: v["series"][0].update(observed_at="2000-01-01T00:00:01+25:00"),
    lambda v: v["series"][1].update(observed_at=v["series"][0]["observed_at"]),
    lambda v: v["series"][1].update(observed_at="1999-12-31T23:59:59Z"),
    lambda v: v["series"][1].update(observed_at="2000-01-01T01:00:01+01:00"),
    lambda v: v["series"].append(deepcopy(v["series"][-1])),
    lambda v: v["series"].pop(),
])
def test_raw_loss_or_time_claims_that_disagree_with_retained_evidence_fail(change):
    wanted = request(fault="uncommitted")
    output = train(wanted)
    change(output["telemetry"])
    with pytest.raises(HubError, match="training_telemetry"):
        validate_training_result(wanted, output)


def test_utc_ordering_and_wall_clock_are_supported_but_simulated_clock_is_not_real():
    wanted = request()
    telemetry = train(wanted)["telemetry"]
    telemetry["observation_clock"] = "wall_clock"
    telemetry["series"][0]["observed_at"] = "2000-01-01T01:00:01+01:00"
    telemetry["series"][1]["observed_at"] = "2000-01-01T00:00:02Z"
    validate_telemetry(telemetry, True, prepared()["examples"] + prepared()["examples"][:1], 0)
    telemetry["simulation"] = False
    validate_telemetry(telemetry, False, prepared()["examples"] + prepared()["examples"][:1], 0)
    telemetry["observation_clock"] = "synthetic_optimizer_step"
    with pytest.raises(HubError, match="synthetic clock requires simulation"):
        validate_telemetry(telemetry, False, prepared()["examples"] + prepared()["examples"][:1], 0)


def test_zero_loss_is_a_value_but_zero_supervision_has_no_defined_mean():
    telemetry = train(request())["telemetry"]
    examples = prepared()["examples"] + prepared()["examples"][:1]
    telemetry["series"][0].update(loss=0, loss_numerator=0)
    validate_telemetry(telemetry, True, examples, 0)
    examples = [deepcopy(examples[0])]
    examples[0]["labels"] = [-100] * len(examples[0]["labels"])
    telemetry["series"] = telemetry["series"][:1]
    telemetry["series"][0].update(loss_denominator=0, attempt_supervised_tokens=0)
    with pytest.raises(HubError, match="Raw loss"):
        validate_telemetry(telemetry, True, examples, 0)


class LegacyCurveTrainer(ShimTrainer):
    def run(self, *args, **kwargs):
        result = super().run(*args, **kwargs)
        telemetry = result["telemetry"]
        telemetry["schema_version"] = 1
        telemetry.pop("smoothing")
        telemetry.pop("observation_clock")
        for point in telemetry["series"]:
            for key in ("loss_numerator", "loss_denominator", "observed_at"):
                point.pop(key)
        return result


@pytest.mark.parametrize("legacy", [False, True])
def test_report_raw_curves_reproduce_from_private_packet_and_legacy_gaps_remain(legacy, tmp_path):
    from prelude_hub.config import load_config
    from prelude_hub.reporting import generate_report, verify_report
    from prelude_hub.review import import_review, prepare_review
    from prelude_hub.service import Hub, initialize

    info = initialize(tmp_path / "author")
    hub = Hub(info["workspace"], trainer=LegacyCurveTrainer() if legacy else ShimTrainer())
    frozen = hub.freeze(load_config(info["experiment"]))
    partial = hub.run(frozen["locks"]["baseline"], fault="uncommitted")
    left = hub.run(frozen["locks"]["baseline"], parent=partial["checkpoint"], continuation="resume")
    right = hub.run(frozen["locks"]["treatment"], scheduler="slurm-shim")
    comparison = hub.compare(left["evaluation"], right["evaluation"])["comparison"]
    packet = tmp_path / "retained-packet"
    prepare_review(hub, comparison, packet)
    original = generate_report(hub, comparison, tmp_path / "first-report", packet=packet)
    independent = Hub(tmp_path / "independent-reader")
    import_review(independent, packet)
    reproduced = generate_report(independent, comparison, tmp_path / "second-report", packet=packet)
    assert original["report_id"] == reproduced["report_id"]
    for name in original["files"]:
        assert (tmp_path / "first-report" / name).read_bytes() == (tmp_path / "second-report" / name).read_bytes()
    assert verify_report(tmp_path / "second-report")["report_id"] == original["report_id"]
    report = json.loads((tmp_path / "second-report" / "report.json").read_text())
    assert report["simulation"] and not report["scientific_evidence"]
    curves = report["tables"]["training_curve"]
    assert len(curves) == 8
    assert {point["telemetry_version"] for point in curves} == {1 if legacy else 2}
    for result in (partial, left, right):
        rows = [p for p in curves if p["run_id"] == result["run"]]
        training = independent.store.get(result["run"])["payload"]["training"]
        assert len(rows) == training["consumption"]["committed_steps"]
        assert all(row["simulation"] for row in rows)
        if legacy:
            assert all(row[key] is None for row in rows for key in (
                "loss_numerator", "loss_denominator", "observed_at", "smoothing_method", "observation_clock"))
        else:
            assert sum(row["loss_denominator"] for row in rows) == training["consumption"]["supervised_tokens"]
            for row in rows:
                assert row["loss"] == pytest.approx(row["loss_numerator"] / row["loss_denominator"])
                assert row["smoothing_method"] == "none" and row["observation_clock"] == "synthetic_optimizer_step"
                assert datetime.fromisoformat(row["observed_at"]).utcoffset() is not None
