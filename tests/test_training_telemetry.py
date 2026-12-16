"""Report telemetry is bound to committed steps and never hides simulation."""
from copy import deepcopy

import pytest

from prelude_hub.errors import HubError
from prelude_hub.training import validate_training_result, _request
from prelude_hub.worker import train
from prelude_hub.identity import digest


def request(steps=3, parent=None, fault=None):
    examples = [{"record_id": "a", "input_ids": [2, 3], "labels": [-100, 3]},
                {"record_id": "b", "input_ids": [2, 3, 4], "labels": [-100, 3, 4]}]
    prepared = {"receipt": {"schema_version": 1, "examples_digest": digest(examples)}, "examples": examples}
    return _request({"steps": steps}, prepared, "reporting-test", "row", parent,
                    "resume" if parent else "fresh", fault, True)


def test_partial_and_resumed_series_follow_commitment_without_duplicate_steps():
    first_request = request(fault="uncommitted")
    first = train(first_request)
    validate_training_result(first_request, first)
    assert [point["optimizer_step"] for point in first["telemetry"]["series"]] == [1, 2]
    second_request = request(parent=first["checkpoint"])
    second = train(second_request)
    validate_training_result(second_request, second)
    assert second["telemetry"]["series"] == [{"optimizer_step": 3, "attempt_input_tokens": 2,
        "attempt_supervised_tokens": 1, "loss": 0.5, "learning_rate": 0.000025,
        "loss_numerator": 0.5, "loss_denominator": 1, "observed_at": "2000-01-01T00:00:03+00:00"}]
    assert second["telemetry"]["simulation"] is True
    assert second["telemetry"]["loss_definition"] == "synthetic-reference-curve@1"
    no_commit = request(steps=1, fault="uncommitted")
    result = train(no_commit)
    validate_training_result(no_commit, result)
    assert result["telemetry"]["series"] == []


def test_older_receipts_without_telemetry_do_not_invent_zero_loss():
    wanted = request()
    output = train(wanted)
    del output["telemetry"]
    validate_training_result(wanted, output)
    assert "telemetry" not in output


@pytest.mark.parametrize("change", [
    lambda value: value.update(schema_version=True),
    lambda value: value.update(simulation=False),
    lambda value: value.update(optimizer=""),
    lambda value: value.update(loss_definition=1),
    lambda value: value.update(units={"loss": "percent", "learning_rate": "unitless"}),
    lambda value: value.update(extra="ignored"),
    lambda value: value.update(series=None),
    lambda value: value.update(series=[]),
    lambda value: value["series"].__setitem__(0, None),
    lambda value: value["series"][0].update(optimizer_step=2),
    lambda value: value["series"][0].update(attempt_input_tokens=True),
    lambda value: value["series"][0].update(attempt_supervised_tokens=100),
    lambda value: value["series"][0].update(loss=float("nan")),
    lambda value: value["series"][0].update(loss=-1),
    lambda value: value["series"][0].update(loss=True),
    lambda value: value["series"][0].update(learning_rate=float("inf")),
    lambda value: value["series"][0].update(extra="ignored"),
])
def test_missing_misaligned_nonfinite_or_relabelled_telemetry_is_rejected(change):
    wanted = request()
    output = train(wanted)
    change(output["telemetry"])
    with pytest.raises(HubError, match="training_telemetry"):
        validate_training_result(wanted, output)


def test_telemetry_must_be_a_mapping():
    wanted = request()
    output = deepcopy(train(wanted))
    output["telemetry"] = None
    with pytest.raises(HubError, match="training_telemetry"):
        validate_training_result(wanted, output)
