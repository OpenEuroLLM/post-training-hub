"""Hub ordering/port contracts; native tests own BLAS and provider semantics."""

import copy
import sys
from types import SimpleNamespace

import pytest

from qualification.prime_rl.parity import blas_controls, check, collect, shared_fa2
from qualification.prime_rl.parity.test_shared_fa2 import diagnostic  # noqa: F401


@pytest.fixture
def controlled(monkeypatch):
    plan = {"diagnostic_blas_preference": "cublas", "diagnostic_sampler_linear": "torch", "runtime": {
        "trainer": {"effective_config": {"diagnostic_blas_preference": "cublas"}},
        "sampler": {"effective_config": {"diagnostic_blas_preference": "cublas", "diagnostic_sampler_linear": "torch",
                    "native_inference_config": {"shared_fa2_diagnostic": {"provider_sha256": "a" * 64}}}}}}
    rows = []
    def append(event, payload):
        row = {"sequence": len(rows) + 1, "receipt": check.digest(event), "event": event, "payload": payload}
        rows.append(row)
        return row
    append("opened", {"phase": "fixed", "engine_id": "trainer-5", "pid": 234})
    loaded = append("loaded", {"checkpoint": check.digest("checkpoint")})
    append("blas_preference_activated", {"state": {"observed": True}, "forward_start_receipt": None})
    start = append("forward_start", {})
    for event in ("blas_preference_forward_start", "blas_preference_forward_end"):
        append(event, {"state": {"observed": True}, "forward_start_receipt": start["receipt"]})
    append("forward_end", {"start_sequence": start["sequence"]})
    for event in ("blas_preference_optimizer_start", "blas_preference_optimizer_complete"):
        append(event, {"state": {"observed": True}, "forward_start_receipt": None})
    calls = []
    def validator(state, **kwargs):
        calls.append((copy.deepcopy(state), kwargs))
        if state.get("observed") is not True:
            raise ValueError("synthetic native rejection")
    monkeypatch.setitem(sys.modules, "prime_rl.utils.parity_blas", SimpleNamespace(validate_state=validator))
    return plan, rows, calls


def test_blas_receipts_forward_each_boundary_to_native_validator(controlled):
    plan, rows, calls = controlled
    assert blas_controls.requested(plan) == "cublas"
    blas_controls.trainer(rows, plan)
    assert len(calls) == 5
    for state, kwargs in calls:
        assert state == {"observed": True}
        assert kwargs == {"role": "trainer", "rank": 5, "load": {
            "plan": check.digest(plan), "phase": "fixed", "checkpoint": rows[1]["payload"]["checkpoint"],
            "loaded_receipt": rows[1]["receipt"], "engine": "trainer-5", "rank": 5, "pid": 234}}
    for row in rows:
        if row["event"] in blas_controls.EVENTS:
            state = {"blas_preference_activated": "ready", "blas_preference_forward_start": "forward",
                     "blas_preference_forward_end": "forward", "blas_preference_optimizer_start": "scored",
                     "blas_preference_optimizer_complete": "optimizer"}[row["event"]]
            blas_controls.event(row, "trainer", state, plan)
            with pytest.raises(check.ParityError):
                blas_controls.event(row, "trainer", "finished", plan)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "forward", "order", "native_failure", "optimizer_forward",
                                    "unplanned", "sampler_option", "trainer_option"])
def test_blas_binding_faults_fail(controlled, fault):
    plan, rows, calls = controlled
    if fault == "missing":
        rows.pop(2)
    elif fault == "duplicate":
        rows.append(copy.deepcopy(rows[2]))
    elif fault == "forward":
        rows[4]["payload"]["forward_start_receipt"] = check.digest("wrong")
    elif fault == "order":
        rows[2]["sequence"] = 50
    elif fault == "native_failure":
        rows[4]["payload"]["state"]["observed"] = False
    elif fault == "optimizer_forward":
        rows[-1]["payload"]["forward_start_receipt"] = rows[3]["receipt"]
    elif fault == "unplanned":
        plan.pop("diagnostic_blas_preference")
    elif fault == "sampler_option":
        plan["diagnostic_sampler_linear"] = None
    else:
        plan["runtime"]["trainer"]["effective_config"]["diagnostic_blas_preference"] = None
    with pytest.raises((check.ParityError, ValueError)):
        blas_controls.trainer(rows, plan)


def test_sampler_port_and_complete_decoder_projection_count(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "prime_rl.utils.shared_fa2_parity", SimpleNamespace(
        validate_state=lambda *args, **kwargs: calls.append((args, kwargs))))
    value = {"receipt": {"layers": 2}, "linear_controls": {"checked_projection_modules": 14}}
    blas_controls.sampler(value, {"load": 1}, {"provider": 2})
    assert calls == [(([value], [{"load": 1}], {"provider": 2}), {"blas_preference": "cublas"})]
    value["linear_controls"]["checked_projection_modules"] = 13
    with pytest.raises(check.ParityError, match="every decoder"):
        blas_controls.sampler(value, {}, {})


def test_shared_fa2_control_extension_keeps_native_validation(diagnostic, monkeypatch):
    plan, rows, _, _ = diagnostic
    plan.update(diagnostic_blas_preference="cublas", diagnostic_sampler_linear="torch")
    plan["runtime"]["trainer"] = {"effective_config": {"diagnostic_blas_preference": "cublas"}}
    plan["runtime"]["sampler"]["effective_config"].update(
        diagnostic_blas_preference="cublas", diagnostic_sampler_linear="torch")
    for row in rows:
        if row["event"] in ("shared_fa2_worker_state_start", "shared_fa2_worker_state_end"):
            row["payload"]["workers"][0].update(blas_preference={}, linear_controls={"checked_projection_modules": 14})
    calls = []
    monkeypatch.setitem(sys.modules, "prime_rl.utils.shared_fa2_parity", SimpleNamespace(
        validate_state=lambda *args, **kwargs: calls.append((args, kwargs))))
    shared_fa2.validate(rows, "sampler", plan)
    assert len(calls) == 2


def test_collector_orders_cohort_and_blas_events(controlled, monkeypatch):
    plan, rows, _ = controlled
    plan["cohort"] = {"policy": "rank_replicated_cases_v1"}
    rows.insert(1, {"event": "load_start", "payload": {}})
    rows.insert(4, {"event": "cohort_loss_normalization", "payload": {}})
    rows.insert(-2, {"event": "trainer_record", "payload": {}})
    rows.insert(-1, {"event": "optimizer_step_lr_zero", "payload": {"learning_rates": [0]}})
    rows.append({"event": "optimizer_step_completed", "payload": {}})
    monkeypatch.setattr(shared_fa2, "options", lambda plan: None)
    monkeypatch.setattr(blas_controls, "trainer", lambda *args: None)
    collect.validate_order(rows, "trainer", plan)
    plan.pop("cohort")
    with pytest.raises(check.ParityError, match="normalization"):
        collect.validate_order(rows, "trainer", plan)
