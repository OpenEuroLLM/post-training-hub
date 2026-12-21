"""Validate declared d57 BLAS observations without changing journal contents."""
from collections import Counter

from qualification.prime_rl.parity import check

EVENTS = {
    "blas_preference_activated", "blas_preference_forward_start", "blas_preference_forward_end",
    "blas_preference_optimizer_start", "blas_preference_optimizer_complete",
}


def requested(plan):
    selected = plan.get("diagnostic_blas_preference")
    effective = [plan.get("runtime", {}).get(role, {}).get("effective_config", {})
                 for role in ("trainer", "sampler")]
    if selected is None:
        check.need(plan.get("diagnostic_sampler_linear") is None
                   and all(value.get("diagnostic_blas_preference") is None
                           and value.get("diagnostic_sampler_linear") is None for value in effective),
                   "Unbound diagnostic BLAS/linear declaration")
        return None
    check.need(selected == "cublas" and all(value.get("diagnostic_blas_preference") == selected for value in effective)
               and plan.get("diagnostic_sampler_linear") == effective[1].get("diagnostic_sampler_linear") == "torch"
               and effective[1].get("native_inference_config", {}).get("shared_fa2_diagnostic") is not None,
               "Unsupported or inconsistent diagnostic BLAS/linear declaration")
    return selected


def event(row, role, state, plan):
    check.need(requested(plan) == "cublas" and role == "trainer", "Unplanned diagnostic BLAS event")
    expected = {"blas_preference_activated": "ready", "blas_preference_forward_start": "forward",
                "blas_preference_forward_end": "forward", "blas_preference_optimizer_start": "scored",
                "blas_preference_optimizer_complete": "optimizer"}
    check.need(row["event"] in expected and state == expected[row["event"]],
               "Diagnostic BLAS event outside its native operation")
    check.fields(row["payload"], ("state", "forward_start_receipt"), "diagnostic BLAS payload")


def trainer(rows, plan):
    if requested(plan) is None:
        return
    from prime_rl.utils.parity_blas import validate_state
    header = rows[0]["payload"]
    loaded = next(row for row in rows if row["event"] == "loaded")
    rank = int(header["engine_id"].removeprefix("trainer-"))
    load = {"plan": check.digest(plan), "phase": header["phase"],
            "checkpoint": loaded["payload"]["checkpoint"], "loaded_receipt": loaded["receipt"],
            "engine": header["engine_id"], "rank": rank, "pid": header["pid"]}
    observations = [row for row in rows if row["event"] in EVENTS]
    starts = {row["receipt"]: row for row in rows if row["event"] == "forward_start"}
    check.need(Counter(row["event"] for row in observations) == {
        "blas_preference_activated": 1, "blas_preference_forward_start": len(starts),
        "blas_preference_forward_end": len(starts), "blas_preference_optimizer_start": 1,
        "blas_preference_optimizer_complete": 1}, "Incomplete/duplicate diagnostic BLAS observations")
    for row in observations:
        check.fields(row["payload"], ("state", "forward_start_receipt"), "diagnostic BLAS payload")
        validate_state(row["payload"]["state"], role="trainer", rank=rank, load=load)
    def one(event_name):
        return next(row for row in observations if row["event"] == event_name)
    activation = one("blas_preference_activated")
    optimizer_start, optimizer_end = one("blas_preference_optimizer_start"), one("blas_preference_optimizer_complete")
    check.need(all(row["payload"]["forward_start_receipt"] is None
                   for row in (activation, optimizer_start, optimizer_end)), "Non-forward BLAS receipt has a forward binding")
    ends = {row["payload"]["start_sequence"]: row for row in rows if row["event"] == "forward_end"}
    for name in ("blas_preference_forward_start", "blas_preference_forward_end"):
        check.need({row["payload"]["forward_start_receipt"] for row in observations if row["event"] == name}
                   == set(starts), "Diagnostic BLAS observation belongs to another forward")
    for key, start in starts.items():
        before = next(row for row in observations if row["event"] == "blas_preference_forward_start"
                      and row["payload"]["forward_start_receipt"] == key)
        after = next(row for row in observations if row["event"] == "blas_preference_forward_end"
                     and row["payload"]["forward_start_receipt"] == key)
        check.need(loaded["sequence"] < activation["sequence"] < start["sequence"] < before["sequence"]
                   < after["sequence"] < ends[start["sequence"]]["sequence"] < optimizer_start["sequence"]
                   < optimizer_end["sequence"], "Diagnostic BLAS forward/optimizer order differs")


def sampler(value, load, selected):
    from prime_rl.utils.shared_fa2_parity import validate_state
    validate_state([value], [load], selected, blas_preference="cublas")
    check.need(type(value["linear_controls"]["checked_projection_modules"]) is int
               and value["linear_controls"]["checked_projection_modules"] == 7 * value["receipt"]["layers"],
               "Diagnostic linear receipts must cover every decoder projection")
