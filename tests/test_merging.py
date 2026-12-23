"""Merge fake model state through a worker, then independently verify its bindings."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import shutil

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import LocalBackend, Site
from prelude_hub.identity import canonical_json, digest
from prelude_hub.lineage import merge
from prelude_hub.merging import _parent, _request_valid, _weights, checkpoint_complete, merge_checkpoints, validate_merge, worker_result
from prelude_hub.service import Hub

CORPUS = Path(__file__).parent / "fixtures/compatibility/v1-7fc6822"


@pytest.fixture
def campaign(tmp_path):
    shutil.copytree(CORPUS / "store", tmp_path / ".hub")
    meta = json.loads((CORPUS / "fixture.json").read_bytes())
    return Hub(tmp_path), meta, [run["checkpoint"] for run in meta["runs"].values()]


def test_merge_worker_retains_coefficients_state_and_union_ancestry(campaign):
    hub, meta, parents = campaign
    result = merge_checkpoints(hub, parents, weights=[1, 3])
    assert result["simulation"] and result["receipt"]["coefficients"] == [0.25, 0.75]
    checkpoint = hub.store.get(result["checkpoint"])["payload"]
    assert validate_merge(hub, checkpoint) == result["receipt"]
    assert checkpoint["model_state"]["state_id"] == result["receipt"]["state_id"]
    assert checkpoint["full_state"] is None and "checkpoint" not in checkpoint
    assert checkpoint["consumption"]["committed_record_ids"] == []
    assert checkpoint["merge_execution"]["backend"] == "local"
    assert checkpoint["merge_execution"]["argv"][1:3] == ["-m", "prelude_hub.merging"]
    assert checkpoint["merge_execution"]["input_ids"] == checkpoint["inputs"]
    request = hub.store.get(checkpoint["merge_request"])["payload"]
    assert request["site_config"]["container_overlays"] == []
    assert Site.from_dict(request["site_config"]).identity() == request["site"]
    assert request["parents"] == parents and request["weights"] == [1, 3]
    assert request["parent_complete"] == [True, True] and request["allow_partial"] is False
    assert checkpoint["subject_complete"] is True and checkpoint_complete(hub, result["checkpoint"])
    assert result["receipt"]["subject_complete"] is True
    assert worker_result(request) == result["receipt"]
    remaining = hub.remaining(result["checkpoint"], meta["canonical"])
    prior = [hub.remaining(parent, meta["canonical"]) for parent in parents]
    expected = sorted(set().union(*(set(item["committed_source_records"]) for item in prior)))
    assert remaining["committed_source_records"] == expected
    assert remaining["ancestry_checkpoints"] == 3
    # The retry is a different attempt, with the same deterministic simulated state.
    repeated = merge_checkpoints(hub, parents, weights=[1, 3])
    assert repeated["checkpoint"] != result["checkpoint"]
    assert repeated["receipt"]["state_id"] == result["receipt"]["state_id"]
    assert repeated["receipt"]["request_digest"] != result["receipt"]["request_digest"]
    assert len(hub.store.list("merge_run")) == 2


def test_nested_merge_on_second_site_preserves_shared_ancestry_and_admission(campaign):
    hub, meta, parents = campaign
    first = merge_checkpoints(hub, parents)
    site = Site("cluster-two", hub.store.root / "second-cluster", hub.store.root, scheduler="slurm-shim")
    nested = merge_checkpoints(hub, [first["checkpoint"], parents[0]], site=site)
    payload = hub.store.get(nested["checkpoint"])["payload"]
    assert payload["merge_execution"]["backend"] == "slurm-shim"
    assert validate_merge(hub, payload) == nested["receipt"]
    assert hub.remaining(nested["checkpoint"], meta["canonical"])["ancestry_checkpoints"] == 4
    ancestry = hub._checkpoint_admission(nested["checkpoint"])
    assert {item["checkpoint"] for item in ancestry} == set(parents)
    assert all(item["assessment"]["final_candidate"] is False for item in ancestry)


@pytest.mark.parametrize("weights", [[], [1], [1, 2, 3], [True, 1], [0, 1], [-1, 1], [float("nan"), 1],
                                    [float("inf"), 1], (1, 1), ["1", 1], [1e-300, 1e300], [10**1000, 1]])
def test_invalid_weights_fail_before_any_execution(campaign, weights):
    hub, _, parents = campaign
    with pytest.raises(HubError, match="MERGE_WEIGHTS"):
        merge_checkpoints(hub, parents, weights=weights)
    assert not hub.store.list("merge_request")
    assert _weights([1e308, 1e308], 2)[1] == [0.5, 0.5]


@pytest.mark.parametrize("parents", [[], None, ["only-one"]])
def test_merging_requires_a_real_pair(campaign, parents):
    hub, _, _ = campaign
    with pytest.raises(HubError, match="MERGE_PARENTS"):
        merge_checkpoints(hub, parents)


def test_duplicate_legacy_ancestry_and_incompatible_or_missing_native_states(campaign, monkeypatch):
    hub, _, parents = campaign
    with pytest.raises(HubError, match="MERGE_PARENTS"):
        merge_checkpoints(hub, [parents[0], parents[0]])
    legacy = merge(hub.store, parents)
    with pytest.raises(HubError, match="MERGE_RUNTIME_UNAVAILABLE"):
        merge_checkpoints(hub, [legacy, parents[0]])
    original = hub.store.get(parents[1])["payload"]
    # An external store implementation must not silently supply real state to
    # this CPU producer. The built-in store itself already rejects that payload.
    with monkeypatch.context() as patch:
        patch.setattr(hub.store, "get", lambda reference: {"kind": "checkpoint", "payload": {**original, "simulation": False}})
        with pytest.raises(HubError, match="MERGE_EVIDENCE"):
            _parent(hub, parents[1], set())
    changed = hub.store.put("checkpoint", {**original, "model_signature": "wrong"})
    with pytest.raises(HubError, match="MERGE_INCOMPATIBLE"):
        merge_checkpoints(hub, [parents[0], changed])
    changed = deepcopy(original)
    changed["checkpoint"]["checkpoint_id"] = "wrong"
    bad = hub.store.put("checkpoint", changed)
    with pytest.raises(HubError, match="native state"):
        merge_checkpoints(hub, [parents[0], bad])
    changed["checkpoint"].pop("lock_id")
    missing = hub.store.put("checkpoint", changed)
    with pytest.raises(HubError, match="fields are missing"):
        merge_checkpoints(hub, [parents[0], missing])
    with pytest.raises(HubError, match="LINEAGE_CYCLE"):
        _parent(hub, parents[0], {parents[0]})


def test_compatible_native_hash_cannot_merge_different_model_families(campaign):
    hub, _, parents = campaign
    changed = deepcopy(hub.store.get(parents[1])["payload"])
    old_lock = hub.store.get(changed["checkpoint"]["lock_id"])["payload"]
    new_lock = {**old_lock, "base_model": "different-model-family"}
    changed["checkpoint"]["lock_id"] = hub.store.put("lock", new_lock)
    native = changed["checkpoint"]
    native["checkpoint_id"] = digest({key: value for key, value in native.items() if key != "checkpoint_id"})
    changed["model_signature"] = digest({key: new_lock[key] for key in ("base_model", "tokenizer", "template")})
    other = hub.store.put("checkpoint", changed)
    with pytest.raises(HubError, match="MERGE_INCOMPATIBLE"):
        merge_checkpoints(hub, [parents[0], other])


@pytest.mark.parametrize("mutation", ["schema", "parents", "parent_states", "binding", "coefficients", "code", "site", "partial_type", "partial_missing"])
def test_worker_request_contract_is_explicit(campaign, mutation):
    hub, _, parents = campaign
    merged = merge_checkpoints(hub, parents)
    checkpoint = hub.store.get(merged["checkpoint"])["payload"]
    request = deepcopy(hub.store.get(checkpoint["merge_request"])["payload"])
    if mutation == "schema":
        request["schema_version"] = True
    elif mutation == "parents":
        request["parents"] = [parents[0], parents[0]]
    elif mutation == "parent_states":
        request["parent_states"] = []
    elif mutation == "binding":
        request["model_binding"]["extra"] = "ignored"
    elif mutation == "coefficients":
        request["coefficients"] = [0.8, 0.2]
    elif mutation == "code":
        request["code_digest"] = "missing"
    elif mutation == "site":
        request["site"] = digest("different-site")
    elif mutation == "partial_type":
        request["allow_partial"] = "yes"
    else:
        request["parent_complete"] = [True]
    with pytest.raises(HubError, match="MERGE_EVIDENCE"):
        _request_valid(request)


@pytest.mark.parametrize("mutation", ["schema", "parents", "state", "receipt", "execution", "parent_pins", "completeness", "parent_completeness"])
def test_regrading_detects_changed_claims_even_with_new_artifact_hash(campaign, mutation):
    hub, _, parents = campaign
    merged = merge_checkpoints(hub, parents)
    value = deepcopy(hub.store.get(merged["checkpoint"])["payload"])
    if mutation == "schema":
        value["schema_version"] = 1
    elif mutation == "parents":
        value["parents"].reverse()
    elif mutation == "state":
        value["model_state"]["state_id"] = digest("invented-state")
    elif mutation == "receipt":
        value["merge_receipt"]["coefficients"] = [0.9, 0.1]
    elif mutation == "execution":
        value["merge_execution"]["exit_code"] = 1
    elif mutation == "completeness":
        value["subject_complete"] = False
    else:
        request = deepcopy(hub.store.get(value["merge_request"])["payload"])
        if mutation == "parent_pins":
            request["parent_states"][0] = digest("invented-parent")
        else:
            request["parent_complete"][0] = False
            request["allow_partial"] = True
        value["merge_request"] = hub.store.put("merge_request", request)
        value["merge_receipt"] = worker_result(request)
    bad = hub.store.put("checkpoint", value)
    with pytest.raises(HubError, match="MERGE_EVIDENCE|ADAPTER_EXECUTION"):
        validate_merge(hub, hub.store.get(bad)["payload"])


def test_partial_merge_requires_explicit_opt_in_and_cannot_hide_nested_incomplete_input(tmp_path):
    from prelude_hub.config import load_config
    from prelude_hub.service import initialize
    info = initialize(tmp_path / "partial")
    hub = Hub(info["workspace"])
    frozen = hub.freeze(load_config(info["experiment"]))
    partial = hub.run(frozen["locks"]["baseline"], fault="uncommitted")["checkpoint"]
    full = hub.run(frozen["locks"]["treatment"])["checkpoint"]
    assert not checkpoint_complete(hub, partial) and checkpoint_complete(hub, full)
    with pytest.raises(HubError, match="MERGE_PARTIAL"):
        merge_checkpoints(hub, [partial, full])
    assert not hub.store.list("merge_request")
    merged = merge_checkpoints(hub, [partial, full], allow_partial=True)
    value = hub.store.get(merged["checkpoint"])["payload"]
    assert value["subject_complete"] is False and merged["receipt"]["parent_complete"] == [False, True]
    with pytest.raises(HubError, match="MERGE_PARTIAL"):
        merge_checkpoints(hub, [merged["checkpoint"], full])
    nested = merge_checkpoints(hub, [merged["checkpoint"], full], allow_partial=True)
    assert not checkpoint_complete(hub, nested["checkpoint"])
    assert nested["receipt"]["subject_complete"] is False
    # No field in a partial wrapper can change its native optimizer commitment.
    native = deepcopy(hub.store.get(partial)["payload"])
    native["complete"] = True
    forged = hub.store.put("checkpoint", native)
    with pytest.raises(HubError, match="Parent completeness"):
        checkpoint_complete(hub, forged)
    native["total_consumption"]["committed_steps"] = native["planned_steps"]
    forged = hub.store.put("checkpoint", native)
    with pytest.raises(HubError, match="optimizer progress"):
        checkpoint_complete(hub, forged)
    native["checkpoint"]["full_state"] = None
    native["checkpoint"]["checkpoint_id"] = digest({key: item for key, item in native["checkpoint"].items() if key != "checkpoint_id"})
    forged = hub.store.put("checkpoint", native)
    with pytest.raises(HubError, match="missing optimizer progress"):
        checkpoint_complete(hub, forged)


@pytest.mark.parametrize("fault", ["nonzero", "missing", "json", "override", "start"])
def test_worker_failures_keep_failed_attempt_and_never_publish_checkpoint(campaign, monkeypatch, fault):
    hub, _, parents = campaign
    original = LocalBackend.run
    def faulty(self, job):
        if fault == "start":
            raise HubError("execution_start", "simulated failed worker start")
        execution = original(self, job)
        result_path = Path(job.cwd) / "result.json"
        if fault == "nonzero":
            execution["state"] = "failed"
            execution["exit_code"] = 1
        elif fault == "missing":
            result_path.unlink()
        elif fault == "json":
            result_path.write_text("{")
        else:
            receipt = json.loads(result_path.read_bytes())
            receipt["coefficients"] = [0.9, 0.1]
            result_path.write_bytes(canonical_json(receipt))
        return execution
    monkeypatch.setattr(LocalBackend, "run", faulty)
    with pytest.raises(HubError, match="ADAPTER_EXECUTION|MERGE_OUTPUT|MERGE_EVIDENCE|execution_start"):
        merge_checkpoints(hub, parents)
    assert len(hub.store.list("checkpoint")) == 2
    attempts = hub.store.list("merge_run")
    assert len(attempts) == 1 and attempts[0]["payload"]["state"] == "failed"
    assert hub.store.get(attempts[0]["payload"]["request"])["kind"] == "merge_request"
    assert len(list((hub.store.root / "work").glob("merge-*/failure.json"))) == 1


def test_worker_entrypoint_uses_same_request_contract(campaign, monkeypatch, tmp_path):
    hub, _, parents = campaign
    merged = merge_checkpoints(hub, parents)
    checkpoint = hub.store.get(merged["checkpoint"])["payload"]
    request = hub.store.get(checkpoint["merge_request"])["payload"]
    path, output = tmp_path / "request.json", tmp_path / "out.json"
    path.write_bytes(canonical_json(request))
    monkeypatch.setattr("sys.argv", ["merging", "--request", str(path), "--output", str(output)])
    with pytest.warns(RuntimeWarning, match="found in sys.modules"):
        runpy.run_module("prelude_hub.merging", run_name="__main__")
    assert json.loads(output.read_bytes()) == merged["receipt"]
