"""Four synthetic cases, eight observations; these tests attest no GPU execution."""

import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys

import pytest

from qualification.prime_rl.parity import check, collect, replicated, replicated_receipts as receipts
from qualification.prime_rl.parity.test_check import fixture


@pytest.fixture
def inputs():
    plan = {"schema_version": 1, "kind": "prime_rl_parity_plan", "simulation": True, "profile": "smoke",
            "trainer_ranks": list(range(8)), "sampler_worker_ranks": [0], "phases": {}, "runtime": {},
            "checkpoints": {name: {"files": {"model.safetensors": check.digest(name)}} for name in ("A", "B")},
            "tokenizer": check.digest("tokenizer"), "chat_template": check.digest("template"),
            "readback": {"checkpoint": "B", "trainer_world_size": 8, "completion_sha256": check.digest("completion"),
                         "export_files_sha256": check.digest("export")}}
    cases = [f"case-{index}" for index in range(4)]
    plan["cohort"] = {"policy": replicated.POLICY, "unique_case_count": 4, "replicas": 2,
                      "rank_assignments": [{"rank": rank, "case_id": cases[rank % 4], "replica": rank // 4,
                                            "trainer_task": rank // 4, "local_rank": rank % 4} for rank in range(8)]}
    phases = {}
    for phase in replicated.PHASES:
        mode = "rollout" if phase == "rollout" else "fixed_score"
        trainer, sampler, probes, tolerance = fixture(mode)
        checkpoint_name = "A" if phase == "fixed" else "B"
        checkpoint = check.digest(plan["checkpoints"][checkpoint_name]["files"])
        version = 0 if phase == "fixed" else 1
        for role, capture in (("trainer", trainer), ("sampler", sampler)):
            capture["records"] = [{**copy.deepcopy(capture["records"][0]), "case_id": cases[rank % 4],
                                   "engine_id": f"trainer-{rank}" if role == "trainer" else "sampler-0"}
                                  for rank in range(8 if role == "trainer" else 4)]
            engines = [f"trainer-{rank}" for rank in range(8)] if role == "trainer" else ["sampler-0"]
            capture["runtime"]["engine_ids"] = engines
            capture["runtime"]["effective_config"]["distributed_layout"] = {
                "processes": 8 if role == "trainer" else 1, "nodes": 2 if role == "trainer" else 1}
            capture["identity"].update(checkpoint=checkpoint, policy_version=version)
            capture["load_acknowledgments"] = [{**copy.deepcopy(capture["load_acknowledgments"][0]),
                "engine_id": engine, "requested_checkpoint": checkpoint, "loaded_checkpoint": checkpoint,
                "policy_version": version, "cache_policy_version": version if role == "sampler" else None,
                "receipt": check.digest(phase + engine)} for engine in engines]
            for record in capture["records"]:
                record["weight_context"].update(forward_checkpoint=checkpoint, version_start=version, version_end=version)
                if phase != "fixed":
                    record["logprobs"] = [None, -.1, -.4, -.9]
                    if role == "trainer":
                        record["sampling_logprobs"] = record["logprobs"].copy()
            plan["runtime"][role] = copy.deepcopy(capture["runtime"])
        for capture in (trainer, sampler):
            capture["identity"]["inputs"] = check.input_digest(sampler["records"])
        probes["cases"] = [{**copy.deepcopy(probes["cases"][0]), "case_id": case} for case in cases]
        plan["phases"][phase] = {"mode": mode, "checkpoint": checkpoint_name, "policy_version": version,
            "probes": [{"case_id": case} for case in cases],
            "tolerance": {**{key: value for key, value in tolerance.items() if key not in ("scope", "schema_version", "kind")},
                          "min_cases": 4, "review_reference": "synthetic-original-limits"}}
        phases[phase] = {"trainer": trainer, "sampler": sampler, "probes": probes}
    return plan, phases


def test_each_replica_checks_original_population_without_mutating_receipts(inputs):
    plan, phases = inputs
    original = copy.deepcopy(inputs)
    artifacts = replicated.numerical_artifacts(plan, phases, {"simulation": True})
    report = artifacts["report.json"]
    assert report["status"] == "passed" and report["simulation"] is True
    assert report["unique_case_count"] == report["sampler_requests_per_phase"] == 4
    assert report["trainer_observations_per_phase"] == 8
    assert report["qualification"] is report["release_eligible"] is False
    for replica in range(2):
        view = artifacts[f"replica-{replica}/fixed-trainer.json"]
        actual = view["runtime"]["effective_config"]
        assert actual["distributed_layout"] == {"processes": 8, "nodes": 2}
        assert actual["hardware"] == plan["runtime"]["trainer"]["effective_config"]["hardware"]
        assert actual["capture_view"]["actual_engine_ids"] == plan["runtime"]["trainer"]["engine_ids"]
        assert len(view["runtime"]["engine_ids"]) == len(view["records"]) == 4
        assert artifacts[f"replica-{replica}/fixed-tolerance.json"]["limits"] == plan["phases"]["fixed"]["tolerance"]["limits"]
        assert report["replicas"][str(replica)]["reload"]["changed_score_tokens"] == 12
    assert inputs == original


def test_one_bad_replica_fails_without_averaging(inputs):
    plan, phases = inputs
    phases["rollout"]["trainer"]["records"][7]["logprobs"][-1] -= 2
    artifacts = replicated.numerical_artifacts(plan, phases, {"simulation": True})
    report = artifacts["report.json"]
    assert report["status"] == "failed"
    assert report["replicas"]["0"]["status"] == "passed"
    assert report["replicas"]["1"]["status"] == "failed"
    token = report["paired_token_ranges"]["rollout"][-1]
    assert token["trainer_ranks"] == [3, 7]
    assert token["delta_by_replica"] == [0., -2.]
    assert token["delta_range"] == [-2., 0.]


@pytest.mark.parametrize("fault", ["missing_rank", "duplicate_rank", "wrong_case", "missing_ack", "duplicate_ack",
                                    "checkpoint", "runtime", "sampler_population", "probes", "cohort", "assignment",
                                    "rank_list", "single_node", "sampler_layout", "phase_population", "missing_phase", "review"])
def test_incomplete_or_misassigned_population_rejected(inputs, fault):
    plan, phases = inputs
    capture = phases["fixed"]["trainer"]
    if fault == "missing_rank":
        capture["records"].pop()
    elif fault == "duplicate_rank":
        capture["records"][7]["engine_id"] = "trainer-6"
    elif fault == "wrong_case":
        capture["records"][7]["case_id"] = "case-0"
    elif fault == "missing_ack":
        capture["load_acknowledgments"].pop()
    elif fault == "duplicate_ack":
        capture["load_acknowledgments"][7]["engine_id"] = "trainer-6"
    elif fault == "checkpoint":
        capture["identity"]["checkpoint"] = check.digest("wrong")
    elif fault == "runtime":
        capture["runtime"]["container"] = check.digest("wrong")
    elif fault == "sampler_population":
        phases["fixed"]["sampler"]["records"].reverse()
    elif fault == "probes":
        phases["fixed"]["probes"]["cases"].pop()
    elif fault == "cohort":
        plan.pop("cohort")
    elif fault == "assignment":
        plan["cohort"]["rank_assignments"][7]["replica"] = 0
    elif fault == "rank_list":
        plan["trainer_ranks"].pop()
    elif fault == "single_node":
        plan["runtime"]["trainer"]["effective_config"]["distributed_layout"]["nodes"] = 1
    elif fault == "sampler_layout":
        plan["runtime"]["sampler"]["engine_ids"].append("sampler-1")
    elif fault == "phase_population":
        plan["phases"]["rollout"]["probes"].reverse()
    elif fault == "missing_phase":
        phases.pop("reloaded")
    else:
        plan["phases"]["fixed"]["tolerance"]["review_reference"] = " "
    with pytest.raises(check.ParityError):
        replicated.numerical_artifacts(plan, phases, {})


def test_no_legacy_single_node_bypass(inputs, tmp_path, monkeypatch):
    plan, _ = inputs
    def forbidden(*args, **kwargs):
        pytest.fail("Read/scored journals before full native gate")
    monkeypatch.setattr(collect, "phase_inputs", forbidden)
    with pytest.raises(check.ParityError, match="authenticated replicated"):
        collect.assemble(plan, tmp_path)
    stripped = copy.deepcopy(plan)
    stripped.pop("cohort")
    with pytest.raises(check.ParityError, match="authenticated replicated"):
        collect.assemble(stripped, tmp_path)
    monkeypatch.setattr(receipts, "validate", lambda *args, **kwargs: check.need(False, "native gate failed"))
    with pytest.raises(check.ParityError, match="native gate failed"):
        replicated.assemble(plan, tmp_path, collection_manifest=tmp_path / "manifest.json",
                            collection_manifest_sha256="0" * 64, native_source=tmp_path / "source")


def test_collector_gate_precedes_views_and_evidence_rechecked(inputs, tmp_path, monkeypatch):
    plan, phases = inputs
    calls = []
    monkeypatch.setattr(receipts, "validate", lambda *args, **kwargs: calls.append("gate") or {"simulation": True})
    def phase_inputs(plan, root, phase):
        calls.append(phase)
        return {key: phases[phase][key] for key in ("trainer", "sampler")}, phases[phase]["probes"], []
    monkeypatch.setattr(collect, "phase_inputs", phase_inputs)
    monkeypatch.setattr(collect, "sampler_continuity", lambda *args: calls.append("continuity"))
    monkeypatch.setattr(receipts, "authenticate", lambda *args: calls.append("rehash"))
    result = replicated.assemble(plan, tmp_path, collection_manifest=tmp_path / "manifest.json",
                                 collection_manifest_sha256="0" * 64, native_source=tmp_path / "source")
    assert result["report.json"]["status"] == "passed"
    assert calls == ["gate", *replicated.PHASES, "continuity", "rehash"]


def test_checker_remains_byte_identical():
    assert hashlib.sha256(Path(check.__file__).read_bytes()).hexdigest() == "201b5aa627929295e19e1e0db09f58b3a02089ce0d51653262508de8a2c6fdf9"


@pytest.mark.parametrize("status,exit_code", [("passed", 0), ("failed", 1)])
def test_cli_reports_both_replica_result(inputs, tmp_path, monkeypatch, capsys, status, exit_code):
    plan, phases = inputs
    if status == "failed":
        phases["fixed"]["trainer"]["records"][4]["logprobs"][-1] -= 1
    artifacts = replicated.numerical_artifacts(plan, phases, {"simulation": True})
    (tmp_path / "capture").mkdir()
    (tmp_path / "capture/plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr(replicated, "assemble", lambda *args, **kwargs: artifacts)
    args = [str(tmp_path / "capture"), "--collection-manifest", str(tmp_path / "capture/manifest.json"),
            "--collection-manifest-sha256", "0" * 64, "--native-source", str(tmp_path / "source"),
            "--output", str(tmp_path / "output")]
    assert replicated.main(args) == exit_code
    assert json.loads(capsys.readouterr().out)["status"] == status
    assert check.bundle_report(tmp_path / "output/replica-0/bundle.json") == artifacts["replica-0/report.json"]
    assert replicated.main(args) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "invalid"
    monkeypatch.setattr(sys, "argv", ["replicated", *args])
    with pytest.warns(RuntimeWarning, match="found in sys.modules"):
        with pytest.raises(SystemExit) as error:
            runpy.run_module(replicated.__name__, run_name="__main__")
    assert error.value.code == 2
