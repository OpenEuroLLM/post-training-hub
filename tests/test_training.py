import json
from pathlib import Path
import runpy
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import LocalBackend, Site
from prelude_hub.identity import canonical_json, digest
from prelude_hub.training import (CommandTrainer, ShimTrainer, _read_result, _request,
    rl_preflight, validate_continuation, validate_prepared, validate_rl_result,
    validate_training_result, verify_rollout_archive)
from prelude_hub import worker


def prepared():
    examples = [
        {"record_id": "source-a", "source_record_id": "source-a", "variant_id": "variant-a",
         "input_ids": [10, 11, 12], "labels": [-100, 11, 12], "assistant_mask": [0, 1, 1]},
        {"record_id": "source-b", "source_record_id": "source-b", "variant_id": "variant-b",
         "input_ids": [21, 22], "labels": [-100, 22], "assistant_mask": [0, 1]},
    ]
    return {"examples": examples, "receipt": {"schema_version": 1, "examples_digest": digest(examples), "policy": {"supervision": "all_assistant"},
            "template_digest": "sha256:template", "tokenizer_digest": "sha256:tokenizer"}}


def request(**kwargs):
    defaults = dict(lock={"base_model": "pinned-base", "train_recipe": "cpu-reference", "steps": 2},
                    prepared=prepared(), attempt_id="attempt-one", granularity="row", parent=None,
                    continuation="fresh", fault=None, simulation=True)
    return _request(**(defaults | kwargs))


def mutate_prepared(fn):
    bundle = prepared()
    fn(bundle)
    bundle["receipt"]["examples_digest"] = digest(bundle["examples"])
    return bundle


def test_subprocess_training_consumption_and_site_portability(tmp_path):
    lock = {"lock_id": "lock-frozen", "base_model": "base", "train_recipe": "shim", "steps": 3}
    trainer = ShimTrainer()
    first = trainer.run(lock, prepared(), tmp_path / "local")
    site = Site.from_dict({"schema_version": 1, "name": "other-cluster", "scheduler": "slurm-shim", "work_root": str(tmp_path / "slurm"), "storage_root": str(tmp_path / "artifacts")})
    second = trainer.run(lock, prepared(), tmp_path / "slurm", site=site)
    assert first["effective"] == second["effective"]
    assert first["lock_id"] == second["lock_id"] == "lock-frozen"
    assert first["attempt_id"] != second["attempt_id"]
    assert first["execution"]["backend"] == "local"
    assert second["execution"]["backend"] == "slurm-shim"
    assert first["consumption"]["committed_steps"] == 3
    assert [x["record_id"] for x in first["consumption"]["committed_occurrences"]] == ["source-a", "source-b", "source-a"]
    assert first["consumption"]["input_tokens"] == 8
    assert first["consumption"]["supervised_tokens"] == 5
    assert first["checkpoint"]["full_state"]["optimizer"]["steps"] == 3
    assert first["simulation"] is True
    assert Path(first["attempt_directory"], "request.json").is_file()


def test_resume_restores_sampler_and_optimizer_but_fork_resets(tmp_path):
    trainer = ShimTrainer()
    lock = {"base_model": "base", "train_recipe": "shim", "steps": 2}
    initial = trainer.run(lock, prepared(), tmp_path, fault="uncommitted")
    parent = initial["checkpoint"]
    resumed = trainer.run(lock, prepared(), tmp_path, parent=parent, continuation="resume")
    with pytest.raises(HubError, match="resume_complete"):
        trainer.run(lock, prepared(), tmp_path, parent=resumed["checkpoint"], continuation="resume")
    assert resumed["consumption"]["committed_record_ids"] == ["source-b"]
    assert resumed["checkpoint"]["full_state"]["optimizer"]["steps"] == 2
    assert resumed["checkpoint"]["full_state"]["sampler"]["position"] == 2
    assert resumed["checkpoint"]["parents"] == [parent["checkpoint_id"]]
    forked = trainer.run({**lock, "steps": 1}, prepared(), tmp_path, parent=parent, continuation="fork")
    assert forked["consumption"]["committed_record_ids"] == ["source-a"]
    assert forked["checkpoint"]["full_state"]["optimizer"]["steps"] == 1
    assert forked["checkpoint"]["parents"] == [parent["checkpoint_id"]]
    with pytest.raises(HubError, match="resume_incompatible"):
        trainer.run({**lock, "base_model": "changed"}, prepared(), tmp_path, parent=parent, continuation="resume")


def test_coarse_and_uncommitted_are_honest(tmp_path):
    trainer = ShimTrainer()
    lock = {"steps": 2}
    coarse = trainer.run(lock, prepared(), tmp_path, granularity="checkpoint")
    assert coarse["consumption"]["committed_record_ids"] is None
    assert coarse["consumption"]["committed_occurrences"] is None
    interrupted = trainer.run(lock, prepared(), tmp_path, fault="uncommitted")
    assert len(interrupted["consumption"]["delivered_occurrences"]) == 2
    assert len(interrupted["consumption"]["committed_occurrences"]) == 1
    assert interrupted["consumption"]["committed_record_ids"] == ["source-a"]


@pytest.mark.parametrize("fault, code", [("exit", "training_execution_failed"), ("missing", "training_execution_failed"),
    ("corrupt", "invalid_worker_output"), ("partial", "invalid_worker_output"), ("ignored", "effective_config_mismatch"),
    ("timeout", "training_execution_failed")])
def test_failed_attempt_evidence_survives_and_retry_is_new(tmp_path, fault, code):
    trainer = ShimTrainer()
    with pytest.raises(HubError, match=code):
        trainer.run({"steps": 2}, prepared(), tmp_path, fault=fault, timeout_seconds=0.1 if fault == "timeout" else 10)
    failures = list(tmp_path.glob("attempt-*/failure.json"))
    assert len(failures) == 1
    original = failures[0].read_bytes()
    successful = trainer.run({"steps": 2}, prepared(), tmp_path)
    assert failures[0].read_bytes() == original
    assert Path(successful["attempt_directory"]) != failures[0].parent


def test_command_adapter_requires_real_runtime_evidence(tmp_path):
    fake_real = CommandTrainer((sys.executable, "-m", "prelude_hub.worker", "train"))
    with pytest.raises(HubError, match="training_receipt_mismatch"):
        fake_real.run({"steps": 2}, prepared(), tmp_path)
    with pytest.raises(HubError, match="real_fault_injection"):
        fake_real.run({"steps": 2}, prepared(), tmp_path, fault="exit")
    missing = CommandTrainer((str(tmp_path / "nonexistent"),), simulation=True)
    with pytest.raises(HubError, match="execution_start"):
        missing.run({"steps": 1}, prepared(), tmp_path)
    assert len(list(tmp_path.glob("attempt-*/failure.json"))) == 2
    with pytest.raises(HubError, match="adapter_simulation"):
        CommandTrainer(("python",), simulation="false")
    with pytest.raises(HubError, match="execution_binding"):
        ShimTrainer().run({"steps": 1}, prepared(), tmp_path, site=Site.local(tmp_path), backend=LocalBackend())


@pytest.mark.parametrize("bad", [None, [], {}, {"receipt": {}}, {"receipt": [], "examples": []}])
def test_preparation_receipt_required(bad):
    with pytest.raises(HubError, match="missing_mask_receipt"):
        validate_prepared(bad)


def test_prepared_data_integrity_and_empty_selection():
    bundle = prepared()
    bundle["examples"][0]["labels"][0] = 10
    with pytest.raises(HubError, match="preparation_digest"):
        validate_prepared(bundle)
    for examples in ([], None, "bad"):
        with pytest.raises(HubError, match="empty_training_data"):
            validate_prepared({"receipt": {"schema_version": 1}, "examples": examples})
    for version in (None, True, 3):
        bundle = prepared()
        bundle["receipt"]["schema_version"] = version
        with pytest.raises(HubError, match="mask_receipt_schema"):
            validate_prepared(bundle)


@pytest.mark.parametrize("fn, code", [
    (lambda b: b["examples"].__setitem__(0, None), "invalid_prepared"),
    (lambda b: b["examples"][0].update(record_id=""), "invalid_prepared"),
    (lambda b: b["examples"][0].update(source_record_id=1), "invalid_prepared"),
    (lambda b: b["examples"][1].update(variant_id="variant-a"), "duplicate_variant"),
    (lambda b: b["examples"][1].update(variant_id=1), "duplicate_variant"),
    (lambda b: b["examples"][0].update(input_ids=None), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(labels=None), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(input_ids=[]), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(input_ids=[-1, 11, 12]), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(input_ids=[True, 11, 12]), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(labels=[-100, 15, 12]), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(labels=[-100, 11, True]), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(labels=[-100, -100, -100]), "empty_supervision"),
    (lambda b: b["examples"][0].update(assistant_mask="bad"), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(assistant_mask=[0]), "invalid_loss_mask"),
    (lambda b: b["examples"][0].update(assistant_mask=[1, 1, 1]), "invalid_loss_mask"),
])
def test_prepared_invalid_semantics(fn, code):
    with pytest.raises(HubError, match=code):
        validate_prepared(mutate_prepared(fn))


def test_optional_source_and_variant_fields():
    bundle = prepared()
    for row in bundle["examples"]:
        for key in ("source_record_id", "variant_id", "assistant_mask"):
            row.pop(key)
    bundle["receipt"]["examples_digest"] = digest(bundle["examples"])
    req = request(prepared=bundle)
    result = worker.train(req)
    validate_training_result(req, result)


@pytest.mark.parametrize("options, code", [
    ({"lock": {}}, "missing_lock"), ({"lock": None}, "missing_lock"),
    ({"lock": {"steps": 0}}, "training_steps"), ({"lock": {"steps": True}}, "training_steps"),
    ({"lock": {"steps": 100001}}, "training_steps"), ({"granularity": "estimated"}, "consumption_granularity"),
    ({"fault": "nonsense"}, "unknown_fault"), ({"continuation": "continue"}, "continuation_mode"),
    ({"continuation": "resume"}, "continuation_parent"), ({"parent": {}}, "continuation_parent"),
])
def test_request_and_continuation_guards(options, code):
    with pytest.raises(HubError, match=code):
        request(**options)


def test_resume_state_requirements():
    for state in (None, {}, {"optimizer": "yes"}, {"optimizer": {}, "scheduler": {}, "sampler": {}}):
        with pytest.raises(HubError, match="resume_state_missing"):
            validate_continuation({"full_state": state}, "resume", "identity")
    for state in (
        {"optimizer": "x", "scheduler": "x", "sampler": "x"},
        {"optimizer": {"steps": -1}, "scheduler": {"steps": -1}, "sampler": {"position": 0}},
        {"optimizer": {"steps": 1}, "scheduler": {"steps": 2}, "sampler": {"position": 0}},
        {"optimizer": {"steps": 1}, "scheduler": {"steps": 1}, "sampler": {"position": -1}},
    ):
        with pytest.raises(HubError, match="resume_state_invalid"):
            validate_continuation({"full_state": state}, "resume", "identity")


@pytest.mark.parametrize("mutate,code", [
    (lambda r: r.update(extra=True), "training_receipt_schema"),
    (lambda r: r.update(schema_version=2), "training_receipt_schema"),
    (lambda r: r.update(schema_version=True), "training_receipt_schema"),
    (lambda r: r.update(simulation=1), "training_receipt_schema"),
    (lambda r: r.update(kind="wrong"), "training_receipt_schema"),
    (lambda r: r.update(lock_id="different"), "training_receipt_mismatch"),
    (lambda r: r.update(mask_receipt={}), "mask_receipt_mismatch"),
    (lambda r: r.update(consumption={}), "consumption_schema"),
    (lambda r: r["consumption"].update(granularity="checkpoint"), "consumption_granularity"),
    (lambda r: r["consumption"]["delivered_occurrences"].reverse(), "consumption_order"),
    (lambda r: r["consumption"].update(committed_steps=99), "consumption_count"),
    (lambda r: r["consumption"].update(committed_steps=True), "consumption_count"),
    (lambda r: r["consumption"].update(committed_record_ids=[]), "consumption_rows"),
    (lambda r: r["consumption"].update(committed_occurrences=[]), "consumption_rows"),
    (lambda r: r["consumption"].update(input_tokens=99), "consumption_count"),
    (lambda r: r["consumption"].update(supervised_tokens=99), "consumption_count"),
    (lambda r: r["checkpoint"].update(parents=["invented"]), "checkpoint_mismatch"),
    (lambda r: r["checkpoint"].update(simulation=1), "checkpoint_mismatch"),
    (lambda r: r["checkpoint"].update(checkpoint_id="wrong"), "checkpoint_digest"),
])
def test_runtime_receipt_rejects_unsupported_claims(mutate, code):
    req = request()
    result = worker.train(req)
    mutate(result)
    with pytest.raises(HubError, match=code):
        validate_training_result(req, result)


def test_coarse_cannot_claim_row_precision_and_bad_top_level():
    req = request(granularity="checkpoint")
    result = worker.train(req)
    result["consumption"]["committed_record_ids"] = []
    with pytest.raises(HubError, match="consumption_false_precision"):
        validate_training_result(req, result)
    with pytest.raises(HubError, match="training_receipt_schema"):
        validate_training_result(req, [])


def test_worker_output_errors(tmp_path):
    with pytest.raises(HubError, match="invalid_worker_output"):
        _read_result(tmp_path / "absent")
    (tmp_path / "source").write_text("{}")
    (tmp_path / "link").symlink_to(tmp_path / "source")
    with pytest.raises(HubError, match="symlink"):
        _read_result(tmp_path / "link")


def test_rl_preflight_runs_real_worker_and_verifies_archive(tmp_path):
    result = rl_preflight(tmp_path)
    manifest = verify_rollout_archive(Path(result["archive"]))
    assert manifest["summary"]["raw_rollouts"] == 8
    assert manifest["summary"]["effective_rollouts"] == 2
    assert manifest["summary"]["rejections"] == ["empty", "truncated", "malformed", "missing_resource", "empty_final", "wrong_language"]
    assert result["execution"]["state"] == "completed"
    with pytest.raises(HubError, match="rl_unsafe_reward"):
        rl_preflight(tmp_path, fault="unsafe_reward")
    with pytest.raises(HubError, match="rl_execution_failed"):
        rl_preflight(tmp_path, fault="exit")


@pytest.mark.parametrize("mutate,code", [
    (lambda r: r.update(extra=1), "rl_receipt_schema"),
    (lambda r: r.update(schema_version=2), "rl_receipt_schema"),
    (lambda r: r.update(simulation=1), "rl_receipt_schema"),
    (lambda r: r.update(kind="other"), "rl_receipt_schema"),
    (lambda r: r.update(cases=[None]), "rl_coverage"),
    (lambda r: r.update(cases=[]), "rl_coverage"),
    (lambda r: r.update(cases=None), "rl_coverage"),
    (lambda r: r["cases"][0].update(reward=True), "rl_unsafe_reward"),
    (lambda r: r["cases"][0].update(extra=1), "rl_unsafe_reward"),
    (lambda r: r["cases"][0].update(accepted=False), "rl_accounting"),
    (lambda r: r["cases"][0].update(raw=None), "rl_accounting"),
    (lambda r: r["cases"][0].update(length=100), "rl_accounting"),
])
def test_rl_invalid_evidence(mutate, code):
    result = worker.rl({})
    mutate(result)
    with pytest.raises(HubError, match=code):
        validate_rl_result(result)


def test_rl_reward_parser_failures_are_never_positive():
    for raw in ('[]', '{}', '{"answer":true}', '{"answer":2,"extra":1}'):
        assert worker.reward(raw) == (None, False, "malformed")
    with pytest.raises(HubError, match="rl_receipt_schema"):
        validate_rl_result([])


@pytest.mark.parametrize("change,code", [
    ({"schema_version": 2}, "archive_schema"), ({"kind": "other"}, "archive_schema"),
    ({"inclusion": "sampled_unspecified"}, "archive_inclusion"), ({"files": {}}, "archive_files"),
    ({"files": None}, "archive_files"), ({"files": {"traces.json": "wrong"}}, "archive_digest"),
    ({"summary": {}}, "archive_summary"), ({"simulation": False}, "archive_summary"),
])
def test_archive_refuses_broken_retention(tmp_path, change, code):
    result = rl_preflight(tmp_path)
    path = Path(result["archive"])
    manifest = json.loads((path / "manifest.json").read_text())
    (path / "manifest.json").write_bytes(canonical_json(manifest | change))
    with pytest.raises(HubError, match=code):
        verify_rollout_archive(path)


def test_archive_symlinks_extra_files_and_exact_bytes(tmp_path):
    result = rl_preflight(tmp_path)
    path = Path(result["archive"])
    trace = path / "traces.json"
    saved = trace.read_bytes()
    trace.write_bytes(saved + b"\n")
    with pytest.raises(HubError, match="archive_digest"):
        verify_rollout_archive(path)
    trace.write_bytes(saved)
    (path / "unlisted").write_text("not retained")
    with pytest.raises(HubError, match="archive_files"):
        verify_rollout_archive(path)
    (path / "unlisted").unlink()
    (tmp_path / "trace").write_bytes(saved)
    trace.unlink()
    trace.symlink_to(tmp_path / "trace")
    with pytest.raises(HubError, match="archive_path"):
        verify_rollout_archive(path)
    manifest = path / "manifest.json"
    saved_manifest = manifest.read_bytes()
    manifest.unlink()
    (tmp_path / "manifest").write_bytes(saved_manifest)
    manifest.symlink_to(tmp_path / "manifest")
    with pytest.raises(HubError, match="archive_path"):
        verify_rollout_archive(path)


@pytest.mark.parametrize("fault,expected", [(None, 0), ("exit", 7), ("missing", 0), ("corrupt", 0), ("partial", 0), ("timeout", 0), ("ignored", 0)])
def test_worker_cli_fault_modes(tmp_path, monkeypatch, fault, expected):
    req = request(fault=fault)
    reqpath, outpath = tmp_path / "request", tmp_path / "output"
    reqpath.write_bytes(canonical_json(req))
    slept = []
    monkeypatch.setattr(worker.time, "sleep", lambda seconds: slept.append(seconds))
    assert worker.main(["train", "--request", str(reqpath), "--output", str(outpath)]) == expected
    assert slept == ([60] if fault == "timeout" else [])


def test_worker_module_entry_point(tmp_path, monkeypatch):
    reqpath, outpath = tmp_path / "request", tmp_path / "output"
    reqpath.write_bytes(canonical_json({"fault": None}))
    monkeypatch.setattr(sys, "argv", ["worker", "rl", "--request", str(reqpath), "--output", str(outpath)])
    with pytest.raises(SystemExit) as exited:
        runpy.run_module("prelude_hub.worker", run_name="__main__")
    assert exited.value.code == 0
    validate_rl_result(json.loads(outpath.read_text()))


def test_unsafe_reward_fault_is_visible_from_worker():
    with pytest.raises(HubError, match="rl_unsafe_reward"):
        validate_rl_result(worker.rl({"fault": "unsafe_reward"}))
