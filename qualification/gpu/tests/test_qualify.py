"""Actual Hub/controller composition with explicitly fabricated GPU port outputs."""
from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from uuid import uuid4

import pytest

from qualification.gpu import qualify
from prelude_hub.errors import HubError
from prelude_hub.evaluation import _seal
from prelude_hub.gpu_evaluation import evaluate
from prelude_hub.gpu_training import train
from prelude_hub.identity import canonical_json, digest
from prelude_hub.pinned_files import file_entry
from prelude_hub.preparation import build_tokenizer
from prelude_hub.training import _request


@pytest.fixture
def configured(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tests"))
    from test_gpu_training import fake_runner
    tokenizer = build_tokenizer()
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer.save_pretrained(tokenizer_dir)
    files = {p.name: file_entry(p) for p in tokenizer_dir.iterdir() if p.is_file()}
    (tmp_path / "tokenizer-files.json").write_bytes(canonical_json(files))
    config = {"schema_version": 1, "dtype": "float32", "model": {"kind": "synthetic_gpt2",
        "vocab_size": len(tokenizer), "hidden_size": 16, "heads": 2, "layers": 1},
        "packages": {name: "0.0.0+cpu.fixture" for name in ("torch", "transformers", "accelerate")}}
    (tmp_path / "runtime.json").write_bytes(canonical_json(config))
    adapters = tmp_path / "adapters.json"
    adapters.write_bytes(canonical_json({"schema_version": 1,
        "training": {"implementation": "transformers-single-gpu@1", "simulation": False,
            "command": ["python", "-m", "prelude_hub.gpu_worker"], "runtime": "runtime.json"},
        "evaluation": {"implementation": "transformers-greedy-screen@1", "simulation": False,
            "command": ["python", "-m", "prelude_hub.gpu_evaluation"], "tokenizer": "tokenizer",
            "tokenizer_manifest": "tokenizer-files.json"},
        "preparation": {"implementation": "reference-gpu-preparation@1"}}))
    site = tmp_path / "site.json"
    site.write_bytes(canonical_json({"schema_version": 1, "name": "explicit-controller-test", "scheduler": "slurm",
        "work_root": str(tmp_path / "work"), "storage_root": str(tmp_path / "store"),
        "resources": {"cpus": 1, "gpus": 1, "memory_mb": 1024}}))
    worker_revision = digest({"notice": "Explicit CPU port fixture; no GPU evidence"})
    args = Namespace(workspace=tmp_path / "campaign", site=site, allocation="12345", adapters=adapters,
                     runtime_revision=worker_revision, learning_rate=0.001, skip_fork=False)
    calls = {"training": [], "evaluation": []}

    def execution(site, inputs):
        return {"state": "completed", "exit_code": 0, "simulation": False, "site_id": site.identity(),
            "input_ids": inputs, "missing_outputs": [], "fixture_notice": "Fabricated CPU controller test; never GPU qualification",
            "job_id": "explicit-stub-" + uuid4().hex, "started_at": "2026-01-01T00:00:00+00:00",
            "finished_at": "2026-01-01T00:00:01+00:00", "backend": "dependency-stub", "resource_enforcement": "none-dependency-stub",
            "resources": {"cpus": 1, "gpus": 1, "memory_mb": 1024}}

    def train_command(command, lock, prepared, directory, **options):
        argv = list(command.argv)
        runtime = json.loads(Path(argv[argv.index("--runtime") + 1]).read_text())
        stop = int(argv[argv.index("--stop-after-steps") + 1]) if "--stop-after-steps" in argv else None
        parent = Path(argv[argv.index("--parent-directory") + 1]) if "--parent-directory" in argv else None
        attempt = Path(directory) / ("fabricated-training-" + uuid4().hex)
        request = _request(lock, prepared, uuid4().hex, options["granularity"], options["parent"], options["continuation"], None, False)
        result = train(request, runtime, attempt, runner=fake_runner, parent_directory=parent, stop_after_steps=stop)
        result.update(attempt_directory=str(attempt), execution=execution(options["backend"].site, [request["lock_id"], request["preparation_id"]]))
        calls["training"].append(request)
        return result

    def evaluate_command(command, lock, checkpoint, directory, **options):
        argv = list(command.argv)
        native = Path(argv[argv.index("--checkpoint-directory") + 1])
        attempt = Path(directory) / ("fabricated-generation-" + uuid4().hex)
        attempt.mkdir()
        request = {"lock_id": lock["lock_id"], "checkpoint_id": checkpoint["checkpoint_id"],
            "data_build": lock["data_build"], "protocol": lock["eval_protocol"], "simulation": False, "fault": None}
        result = evaluate(request, checkpoint, native, tokenizer,
            generator=lambda tokens, **kwargs: [tokenizer.eos_token_id], observed_runtime=worker_revision,
            evidence_path=attempt / "generation.json")
        result.update(attempt_directory=str(attempt), execution=execution(options["backend"].site, [lock["lock_id"], checkpoint["checkpoint_id"]]))
        calls["evaluation"].append(request)
        return _seal(result)

    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandTrainer.run", train_command)
    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandEvaluationAdapter.run", evaluate_command)
    return args, calls


def test_campaign_executes_bounded_native_workflow_and_retains_handoff(configured):
    args, calls = configured
    result = qualify.campaign(args)
    assert result["status"] == "completed"
    assert result["simulation"] is True and result["core_workflow_checks_passed"] is True
    assert [row["continuation"] for row in calls["training"]] == ["fresh", "resume", "fresh", "fork"]
    assert len(calls["evaluation"]) == 3
    recipes = [row["lock"]["training_config"] for row in calls["training"]]
    assert recipes[0]["learning_rate"] == 0.001 and recipes[2]["learning_rate"] == 0.0005
    assert all(row["lock"]["steps"] == 3 for row in calls["training"])
    names = {row["name"]: row for row in result["stages"]}
    assert names["baseline-partial"]["result"]["state"] == "incomplete"
    assert names["verify-runtime-and-native-files"]["result"]["baseline"]["committed_steps"] == 2
    assert names["verify-review-packet"]["result"]["verified"] is True
    assert names["independent-review-import"]["result"]["count"] > 0
    assert names["verify-report"]["result"]["verified"] is True
    inventory = json.loads((args.workspace / "retained-evidence.json").read_text())
    assert any(row["kind"] == "checkpoint" and row["files"] for row in inventory["objects"])
    assert json.loads((args.workspace / "qualification.json").read_text()) == result


def test_skip_fork_and_large_packet_are_explicit(configured, monkeypatch):
    args, calls = configured
    args.skip_fork = True
    monkeypatch.setattr(qualify, "PACKET_BYTE_LIMIT", 1)
    result = qualify.campaign(args)
    assert "fork" not in result["result"]["runs"] and len(calls["training"]) == 3
    assert result["scope"]["fork_requested"] is False
    skipped = next(row for row in result["stages"] if row["name"] == "portable-review-packet")
    assert skipped["status"] == "declared-size-skip"
    assert skipped["retained_bytes"] > skipped["limit"]
    assert result["result"]["report"] is not None


def test_failed_stage_and_runtime_attempt_are_retained(configured, monkeypatch):
    args, _ = configured
    def fail(*values, **kwargs):
        raise HubError("EXPLICIT_GPU_TEST_FAILURE", "Injected failure before any GPU call.")
    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandTrainer.run", fail)
    with pytest.raises(HubError, match="EXPLICIT_GPU_TEST_FAILURE"):
        qualify.campaign(args)
    retained = json.loads((args.workspace / "qualification.json").read_text())
    assert retained["status"] == "failed"
    assert retained["stages"][-1]["name"] == "baseline-partial"
    assert retained["stages"][-1]["error"]["code"] == "EXPLICIT_GPU_TEST_FAILURE"
    from prelude_hub.service import Hub
    failed = Hub(args.workspace).store.list("run")
    assert len(failed) == 1 and failed[0]["payload"]["state"] == "failed"


@pytest.mark.parametrize("attribute,value,code", [("allocation", "bad", "QUALIFICATION_INPUT"),
    ("runtime_revision", "main", "QUALIFICATION_INPUT"), ("learning_rate", float("nan"), "QUALIFICATION_INPUT"),
    ("learning_rate", 0, "QUALIFICATION_INPUT")])
def test_controller_rejects_unpinned_or_unbounded_inputs(configured, attribute, value, code):
    args, _ = configured
    setattr(args, attribute, value)
    with pytest.raises(HubError, match=code):
        qualify.campaign(args)
    assert not args.workspace.exists()


def test_workspace_and_site_constraints(configured):
    args, _ = configured
    site = json.loads(args.site.read_text())
    site["resources"]["gpus"] = 2
    args.site.write_bytes(canonical_json(site))
    with pytest.raises(HubError, match="QUALIFICATION_SITE"):
        qualify.campaign(args)
    args.workspace.mkdir()
    (args.workspace / "old-evidence").write_text("must survive")
    with pytest.raises(HubError, match="QUALIFICATION_WORKSPACE"):
        qualify.campaign(args)
    assert (args.workspace / "old-evidence").read_text() == "must survive"


def test_reference_adapter_cannot_be_mislabeled_real(configured):
    args, _ = configured
    adapters = json.loads(args.adapters.read_text())
    adapters.pop("training")
    args.adapters.write_bytes(canonical_json(adapters))
    with pytest.raises(HubError, match="QUALIFICATION_ADAPTERS"):
        qualify.campaign(args)


def test_new_qualification_requires_frozen_training_software(configured):
    args, _ = configured
    runtime_path = args.adapters.parent / "runtime.json"
    config = json.loads(runtime_path.read_text())
    config.pop("packages")
    runtime_path.write_bytes(canonical_json(config))
    with pytest.raises(HubError, match="QUALIFICATION_PACKAGES"):
        qualify.campaign(args)
    assert not args.workspace.exists()


def test_controller_environment_pins_own_lock_and_observed_versions():
    from prelude_hub.pinned_files import file_entry
    result = qualify.controller_environment()
    assert result["dependency_lock"] == {"path": str(Path(qualify.__file__).with_name("uv.lock")),
                                         **file_entry(Path(qualify.__file__).with_name("uv.lock"))}
    assert "transformers" in result["packages"] and "tokenizers" in result["packages"]
    assert result["python"] == sys.version


def test_journal_optional_gap_does_not_hide_unexpected_failure(tmp_path):
    journal = qualify.Journal(tmp_path / "journal.json", {"fixture": True})
    def unsupported():
        raise HubError("EXPLICIT_UNSUPPORTED", "A declared boundary.")
    assert journal.stage("export", unsupported, optional=True) is None
    assert journal.value["stages"][-1]["status"] == "unsupported"
    def crash():
        raise RuntimeError("Unexpected producer bug")
    with pytest.raises(RuntimeError, match="producer bug"):
        journal.stage("unexpected", crash, optional=True)
    assert journal.value["status"] == "failed"


def test_main_reports_failure_and_optional_gap(configured, monkeypatch, capsys):
    args, _ = configured
    argv = ["--workspace", str(args.workspace), "--site", str(args.site), "--allocation", args.allocation,
            "--adapters", str(args.adapters), "--runtime-revision", args.runtime_revision]
    def fail(value):
        raise HubError("EXPLICIT_FAILURE", "controller fixture")
    monkeypatch.setattr(qualify, "campaign", fail)
    assert qualify.main(argv) == 2
    assert "EXPLICIT_FAILURE" in capsys.readouterr().out
    monkeypatch.setattr(qualify, "campaign", lambda value: {"status": "completed_with_gaps"})
    assert qualify.main(argv + ["--skip-fork"]) == 1
    monkeypatch.setattr(qualify, "campaign", lambda value: {"status": "completed"})
    assert qualify.main(argv) == 0


@pytest.mark.parametrize("damage", ["training-count", "evaluation-marker"])
def test_independent_runtime_predicates_reject_damaged_evidence(configured, monkeypatch, damage):
    from prelude_hub.store import ArtifactStore
    args, _ = configured
    args.skip_fork = True
    original_stage, original_get = qualify.Journal.stage, ArtifactStore.get
    def damaged_read(store, *values, **kwargs):
        manifest = deepcopy(original_get(store, *values, **kwargs))
        if manifest["kind"] == "run" and damage == "training-count":
            manifest["payload"]["training"]["consumption"]["committed_steps"] = 999
        if manifest["kind"] == "evaluation" and damage == "evaluation-marker":
            manifest["payload"]["bundle"]["simulation"] = True
        return manifest
    def stage(journal, name, operation, **options):
        if name == "verify-runtime-and-native-files":
            with monkeypatch.context() as local:
                local.setattr(ArtifactStore, "get", damaged_read)
                return original_stage(journal, name, operation, **options)
        return original_stage(journal, name, operation, **options)
    monkeypatch.setattr(qualify.Journal, "stage", stage)
    with pytest.raises(HubError, match="QUALIFICATION_EVIDENCE"):
        qualify.campaign(args)
    result = json.loads((args.workspace / "qualification.json").read_text())
    assert result["status"] == "failed"
    assert result["stages"][-1]["name"] == "verify-runtime-and-native-files"


def test_unsupported_exports_remain_visible_gaps(configured, monkeypatch):
    args, _ = configured
    args.skip_fork = True
    def unsupported(*values, **options):
        raise HubError("EXPLICIT_EXPORT_BOUNDARY", "This fake exporter is unavailable.")
    monkeypatch.setattr(qualify, "prepare_review", unsupported)
    monkeypatch.setattr(qualify, "generate_report", unsupported)
    result = qualify.campaign(args)
    assert result["status"] == "completed_with_gaps"
    assert result["result"]["report"] is None
    gaps = [row for row in result["stages"] if row["status"] == "unsupported"]
    assert [row["name"] for row in gaps] == ["portable-review-packet", "technical-report"]
    assert all(row["error"]["code"] == "EXPLICIT_EXPORT_BOUNDARY" for row in gaps)


def test_executable_entry_point_reports_invalid_allocation(configured, monkeypatch):
    args, _ = configured
    monkeypatch.setattr(sys, "argv", ["qualify", "--workspace", str(args.workspace), "--site", str(args.site),
        "--allocation", "invalid", "--adapters", str(args.adapters), "--runtime-revision", args.runtime_revision])
    with pytest.raises(SystemExit) as result:
        runpy.run_module("qualification.gpu.qualify", run_name="__main__")
    assert result.value.code == 2 and not args.workspace.exists()


def test_suite_science_has_exactly_three_synthetic_screen_items():
    receipt = {"tokenizer": "tokenizer-content", "template": "template-content"}
    protocol = qualify.suite_overrides(receipt, "observed-worker", "<|im_end|>")
    assert len(protocol["items"]) == 3
    assert {row["language"] for row in protocol["items"]} == {"en", "fi", "fr"}
    assert protocol["tokenizer"] == receipt["tokenizer"] and protocol["template"] == receipt["template"]
    assert protocol["runtime_revision"] == "observed-worker"
    assert protocol["sandbox"] == "no-tools" and protocol["suite_role"] == "screen"
    assert protocol["samples_per_item"] == 1 and protocol["retries_per_sample"] == 0
    assert protocol["max_reasoning_tokens"] == 0 and protocol["mode"] == "no_think"
