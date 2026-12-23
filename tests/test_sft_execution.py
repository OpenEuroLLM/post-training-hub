"""One-command SFT crosses the real native prepare/collect boundaries on CPU."""
import json
import runpy
from pathlib import Path
import subprocess
import warnings
import sys

import pytest
import yaml

from prelude_hub import sft_execution as service, sft_worker
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, canonical_json
from test_campaign import inputs as inputs, tokenizer as tokenizer, write_yaml
from test_native_handoff import native as native
from test_sft_run import standalone as standalone


@pytest.fixture
def execution(standalone, tmp_path, monkeypatch):
    path, binding, _ = standalone
    value = yaml.safe_load(binding.read_text())
    site_path = tmp_path / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["slurm"].update(gpus_per_node=1, cpus_per_task=1, mem="64M", wall_time="00:01:00")
    write_yaml(site_path, site)
    value["simulation"] = True
    write_yaml(binding, value)
    state = {"calls": [], "terminal_errors": 0, "train_exit": 0, "fail_action": None,
             "interrupt": False, "observed_allocations": []}

    class Backend:
        def __init__(self, site, allocation):
            self.site, self.allocation = site, allocation

        def submit(self, job):
            self.job = job
            state["calls"].append((self.site, job))
            self.train = self.site.container is None
            job.log_directory.mkdir()
            (job.log_directory / "stdout-node0-0.log").write_text("bounded fixture\n")
            if self.train:
                completed = subprocess.run(job.argv, check=False, capture_output=True)
                assert completed.returncode == 0, completed.stderr
                handoff = Path(job.argv[1]).parent
                manifest = json.loads((handoff / "manifest.json").read_text())
                run = Path(manifest["run_directory"])
                if state["train_exit"] == 0:
                    step = yaml.safe_load((handoff / "config.yaml").read_text())["training"]["max_steps"]
                    checkpoint = run / "checkpoints" / f"checkpoint-{step}"
                    checkpoint.mkdir(parents=True)
                    for name, record in {"trainer_state.json": {"global_step": step},
                        "config.json": {"model_type": "synthetic"}, "tokenizer_config.json": {},
                        "tokenizer.json": {}}.items():
                        (checkpoint / name).write_text(json.dumps(record))
                    (checkpoint / "model.safetensors").write_bytes(b"opaque fixture; no loadability claim")
                    (run / "checkpoints/train_results.json").write_text('{"train_loss":1}')
            else:
                self.request = json.loads(Path(job.argv[-1]).read_text())
                if state["fail_action"] != self.request["action"]:
                    sft_worker.execute(self.request)
            return "fixture-step"

        def submission(self, identifier):
            return {"job_id": identifier, "allocation_id": self.allocation,
                    "cwd": str(self.job.cwd), "argv": list(self.job.argv), "site_id": self.site.identity()}

        def wait(self, identifier):
            if self.train and state["interrupt"]:
                state["interrupt"] = False
                raise KeyboardInterrupt
            failed = state["train_exit"] if self.train else int(state["fail_action"] == self.request["action"])
            return {"state": "failed" if failed else "completed", "exit_code": failed,
                    "scheduler": {"allocation_id": self.allocation, "step": {"step_id": "3"},
                                  "allocation": {"restart_count": 0}}, "stdout": "", "stderr": ""}

        def cancel(self, identifier):
            state["cancelled"] = identifier
            state["train_exit"] = 143

        def terminal_from_receipt(self, receipt, output):
            state["observed_allocations"].append(self.allocation)
            output.mkdir()
            if state["terminal_errors"]:
                state["terminal_errors"] -= 1
                raise HubError("execution_terminal", "Delayed accounting")
            return {"schema_version": 1, "job_id": "42", "step_id": "3", "restart_count": 0,
                    "state": "FAILED" if receipt["exit_code"] else "COMPLETED",
                    "exit_code": {"status": receipt["exit_code"], "signal": 0},
                    "ended_at": "2026-12-17T15:00:00+00:00", "node_names": ["node0"],
                    "observation_sha256": "sha256:" + "a" * 64, "proctrack": "proctrack/cgroup"}

    monkeypatch.setattr(service, "SlurmAllocationBackend", Backend)
    monkeypatch.setattr(service.time, "sleep", lambda seconds: None)
    return path, binding, state


def test_one_command_prepares_trains_collects_and_keeps_site_separate(execution):
    path, binding, state = execution
    progress = []
    result = service.run_sft(path, binding, "42", progress=lambda phase, attempt: progress.append(phase))
    assert result["status"] == "completed" and result["simulation"] is True
    assert result["qualification_advice"]["runtime_verified"] is False
    assert result["qualification_advice"]["results"][0]["status"] == "unknown"
    assert "collection_site" not in result
    assert progress == ["created", "prepare", "train", "observe", "collect", "collected"]
    assert [site.container is None for site, _ in state["calls"]] == [False, True, False]
    attempt = Path(result["attempt"])
    assert (attempt / "qualification-advice.json.sha256").is_file()
    assert (attempt / "handoff/manifest.json").is_file()
    assert (attempt / "process-result.json").is_file()
    expected_data = str((binding.parent / yaml.safe_load(binding.read_text())["train_data"]).resolve())
    assert result["selected"]["data"] == expected_data
    assert service.status_sft(attempt)["status"] == "completed"
    count = len(state["calls"])
    assert service.finish_sft(attempt, "99")["status"] == "completed"
    assert len(state["calls"]) == count
    with pytest.raises(HubError, match="completed runs"):
        service.resume_sft(attempt, "99")


def test_fresh_nested_output_root_runs_and_keeps_attempts_independent(execution, tmp_path):
    path, binding, state = execution
    output_root = tmp_path / "new-team-output" / "prelude" / "runs"
    profile = yaml.safe_load(binding.read_text())
    profile["output_root"] = str(output_root.relative_to(binding.parent))
    write_yaml(binding, profile)
    assert not output_root.parent.exists()

    first = service.run_sft(path, binding, "42")
    original = (Path(first["attempt"]) / "result.json").read_bytes()
    second = service.run_sft(path, binding, "42")

    assert first["status"] == second["status"] == "completed"
    assert first["simulation"] is second["simulation"] is True
    assert first["attempt"] != second["attempt"]
    assert first["run_directory"] != second["run_directory"]
    assert len(state["calls"]) == 6
    for result in (first, second):
        attempt = Path(result["attempt"])
        assert attempt.parent == output_root / ".hub-sft-attempts"
        assert Path(result["run_directory"]).parent == output_root
        assert (attempt / "handoff/manifest.json").is_file()
        assert (attempt / "process-result.json").is_file()
        assert service.status_sft(attempt)["status"] == "completed"
    assert (Path(first["attempt"]) / "result.json").read_bytes() == original


def test_resume_uses_retained_authoring_and_keeps_original_attempt(execution):
    path, binding, state = execution
    state["train_exit"] = 75
    first = service.run_sft(path, binding, "42")
    assert first["status"] == "failed"
    original = (Path(first["attempt"]) / "result.json").read_bytes()
    path.write_text("broken after the first attempt\n")
    state["train_exit"] = 0
    resumed = service.resume_sft(first["attempt"], "42")
    assert resumed["status"] == "completed"
    assert resumed["run_directory"] == first["run_directory"]
    assert resumed["parent"] == first["attempt"] and resumed["attempt"] != first["attempt"]
    assert (Path(first["attempt"]) / "result.json").read_bytes() == original


def test_accounting_retry_never_relaunches_training(execution):
    path, binding, state = execution
    state["terminal_errors"] = 3
    with pytest.raises(HubError, match="no training will be relaunched") as error:
        service.run_sft(path, binding, "42")
    attempt = Path(error.value.location)
    assert service.status_sft(attempt)["phase"] == "observe"
    assert len(state["calls"]) == 2
    result = service.finish_sft(attempt, "99")
    assert result["status"] == "completed"
    assert state["observed_allocations"] == ["42"] * 4
    assert len(state["calls"]) == 3


def test_collection_failure_can_be_finished_without_retraining(execution):
    path, binding, state = execution
    state["fail_action"] = "collect"
    with pytest.raises(HubError, match="collect failed") as error:
        service.run_sft(path, binding, "42")
    attempt = Path(error.value.location).parents[1]
    state["fail_action"] = None
    result = service.finish_sft(attempt, "42")
    assert result["status"] == "completed"
    assert sum(site.container is None for site, _ in state["calls"]) == 1
    assert len(state["observed_allocations"]) == 1


def test_ctrl_c_cancels_only_step_and_collects_failure(execution):
    path, binding, state = execution
    state.update(interrupt=True, train_exit=75)
    result = service.run_sft(path, binding, "42")
    assert state["cancelled"] == "fixture-step"
    assert result["status"] == "failed"


def test_failed_preparation_leaves_attempt_and_never_starts_training(execution):
    path, binding, state = execution
    state["fail_action"] = "prepare"
    with pytest.raises(HubError, match="prepare failed") as error:
        service.run_sft(path, binding, "42")
    attempt = Path(error.value.location).parents[1]
    assert service.status_sft(attempt)["phase"] == "prepare"
    assert len(state["calls"]) == 1
    with pytest.raises(HubError, match="No retained training"):
        service.finish_sft(attempt, "42")


def test_data_override_is_resolved_at_call_site(execution, tmp_path, monkeypatch):
    path, binding, _ = execution
    source = (binding.parent / yaml.safe_load(binding.read_text())["train_data"]).resolve()
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(source.read_bytes())
    monkeypatch.chdir(tmp_path)
    result = service.run_sft(path, binding, "42", data="replacement.jsonl")
    assert result["selected"]["data"] == str(replacement)


def test_corrupted_worker_source_blocks_finish(execution):
    path, binding, state = execution
    state["fail_action"] = "collect"
    with pytest.raises(HubError) as error:
        service.run_sft(path, binding, "42")
    attempt = Path(error.value.location).parents[1]
    (attempt / "source/prelude_hub/sft_worker.py").write_text("changed\n")
    with pytest.raises(HubError, match="worker source changed"):
        service.finish_sft(attempt, "42")


def test_public_run_advice_cannot_mask_retained_source_refusal(execution, tmp_path, capsys):
    from prelude_hub import native_cli

    path, binding, state = execution
    catalog = tmp_path / "targets.json"
    catalog.write_text('{"schema_version":1,"targets":[],"evidence":[]}')
    state["fail_action"] = "collect"
    assert native_cli.main(["sft", "run", str(path), "--bindings", str(binding),
        "--qualification-targets", str(catalog), "--allocation", "42", "--json"]) == 2
    output = capsys.readouterr()
    assert "Declared qualification coverage: 1 unknown" in output.err
    assert "current worker runtime unverified" in output.err
    attempt = Path(json.loads(output.out)["error"]["location"]).parents[1]
    status = service.status_sft(attempt)
    assert status["qualification_advice"]["effective_config_verified"] is False
    (attempt / "source/prelude_hub/sft_worker.py").write_text("changed\n")
    calls = len(state["calls"])
    assert native_cli.main(["sft", "finish", str(attempt), "--allocation", "42", "--json"]) == 2
    assert "worker source changed" in capsys.readouterr().out
    assert len(state["calls"]) == calls


def test_invalid_explicit_catalog_refuses_before_attempt_creation(execution, tmp_path):
    path, binding, state = execution
    with pytest.raises(HubError, match="Explicit qualification catalog"):
        service.run_sft(path, binding, "42", qualification_targets=tmp_path / "missing.json")
    assert state["calls"] == []
    assert not list(tmp_path.rglob(".hub-sft-attempts"))


def test_controller_lock_is_exclusive_and_status_does_not_create_one(tmp_path):
    with service._lock(tmp_path):
        with pytest.raises(HubError, match="Another controller"):
            with service._lock(tmp_path):
                pass


def test_worker_refuses_unknown_action_and_bad_usage(tmp_path):
    with pytest.raises(HubError, match="Unsupported"):
        sft_worker.execute({"attempt": str(tmp_path), "action": "guess"})
    with pytest.raises(HubError, match="requires one"):
        sft_worker.main([])


def test_profile_can_omit_data_when_explicitly_selected(execution, tmp_path):
    path, binding, _ = execution
    value = yaml.safe_load(binding.read_text())
    selected = (binding.parent / value.pop("train_data")).resolve()
    write_yaml(binding, value)
    result = service.run_sft(path, binding, "42", data=selected)
    assert result["selected"]["data"] == str(selected)
    assert result["selected"]["site"] == str(tmp_path / "site.yaml")
    assert result["selected"]["nodes"] == result["selected"]["gpus_per_node"] == 1


def test_missing_data_fails_before_worker_submission(execution):
    path, binding, state = execution
    with pytest.raises(HubError, match="existing conversational JSONL"):
        service.run_sft(path, binding, "42", data=binding.parent / "absent.jsonl")
    assert not state["calls"]


@pytest.mark.parametrize("invalid", ["data", "site"])
def test_fresh_output_root_is_not_created_before_input_validation(execution, tmp_path, invalid):
    path, binding, state = execution
    output_root = tmp_path / "uncreated" / "runs"
    profile = yaml.safe_load(binding.read_text())
    profile["output_root"] = str(output_root)
    if invalid == "data":
        profile["train_data"] = "absent.jsonl"
    else:
        site = tmp_path / "site.yaml"
        config = yaml.safe_load(site.read_text())
        config["container"]["image"] = "absent.sif"
        write_yaml(site, config)
    write_yaml(binding, profile)
    with pytest.raises(HubError):
        service.run_sft(path, binding, "42")
    assert not state["calls"]
    assert not output_root.parent.exists()


@pytest.mark.parametrize("relative", ["training-receipt.json", "terminal.json", "process-result.json",
                                      "bindings.json", "site.json", "worker.sh", "handoff/command.json"])
def test_finish_rejects_changed_retained_controls_without_new_work(execution, relative):
    path, binding, state = execution
    state["fail_action"] = "collect"
    with pytest.raises(HubError) as error:
        service.run_sft(path, binding, "42")
    attempt = Path(error.value.location).parents[1]
    changed = attempt / relative
    changed.write_bytes(changed.read_bytes() + b"\n ")
    if relative in {"bindings.json", "site.json"}:
        value = json.loads(changed.read_text())
        value["unexpected"] = True
        changed.write_text(json.dumps(value))
    before = len(state["calls"])
    with pytest.raises(HubError, match="changed|differs"):
        service.finish_sft(attempt, "42")
    assert len(state["calls"]) == before


@pytest.mark.parametrize("record,key,value", [("terminal.json", "step_id", "999"),
                                               ("process-result.json", "exit_code", 99)])
def test_even_resealed_cached_controls_must_bind_original_execution(execution, record, key, value):
    path, binding, state = execution
    state["fail_action"] = "collect"
    with pytest.raises(HubError) as error:
        service.run_sft(path, binding, "42")
    attempt = Path(error.value.location).parents[1]
    item = attempt / record
    content = json.loads(item.read_text())
    content[key] = value
    raw = canonical_json(content)
    item.write_bytes(raw)
    Path(str(item) + ".sha256").write_text(bytes_digest(raw))
    with pytest.raises(HubError, match="different step|differs from this handoff"):
        service.finish_sft(attempt, "42")


@pytest.mark.parametrize("changed", ["result", "report", "metadata", "handoff"])
def test_status_rejects_corrupted_completion_evidence(execution, changed):
    path, binding, _ = execution
    result = service.run_sft(path, binding, "42")
    attempt = Path(result["attempt"])
    target = attempt / {"result": "result.json", "metadata": "attempt.json",
                        "handoff": "handoff/manifest.json"}.get(changed, "result.json")
    if changed == "report":
        target = Path(result["collection"]) / "report.json"
    content = json.loads(target.read_text())
    content["status"] = "unknown"
    target.write_text(json.dumps(content))
    with pytest.raises(HubError, match="changed|differs|intact"):
        service.status_sft(attempt)


def test_saved_status_does_not_read_large_artifact_payloads(execution, monkeypatch):
    path, binding, state = execution
    result = service.run_sft(path, binding, "42")
    attempt = Path(result["attempt"])
    # Sparse synthetic file: a saved-status query must not reread dataset bytes.
    with (attempt / "handoff/source.jsonl").open("wb") as stream:
        stream.truncate(3 * 1024**3)
    def reject_payload_read(path):
        pytest.fail(f"Saved status attempted to hash a payload: {path}")
    monkeypatch.setattr(service, "_file_pin", reject_payload_read)
    before = len(state["calls"])
    observed = service.status_sft(attempt)
    assert observed["status"] == "completed" and observed["verification"] == "metadata"
    assert service.finish_sft(attempt, "99")["verification"] == "metadata"
    assert len(state["calls"]) == before


@pytest.mark.parametrize("operation", ["resume", "finish"])
def test_continuing_work_rechecks_retained_payloads(execution, operation):
    path, binding, state = execution
    if operation == "resume":
        state["train_exit"] = 75
        attempt = Path(service.run_sft(path, binding, "42")["attempt"])
    else:
        state["fail_action"] = "collect"
        with pytest.raises(HubError, match="collect failed") as error:
            service.run_sft(path, binding, "42")
        attempt = Path(error.value.location).parents[1]
    with (attempt / "handoff/source.jsonl").open("ab") as stream:
        stream.write(b"changed after the original execution\n")
    assert service.status_sft(attempt)["verification"] == "metadata"
    before = len(state["calls"])
    with pytest.raises(HubError, match="handoff file changed"):
        getattr(service, operation + "_sft")(attempt, "42")
    assert len(state["calls"]) == before


def test_status_before_launch_is_read_only_and_explicitly_unknown(execution):
    path, binding, _ = execution
    values, site = service._configuration(binding, None)
    attempt = service._new(values, site, path, "42")
    result = service.status_sft(attempt)
    assert result["phase"] == "created" and result["status"] == "incomplete"
    assert result["controller_active"] is result["outcome_known"] is False
    assert not (attempt / "controller.lock").exists()


def test_record_publication_can_recover_matching_pin_without_overwrite(tmp_path):
    path = tmp_path / "receipt.json"
    value = {"status": "observed"}
    Path(str(path) + ".sha256").write_text(bytes_digest(canonical_json(value)))
    service._save_record(path, value)
    assert service._record(path) == value
    with pytest.raises(HubError, match="different content pin"):
        service._save_record(path, {"status": "changed"})


def test_worker_detects_input_change_during_snapshot(standalone, tmp_path, monkeypatch):
    from prelude_hub import store
    path, _, _ = standalone
    output = tmp_path / "attempt"
    output.mkdir()
    original = store._read_regular
    monkeypatch.setattr(store, "_read_regular", lambda file: original(file) + (b"\n" if file.name == "model.yaml" else b""))
    with pytest.raises(HubError, match="while snapshotting"):
        sft_worker.execute({"action": "prepare", "attempt": str(output), "run": str(path)})


def test_worker_rechecks_snapshot_before_native_preparation(standalone, tmp_path, monkeypatch):
    from prelude_hub import sft_run
    path, _, _ = standalone
    output = tmp_path / "attempt"
    output.mkdir()
    original = sft_run._run
    def edited_snapshot(file):
        if file.parent == output / "authored":
            native = file.parent / "train.yaml"
            native.write_text(native.read_text() + "\n# concurrent edit\n")
        return original(file)
    monkeypatch.setattr(sft_run, "_run", edited_snapshot)
    with pytest.raises(HubError, match="snapshot differs"):
        sft_worker.execute({"action": "prepare", "attempt": str(output), "run": str(path)})


def test_worker_cli_success_and_module_entry(tmp_path, monkeypatch, capsys):
    request = tmp_path / "request.json"
    request.write_text('{"attempt":"unused","action":"unsupported"}')
    monkeypatch.setattr(sft_worker, "execute", lambda request: {"status": "fixture"})
    monkeypatch.setattr("sys.argv", ["worker", str(request)])
    assert sft_worker.main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "fixture"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(HubError, match="Unsupported"):
            runpy.run_module("prelude_hub.sft_worker", run_name="__main__")


@pytest.mark.parametrize("key,value", [("schema_version", 1), ("schema_version", True),
    ("simulation", False), ("continuation", "resume"), ("train_data", ""), ("output_root", "existing-file")])
def test_invalid_profiles_fail_before_native_work(execution, key, value):
    path, binding, state = execution
    profile = yaml.safe_load(binding.read_text())
    profile[key] = value
    if key == "output_root":
        (binding.parent / value).write_text("existing user file\n")
    write_yaml(binding, profile)
    with pytest.raises(HubError):
        service.run_sft(path, binding, "42")
    assert not state["calls"]
    if key == "output_root":
        assert (binding.parent / value).read_text() == "existing user file\n"


@pytest.mark.parametrize("field,value", [("modules", ["module"]), ("mem", "all"),
                                        ("wall_time", "00:00:00"), ("cpus_per_task", 0),
                                        ("wall_time", "1-24:00:00"), ("wall_time", "48:60:00")])
def test_unsupported_site_settings_are_rejected(execution, tmp_path, field, value):
    path, binding, state = execution
    site = tmp_path / "site.yaml"
    config = yaml.safe_load(site.read_text())
    config["slurm"][field] = value
    write_yaml(site, config)
    with pytest.raises(HubError):
        service.run_sft(path, binding, "42")
    assert not state["calls"]


@pytest.mark.parametrize("wall_time,seconds", [("49:00:01", 176401), ("2-01:00:01", 176401),
                                              ("125:00:00", 450000)])
def test_every_phase_uses_explicit_site_budget_without_day_cap(execution, tmp_path, wall_time, seconds):
    path, binding, state = execution
    site = tmp_path / "site.yaml"
    config = yaml.safe_load(site.read_text())
    config["slurm"]["wall_time"] = wall_time
    write_yaml(site, config)
    result = service.run_sft(path, binding, "42")
    assert result["status"] == "completed"
    assert result["selected"]["wall_time"] == wall_time
    assert len(state["calls"]) == 3
    assert all(job.timeout_seconds == seconds for _, job in state["calls"])


def test_handoff_pin_streams_large_files_in_bounded_reads(tmp_path, monkeypatch):
    path = tmp_path / "source.jsonl"
    content = b"abcdef\n" * 1_000_000
    path.write_bytes(content)
    original = service.os.fdopen
    reads = []
    class Stream:
        def __init__(self, descriptor, mode):
            self.stream = original(descriptor, mode)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
        def fileno(self):
            return self.stream.fileno()
        def read(self, size):
            assert 0 < size <= 1024 * 1024
            reads.append(size)
            return self.stream.read(size)
    monkeypatch.setattr(service.os, "fdopen", Stream)
    assert service._file_pin(path) == {"bytes": len(content), "sha256": bytes_digest(content)}
    assert len(reads) > 2


@pytest.mark.parametrize('selected', ['post-training-trl', 'megatron-prelude'])
def test_worker_refuses_route_mismatch_before_authored_or_native_mutation(standalone, tmp_path, selected):
    from test_sft_implementation import select
    from prelude_hub.sft_implementation import MEGATRON_OWNER

    path, _, output = standalone
    if selected == 'megatron-prelude':
        select(path, selected, MEGATRON_OWNER)
    output.mkdir()
    request = {'action': 'prepare', 'attempt': str(output), 'run': str(path),
               'implementation': 'megatron-prelude' if selected == 'post-training-trl' else 'post-training-trl'}
    with pytest.raises(HubError, match='Authored implementation differs'):
        sft_worker.execute(request)
    assert not list(output.iterdir())
    request_path = tmp_path / 'mismatched-route.json'
    request_path.write_text(json.dumps(request))
    completed = subprocess.run([sys.executable, '-B', '-m', 'prelude_hub.sft_worker', str(request_path)],
                               capture_output=True, text=True)
    assert completed.returncode != 0 and 'Authored implementation differs' in completed.stderr
    assert not list(output.iterdir()) and json.loads(request_path.read_text()) == request


@pytest.mark.parametrize('keys', [[], ['post_training_checkout', 'megatron_checkout']])
def test_missing_or_ambiguous_binding_owner_refuses_before_attempt(keys, tmp_path):
    binding = tmp_path / 'bindings.json'
    binding.write_text(json.dumps({key: 'native' for key in keys}))
    with pytest.raises(HubError, match='exactly one native owner path'):
        service.run_sft(tmp_path / 'run.yaml', binding, 'no-site-fixture')
    assert list(tmp_path.iterdir()) == [binding]


def test_changed_binding_owner_cannot_cross_selected_route(execution):
    _, binding, _ = execution
    with pytest.raises(HubError, match='bindings differ from the requested adapter'):
        service._configuration(binding, None, implementation='megatron-prelude')
