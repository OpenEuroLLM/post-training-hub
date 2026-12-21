"""Collection recovery retains its explicit launcher without changing the attempt."""
import json
from pathlib import Path
import subprocess
import stat

import pytest
import yaml

from prelude_hub import sft_execution as service, sft_worker
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from test_sft_execution import execution as execution
from test_campaign import inputs as inputs, tokenizer as tokenizer, write_yaml
from test_native_handoff import native as native
from test_sft_run import standalone as standalone
from test_sft_megatron import megatron as megatron, terminal


@pytest.fixture
def pending(execution, tmp_path):
    path, binding, state = execution
    original = yaml.safe_load((tmp_path / "site.yaml").read_text())
    original["slurm"]["qos"] = "original"
    write_yaml(tmp_path / "site.yaml", original)
    state["fail_action"] = "collect"
    with pytest.raises(HubError, match="collect failed") as error:
        service.run_sft(path, binding, "42")
    attempt = Path(error.value.location).parents[1]
    state["fail_action"] = None
    environment = tmp_path / "recovery.env"
    environment.write_text("export NATIVE_CONFIG_LOCK_DIR=/fixture/cache-locks\n")
    profile = tmp_path / "recovery.json"
    selected = json.loads(json.dumps(original))
    selected["container"]["env_file"] = str(environment)
    selected["slurm"].pop("qos")
    selected["slurm"].update(wall_time="00:02:00", partition="recovery")
    profile.write_text(json.dumps(selected))
    return attempt, profile, state


def last_stage(attempt):
    stages = [p for p in (attempt / "workers").iterdir() if (p / "collection-site").exists()]
    return max(stages, key=lambda p: p.stat().st_mtime_ns)


def test_collection_override_roundtrip_retains_inputs_and_never_retrains(pending):
    attempt, profile, state = pending
    unchanged = {p: p.read_bytes() for p in attempt.rglob("*") if p.is_file()
                 and "__pycache__" not in p.parts}
    original = service._metadata(attempt)
    selected = json.loads(profile.read_text())
    result = service.finish_sft(attempt, "99", collection_site=profile)
    assert result["status"] == "completed"
    assert sum(site.container is None for site, _ in state["calls"]) == 1
    site, job = state["calls"][-1]
    stage = job.cwd
    retained = stage / "collection-site"
    evidence = service._record(retained / "receipt.json")
    assert site.container == original["site"]["container"]["image"]
    assert job.timeout_seconds == 120
    assert site.partition == "recovery" and site.qos is None
    assert evidence["attempt_id"] == original["attempt_id"]
    assert evidence["handoff_id"] == service._handoff(attempt)["handoff_id"]
    assert evidence["native_python"] == job.argv[-2] == original["bindings"].get("native_python", "python3")
    assert job.argv[4] == str(attempt / "source")
    assert job.argv[2] == str(retained / "collection-environment.sh")
    assert (retained / "collection-environment.sh").read_bytes() == Path(selected["container"]["env_file"]).read_bytes()
    assert (retained / "original-environment.sh").read_bytes() == Path(original["site"]["container"]["env_file"]).read_bytes()
    for name in ("original-environment.sh", "collection-environment.sh"):
        assert stat.S_IMODE((retained / name).stat().st_mode) == 0o600
    assert (retained / "profile.input").read_bytes() == profile.read_bytes()
    assert evidence["original_site_id"] == digest(original["site"])
    assert evidence["collection_site_id"] == digest(selected)
    effective = json.loads((retained / "effective-site.json").read_text())
    assert effective["container"]["env_file"] == job.argv[2]
    assert evidence["effective_site_id"] == digest(effective)
    assert {item["key"] for item in evidence["delta"]} == {"env_file", "wall_time", "qos", "partition"}
    submission = json.loads((stage / "submission.json").read_text())
    assert submission["allocation_id"] == "99" and submission["argv"] == list(job.argv)
    assert evidence["worker_site_id"] == submission["site_id"] == site.identity()
    assert evidence["worker_resources"] == site.resources
    assert site.resources["nodes"] == site.resources["gpus"] == 1
    assert evidence["output"] == result["collection"]
    assert evidence["worker_stage"] == str(stage)
    assert evidence["inputs"]["request"] == {"path": str(stage / "request.json"),
                                               "pin": service._file_pin(stage / "request.json")}
    assert result["collection_site"] == {"receipt": str(retained / "receipt.json"),
        "pin": service._file_pin(retained / "receipt.json"), "effective_site_id": evidence["effective_site_id"],
        "worker_files": {name: service._file_pin(stage / (name + ".json"))
                         for name in ("request", "submission", "execution")}}
    assert service.status_sft(attempt)["collection_site"] == result["collection_site"]
    assert json.loads((stage / "execution.json").read_text())["state"] == "completed"
    assert all(p.read_bytes() == raw for p, raw in unchanged.items())
    count = len(state["calls"])
    profile.unlink()
    assert service.finish_sft(attempt, "100", collection_site=profile)["status"] == "completed"
    assert len(state["calls"]) == count


def test_collection_image_can_move_only_with_same_bytes(pending, tmp_path):
    attempt, profile, state = pending
    selected = json.loads(profile.read_text())
    image = tmp_path / "same-bytes.sif"
    image.write_bytes(Path(selected["container"]["image"]).read_bytes())
    selected["container"]["image"] = str(image)
    profile.write_text(json.dumps(selected))
    assert service.finish_sft(attempt, "99", collection_site=profile)["status"] == "completed"
    assert state["calls"][-1][0].container == str(image)
    evidence = service._record(last_stage(attempt) / "collection-site/receipt.json")
    assert evidence["inputs"]["original_image"]["pin"] == evidence["inputs"]["collection_image"]["pin"]


@pytest.mark.parametrize("field", ["image", "env_file"])
def test_trl_override_refuses_original_input_drift_since_preparation(pending, field):
    attempt, profile, state = pending
    meta = service._metadata(attempt)
    Path(meta["site"]["container"][field]).write_bytes(b"changed since preparation")
    count = len(state["calls"])
    with pytest.raises(HubError, match="Original collection image or environment changed after preparation"):
        service.finish_sft(attempt, "99", collection_site=profile)
    assert len(state["calls"]) == count
    assert not (attempt / "result.json").exists()


@pytest.mark.parametrize("change", ["image", "bind_mounts", "path", "runtime", "schema", "relative", "slurm",
                                   "constraint", "num_nodes", "gpus_per_node"])
def test_invalid_override_refuses_without_new_submission(pending, tmp_path, change):
    attempt, profile, state = pending
    selected = json.loads(profile.read_text())
    if change == "image":
        image = tmp_path / "different.sif"
        image.write_bytes(b"different image")
        selected["container"]["image"] = str(image)
    elif change in {"bind_mounts", "path", "runtime"}:
        selected["container"][change] = ["/tmp:/frozen-source"] if change == "bind_mounts" else "different"
    elif change == "schema":
        selected["extra"] = True
    elif change == "relative":
        selected["container"]["env_file"] = "relative.env"
    elif change in {"constraint", "num_nodes", "gpus_per_node"}:
        selected["slurm"][change] = "ignored" if change == "constraint" else 2
    else:
        selected["slurm"]["wall_time"] = "00:00:00"
    profile.write_text(json.dumps(selected))
    count = len(state["calls"])
    with pytest.raises(HubError):
        service.finish_sft(attempt, "99", collection_site=profile)
    assert len(state["calls"]) == count
    assert not (attempt / "result.json").exists()
    assert last_stage(attempt).is_dir()


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("target", ["profile", "env", "image", "snapshot", "receipt", "request", "source", "source_inventory", "handoff", "attempt"])
def test_override_detects_drift_and_retains_failed_evidence(pending, monkeypatch, when, target):
    attempt, profile, state = pending
    selected = json.loads(profile.read_text())
    def mutate():
        retained = last_stage(attempt) / "collection-site"
        path = {"profile": profile, "env": Path(selected["container"]["env_file"]),
                "image": Path(selected["container"]["image"]),
                "snapshot": retained / "collection-environment.sh",
                "request": retained.parent / "request.json",
                "receipt": retained / "receipt.json", "source": attempt / "source/prelude_hub/sft_worker.py",
                "source_inventory": attempt / "source.json", "handoff": attempt / "handoff/manifest.json",
                "attempt": attempt / "attempt.json"}[target]
        if target == "source_inventory":
            # Even a self-consistent source inventory cannot replace the pinned original.
            value = json.loads(path.read_text())
            worker = attempt / "source/prelude_hub/sft_worker.py"
            worker.write_bytes(worker.read_bytes() + b"\n# changed\n")
            value["sft_worker.py"] = service.bytes_digest(worker.read_bytes())
            path.write_text(json.dumps(value))
        elif target in {"handoff", "attempt", "receipt"}:
            value = json.loads(path.read_text())
            value["extra"] = "changed"
            if target == "receipt":
                raw = service.canonical_json(value)
                path.write_bytes(raw)
                Path(str(path) + ".sha256").write_text(service.bytes_digest(raw))
            else:
                identity = "handoff_id" if target == "handoff" else "attempt_id"
                value[identity] = digest({k: v for k, v in value.items() if k != identity})
                path.write_text(json.dumps(value))
        else:
            path.write_bytes(path.read_bytes() + b"\n# changed\n")
    def progress(phase, root):
        if when == "before" and phase == "collect":
            mutate()
    if when == "after":
        original = service._wait
        def wait(*args):
            result = original(*args)
            mutate()
            return result
        monkeypatch.setattr(service, "_wait", wait)
    count = len(state["calls"])
    with pytest.raises(HubError, match="changed"):
        service.finish_sft(attempt, "99", collection_site=profile, progress=progress)
    assert len(state["calls"]) == count + int(when == "after")
    assert not (attempt / "result.json").exists()
    assert (last_stage(attempt) / "execution.json").exists() is (when == "after")


def test_failed_override_retry_preserves_each_output(pending):
    attempt, profile, state = pending
    state["fail_action"] = "collect"
    with pytest.raises(HubError, match="collect failed"):
        service.finish_sft(attempt, "99", collection_site=profile)
    failed = last_stage(attempt)
    saved = {p: p.read_bytes() for p in failed.rglob("*") if p.is_file()}
    state["fail_action"] = None
    assert service.finish_sft(attempt, "100", collection_site=profile)["status"] == "completed"
    fresh = last_stage(attempt)
    assert fresh != failed
    assert json.loads((fresh / "request.json").read_text())["output"] != json.loads((failed / "request.json").read_text())["output"]
    assert all(p.read_bytes() == raw for p, raw in saved.items())
    assert sum(site.container is None for site, _ in state["calls"]) == 1


def test_override_cannot_prepare(pending):
    attempt, profile, state = pending
    count = len(state["calls"])
    with pytest.raises(HubError, match="cannot prepare or train"):
        service._worker(attempt, "99", "prepare", None, collection_site=profile)
    assert len(state["calls"]) == count


def test_retained_environment_is_sourced_with_original_interpreter_and_frozen_source(pending, tmp_path):
    attempt, profile, state = pending
    service.finish_sft(attempt, "99", collection_site=profile)
    _, job = state["calls"][-1]
    interpreter = tmp_path / "interpreter"
    interpreter.write_text('#!/bin/bash\nprintf "%s\\n" "$NATIVE_CONFIG_LOCK_DIR" "$PYTHONPATH" "$@"\n')
    interpreter.chmod(0o700)
    argv = list(job.argv)
    argv[-2] = str(interpreter)
    result = subprocess.run(argv, check=True, capture_output=True, text=True)
    assert result.stdout.splitlines() == ["/fixture/cache-locks", str(attempt / "source"),
                                          "-m", "prelude_hub.sft_worker", job.argv[-1]]


@pytest.mark.parametrize("changed", [None, "image", "env_file", "after_image", "after_env_file", "relocated"])
def test_megatron_override_keeps_original_native_site_checks(megatron, tmp_path, monkeypatch, changed):
    path, bindings, _, _ = megatron
    calls = []
    state = {"fail_collect": True}
    class Backend:
        def __init__(self, site, allocation):
            self.site, self.allocation = site, allocation
        def submit(self, job):
            self.train = Path(job.argv[1]).name == "train.sh"
            self.collect = not self.train and json.loads(Path(job.argv[-1]).read_text())["action"] == "collect"
            calls.append((self.site, job, self.train))
            if not self.train and not (self.collect and state["fail_collect"]):
                sft_worker.execute(json.loads(Path(job.argv[-1]).read_text()))
            return "fixture"
        def submission(self, identifier):
            return {"job_id": identifier, "site_id": self.site.identity()}
        def wait(self, identifier):
            code = int(self.collect and state["fail_collect"])
            return {"state": "failed" if code else "completed", "exit_code": code,
                    "scheduler": {"allocation_id": self.allocation, "step": {"step_id": "3"},
                                  "allocation": {"restart_count": 0}}}
        def terminal_from_receipt(self, receipt, output):
            return terminal()
    monkeypatch.setattr(service, "SlurmAllocationBackend", Backend)
    with pytest.raises(HubError, match="collect failed") as error:
        service.run_sft(path, bindings, "42")
    attempt = Path(error.value.location).parents[1]
    original = service._metadata(attempt)
    profile = tmp_path / "recover.json"
    selected = json.loads(json.dumps(original["site"]))
    environment = tmp_path / "recover.env"
    environment.write_text("export MEGATRON_CONFIG_LOCK_DIR=/fixture/cache-locks\n")
    selected["container"]["env_file"] = str(environment)
    if changed == "relocated":
        image = tmp_path / "same-image.sif"
        image.write_bytes(Path(selected["container"]["image"]).read_bytes())
        selected["container"]["image"] = str(image)
    profile.write_text(json.dumps(selected))
    state["fail_collect"] = False
    if changed in {"image", "env_file"}:
        Path(original["site"]["container"][changed]).write_bytes(b"changed original input")
        with pytest.raises(HubError, match="changed after preparation"):
            service.finish_sft(attempt, "99", collection_site=profile)
        assert len(calls) == 3
    elif changed in {"after_image", "after_env_file"}:
        wait = service._wait
        def changed_after_wait(*args):
            result = wait(*args)
            Path(original["site"]["container"][changed.removeprefix("after_")]).write_bytes(b"changed after worker")
            return result
        monkeypatch.setattr(service, "_wait", changed_after_wait)
        with pytest.raises(HubError, match="Collection site input changed"):
            service.finish_sft(attempt, "99", collection_site=profile)
        assert len(calls) == 4 and not (attempt / "result.json").exists()
    else:
        result = service.finish_sft(attempt, "99", collection_site=profile)
        assert result["status"] == "completed"
        assert len(calls) == 4
        job = calls[-1][1]
        assert job.argv[2] == str(last_stage(attempt) / "collection-site/collection-environment.sh")
        assert Path(job.argv[2]).read_bytes() == environment.read_bytes()
        assert calls[-1][0].container == selected["container"]["image"]
        assert result["collection_site"]["receipt"] == str(last_stage(attempt) / "collection-site/receipt.json")
    assert sum(train for _, _, train in calls) == 1


def test_saved_override_status_checks_metadata_without_runtime_payload_reads(pending, monkeypatch):
    attempt, profile, _ = pending
    result = service.finish_sft(attempt, "99", collection_site=profile)
    original = service._file_pin
    def metadata_only(path):
        assert Path(path).name in {"receipt.json", "request.json", "submission.json", "execution.json"}
        return original(path)
    monkeypatch.setattr(service, "_file_pin", metadata_only)
    assert service.status_sft(attempt)["collection_site"] == result["collection_site"]
    assert service.finish_sft(attempt, "100", collection_site="unused")["verification"] == "metadata"


@pytest.mark.parametrize("target", ["receipt", "request", "submission", "execution", "receipt_link", "output",
                                   "attempt_id", "handoff_id", "worker_stage", "effective_site_id",
                                   "request_pin", "submission_site"])
def test_saved_override_status_rejects_broken_metadata_joins(pending, target):
    attempt, profile, _ = pending
    result = service.finish_sft(attempt, "99", collection_site=profile)
    stage = last_stage(attempt)
    receipt = stage / "collection-site/receipt.json"
    saved = service._record(attempt / "result.json")
    evidence = service._record(receipt)
    def reseal(path, value):
        raw = service.canonical_json(value)
        path.write_bytes(raw)
        Path(str(path) + ".sha256").write_text(service.bytes_digest(raw))
    if target in {"receipt", "request", "submission", "execution"}:
        path = receipt if target == "receipt" else stage / (target + ".json")
        path.write_bytes(path.read_bytes() + b"\n ")
    elif target == "receipt_link":
        saved["collection_site"]["receipt"] = str(attempt / "other/collection-site/receipt.json")
    elif target == "effective_site_id":
        saved["collection_site"]["effective_site_id"] = "changed"
    elif target in {"request_pin", "submission_site"}:
        name = "request" if target == "request_pin" else "submission"
        path = stage / (name + ".json")
        value = json.loads(path.read_text())
        value["output" if name == "request" else "site_id"] = "changed"
        path.write_text(json.dumps(value))
        saved["collection_site"]["worker_files"][name] = service._file_pin(path)
    else:
        evidence[target] = "changed"
        reseal(receipt, evidence)
        saved["collection_site"]["pin"] = service._file_pin(receipt)
    reseal(attempt / "result.json", saved)
    with pytest.raises(HubError, match="changed|differs|must belong"):
        service.status_sft(attempt)
    assert result["collection"] == saved["collection"]


@pytest.mark.parametrize("target", ["output", "submission_site"])
def test_override_refuses_collector_output_or_submission_from_another_worker(pending, monkeypatch, target):
    attempt, profile, state = pending
    original = service._wait
    def wait(*args):
        result = original(*args)
        stage = last_stage(attempt)
        path = stage / ("result.json" if target == "output" else "submission.json")
        value = json.loads(path.read_text())
        if target == "output":
            value["result"]["output"] = str(attempt / "collections/another-output")
            value["result_id"] = digest(value["result"])
        else:
            value["site_id"] = "another-worker-site"
        path.write_text(json.dumps(value))
        return result
    monkeypatch.setattr(service, "_wait", wait)
    with pytest.raises(HubError, match="differs from the selected worker"):
        service.finish_sft(attempt, "99", collection_site=profile)
    assert not (attempt / "result.json").exists()
    assert sum(site.container is None for site, _ in state["calls"]) == 1
