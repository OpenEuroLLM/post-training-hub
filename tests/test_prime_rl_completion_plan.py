"""Provisional planning never substitutes for fresh artifact acceptance."""

import json
from pathlib import Path
import re

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec
from prelude_hub import prime_rl_completion as completion
from prelude_hub import prime_rl_postrun as service
from prelude_hub import prime_rl_postrun_entrypoint as entry
from prepared_rl_fixture import save
from test_prime_rl_prepared import bundle, postrun, run


def test_provisional_plan_preserves_controls_without_available_artifact_payloads(tmp_path, monkeypatch):
    case = bundle(tmp_path, steps=7, dtype="float32")
    run(case)
    prepared = case["prepared"]
    receipt = prepared / "execution/receipt.json"
    accepted = completion.load_completion(prepared, receipt)
    roots = {accepted["selected"][role] for role in ("checkpoint", "export")}
    for root in roots:
        root.rename(root.with_name(root.name + "-retained"))
    checked = []
    original_require = service._require_files

    def require(root, expected):
        assert Path(root) not in roots, "Provisional planning must not read artifact payloads"
        checked.append(Path(root))
        original_require(root, expected)

    monkeypatch.setattr(service, "_require_files", require)
    planned = completion.plan_completion(prepared, receipt)
    assert planned == accepted
    record = json.loads((prepared / "run-completion.json").read_text())
    assert checked == [Path(record["observation_journals"]["directory"])]
    assert planned["inference"] == prepared / "final-readback.toml"
    assert planned["artifact_files"] == {role: record["artifacts"][role]["files"] for role in ("checkpoint", "export")}


@pytest.mark.parametrize("fault", ["unsafe_inventory", "inventory_digest", "journal", "readback", "receipt"])
def test_bad_controls_reject_even_when_artifact_payload_is_also_bad(tmp_path, fault):
    case = bundle(tmp_path, dtype="float32")
    run(case)
    prepared = case["prepared"]
    receipt = prepared / "execution/receipt.json"
    record_path = prepared / "run-completion.json"
    record = json.loads(record_path.read_text())
    (prepared / "run/weights/step_3/model.safetensors").unlink()
    if fault == "unsafe_inventory":
        files = record["artifacts"]["export"]["files"]
        files["../unsafe"] = files.pop("model.safetensors")
        record["artifacts"]["export"]["content_sha256"] = service._native_digest(files)
        save(record_path, record)
        message = "incomplete or unsafe"
    elif fault == "inventory_digest":
        record["artifacts"]["export"]["content_sha256"] = "0" * 64
        save(record_path, record)
        message = "inventory identity differs"
    elif fault == "journal":
        journals = record["observation_journals"]
        path = Path(journals["directory"]) / next(iter(journals["files"]))
        path.write_bytes(b"changed observation journal")
        message = re.escape(journals["directory"])
    elif fault == "readback":
        (prepared / "final-readback.toml").write_text("# changed control\n")
        message = "changed control file"
    else:
        value = json.loads(receipt.read_text())
        value["input_ids"] = []
        save(receipt, value)
        message = "does not identify"
    for reader in (completion.plan_completion, completion.load_completion):
        with pytest.raises(HubError, match=message):
            reader(prepared, receipt)
    with pytest.raises(HubError, match=message):
        postrun(case)
    assert not case["output"].exists()


@pytest.mark.parametrize("role", ["checkpoint", "export"])
def test_full_completion_apis_reject_current_bad_payload_before_workers(tmp_path, role):
    case = bundle(tmp_path)
    run(case)
    prepared = case["prepared"]
    receipt = prepared / "execution/receipt.json"
    planned = completion.plan_completion(prepared, receipt)
    target = "checkpoint.bin" if role == "checkpoint" else "model.safetensors"
    (planned["selected"][role] / target).write_bytes(b"corrupt retained bytes")
    assert completion.plan_completion(prepared, receipt) == planned
    with pytest.raises(HubError, match="expected inventory"):
        completion.load_completion(prepared, receipt)
    paths = {"completion_path": prepared / "run-completion.json", "training_receipt_path": receipt,
             "terminal_path": None}
    with pytest.raises(HubError, match="expected inventory"):
        service.load_training(**paths)

    class NoWorker:
        def run(self, job):
            raise AssertionError("Corrupt artifact reached standalone service worker")

    job = JobSpec(("unused-after-rejection",), tmp_path, simulation=True)
    output = tmp_path / "standalone-postrun"
    with pytest.raises(HubError, match="expected inventory"):
        service.run_postrun(**paths, output=output, audit_job=job, evaluation_job=job,
                            audit_backend=NoWorker(), evaluation_backend=NoWorker())
    assert not output.exists()


@pytest.mark.parametrize("point", ["inputs.json", "jobs.json", "service"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_reserved_failure_keeps_original_error_and_explicit_fresh_retry(tmp_path, monkeypatch, point, error_type):
    case = bundle(tmp_path)
    run(case)
    original_save = entry._save
    error = error_type("original reserved-output failure")

    def save_or_fail(path, value):
        if path == case["output"] / point:
            raise error
        return original_save(path, value)

    def fail_service(**kwargs):
        raise error

    if point == "service":
        monkeypatch.setattr(service, "run_postrun", fail_service)
    else:
        monkeypatch.setattr(entry, "_save", save_or_fail)
    with pytest.raises(error_type) as caught:
        postrun(case)
    assert caught.value is error
    failure = json.loads((case["output"] / "failure.json").read_text())
    assert failure["type"] == error_type.__name__ and failure["error"] == str(error)
    assert "fresh --output" in failure["next"]
    assert not (case["output"] / "postrun").exists()
    assert not (case["output"] / "result.json").exists()
    original = (case["output"] / "failure.json").read_bytes()
    with pytest.raises(HubError, match="fresh"):
        postrun(case)
    assert (case["output"] / "failure.json").read_bytes() == original


@pytest.mark.parametrize("wrapped", [False, True])
def test_failure_record_write_failure_does_not_mask_rejection(tmp_path, monkeypatch, wrapped):
    case = bundle(tmp_path)
    run(case)
    original_save = entry._save
    error = ValueError("original payload rejection") if wrapped else HubError("PRIME_POSTRUN", "original payload rejection")

    def unavailable_failure(path, value):
        if path == case["output"] / "failure.json":
            raise OSError("failure record filesystem unavailable")
        return original_save(path, value)

    def fail_service(**kwargs):
        raise error

    monkeypatch.setattr(entry, "_save", unavailable_failure)
    monkeypatch.setattr(service, "run_postrun", fail_service)
    with pytest.raises(HubError) as caught:
        postrun(case)
    # The existing public wrapper retains non-HubError inputs as its cause.
    assert (caught.value.__cause__ if wrapped else caught.value) is error
    assert any("Could not save failure.json" in note and "filesystem unavailable" in note for note in error.__notes__)
    assert (case["output"] / "inputs.json").is_file()
    assert (case["output"] / "jobs.json").is_file()
    assert not (case["output"] / "result.json").exists()


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_progress_error_after_acceptance_does_not_mark_saved_result_failed(tmp_path, monkeypatch, error_type):
    case = bundle(tmp_path)
    run(case)
    original_progress = service._progress
    error = error_type("progress interrupted after acceptance")

    def interrupted_progress(message):
        if message.startswith("[postrun] postrun accepted;"):
            raise error
        original_progress(message)

    monkeypatch.setattr(service, "_progress", interrupted_progress)
    with pytest.raises(error_type) as caught:
        postrun(case)
    assert caught.value is error
    result = json.loads((case["output"] / "result.json").read_text())
    assert result["kind"] == "native_prime_postrun" and result["status"] == "complete"
    assert not (case["output"] / "failure.json").exists()


@pytest.mark.parametrize("saved", ["partial", "complete"])
def test_interrupted_result_save_retains_bytes_and_failure(tmp_path, monkeypatch, saved):
    case = bundle(tmp_path)
    run(case)
    original_save = entry._save
    error = KeyboardInterrupt("interrupted acceptance save")

    def interrupted_save(path, value):
        if path == case["output"] / "result.json":
            if saved == "partial":
                path.write_text('{"kind": "native_prime_postrun",')
            else:
                original_save(path, value)
            raise error
        return original_save(path, value)

    monkeypatch.setattr(entry, "_save", interrupted_save)
    with pytest.raises(KeyboardInterrupt) as caught:
        postrun(case)
    assert caught.value is error
    if saved == "partial":
        assert (case["output"] / "result.json").read_text() == '{"kind": "native_prime_postrun",'
    else:
        assert json.loads((case["output"] / "result.json").read_text())["status"] == "complete"
    failure = json.loads((case["output"] / "failure.json").read_text())
    assert failure["status"] == "failed" and failure["error"] == str(error)
    assert (case["output"] / "postrun/result.json").is_file()
