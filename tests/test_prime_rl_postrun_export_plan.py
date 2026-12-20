"""Reuse completed export identity for planning, never for current acceptance."""

import json
from pathlib import Path

import pytest

from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub import prime_rl_postrun as service
from prelude_hub import prime_rl_postrun_entrypoint as entry
from prepared_rl_fixture import inventory as native_inventory, save
from test_prime_rl_prepared import bundle, postrun, run


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_completed_export_planning_keeps_fresh_service_and_postworker_checks(
    tmp_path, monkeypatch, capsys, dtype
):
    case = bundle(tmp_path, steps=7, dtype=dtype)
    run(case)
    completion = json.loads((case["prepared"] / "run-completion.json").read_text())
    artifacts = completion["artifacts"]
    roots = {Path(value["directory"]): role for role, value in artifacts.items()}
    scans, workers = [], []
    original_inventory = entry._inventory
    original_require = service._require_files
    original_run = entry.LocalBackend.run

    def inventory(root, **kwargs):
        assert Path(root) not in roots, "Planning must not rescan completed artifact bytes"
        return original_inventory(root, **kwargs)

    def require(root, expected):
        original_require(root, expected)
        if Path(root) in roots:
            scans.append((roots[Path(root)], tuple(workers), case["output"].exists()))

    def execute(backend, job):
        if not workers:
            assert scans == [
                ("checkpoint", (), True), ("export", (), True),
            ]
        workers.append(job.cwd.name)
        return original_run(backend, job)

    monkeypatch.setattr(entry, "_inventory", inventory)
    monkeypatch.setattr(service, "_require_files", require)
    monkeypatch.setattr(entry.LocalBackend, "run", execute)
    result = postrun(case)
    assert result["status"] == "complete" and result["simulation"] is True
    assert result["release_eligible"] is result["descendant_reuse_allowed"] is False
    expected_files = artifacts["export"]["files"]
    inputs = json.loads((case["output"] / "inputs.json").read_text())
    assert inputs["export_inventory"] == expected_files
    assert inputs["export_inventory"]["STABLE"]["bytes"] == 0
    model_id = digest({"format": "hf", "files": expected_files})
    assert result["model_identity"] == model_id
    assert (f"[postrun] planning with completed export inventory; export={artifacts['export']['directory']}"
            in capsys.readouterr().err.splitlines())
    jobs = json.loads((case["output"] / "jobs.json").read_text())
    assert all(model_id in job["input_ids"] for job in jobs.values())
    assert scans[2:4] == [("checkpoint", ("audit",), True), ("export", ("audit",), True)]
    assert scans[-1] == ("export", tuple(workers), True)
    if dtype == "float32":
        assert scans[4] == ("export", ("audit", "readback"), True)
        assert workers == ["audit", "readback", "evaluation"]
    else:
        assert workers == ["audit", "evaluation"]


@pytest.mark.parametrize("fault", [
    "changed", "missing", "symlink", "extra", "checkpoint", "directory_missing", "directory_symlink",
])
@pytest.mark.parametrize("phase", ["before", "planning"])
def test_artifact_drift_during_planning_blocks_every_worker_and_preserves_fresh_retry(
    tmp_path, monkeypatch, fault, phase
):
    case = bundle(tmp_path)
    run(case)
    root = case["prepared"]
    export = root / "run/weights/step_3"
    target = (root / "run/checkpoints/step_3/trainer/checkpoint.bin"
              if fault == "checkpoint" else export / "model.safetensors")
    original_bytes = target.read_bytes()
    control_paths = [root / "run-completion.json", root / "execution/receipt.json",
                     root / "execution/result.json"]
    controls = {path: path.read_bytes() for path in control_paths}
    original_profile = entry._profile
    original_run = entry.LocalBackend.run
    workers = []

    def corrupt():
        if fault in {"changed", "checkpoint"}:
            target.write_bytes(b"x" * len(original_bytes))
        elif fault == "missing":
            target.unlink()
        elif fault == "symlink":
            copy = tmp_path / "copy-of-original-weights"
            copy.write_bytes(original_bytes)
            target.unlink()
            target.symlink_to(copy)
        elif fault in {"directory_missing", "directory_symlink"}:
            moved = tmp_path / "original-export"
            export.rename(moved)
            if fault == "directory_symlink":
                export.symlink_to(moved, target_is_directory=True)
        else:
            (export / "unexpected.bin").write_bytes(b"extra")

    def changed_profile(path, **kwargs):
        result = original_profile(path, **kwargs)
        corrupt()
        return result

    def unexpected_worker(backend, job):
        workers.append(job.cwd.name)
        raise AssertionError("Changed artifact reached a postrun worker")

    if phase == "before":
        corrupt()
    else:
        monkeypatch.setattr(entry, "_profile", changed_profile)
    monkeypatch.setattr(entry.LocalBackend, "run", unexpected_worker)
    with pytest.raises(HubError, match="expected inventory|must not contain symlinks|retained directory") as caught:
        postrun(case)
    assert not workers
    assert (case["output"] / "inputs.json").is_file()
    assert (case["output"] / "jobs.json").is_file()
    assert not (case["output"] / "postrun").exists()
    assert not (case["output"] / "result.json").exists()
    failure = json.loads((case["output"] / "failure.json").read_text())
    assert failure["error"] == str(caught.value)
    assert failure["status"] == "failed" and failure["type"] == "HubError"
    assert failure["simulation"] is True and failure["qualification"] == "unassessed"
    assert "fresh --output" in failure["next"]
    retained = {path: path.read_bytes() for path in case["output"].rglob("*") if path.is_file()}
    inputs = json.loads((case["output"] / "inputs.json").read_text())
    expected = json.loads(controls[root / "run-completion.json"])["artifacts"]["export"]["files"]
    assert inputs["export_inventory"] == expected
    assert all(path.read_bytes() == content for path, content in controls.items())

    # Restore the originally identified fixture bytes; never repin a changed export.
    if fault in {"directory_missing", "directory_symlink"}:
        if export.is_symlink():
            export.unlink()
        (tmp_path / "original-export").rename(export)
    if target.is_symlink():
        target.unlink()
    target.write_bytes(original_bytes)
    (export / "unexpected.bin").unlink(missing_ok=True)
    monkeypatch.setattr(entry, "_profile", original_profile)
    with pytest.raises(HubError, match="fresh"):
        postrun(case)
    assert not workers
    monkeypatch.setattr(entry.LocalBackend, "run", original_run)
    assert postrun(case, output=tmp_path / "fresh-postrun")["status"] == "complete"
    assert all(path.read_bytes() == content for path, content in retained.items())
    assert all(path.read_bytes() == content for path, content in controls.items())


@pytest.mark.parametrize("phase", ["profile", "reserved"])
def test_consistent_completion_and_export_swap_cannot_replace_planned_lineage(
    tmp_path, monkeypatch, phase
):
    case = bundle(tmp_path)
    run(case)
    completion_path = case["prepared"] / "run-completion.json"
    original_completion = completion_path.read_bytes()
    export = case["prepared"] / "run/weights/step_3"
    accepted = case["prepared"] / "execution/result.json"
    original_accepted = accepted.read_bytes()
    workers = []
    original_profile, original_save = entry._profile, entry._save

    def swap():
        (export / "model.safetensors").write_bytes(b"other completed export")
        completion = json.loads(original_completion)
        completion["artifacts"]["export"] = native_inventory(export)
        save(completion_path, completion)

    def changed_profile(path, **kwargs):
        result = original_profile(path, **kwargs)
        swap()
        return result

    def changed_save(path, value):
        original_save(path, value)
        if path == case["output"] / "jobs.json":
            swap()

    def unexpected_worker(backend, job):
        workers.append(job.cwd.name)
        raise AssertionError("Replaced completion reached a postrun worker")

    if phase == "profile":
        monkeypatch.setattr(entry, "_profile", changed_profile)
    else:
        monkeypatch.setattr(entry, "_save", changed_save)
    monkeypatch.setattr(entry.LocalBackend, "run", unexpected_worker)
    with pytest.raises(HubError, match="Pinned input changed"):
        postrun(case)
    assert not workers
    assert accepted.read_bytes() == original_accepted
    assert not (case["output"] / "result.json").exists()
    assert not (case["output"] / "postrun/result.json").exists()
    if phase == "profile":
        assert not case["output"].exists()
    else:
        # The native reader can accept the self-consistent replacement; the
        # retained planning pins must still reject it at the execution boundary.
        assert (case["output"] / "postrun/handoff.json").is_file()
        assert (case["output"] / "failure.json").is_file()
        manifest = json.loads((case["output"] / "inputs.json").read_text())
        assert manifest["export_inventory"] == json.loads(original_completion)["artifacts"]["export"]["files"]
