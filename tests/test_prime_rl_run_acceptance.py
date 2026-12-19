"""A native zero exit cannot bypass a rejected or unfinished Hub training attempt."""
import json

import pytest

from prelude_hub import native_cli
from prelude_hub.errors import HubError
from prelude_hub.pinned_files import file_entry
from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_run as runner
from test_prime_rl_prepared import prepared as prepared, run, postrun, runtime_profile, save


def test_repinning_a_runtime_after_hub_rejection_cannot_make_training_accepted(prepared, monkeypatch):
    marker = prepared["prepared"].parent / "runtime-image"
    marker.write_bytes(b"runtime before training")
    prepared["profile"]["pinned_files"][str(marker)] = file_entry(marker)
    save(prepared["bindings"], prepared["profile"])
    original = runner.LocalBackend.run

    def change_runtime_after_child(self, job):
        receipt = original(self, job)
        marker.write_bytes(b"runtime replaced during training")
        return receipt

    with monkeypatch.context() as patch:
        patch.setattr(runner.LocalBackend, "run", change_runtime_after_child)
        with pytest.raises(HubError, match="Pinned input changed"):
            run(prepared)
    root = prepared["prepared"]
    assert json.loads((root / "run-completion.json").read_text())["status"] == "completed"
    assert json.loads((root / "execution/receipt.json").read_text())["exit_code"] == 0
    assert (root / "execution/failure.json").exists()
    assert not (root / "execution/result.json").exists()
    prepared["profile"]["pinned_files"][str(marker)] = file_entry(marker)
    save(prepared["bindings"], prepared["profile"])
    with pytest.raises(HubError, match="Hub rejected this training attempt"):
        postrun(prepared)
    assert not prepared["output"].exists()


@pytest.mark.parametrize("fault", ["missing", "failed", "kind", "status", "attempt", "simulation", "qualification", "inputs", "receipt", "completion"])
def test_postrun_requires_unchanged_hub_acceptance_before_any_stage(prepared, fault):
    run(prepared)
    root = prepared["prepared"]
    path = root / "execution/result.json"
    value = json.loads(path.read_text())
    if fault == "missing":
        path.unlink()
    elif fault == "failed":
        save(root / "execution/failure.json", {"error": "late input rejection"})
    else:
        if fault == "kind":
            value["kind"] = "other"
        elif fault == "status":
            value["status"] = "started"
        elif fault == "attempt":
            value["prepared"] += "-other"
        elif fault == "simulation":
            value["simulation"] = False
        elif fault == "qualification":
            value["qualification"] = "approved"
        else:
            value[fault]["sha256"] = "sha256:" + "0" * 64
        save(path, value)
    with pytest.raises(HubError):
        postrun(prepared)
    assert not prepared["output"].exists()


@pytest.mark.parametrize("fault", [None, "changed", "missing", "incomplete", "unverified"])
def test_postrun_pins_accepted_runtime_proofs(prepared, fault):
    runtime_profile(prepared)
    accepted = run(prepared)
    root = prepared["prepared"]
    proof = root / "execution/training/runtime/runtime.json"
    if fault == "changed":
        proof.write_text(proof.read_text() + "\n")
    elif fault == "missing":
        proof.unlink()
    elif fault in {"incomplete", "unverified"}:
        if fault == "incomplete":
            accepted["runtime_proofs"].pop(str(proof))
        else:
            accepted["runtime_provenance_verified"] = False
        save(root / "execution/result.json", accepted)
    if fault:
        with pytest.raises(HubError):
            postrun(prepared)
        assert not prepared["output"].exists()
    else:
        result = postrun(prepared)
        assert result["status"] == "complete"
        inputs = json.loads((prepared["output"] / "inputs.json").read_text())
        assert inputs["pins"][str(proof)] == file_entry(proof)
        assert inputs["pins"][str(root / "execution/result.json")] == file_entry(root / "execution/result.json")


def test_real_training_cannot_replay_acceptance_without_runtime_proofs(prepared):
    run(prepared)
    root = prepared["prepared"]
    path = root / "execution/result.json"
    accepted = json.loads(path.read_text())
    accepted["simulation"] = False
    save(path, accepted)
    # Direct boundary check isolates real-mode proof requirements from the fake receipt.
    with pytest.raises(HubError, match="runtime provenance proofs"):
        entry._completed_run(root, {"simulation": False, "pins": {}})


def test_training_receipt_resource_mismatch_prevents_acceptance(prepared, monkeypatch):
    original = runner.LocalBackend.run

    def wrong_resources(self, job):
        receipt = original(self, job)
        receipt["resources"]["cpus"] += 1
        receipt["allocation"]["requested"][0]["quantity"] += 1
        return receipt

    monkeypatch.setattr(runner.LocalBackend, "run", wrong_resources)
    with pytest.raises(HubError, match="requested resources"):
        run(prepared)
    assert not (prepared["prepared"] / "execution/result.json").exists()


def test_run_summary_exposes_original_training_observation(prepared):
    result = run(prepared)
    assert result["training_observation_status"] == "observed_sampler_to_trainer_token_flow"
    assert "Training observation: observed_sampler_to_trainer_token_flow" in native_cli.summary(result)
