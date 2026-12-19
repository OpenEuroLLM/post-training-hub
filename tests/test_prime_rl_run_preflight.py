"""Allocation refusals preserve untouched preparations; launch rechecks live time."""
import json
from types import SimpleNamespace

import pytest

from prelude_hub.errors import HubError
from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_run as runner
from test_prime_rl_prepared import prepared as prepared, runtime_profile, save
from test_prime_rl_postrun_entrypoint import configure_cluster


def cluster_profile(prepared, tmp_path, monkeypatch):
    runtime_profile(prepared)
    configure_cluster(prepared, tmp_path, monkeypatch)
    prepared["profile"]["stages"]["training"]["resources"]["gpus"] = 1
    save(prepared["bindings"], prepared["profile"])


def slurm_run(prepared):
    return runner.run_prepared(prepared["prepared"], bindings=prepared["bindings"], allocation="42")


@pytest.mark.parametrize("fault", ["expired", "control_failure", "control_exception"])
def test_allocation_refusal_before_claim_preserves_preparation_for_retry(prepared, tmp_path, monkeypatch, fault):
    cluster_profile(prepared, tmp_path, monkeypatch)
    root = prepared["prepared"]
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    requests = []

    def refuse(self, argv):
        requests.append(argv)
        assert argv == ["scontrol", "--oneliner", "show", "job", "42"]
        if fault == "control_exception":
            raise HubError("slurm_control", "Slurm control command failed")
        return SimpleNamespace(returncode=int(fault == "control_failure"), stderr="",
                               stdout="EndTime=2000-01-01T00:00:00")

    with monkeypatch.context() as patch:
        patch.setattr(entry.SlurmAllocationBackend, "_control", refuse)
        with pytest.raises(HubError, match="insufficient time|end time|Slurm control command failed") as caught:
            slurm_run(prepared)
        assert caught.value.location == str(root)
        assert "Preparation was not claimed" in caught.value.hint
        assert "rerun this same PREP" in caught.value.hint
        assert "remaining time exceeds training.timeout_seconds" in caught.value.hint
        assert "fresh" not in str(caught.value)
        assert caught.value.code == ("slurm_control" if fault == "control_exception" else "PRIME_POSTRUN_INPUT")
    assert len(requests) == 1
    assert {path.name: path.read_bytes() for path in root.iterdir()} == before
    assert not (root / "execution").exists()
    assert not (root / "inputs.json").exists()
    # A refreshed allocation can use the original, still-unclaimed preparation.
    assert slurm_run(prepared)["status"] == "completed"


def test_allocation_budget_is_rechecked_immediately_before_execution(prepared, tmp_path, monkeypatch):
    cluster_profile(prepared, tmp_path, monkeypatch)
    requests = []

    def expires_after_preflight(self, argv):
        requests.append(argv)
        assert argv == ["scontrol", "--oneliner", "show", "job", "42"]
        deadline = "2099-12-19T12:00:00" if len(requests) == 1 else "2000-01-01T00:00:00"
        return SimpleNamespace(returncode=0, stderr="", stdout="EndTime=" + deadline)

    monkeypatch.setattr(entry.SlurmAllocationBackend, "_control", expires_after_preflight)
    with pytest.raises(HubError, match="insufficient time") as caught:
        slurm_run(prepared)
    assert "choose a fresh output directory" in caught.value.hint
    assert "not claimed" not in str(caught.value)
    assert len(requests) == 2
    execution = prepared["prepared"] / "execution"
    assert execution.is_dir()
    assert json.loads((execution / "failure.json").read_text())["status"] == "failed"
    assert not (execution / "receipt.json").exists()
    assert not (prepared["prepared"] / "run-completion.json").exists()
