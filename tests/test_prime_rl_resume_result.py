"""Run result presentation at a validated-native-consumer port; no worker launch."""

import json

import pytest

from prelude_hub import prime_rl_postrun_entrypoint as entry, prime_rl_run as runner, native_cli
from prepared_rl_fixture import digest, pin, save
from test_prime_rl_component_run import component_case as component_case, cluster as cluster


@pytest.mark.parametrize("step", [None, 1])
def test_component_run_reports_attempt_updates_and_absolute_origin(
    component_case, monkeypatch, step
):
    case, _ = component_case
    root = case["prepared"]
    handoff = json.loads((root / "handoff.json").read_text())
    if step is None:
        handoff["plan"]["recovery"] = None
    else:
        save(root / "recovery.json", {"synthetic": True})
        handoff["files"]["recovery.json"] = pin(root / "recovery.json")["sha256"]
        handoff["plan"]["recovery"] = {"sha256": digest({"synthetic": True}), "resume_step": step}
    save(root / "handoff.json", handoff)

    def accepted_port(checked, job):
        # Other tests exercise full native completion joins and Slurm proofs.
        # This isolated port returns their validated-view boundary for presentation.
        save(root / "run-completion.json", {"synthetic": True})
        return {
            "argv": list(job.argv),
            "input_ids": list(job.input_ids),
            "cwd": str(job.cwd),
            "resources": job.resources,
        }

    monkeypatch.setattr(entry._CheckedBackend, "run", accepted_port)
    monkeypatch.setattr(runner.service, "require_execution", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner.service,
        "load_training",
        lambda **kwargs: {
            "selected": {"updates": 4},
            "summary": {
                "training_observation_status": "synthetic consumer port",
                "recovery": {
                    "plan": {"sha256": "a" * 64},
                    "document": {"restore": {"source": {"directory": "/original"}}},
                },
            },
        },
    )
    result = runner.run_prepared(root, bindings=case["bindings"], allocation="42")
    assert result["optimizer_updates_observed"] == 4 - (step or 0)
    if step:
        assert result["recovery"] == {
            "source": "/original",
            "step": 1,
            "manifest_sha256": "a" * 64,
            "original_update_horizon": 4,
        }
        from prelude_hub.prime_rl_status import status_prepared

        status = status_prepared(root)
        status["recovery"] = result["recovery"]
        assert "Recovered from step 1: /original" in native_cli.summary(status)
    else:
        assert "recovery" not in result
