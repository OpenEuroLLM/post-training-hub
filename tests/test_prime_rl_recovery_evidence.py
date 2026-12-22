"""Recovery joins at the full Hub boundary; synthetic metadata, no GPU claims."""

from copy import deepcopy
import json

import pytest

from prelude_hub.errors import HubError
from prelude_hub.prime_rl_recovery_evidence import preparation, retain_recovery
from prepared_rl_fixture import digest, pin, save
from test_prime_rl_component_completion import case as case
from test_prime_rl_component_boundaries import (
    complete_component as complete_component,
    read_component,
)
from test_prime_rl_component_services import retain
from test_prime_rl_transfer_evidence import nccl_case


def recovered(case, step=2):
    case = nccl_case(case)
    report, handoff, root = case["report"], case["handoff"], case["prepared"]
    document = {"schema_version": 1, "inputs": {"toy": {"opaque": "native owned"}}, "restore": None}
    if step is not None:
        document["restore"] = {
            "step": step,
            "source": {
                "native_source_sha256": report["source"]["content_sha256"],
                "directory": str(root.parent / "stopped-source"),
            },
            "trainer": {
                "rank_receipts": [
                    {"native": rank} for rank in report["configured"]["trainer_ranks"]
                ]
            },
            "rng": {"opaque": "directory artifact"},
            "judge_parent": {"opaque": "pinned frozen judge"},
        }
    save(root / "recovery.json", document)
    handoff["files"]["recovery.json"] = pin(root / "recovery.json")["sha256"]
    report["plan"]["recovery"] = {"sha256": digest(document), "resume_step": step}
    report["configured"]["recovery"] = document
    report["recovery"] = {
        "mode": "capture" if step is None else "restored",
        "input_identity": document["inputs"],
        "limits": ["Native owner validates state; no GPU qualification"],
    }
    if step is not None:
        report["recovery"].update(
            step=step,
            manifest_sha256=digest(document),
            restore_receipts=[digest(["restored", rank]) for rank in range(5)],
        )
        report["updates"].update(
            first_step=step + 1, attempt_updates=report["configured"]["max_steps"] - step
        )
        report["updates"]["receipts"] = [
            row for row in report["updates"]["receipts"] if row["step"] > step
        ]
    save(root / "handoff.json", handoff)
    report["prepared"]["handoff"] = pin(root / "handoff.json")
    for doc in (
        case["bootstrap"],
        case["launch"],
        case["global_lifecycle"],
        *case["preflights"],
        *case["lifecycles"],
        *case["ready"].values(),
    ):
        doc["binding"].update(
            plan_sha256=digest(report["plan"]),
            prepared_handoff_sha256=report["prepared"]["handoff"]["sha256"],
        )
    case["receipt"]["input_ids"].append("sha256:" + report["prepared"]["handoff"]["sha256"])
    retain(case)
    return case


@pytest.mark.parametrize("step", [None, 2])
def test_full_completion_preserves_native_opaque_rank_judge_and_absolute_horizon(
    complete_component, step
):
    data = recovered(complete_component, step)
    before = deepcopy(data["report"])
    result = read_component(data)
    assert result["selected"]["updates"] == 7
    evidence = result["summary"]["recovery"]
    assert evidence["document"] == before["configured"]["recovery"]
    assert evidence["completion"] == before["recovery"]
    assert (
        result["pins"][str(data["prepared"] / "recovery.json")]["sha256"]
        == "sha256:" + pin(data["prepared"] / "recovery.json")["sha256"]
    )
    assert data["report"] == before


@pytest.mark.parametrize(
    "fault",
    [
        "plan",
        "pin",
        "configured",
        "source",
        "step",
        "offset",
        "count",
        "duplicate",
        "rank_missing",
        "ordinary_receipts",
        "schema1",
        "capture_restore",
        "capture_offset",
    ],
)
def test_recovery_mismatch_never_accepts_completion(complete_component, fault):
    data = recovered(complete_component, None if fault.startswith("capture") else 2)
    report = data["report"]
    if fault == "plan":
        report["plan"]["recovery"]["sha256"] = "a" * 64
    elif fault == "pin":
        save(data["prepared"] / "recovery.json", {})
    elif fault == "configured":
        report["configured"]["recovery"] = {}
    elif fault == "source":
        report["recovery"]["manifest_sha256"] = "a" * 64
    elif fault == "step":
        report["recovery"]["step"] = 3
    elif fault == "offset":
        report["updates"]["first_step"] = 1
    elif fault == "count":
        report["updates"]["attempt_updates"] = 7
    elif fault == "duplicate":
        report["recovery"]["restore_receipts"][-1] = report["recovery"]["restore_receipts"][0]
    elif fault == "rank_missing":
        report["updates"]["receipts"].pop()
    elif fault == "ordinary_receipts":
        report["updates"]["receipts"][0]["step"] = 1
    elif fault == "schema1":
        report["schema_version"] = 1
    elif fault == "capture_restore":
        report["recovery"]["mode"] = "restored"
    else:
        report["updates"]["first_step"] = 1
    retain(data)
    with pytest.raises((HubError, KeyError)):
        read_component(data)


@pytest.mark.parametrize(
    "summary",
    [
        {},
        {"sha256": "x", "resume_step": None},
        {"sha256": "a" * 64, "resume_step": True},
        {"sha256": "a" * 64, "resume_step": 7},
    ],
)
def test_bad_plan_identity_rejected(summary):
    with pytest.raises(HubError):
        preparation({"max_steps": 7, "recovery": summary})


def test_unauthored_recovery_and_schema1_recovery_rejected(tmp_path):
    completion = {
        "schema_version": 1,
        "configured": {},
        "updates": {},
        "recovery": {"mode": "restored"},
    }
    with pytest.raises(HubError, match="Unauthored"):
        retain_recovery(
            completion, {"files": {}}, tmp_path, lambda path: json.loads(path.read_text())
        )
    with pytest.raises(HubError, match="component"):
        retain_recovery(
            completion,
            {
                "files": {"recovery.json": "a" * 64},
                "plan": {"max_steps": 7, "recovery": {"sha256": "a" * 64, "resume_step": 2}},
            },
            tmp_path,
            lambda path: {},
        )


def test_ordinary_completion_keeps_its_original_range(tmp_path):
    first, evidence = retain_recovery(
        {"configured": {}, "updates": {}},
        {"files": {}},
        tmp_path,
        lambda path: pytest.fail("Ordinary run has no recovery document"),
    )
    assert first == 1 and evidence == {}


def test_restored_postrun_plan_and_audit_keep_absolute_optimizer_horizon(complete_component):
    from prelude_hub import prime_rl_completion, prime_rl_postrun

    case = recovered(complete_component)
    root = case["prepared"]
    planned = prime_rl_completion.plan_completion(
        root, root / "execution/receipt.json", root / "execution/terminal.json"
    )
    assert planned["selected"]["updates"] == 7
    assert planned["selected"]["checkpoint"] == root / "run/checkpoints/step_7/trainer"
    audit = {
        "status": "passed",
        "failed_tensors": [],
        "config_sha256": planned["config_pin"].removeprefix("sha256:"),
        "all_saved_model_tensors_have_optimizer_state": True,
        "classification": "UNQUALIFIED_DIAGNOSTIC",
        "release_eligible": False,
        "descendant_reuse_allowed": False,
        "optimizer_counters": {
            "expected_updates": 7,
            "all_optimizer_counters_equal": 7,
            "all_declared_optimizer_parameters_covered": True,
        },
        "hf_export_files": {},
    }
    assert (
        prime_rl_postrun.require_audit(
            audit, config_sha256=planned["config_pin"], updates=planned["selected"]["updates"]
        )
        == {}
    )
    audit["optimizer_counters"].update(expected_updates=5, all_optimizer_counters_equal=5)
    with pytest.raises(HubError, match="optimizer updates"):
        prime_rl_postrun.require_audit(
            audit, config_sha256=planned["config_pin"], updates=planned["selected"]["updates"]
        )


@pytest.mark.parametrize("source", [None, 123, "relative/path"])
def test_restore_origin_is_validated_before_result_presentation(complete_component, source):
    case = recovered(complete_component)
    document = case["report"]["configured"]["recovery"]
    document["restore"]["source"]["directory"] = source
    save(case["prepared"] / "recovery.json", document)
    case["handoff"]["plan"]["recovery"]["sha256"] = digest(document)
    case["report"]["recovery"]["manifest_sha256"] = digest(document)
    with pytest.raises(HubError, match="restore selected"):
        retain_recovery(
            case["report"],
            case["handoff"],
            case["prepared"],
            lambda path: json.loads(path.read_text()),
        )


def test_run_uses_unmocked_restored_completion_consumer_and_writes_result(
    complete_component, tmp_path, monkeypatch
):
    from pathlib import Path
    import shutil
    from prelude_hub import prime_rl_run as runner, prime_rl_postrun_entrypoint as entry
    from test_prime_rl_component_run import component_bundle

    case = recovered(complete_component)
    root = case["prepared"]
    # Replay the complete synthetic producer at the execution port. Native
    # completion/config/parent/source/update/artifact joins run without mocking.
    retained = {
        path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }
    for name in ("execution", "run"):
        shutil.rmtree(root / name)
    (root / "run-completion.json").unlink()
    runtime_case = component_bundle(tmp_path / "controller")
    profile = runtime_case["profile"]
    profile["site"]["work_root"] = str(tmp_path)
    profile["site"]["storage_root"] = str(tmp_path)
    save(runtime_case["bindings"], profile)
    monkeypatch.setattr(entry, "_check_allocation_time", lambda backend, job: None)
    # Scheduler proof is a separate tested port; this fixture is not real Slurm.
    monkeypatch.setattr(runner.service, "require_execution", lambda *args, **kwargs: None)

    def replay(checked, job):
        for name, raw in retained.items():
            if str(name).startswith(("run/", "execution/")) or name == Path("run-completion.json"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        receipt = json.loads((root / "execution/receipt.json").read_text())
        (root / "execution/receipt.json").unlink()
        terminal = json.loads((root / "execution/terminal.json").read_text())
        (root / "execution/terminal.json").unlink()
        checked.terminal = (receipt["job_id"], terminal)
        receipt.update(
            argv=list(job.argv),
            input_ids=list(job.input_ids),
            cwd=str(job.cwd),
            resources=job.resources,
        )
        return receipt

    monkeypatch.setattr(entry._CheckedBackend, "run", replay)
    result = runner.run_prepared(root, bindings=runtime_case["bindings"], allocation="42")
    assert result["optimizer_updates_observed"] == 5
    assert result["recovery"]["source"] == str(tmp_path / "stopped-source")
    assert result["recovery"]["original_update_horizon"] == 7
    assert json.loads((root / "execution/result.json").read_text()) == result
    assert not (root / "execution/failure.json").exists()
