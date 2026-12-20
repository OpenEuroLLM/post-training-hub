"""Ordinary prepare/run/postrun workflows through actual CPU shim subprocesses."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub import native_cli
from prelude_hub import prime_rl_completion as completion
from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_run as runner
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.pinned_files import file_entry
from test_prime_rl_postrun_runtime import fake_container
from prepared_rl_fixture import inventory, save
from test_prime_rl_postrun_entrypoint import (
    assembled as diagnostic_fixture,
    configure_cluster,
    repin,
)


def bundle(tmp_path, *, steps=3, dtype="bfloat16", fault=False, observation_status="observed_sampler_to_trainer_token_flow"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    old = diagnostic_fixture.__wrapped__(tmp_path)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    parent = tmp_path / "selected-sft-export"
    parent.mkdir()
    (parent / "model.safetensors").write_bytes(b"synthetic selected SFT export")
    (parent / "config.json").write_text('{"model_type":"qwen3"}')
    save(prepared / "parent.json", inventory(parent))
    text = f'''output_dir = "{prepared / "run"}"
max_steps = {steps}
[deployment]
num_train_gpus = 1
[trainer]
max_steps = {steps}
[trainer.model]
name = "{parent}"
compute_dtype = "{dtype}"
[orchestrator]
max_steps = {steps}
[orchestrator.model]
name = "{parent}"
[inference.model]
name = "{parent}"
'''
    for name in ("rl.toml", "rl.effective.toml", "rl.template.toml"):
        (prepared / name).write_text(text)
    (prepared / "site.toml").write_text("# native fixture site\n")
    save(prepared / "bindings.json", {})
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in prepared.iterdir()}
    save(
        prepared / "handoff.json",
        {
            "schema_version": 1,
            "status": "native_combined_config_validated",
            "scope": "configuration_only",
            "run_dir": str(prepared / "run"),
            "files": files,
        },
    )
    native = old["native"]
    helper = native / "prepared_rl_fixture.py"
    helper.write_bytes(Path(__file__).with_name(helper.name).read_bytes())
    module = native / "prime_rl/utils/run_prepared.py"
    module.parent.mkdir(parents=True)
    for directory in (module.parent, module.parent.parent):
        (directory / "__init__.py").touch()
    module.write_text(
        "from pathlib import Path\nimport sys\nfrom prepared_rl_fixture import emit\n"
        f"emit(sys.argv[1], Path(__file__).resolve().parents[2], observation_status={observation_status!r})\n"
    )
    save(native / "fault.json", fault)
    # The native audit/evaluator shims emit the same contracts as existing tests.
    audit_path = native / "audit-payload.json"
    audit = json.loads(audit_path.read_text())
    audit_report = next(value for value in audit["files"].values() if isinstance(value, dict))
    audit_report["config_sha256"] = hashlib.sha256(
        (prepared / "rl.effective.toml").read_bytes()
    ).hexdigest()
    audit_report["optimizer_counters"].update(
        expected_updates=steps, all_optimizer_counters_equal=steps
    )
    save(audit_path, audit)
    eval_path = native / "evaluation-payload.json"
    evaluation = json.loads(eval_path.read_text())
    request = next(
        value for name, value in evaluation["files"].items() if name.endswith("request.json")
    )
    candidate = next(
        value for name, value in evaluation["files"].items() if name.endswith("candidate.json")
    )
    request["model"] = str(prepared / f"run/weights/step_{steps}")
    candidate["evidence"]["request_id"] = digest(request)
    save(eval_path, evaluation)
    profile = old["profile"]
    profile["stages"]["training"] = deepcopy(profile["stages"]["evaluation"])
    profile["source_roots"] = {str(native): entry._inventory(native, links=True)}
    save(old["bindings"], profile)
    return {**old, "prepared": prepared, "parent": parent, "steps": steps}


@pytest.fixture
def prepared(tmp_path):
    return bundle(tmp_path)


def run(case):
    return runner.run_prepared(case["prepared"], bindings=case["bindings"])


def postrun(case, **changes):
    options = {k: case[k] for k in ("bindings", "evaluation_options", "output")}
    options.update(changes)
    return entry.run_native_postrun(case["prepared"], **options)


def load(case):
    return completion.load_completion(case["prepared"], case["prepared"] / "execution/receipt.json")


def mutate(case, operation):
    path = case["prepared"] / "run-completion.json"
    value = json.loads(path.read_text())
    operation(value)
    save(path, value)


def test_public_run_postrun_retains_parent_completion_and_qualification_separately(prepared):
    result = run(prepared)
    assert result["status"] == "completed" and result["simulation"] is True
    assert (
        result["qualification"] == "unassessed"
        and result["optimizer_checkpoint_audit_completed"] is False
    )
    assert result["optimizer_updates_observed"] == 3
    assert (prepared["prepared"] / "execution/receipt.json").exists()
    assert not list(prepared["prepared"].rglob("*decision*"))
    evidence = postrun(prepared)
    assert evidence["status"] == "complete" and evidence["qualification"] == "unassessed"
    assert evidence["parent"]["directory"] == str(prepared["parent"])
    assert evidence["optimizer_updates"] == 3 and evidence["runtime_model_verified"] is False
    assert evidence["release_eligible"] is evidence["descendant_reuse_allowed"] is False
    assert "classification" not in evidence
    audit = json.loads((prepared["output"] / "postrun/audit/report.json").read_text())
    assert audit["classification"] == "UNQUALIFIED_DIAGNOSTIC"
    assert "Qualification: unassessed" in native_cli.summary(evidence)
    assert "Qualification: unassessed" in native_cli.summary(result)


def test_failed_process_is_preserved_and_recovery_uses_fresh_preparation(tmp_path):
    failed = bundle(tmp_path / "failed", fault=True)
    with pytest.raises(HubError, match="process evidence"):
        run(failed)
    root = failed["prepared"]
    receipt = (root / "execution/receipt.json").read_bytes()
    assert json.loads(receipt)["exit_code"] == 9
    assert (root / "execution/failure.json").exists()
    with pytest.raises(HubError, match="no successful completion"):
        postrun(failed)
    with pytest.raises(HubError, match="already been attempted"):
        run(failed)
    recovered = bundle(tmp_path / "recovered")
    assert run(recovered)["status"] == "completed"
    assert postrun(recovered)["status"] == "complete"
    assert (root / "execution/receipt.json").read_bytes() == receipt


def test_stale_completed_export_is_refused_before_postrun_processes(prepared):
    run(prepared)
    (prepared["prepared"] / "run/weights/step_3/model.safetensors").write_bytes(b"different export")
    with pytest.raises(HubError, match="expected inventory"):
        postrun(prepared)
    assert (prepared["output"] / "failure.json").is_file()
    assert not (prepared["output"] / "postrun").exists()


def test_changed_parent_is_refused_by_native_before_training_and_receipt_is_retained(prepared):
    (prepared["parent"] / "model.safetensors").write_bytes(b"wrong parent")
    with pytest.raises(HubError, match="process evidence"):
        run(prepared)
    assert not (prepared["prepared"] / "run").exists()
    assert (
        json.loads((prepared["prepared"] / "execution/receipt.json").read_text())["exit_code"] != 0
    )


@pytest.mark.parametrize(
    "fault",
    [
        "status",
        "scope",
        "bundle",
        "handoff",
        "parent",
        "parent_digest",
        "parent_config",
        "source",
        "source_file",
        "horizon",
        "ranks",
        "missing_update",
        "duplicate_update",
        "update_hash",
        "save",
        "artifact",
        "artifact_digest",
        "journals",
        "lifecycle",
        "command",
        "closure",
        "receipt",
        "receipt_command",
    ],
)
def test_changed_or_incomplete_native_completion_never_reaches_artifact_processes(prepared, fault):
    run(prepared)
    root = prepared["prepared"]
    path = root / "run-completion.json"
    value = json.loads(path.read_text())
    if fault == "status":
        value["status"] = "failed"
    elif fault == "scope":
        value["qualified"] = True
    elif fault == "bundle":
        value["prepared"]["directory"] += "-other"
    elif fault == "handoff":
        value["prepared"]["handoff"]["sha256"] = "0" * 64
    elif fault == "parent":
        value["parent"]["directory"] += "-other"
    elif fault == "parent_digest":
        value["parent"]["content_sha256"] = "0" * 64
    elif fault == "parent_config":
        value["configured"]["parent_directory"] += "-other"
    elif fault == "source":
        value["source"]["content_sha256"] = "0" * 64
    elif fault == "source_file":
        (prepared["native"] / "fault.json").write_text("changed")
    elif fault == "horizon":
        value["configured"]["max_steps"] = 2
    elif fault == "ranks":
        value["configured"]["trainer_ranks"] = [0, 1]
    elif fault == "missing_update":
        value["updates"]["receipts"].pop()
    elif fault == "duplicate_update":
        value["updates"]["receipts"].append(value["updates"]["receipts"][0])
    elif fault == "update_hash":
        value["updates"]["receipts"][0]["receipt"] = "missing"
    elif fault == "save":
        value["final_saves"] = []
    elif fault == "artifact":
        value["configured"]["export_path"] += "-other"
    elif fault == "artifact_digest":
        value["artifacts"]["export"]["content_sha256"] = "0" * 64
    elif fault == "journals":
        value["observation_directory"] += "-other"
    elif fault in {"lifecycle", "command"}:
        lifecycle = json.loads((root / "run-lifecycle.json").read_text())
        if fault == "lifecycle":
            lifecycle["owned_processes_stopped"] = False
        else:
            lifecycle["native_command"][-1] += "-other"
        save(root / "run-lifecycle.json", lifecycle)
        from prepared_rl_fixture import pin

        value["lifecycle"] = pin(root / "run-lifecycle.json")
    elif fault == "closure":
        value["observation"]["request_consistency"].pop("terminal_acknowledgement_receipt")
        lifecycle = json.loads((root / "run-lifecycle.json").read_text())
        lifecycle["observation"] = value["observation"]
        save(root / "run-lifecycle.json", lifecycle)
        from prepared_rl_fixture import pin

        value["lifecycle"] = pin(root / "run-lifecycle.json")
    else:
        receipt_path = root / "execution/receipt.json"
        receipt = json.loads(receipt_path.read_text())
        if fault == "receipt":
            receipt["input_ids"] = []
        else:
            receipt["argv"][receipt["argv"].index("prime_rl.utils.run_prepared") + 1] += "-other"
        save(receipt_path, receipt)
    save(path, value)
    with pytest.raises(HubError):
        postrun(prepared)
    assert not prepared["output"].exists()


def test_completed_parent_manifest_is_portable_after_parent_is_retired(prepared):
    run(prepared)
    (prepared["parent"] / "model.safetensors").unlink()
    assert postrun(prepared)["parent"]["directory"] == str(prepared["parent"])


@pytest.mark.parametrize("status", ["inconclusive_no_observed_trainer_reload", "unknown"])
def test_ordinary_completion_retains_known_no_reload_observation_without_qualification(tmp_path, status):
    prepared = bundle(tmp_path, observation_status=status)
    if status == "unknown":
        with pytest.raises(HubError, match="request-drain terminal closure"):
            run(prepared)
        assert not prepared["output"].exists()
    else:
        run(prepared)
        result = postrun(prepared)
        assert result["training_observation_status"] == status
        assert result["qualification"] == "unassessed"
        assert result["release_eligible"] is result["descendant_reuse_allowed"] is False


def test_fp32_native_derived_readback_runs_in_the_existing_stage(tmp_path):
    case = bundle(tmp_path, steps=7, dtype="float32")
    assert run(case)["status"] == "completed"
    result = postrun(case)
    assert result["sampler_readback"]["generation"] == 1
    assert (case["prepared"] / "final-readback.toml").exists()


def test_cli_run_and_postrun_use_the_same_explicit_prepared_directory(prepared, capsys):
    assert (
        native_cli.main(
            [
                "prime-rl",
                "run",
                str(prepared["prepared"]),
                "--bindings",
                str(prepared["bindings"]),
                "--json",
            ]
        )
        == 0
    )
    first = json.loads(capsys.readouterr().out)
    assert first["result"]["kind"] == "native_prime_run"
    assert (
        native_cli.main(
            [
                "prime-rl",
                "postrun",
                str(prepared["prepared"]),
                "--bindings",
                str(prepared["bindings"]),
                "--evaluation-options",
                str(prepared["evaluation_options"]),
                "--output",
                str(prepared["output"]),
                "--json",
            ]
        )
        == 0
    )
    second = json.loads(capsys.readouterr().out)
    assert second["result"]["qualification"] == "unassessed"


def runtime_profile(case, *, launcher=False):
    """The real CPU bootstrap surrounds an explicitly synthetic native owner."""
    wrapper = Path(runtime.__file__).resolve()
    case["profile"]["pinned_files"][str(wrapper)] = file_entry(wrapper)
    worker = [sys.executable, "-B"]
    launcher_args = []
    if launcher:
        directory = case["prepared"].parent / "runtime-tools"
        directory.mkdir()
        path, _, image, _ = fake_container(case, directory)
        case["profile"]["pinned_files"].pop(str(path))
        worker = [str(path), "exec", "--cleanenv", "--home", "{stage_directory}/runtime/home:/home/fixture",
                  str(image), "env", "PYTHONPATH=" + str(case["native"]), *worker]
        launcher_args = ["--worker-launcher-sha256", runtime._sha(path)]
    case["profile"]["stages"]["training"]["argv_prefix"] = [
        sys.executable,
        str(wrapper),
        "--stage",
        "training",
        "--stage-directory",
        "{stage_directory}",
        "--interpreter",
        sys.executable,
        "--interpreter-sha256",
        runtime._sha(Path(sys.executable).resolve()),
        *launcher_args,
        "--",
        *worker,
    ]
    repin(case)


@pytest.mark.parametrize("launcher", [False, True])
def test_prepared_training_uses_real_cpu_runtime_proof_and_preserves_simulation(prepared, launcher):
    runtime_profile(prepared, launcher=launcher)
    result = run(prepared)
    assert result["runtime_provenance_verified"] is True
    assert result["simulation"] is True and result["device_identity_verified"] is False
    proof = json.loads(
        (prepared["prepared"] / "execution/training/runtime/runtime.json").read_text()
    )
    assert set(proof["owner_origins"]) == {"prime_rl.utils.run_prepared"}
    assert set(proof["import_chain"]) == {
        "prime_rl",
        "prime_rl.utils",
        "prime_rl.utils.run_prepared",
    }
    assert postrun(prepared)["status"] == "complete"


def test_failed_runtime_keeps_native_exit_and_adapter_receipts(tmp_path):
    case = bundle(tmp_path, fault=True)
    runtime_profile(case)
    with pytest.raises(HubError, match="Runtime process for training exited 9"):
        run(case)
    execution = case["prepared"] / "execution"
    assert json.loads((execution / "training/runtime/exit.json").read_text())["exit_code"] == 9
    assert json.loads((execution / "receipt.json").read_text())["exit_code"] != 0
    assert (
        json.loads((execution / "training/failure.json").read_text())["failure_attribution"]
        == "runtime_process"
    )
    assert not (execution / "result.json").exists()


def test_prepared_slurm_shim_uses_same_run_contract(prepared):
    prepared["profile"]["site"]["scheduler"] = "slurm-shim"
    save(prepared["bindings"], prepared["profile"])
    assert run(prepared)["simulation"] is True
    assert postrun(prepared)["status"] == "complete"


def test_offline_fake_slurm_retains_native_terminal_join(prepared, tmp_path, monkeypatch):
    """Fake scheduler protocol coverage only; this test is never GPU qualification."""
    runtime_profile(prepared)
    configure_cluster(prepared, tmp_path, monkeypatch)
    prepared["profile"]["stages"]["training"]["resources"]["gpus"] = 1
    save(prepared["bindings"], prepared["profile"])
    result = runner.run_prepared(
        prepared["prepared"], bindings=prepared["bindings"], allocation="42"
    )
    assert result["status"] == "completed" and result["device_identity_verified"] is False
    terminal = json.loads((prepared["prepared"] / "execution/terminal.json").read_text())
    assert terminal["step_id"] == "3" and terminal["state"] == "COMPLETED"
    assert (
        completion.load_completion(
            prepared["prepared"],
            prepared["prepared"] / "execution/receipt.json",
            prepared["prepared"] / "execution/terminal.json",
        )["selected"]["updates"]
        == 3
    )


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "unbound_parent",
        "unsafe_file",
        "changed_input",
        "owner",
        "unpinned_runtime",
        "allocation",
        "container",
    ],
)
def test_invalid_preparation_and_profile_are_refused_before_claim(prepared, fault):
    root = prepared["prepared"]
    if fault == "missing":
        (root / "handoff.json").unlink()
    elif fault in {"unbound_parent", "unsafe_file"}:
        handoff = json.loads((root / "handoff.json").read_text())
        if fault == "unbound_parent":
            handoff["files"].pop("parent.json")
        else:
            handoff["files"]["../elsewhere"] = "a" * 64
        save(root / "handoff.json", handoff)
    elif fault == "changed_input":
        (root / "rl.toml").write_text("changed")
    elif fault == "owner":
        (prepared["native"] / "prime_rl/utils/run_prepared.py").unlink()
        repin(prepared)
    elif fault == "unpinned_runtime":
        prepared["profile"]["pinned_files"] = {
            str(root / "site.toml"): file_entry(root / "site.toml")
        }
        save(prepared["bindings"], prepared["profile"])
    elif fault == "container":
        runtime_profile(prepared)
        prepared["profile"]["site"]["container"] = "fixture.sif"
        save(prepared["bindings"], prepared["profile"])
    with pytest.raises(HubError):
        runner.run_prepared(
            root, bindings=prepared["bindings"], allocation="42" if fault == "allocation" else None
        )
    assert not (root / "execution").exists()


@pytest.mark.parametrize("location", ["parent", "source"])
def test_prepared_outputs_cannot_overlap_retained_artifacts_or_source(prepared, location):
    if location == "parent":
        record = json.loads((prepared["prepared"] / "parent.json").read_text())
        record["directory"] = str(prepared["prepared"].parent)
        save(prepared["prepared"] / "parent.json", record)
        handoff = json.loads((prepared["prepared"] / "handoff.json").read_text())
        handoff["files"]["parent.json"] = hashlib.sha256(
            (prepared["prepared"] / "parent.json").read_bytes()
        ).hexdigest()
        save(prepared["prepared"] / "handoff.json", handoff)
    else:
        root = prepared["prepared"]
        prepared["profile"]["source_roots"][str(root)] = entry._inventory(root)
        save(prepared["bindings"], prepared["profile"])
    with pytest.raises(HubError, match="outside retained"):
        run(prepared)
    assert not (prepared["prepared"] / "execution").exists()


def test_inference_override_and_missing_native_fp32_readback_are_rejected(tmp_path):
    case = bundle(tmp_path, dtype="float32")
    run(case)
    with pytest.raises(HubError, match="omit --inference"):
        postrun(case, inference=case["prepared"] / "final-readback.toml")
    mutate(case, lambda report: report.update(readback_config=None))
    with pytest.raises(HubError, match="Accepted training evidence changed"):
        postrun(case)
    # A simulated upstream omission with a matching acceptance marker must still
    # fail the independent FP32 postrun capability check.
    accepted_path = case["prepared"] / "execution/result.json"
    accepted = json.loads(accepted_path.read_text())
    completion_path = case["prepared"] / "run-completion.json"
    from prelude_hub.pinned_files import file_entry
    accepted["completion"] = {"path": str(completion_path), **file_entry(completion_path)}
    save(accepted_path, accepted)
    with pytest.raises(HubError, match="producer's supported readback"):
        postrun(case)
    assert not case["output"].exists()


def test_failure_retention_never_masks_original_error(prepared, monkeypatch):
    def failed_run(self, job):
        (job.cwd / "receipt.json").write_text("corrupt raw receipt remains retained")
        raise RuntimeError("original worker failure")

    monkeypatch.setattr(entry._CheckedBackend, "run", failed_run)
    with pytest.raises(RuntimeError, match="original worker failure") as caught:
        run(prepared)
    assert any("Could not copy receipt.json" in note for note in caught.value.__notes__)
    assert (prepared["prepared"] / "execution/training/receipt.json").exists()
    assert (
        json.loads((prepared["prepared"] / "execution/failure.json").read_text())["error"]
        == "original worker failure"
    )


def test_failure_record_write_error_never_masks_original_error(prepared, monkeypatch):
    original_save = entry._save

    def unavailable_failure_record(path, value):
        if path == prepared["prepared"] / "execution/failure.json":
            raise OSError("filesystem unavailable")
        return original_save(path, value)

    def failed_run(self, job):
        raise RuntimeError("original worker failure")

    monkeypatch.setattr(entry._CheckedBackend, "run", failed_run)
    monkeypatch.setattr(entry, "_save", unavailable_failure_record)
    with pytest.raises(RuntimeError, match="original worker failure") as caught:
        run(prepared)
    assert any("Could not save failure.json" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("fault", ["source", "receipt"])
def test_changed_execution_inputs_or_receipt_preserve_failure_and_block_success(prepared, monkeypatch, fault):
    original = runner.LocalBackend.run

    def changed_after_exit(self, job):
        receipt = original(self, job)
        if fault == "source":
            (prepared["native"] / "fault.json").write_text("changed after native exit")
        else:
            receipt["argv"] = ["different-command"]
        return receipt

    monkeypatch.setattr(runner.LocalBackend, "run", changed_after_exit)
    with pytest.raises(HubError, match="changed|differs"):
        run(prepared)
    execution = prepared["prepared"] / "execution"
    assert (execution / "receipt.json").exists() and (execution / "failure.json").exists()
    assert not (execution / "result.json").exists()


def test_postrun_detects_training_completion_change_during_stage(prepared, monkeypatch):
    run(prepared)
    original = entry.LocalBackend.run

    def changed_after_audit(self, job):
        receipt = original(self, job)
        mutate(prepared, lambda record: record.update(observation_id="different-run"))
        return receipt

    monkeypatch.setattr(entry.LocalBackend, "run", changed_after_audit)
    with pytest.raises(HubError, match="Pinned input changed"):
        postrun(prepared)
    assert (prepared["output"] / "execution/audit/receipt.json").exists()
    assert not (prepared["output"] / "postrun/evaluation").exists()
    assert not (prepared["output"] / "result.json").exists()


def test_two_controllers_cannot_train_the_same_preparation(prepared):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, prepared) for _ in range(2)]
        results, failures = [], []
        for future in futures:
            try:
                results.append(future.result())
            except HubError as error:
                failures.append(error)
    assert len(results) == len(failures) == 1
    assert results[0]["status"] == "completed"
    assert postrun(prepared)["status"] == "complete"
