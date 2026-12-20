"""Synthetic native receipt joins, never tensor/scoring or GPU qualification.

The shapes follow native oellm-eval cdcee0b. Tensor observations, native outputs
and journals are opaque fixtures: native owners test their scientific semantics.
Even simulation=False cases below only exercise the Hub's boolean contract.
"""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys

import pytest

from prelude_hub import prime_rl_postrun as service
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, digest
from test_prime_rl_postrun import case as case_fixture, save


POLICY = "hf-resident-v1"
SCOPE = "checkpoint_backed_resident_weights_after_declared_cast"
UNQUALIFIED = (
    "config_semantics_verified",
    "tokenizer_semantics_verified",
    "numerical_equivalence_verified",
    "runtime_qualified",
)
FIXTURE = "synthetic Hub receipt contract; no resident model or scientific execution"


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False) + "\n"


def pin(text):
    raw = text.encode()
    return {"sha256": bytes_digest(raw), "bytes": len(raw)}


class ObservedEvaluation:
    """Serialize exact fixture bytes and producer pins for the real subprocess."""

    def __init__(self, case, *, simulation=True):
        self.case = case
        self.root = case["options"]["output"] / "evaluation"
        self.prefix = "attempt/job-000/"
        self.request = deepcopy(case["request"])
        self.request.update(runtime_verification=POLICY, simulation=simulation)
        job = self.request["jobs"][0]
        job["task"] = "fixture_task"
        job["samples"][0]["doc_id"] = 0
        self.model = deepcopy(case["candidate"]["model_evidence"])
        model_pin = pin(encoded(self.model))
        self.attempt = {
            "schema_version": 1,
            "request_id": digest(self.request),
            "model_evidence": self.model,
            "model_artifact_sha256": model_pin["sha256"],
            "simulation": simulation,
            "runtime_nonce": "a" * 32,
            "runtime_root": str(self.root / "attempt"),
            "fixture": FIXTURE,
        }
        historical = self.root / "attempt/job-000"
        self.spec = {
            "schema_version": 1,
            "policy": POLICY,
            "request_id": digest(self.request),
            "job_id": digest(job),
            "attempt_nonce": self.attempt["runtime_nonce"],
            "simulation": simulation,
            "model": self.request["model"],
            "model_evidence": self.model,
            "model_args": self.request["model_args"],
            "model_artifact_sha256": model_pin["sha256"],
            "task": job["task"],
            "samples": [0],
            "output_directory": str(historical / "outputs"),
            "cli_argv": ["run", "--model", "oellm-hf-resident-v1"],
            "fixture": FIXTURE,
        }
        state_identity = digest({"fixture": FIXTURE})
        self.documents = {
            "attempt/model-artifact.json": self.model,
            self.prefix + "runtime-spec.json": self.spec,
            self.prefix + "command.json": [
                sys.executable,
                "-m",
                "oellm.posttrain_hf_runtime",
                "--runtime-spec",
                str(historical / "runtime-spec.json"),
                "--",
                *self.spec["cli_argv"],
            ],
            self.prefix + "samples.json": {job["task"]: [0]},
            self.prefix + "stdout.log": "",
            self.prefix + "stderr.log": "",
            self.prefix + "runtime-calls.jsonl": encoded({"fixture": FIXTURE}),
            self.prefix + "outputs/samples_fixture_task.jsonl": encoded({"fixture": FIXTURE}),
            self.prefix + "outputs/results_fixture.json": {"fixture": FIXTURE},
        }
        for phase in ("before", "after"):
            self.documents[self.prefix + f"resident-{phase}.json"] = {
                "schema_version": 1,
                "kind": "hf_resident_state",
                "status": "matched",
                "phase": phase,
                "model_identity": self.model["identity"],
                "resident_state_identity": state_identity,
                "fixture": FIXTURE,
            }
        self.report = {
            "schema_version": 1,
            "kind": "hf_resident_runtime",
            "status": "verified",
            "policy": POLICY,
            "comparison_scope": SCOPE,
            **{
                name: self.spec[name]
                for name in (
                    "request_id",
                    "job_id",
                    "attempt_nonce",
                    "simulation",
                    "model_artifact_sha256",
                    "output_directory",
                    "task",
                )
            },
            "requested_model_path": self.spec["model"],
            "model_identity": self.model["identity"],
            "persistent_state_unchanged": True,
            "before": {"path": "resident-before.json"},
            "after": {"path": "resident-after.json"},
            "scoring": {
                "requests": 1,
                "public_operations": 1,
                "journal": {"path": "runtime-calls.jsonl"},
            },
            "native_files": {
                name.removeprefix(self.prefix + "outputs/"): pin(
                    value if isinstance(value, str) else encoded(value)
                )
                for name, value in self.documents.items()
                if name.startswith(self.prefix + "outputs/")
            },
            **{
                name: False
                for name in (*UNQUALIFIED, "remote_attestation", "response_cache", "logits_cache")
            },
            "fixture": FIXTURE,
        }
        self.process = {
            "exit_code": 0,
            "error": None,
            "benchmark": job["benchmark"],
            "directory": "job-000",
        }
        self.attempt["jobs"] = [self.process]
        self.proof = {
            "benchmark": job["benchmark"],
            "simulation": simulation,
            "model_identity": self.model["identity"],
            "resident_state_identity": state_identity,
            "weights_observed": True,
            "scope": SCOPE,
            "scoring": {
                "requests": 1,
                "public_operations": 1,
                "documents": 1,
                "journal_sha256": pin(self.documents[self.prefix + "runtime-calls.jsonl"])[
                    "sha256"
                ],
            },
        }
        self.candidate = deepcopy(case["candidate"])
        self.candidate.update(
            simulation=simulation,
            runtime_model_verified=not simulation,
            runtime_evidence={
                "policy": POLICY,
                "status": "verified_simulated_fixture" if simulation else "verified",
                "jobs": [self.proof],
                **{name: False for name in UNQUALIFIED},
            },
        )
        self.candidate["evidence"]["native_files"] = {
            "job-000/outputs/samples_fixture_task.jsonl": self.report["native_files"][
                "samples_fixture_task.jsonl"
            ]["sha256"]
        }
        case["options"]["evaluation_job"] = replace(
            case["options"]["evaluation_job"],
            argv=(*case["options"]["evaluation_job"].argv, "--runtime-verification", POLICY),
        )
        self.seal()

    def seal(self):
        """Update byte references only; retain deliberately inconsistent control fields."""
        self.files = {
            name: value if isinstance(value, str) else encoded(value)
            for name, value in self.documents.items()
        }
        self.files["request.json"] = self.files["attempt/request.json"] = encoded(self.request)
        for phase in ("before", "after"):
            self.report[phase].update(pin(self.files[self.prefix + f"resident-{phase}.json"]))
        self.report["scoring"]["journal"].update(
            pin(self.files[self.prefix + "runtime-calls.jsonl"])
        )
        self.process["runtime_spec"] = pin(self.files[self.prefix + "runtime-spec.json"])
        self.report["spec_sha256"] = self.process["runtime_spec"]["sha256"]
        self.files[self.prefix + "runtime-report.json"] = encoded(self.report)
        self.process["runtime_report"] = pin(self.files[self.prefix + "runtime-report.json"])
        self.proof["report"] = deepcopy(self.process["runtime_report"])
        self.files[self.prefix + "process.json"] = encoded(self.process)
        self.files["attempt/attempt.json"] = encoded(self.attempt)
        self.candidate["evidence"].update(
            request_id=digest(self.request), attempt_id=digest(self.attempt)
        )
        self.files["candidate.json"] = encoded(self.candidate)
        self.payload()
        return self

    def payload(self):
        save(
            self.case["eval_payload"],
            {"files": {str(self.root / name): text for name, text in self.files.items()}},
        )

    def materialize(self):
        for name, text in self.files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return self

    def check(self):
        return service.require_evaluation_runtime(
            self.candidate,
            self.request,
            self.root,
            policy=POLICY,
            simulation=self.request["simulation"],
        )


def observed_evaluation(case, *, simulation=True):
    return ObservedEvaluation(case, simulation=simulation)


@pytest.fixture
def case(tmp_path):
    return case_fixture.__wrapped__(tmp_path)


@pytest.fixture
def observed(case):
    return observed_evaluation(case)


def test_actual_subprocess_observed_fixture_retains_bytes_and_no_real_verification(observed):
    result = service.run_postrun(**observed.case["options"])
    assert result["status"] == "complete" and result["simulation"] is True
    assert result["runtime_model_verified"] is False
    assert result["runtime_evidence"] == observed.candidate["runtime_evidence"]
    assert result["evaluation_files"] == service._evaluation_inventory(observed.root)
    assert result["evaluation_files"][observed.prefix + "stdout.log"]["bytes"] == 0
    assert result["release_eligible"] is result["descendant_reuse_allowed"] is False


@pytest.mark.parametrize("simulation", [False, True])
def test_observed_scope_boolean_contract_is_not_execution_qualification(case, simulation):
    fixture = observed_evaluation(case, simulation=simulation).materialize()
    assert fixture.check()["observation"] == fixture.candidate["runtime_evidence"]
    assert fixture.candidate["runtime_model_verified"] is (not simulation)


@pytest.mark.parametrize("verified", [False, None, "absent"])
def test_plain_and_legacy_candidates_produce_false_verification(case, verified):
    payload = json.loads(case["eval_payload"].read_text())
    candidate = payload["files"][str(case["options"]["output"] / "evaluation/candidate.json")]
    if verified == "absent":
        candidate.pop("runtime_model_verified")
    else:
        candidate["runtime_model_verified"] = verified
    save(case["eval_payload"], payload)
    assert service.run_postrun(**case["options"])["runtime_model_verified"] is False


@pytest.mark.parametrize("verified", [True, 0, 1, "false", [], {}])
def test_plain_candidates_cannot_promote_or_mistype_verification(case, verified):
    candidate = deepcopy(case["candidate"])
    candidate["runtime_model_verified"] = verified
    with pytest.raises(HubError, match="Unrequested"):
        service.require_evaluation_runtime(
            candidate, case["request"], Path("unused"), policy=None, simulation=True
        )


def test_plain_candidate_cannot_supply_unrequested_observation(case):
    candidate = deepcopy(case["candidate"])
    candidate["runtime_evidence"] = {}
    with pytest.raises(HubError, match="Unrequested"):
        service.require_evaluation_runtime(
            candidate, case["request"], Path("unused"), policy=None, simulation=True
        )


@pytest.mark.parametrize(
    "suffix",
    [
        ("--runtime-verification",),
        ("--runtime-verification", "unknown"),
        ("--runtime-verification=hf-resident-v1",),
        ("--runtime-verification", POLICY, "--runtime-verification", POLICY),
    ],
)
def test_invalid_executed_policy_is_rejected_before_output(case, suffix):
    case["options"]["evaluation_job"] = replace(
        case["options"]["evaluation_job"], argv=(*case["options"]["evaluation_job"].argv, *suffix)
    )
    with pytest.raises(HubError):
        service.run_postrun(**case["options"])
    assert not case["options"]["output"].exists()


@pytest.mark.parametrize("declared", [None, "unknown"])
def test_retained_request_cannot_omit_or_change_requested_policy(observed, declared):
    observed.request["runtime_verification"] = declared
    observed.seal().materialize()
    with pytest.raises(HubError, match="changed or omitted"):
        observed.check()


@pytest.mark.parametrize(
    "fault",
    [
        "missing_jobs",
        "extra_jobs",
        "duplicate_jobs",
        "attempt_jobs",
        "wrong_request",
        "wrong_job",
        "wrong_nonce",
        "bad_nonce",
        "wrong_model",
        "wrong_artifact_pin",
        "simulation",
        "verified_simulation",
        "scope",
        "qualification",
        "report_qualification",
        "failed_process",
        "process_mismatch",
        "wrong_spec_model",
        "wrong_samples",
        "wrong_command",
        "historical_outputs",
        "wrong_phase",
        "wrong_state",
        "unsafe_phase_path",
        "unsafe_journal_path",
        "wrong_scoring",
        "native_samples",
        "unknown_policy",
        "bad_model_args",
        "malformed_observation",
    ],
)
def test_control_records_must_bind_the_same_native_attempt(observed, fault):
    if fault == "missing_jobs":
        observed.candidate["runtime_evidence"]["jobs"] = []
    elif fault in {"extra_jobs", "duplicate_jobs"}:
        observed.candidate["runtime_evidence"]["jobs"].append(
            {} if fault == "extra_jobs" else deepcopy(observed.proof)
        )
    elif fault == "attempt_jobs":
        observed.attempt["jobs"] = []
    elif fault == "wrong_request":
        observed.attempt["request_id"] = "sha256:" + "0" * 64
    elif fault == "wrong_job":
        observed.spec["job_id"] = observed.report["job_id"] = "sha256:" + "0" * 64
    elif fault == "wrong_nonce":
        observed.spec["attempt_nonce"] = observed.report["attempt_nonce"] = "b" * 32
    elif fault == "bad_nonce":
        observed.attempt["runtime_nonce"] = "not-a-nonce"
    elif fault == "wrong_model":
        observed.proof["model_identity"] = "sha256:" + "0" * 64
    elif fault == "wrong_artifact_pin":
        observed.attempt["model_artifact_sha256"] = "sha256:" + "0" * 64
    elif fault == "simulation":
        observed.report["simulation"] = False
    elif fault == "verified_simulation":
        observed.candidate["runtime_model_verified"] = True
    elif fault == "scope":
        observed.proof["scope"] = "numerical-equivalence"
    elif fault == "qualification":
        observed.candidate["runtime_evidence"]["runtime_qualified"] = True
    elif fault == "report_qualification":
        observed.report["remote_attestation"] = True
    elif fault == "failed_process":
        observed.process["exit_code"] = 1
    elif fault == "process_mismatch":
        observed.process["benchmark"] = "another-task"
    elif fault == "wrong_spec_model":
        observed.spec["model"] = "/different/model"
    elif fault == "wrong_samples":
        observed.documents[observed.prefix + "samples.json"] = {"fixture_task": [1]}
    elif fault == "wrong_command":
        observed.documents[observed.prefix + "command.json"][-1] = "another-model"
    elif fault == "historical_outputs":
        observed.spec["output_directory"] = "/different/outputs"
    elif fault == "wrong_phase":
        observed.documents[observed.prefix + "resident-before.json"]["phase"] = "after"
    elif fault == "wrong_state":
        observed.proof["resident_state_identity"] = "sha256:" + "0" * 64
    elif fault == "unsafe_phase_path":
        observed.report["before"]["path"] = "../../outside.json"
    elif fault == "unsafe_journal_path":
        observed.report["scoring"]["journal"]["path"] = "/outside.jsonl"
    elif fault == "wrong_scoring":
        observed.proof["scoring"]["documents"] = 2
    elif fault == "native_samples":
        observed.candidate["evidence"]["native_files"] = {}
    elif fault == "unknown_policy":
        observed.report["policy"] = "unknown"
    elif fault == "bad_model_args":
        observed.spec["model_args"] = {"dtype": "float16"}
    else:
        observed.candidate["runtime_evidence"] = []
    observed.seal().materialize()
    with pytest.raises(HubError):
        observed.check()


@pytest.mark.parametrize(
    "name",
    [
        "candidate.json",
        "request.json",
        "attempt/request.json",
        "attempt/attempt.json",
        "attempt/model-artifact.json",
        "attempt/job-000/runtime-spec.json",
        "attempt/job-000/runtime-report.json",
        "attempt/job-000/resident-before.json",
        "attempt/job-000/resident-after.json",
        "attempt/job-000/runtime-calls.jsonl",
        "attempt/job-000/process.json",
        "attempt/job-000/command.json",
        "attempt/job-000/samples.json",
        "attempt/job-000/stdout.log",
        "attempt/job-000/stderr.log",
        "attempt/job-000/outputs/samples_fixture_task.jsonl",
        "attempt/job-000/outputs/results_fixture.json",
    ],
)
def test_missing_required_native_files_fail_even_after_successful_process(observed, name):
    del observed.files[name]
    observed.payload()
    error = FileNotFoundError if name in {"candidate.json", "request.json"} else HubError
    with pytest.raises(error):
        service.run_postrun(**observed.case["options"])
    output = observed.case["options"]["output"]
    assert json.loads((output / "evaluation-execution.json").read_text())["exit_code"] == 0
    assert not (output / "result.json").exists()


@pytest.mark.parametrize(
    "name",
    [
        "attempt/job-000/runtime-spec.json",
        "attempt/job-000/runtime-report.json",
        "attempt/job-000/resident-before.json",
        "attempt/job-000/resident-after.json",
        "attempt/job-000/runtime-calls.jsonl",
        "attempt/job-000/outputs/samples_fixture_task.jsonl",
        "attempt/job-000/outputs/results_fixture.json",
    ],
)
def test_changed_pinned_bytes_are_rejected(observed, name):
    observed.materialize()
    path = observed.root / name
    path.write_text(path.read_text() + " ")
    with pytest.raises(HubError):
        observed.check()


def test_unreported_extra_native_output_is_rejected(observed):
    observed.materialize()
    (observed.root / observed.prefix / "outputs/extra.json").write_text("{}")
    with pytest.raises(HubError, match="output membership"):
        observed.check()


@pytest.mark.parametrize("field", ["runtime_spec", "runtime_report"])
def test_worker_control_records_require_explicit_producer_pins(observed, field):
    observed.process[field] = None
    if field == "runtime_report":
        observed.proof["report"] = None
    observed.files[observed.prefix + "process.json"] = encoded(observed.process)
    observed.files["attempt/attempt.json"] = encoded(observed.attempt)
    observed.candidate["evidence"]["attempt_id"] = digest(observed.attempt)
    observed.files["candidate.json"] = encoded(observed.candidate)
    observed.materialize()
    with pytest.raises(HubError):
        observed.check()


@pytest.mark.parametrize("directory", [False, True])
def test_file_and_directory_symlinks_cannot_escape_retained_evidence(observed, tmp_path, directory):
    observed.materialize()
    if directory:
        target = observed.root / "attempt/job-000/outputs"
        outside = tmp_path / "external-outputs"
        target.rename(outside)
        target.symlink_to(outside, target_is_directory=True)
    else:
        target = observed.root / "attempt/job-000/runtime-report.json"
        outside = tmp_path / "external-report.json"
        target.rename(outside)
        target.symlink_to(outside)
    with pytest.raises(HubError, match="symlinks"):
        observed.check()


def test_portable_evidence_uses_retained_relative_files_not_old_runtime_paths(observed, tmp_path):
    observed.materialize()
    original = observed.root
    moved = tmp_path / "portable-evaluation"
    shutil.move(str(original), moved)
    observed.root = moved
    assert not original.exists()
    assert observed.check()["files"] == service._evaluation_inventory(moved)


def test_changes_during_collection_fail_without_publishing(observed, monkeypatch):
    observed.materialize()
    original = service._read_regular
    changed = False

    def mutate(path):
        nonlocal changed
        raw = original(path)
        if Path(path).name == "runtime-report.json" and not changed:
            changed = True
            (observed.root / "attempt/job-000/stdout.log").write_text("changed during collection")
        return raw

    monkeypatch.setattr(service, "_read_regular", mutate)
    with pytest.raises(HubError, match="changed during collection"):
        observed.check()


def test_changes_after_collection_fail_at_final_publication_gate(observed, monkeypatch):
    original = service._evaluation_inventory
    calls = 0

    def mutate(root):
        nonlocal calls
        calls += 1
        if calls == 3:
            (root / "attempt/job-000/stderr.log").write_text("changed before publication")
        return original(root)

    monkeypatch.setattr(service, "_evaluation_inventory", mutate)
    with pytest.raises(HubError, match="before publishing"):
        service.run_postrun(**observed.case["options"])
    assert not (observed.case["options"]["output"] / "result.json").exists()


def test_failed_attempt_is_immutable_and_fresh_retry_reuses_no_training(observed, tmp_path):
    report = observed.prefix + "runtime-report.json"
    original_report = observed.files.pop(report)
    observed.payload()
    with pytest.raises(HubError):
        service.run_postrun(**observed.case["options"])
    old_output = observed.case["options"]["output"]
    retained = {
        str(path.relative_to(old_output)): path.read_bytes()
        for path in old_output.rglob("*")
        if path.is_file()
    }
    with pytest.raises(FileExistsError):
        service.run_postrun(**observed.case["options"])
    new_output = tmp_path / "retry"
    options = dict(observed.case["options"])
    options["output"] = new_output
    for role in ("audit", "evaluation"):
        job = options[role + "_job"]
        argv = tuple(str(value).replace(str(old_output), str(new_output)) for value in job.argv)
        options[role + "_job"] = replace(job, argv=argv)
    audit_payload = json.loads(observed.case["audit_payload"].read_text())
    audit_payload["files"] = {
        name.replace(str(old_output), str(new_output)): value
        for name, value in audit_payload["files"].items()
    }
    save(observed.case["audit_payload"], audit_payload)
    observed.files[report] = original_report
    observed.root = new_output / "evaluation"
    observed.payload()
    training_before = observed.case["options"]["training_receipt_path"].read_bytes()
    assert service.run_postrun(**options)["status"] == "complete"
    assert observed.case["options"]["training_receipt_path"].read_bytes() == training_before
    assert retained == {
        str(path.relative_to(old_output)): path.read_bytes()
        for path in old_output.rglob("*")
        if path.is_file()
    }
