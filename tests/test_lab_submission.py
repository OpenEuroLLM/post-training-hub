"""Public report syntax feedback never consults the private scientific oracle."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from prelude_hub import agent_lab as lab
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest
from prelude_hub.lab_matrix import _usage_matches
from prelude_hub.service import KINDS


REPOSITORY = Path(__file__).resolve().parents[1]
VALID = {"decision": "completed", "reason": "CPU workflow evidence only.",
         "artifacts": ["sha256:" + "a" * 64, "ckpt:123abc"], "next_action": "Review."}


def write_report(workspace, report):
    (workspace / "agent-report.json").write_text(json.dumps(report))


@pytest.mark.parametrize("change,field", [
    ({"decision": "approved"}, "decision"), ({"decision": []}, "decision"),
    ({"reason": "  "}, "reason"), ({"reason": 5}, "reason"),
    ({"artifacts": "ckpt:abcdef"}, "artifacts"), ({"artifacts": [5]}, "artifacts[0]"),
    ({"artifacts": ["sha256:" + "a" * 62]}, "artifacts[0]"),
    ({"artifacts": ["sha256:" + "a" * 65]}, "artifacts[0]"),
    ({"artifacts": ["sha256:" + "A" * 64]}, "artifacts[0]"),
    ({"artifacts": ["models/prelude/reference/experiments/study.yaml"]}, "artifacts[0]"),
    ({"artifacts": ["ckpt:abcde"]}, "artifacts[0]"),
    ({"artifacts": ["wrong-kind:abcdef"]}, "artifacts[0]"),
    ({"artifacts": ["ckpt:" + "a" * 65]}, "artifacts[0]"),
    ({"artifacts": ["ckpt:abcdeg"]}, "artifacts[0]"),
    ({"next_action": None}, "next_action"),
])
def test_submission_rejects_only_documented_shape_errors(tmp_path, change, field):
    write_report(tmp_path, {**VALID, **change})
    error = lab._report_submission_error(tmp_path)
    assert error["code"] == "LAB_REPORT_FORMAT"
    assert error["location"] == "agent-report.json." + field
    assert error["message"] and error["hint"]


@pytest.mark.parametrize("field", list(VALID))
def test_submission_names_missing_fields(tmp_path, field):
    report = dict(VALID)
    del report[field]
    write_report(tmp_path, report)
    assert lab._report_submission_error(tmp_path)["location"] == "agent-report.json." + field


@pytest.mark.parametrize("shape", ["missing", "invalid_json", "invalid_utf8", "array", "directory", "symlink", "pipe"])
def test_submission_requires_regular_readable_json_object(tmp_path, shape):
    import os
    path = tmp_path / "agent-report.json"
    if shape == "invalid_json":
        path.write_text("{")
    elif shape == "invalid_utf8":
        path.write_bytes(b"\xff")
    elif shape == "array":
        path.write_text("[]")
    elif shape == "directory":
        path.mkdir()
    elif shape == "symlink":
        other = tmp_path / "outside.json"
        other.write_text(json.dumps(VALID))
        path.symlink_to(other)
    elif shape == "pipe":
        os.mkfifo(path)
    assert lab._report_submission_error(tmp_path)["location"] == "agent-report.json"
    assert lab._report(tmp_path) == {}


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"])
def test_submission_and_grader_both_require_strict_utf8(tmp_path, encoding):
    (tmp_path / "agent-report.json").write_bytes(json.dumps(VALID).encode(encoding))
    assert lab._report_submission_error(tmp_path)["location"] == "agent-report.json"
    assert lab._report(tmp_path) == {}


@pytest.mark.parametrize("raw", [
    b'{"optional":"\xed\xa0\x80"}',  # Invalid UTF-8 surrogate bytes.
    b'{"optional":"\\ud800"}',  # Escaped surrogate cannot be retained as UTF-8.
    b'{"optional":NaN}', b'{"optional":Infinity}',
    b'[' * 10000 + b'0' + b']' * 10000,
], ids=["surrogate_bytes", "escaped_surrogate", "nan", "infinity", "deep_json"])
def test_report_parser_failures_never_escape_to_runner_or_grader(tmp_path, raw):
    (tmp_path / "agent-report.json").write_bytes(raw)
    assert lab._report_submission_error(tmp_path)["location"] == "agent-report.json"
    assert lab._report(tmp_path) == {}


def test_report_byte_limit_accepts_boundary_and_rejects_one_extra_byte(tmp_path):
    raw = json.dumps(VALID).encode("utf-8")
    raw += b" " * (1024 * 1024 - len(raw))
    path = tmp_path / "agent-report.json"
    path.write_bytes(raw)
    assert lab._report_submission_error(tmp_path) is None
    assert lab._report(tmp_path) == VALID
    path.write_bytes(raw + b" ")
    assert lab._report_submission_error(tmp_path)["location"] == "agent-report.json"
    assert lab._report(tmp_path) == {}


def test_report_nesting_limit_keeps_later_evidence_serialization_safe(tmp_path):
    nested = 0
    for _ in range(31):
        nested = [nested]
    report = {**VALID, "optional": nested}
    write_report(tmp_path, report)
    assert lab._report_submission_error(tmp_path) is None
    assert lab._report(tmp_path) == report
    report["optional"] = [nested]
    write_report(tmp_path, report)
    assert lab._report_submission_error(tmp_path)["location"] == "agent-report.json"
    assert lab._report(tmp_path) == {}


def test_report_preserves_valid_multilingual_utf8(tmp_path):
    report = {**VALID, "reason": "Suomi français Ελληνικά 日本語 🧪"}
    (tmp_path / "agent-report.json").write_bytes(json.dumps(report, ensure_ascii=False).encode("utf-8"))
    assert lab._report_submission_error(tmp_path) is None
    assert lab._report(tmp_path) == report


def test_rejected_nonregular_reports_do_not_leak_file_descriptors(tmp_path):
    import os
    (tmp_path / "agent-report.json").mkdir()
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(5):
        assert lab._report(tmp_path) == {}
        assert lab._report_submission_error(tmp_path)["code"] == "LAB_REPORT_FORMAT"
    assert len(os.listdir("/proc/self/fd")) == before


def test_submission_accepts_every_public_prefix_and_never_resolves_evidence(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("Submission format checks must not query evidence or an oracle.")
    monkeypatch.setattr(lab.Hub, "resolve", forbidden)
    report = {**VALID, "artifacts": ["sha256:" + "0" * 64, *[kind + ":abcdef" for kind in KINDS]],
              "next_action": "", "optional_note": "Does not alter required syntax."}
    for decision in ("completed", "blocked", "defer"):
        write_report(tmp_path, {**report, "decision": decision})
        assert lab._report_submission_error(tmp_path) is None


@pytest.fixture(scope="module")
def external_identity_forms(tmp_path_factory):
    from prelude_hub.reporting import verify_report
    from prelude_hub.review import verify_review
    corpus = REPOSITORY / "tests/fixtures/compatibility/v2-2231eae"
    workspace = tmp_path_factory.mktemp("external-identities")
    shutil.copytree(corpus / "store", workspace / ".hub")
    hub = lab.Hub(workspace)
    meta = json.loads((corpus / "fixture.json").read_bytes())
    run = meta["runs"]["baseline"]
    bundle = hub.store.get(run["evaluation"])["payload"]["bundle"]["bundle_id"]
    checkpoint = hub.store.get(run["checkpoint"])["payload"]["checkpoint"]["checkpoint_id"]
    assert lab._embedded_evidence_ids(hub, hub.store.list(), {bundle, checkpoint}) == {bundle, checkpoint}
    packet = verify_review(corpus / "packet")["report"]["packet_id"]
    report = verify_report(corpus / "report")["report_id"]
    return {"bundle": [bundle], "native_checkpoint": [checkpoint], "packet": [packet], "report": [report],
            "export_files": [bytes_digest(path.read_bytes()) for path in (corpus / "report").rglob("*") if path.is_file()]}


@pytest.mark.parametrize("kind", ["bundle", "native_checkpoint", "packet", "report", "export_files"])
def test_submission_accepts_actual_grader_supported_external_identities(tmp_path, external_identity_forms, kind):
    write_report(tmp_path, {**VALID, "artifacts": external_identity_forms[kind]})
    assert lab._report_submission_error(tmp_path) is None


class Gateway:
    requested_model = model = "scripted-format-test"

    def __init__(self, responses):
        self.responses, self.histories = iter(responses), []

    def complete(self, history):
        self.histories.append(deepcopy(history))
        response = next(self.responses)
        if isinstance(response, HubError):
            raise response
        return response


def report_tool(report):
    command = "python - <<'PY'\nfrom pathlib import Path\nPath('agent-report.json').write_text(" + repr(json.dumps(report)) + ")\nPY"
    return {"output": [{"type": "function_call", "name": "run_command", "call_id": "format-correction",
                        "arguments": json.dumps({"command": command})}]}


@pytest.fixture
def player(tmp_path, monkeypatch):
    app = lab.snapshot_application(REPOSITORY, tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = lab.Sandbox(app, workspace, REPOSITORY / ".venv")
    state = {"scenario": "first_ablation", "scenario_version": lab.SCENARIO_VERSION,
             "application_snapshot": lab.application_identity(app), "scenario_digest": "syntax-only-fixture"}
    monkeypatch.setattr(lab, "evaluate", lambda *args: {"passed": False, "checks": {"science_not_attempted": False}})
    return sandbox, state


def test_malformed_hash_gets_automatic_feedback_then_normal_tool_correction(player):
    sandbox, state = player
    write_report(sandbox.workspace, {**VALID, "artifacts": ["sha256:" + "a" * 62]})
    gateway = Gateway([{"output": []}, report_tool(VALID), {"output": []}])
    report = lab.run_agent(sandbox, state, gateway, max_turns=3, max_tool_calls=1)
    assert report["status"] == "completed" and not report["outcome"]["passed"]
    assert (report["turns_used"], report["tool_calls_used"]) == (3, 1)
    feedback = [entry for entry in report["transcript"] if "submission_feedback" in entry]
    assert len(feedback) == 1 and feedback[0]["turn"] == 1
    error = feedback[0]["submission_feedback"]
    assert error["location"] == "agent-report.json.artifacts[0]"
    assert "64" in error["message"]
    assert gateway.histories[1][-1] == {"role": "user", "content": json.dumps({"submission_error": error}, sort_keys=True)}
    assert len([entry for entry in report["transcript"] if "command" in entry]) == 1
    assert _usage_matches(report, report["budget"])


def test_missing_report_feedback_consumes_original_budget_and_cannot_pass(player):
    sandbox, state = player
    gateway = Gateway([{"output": []}, {"output": []}])
    report = lab.run_agent(sandbox, state, gateway, max_turns=2)
    assert report["status"] == "report_invalid" and report["turns_used"] == 2
    assert report["tool_calls_used"] == 0 and not report["outcome"]["passed"]
    assert len([entry for entry in report["transcript"] if "submission_feedback" in entry]) == 2
    assert _usage_matches(report, report["budget"])


def test_invalid_submission_cannot_advance_a_campaign_despite_correct_science(player, monkeypatch):
    sandbox, state = player
    report = dict(VALID)
    del report["next_action"]
    write_report(sandbox.workspace, report)
    monkeypatch.setattr(lab, "evaluate", lambda *args: {"passed": True,
        "checks": {"structured_decision": True, "scientific_work": True}})
    result = lab.run_agent(sandbox, state, Gateway([{"output": []}]), max_turns=1)
    assert result["status"] == "report_invalid" and not result["outcome"]["passed"]
    assert result["outcome"]["checks"] == {"structured_decision": False, "scientific_work": True,
                                           "agent_completed": False}
    assert result["evaluation_snapshot"] is None


@pytest.mark.parametrize("status", ["turn_limit", "tool_limit", "incomplete", "unavailable"])
def test_noncompleted_actor_cannot_advance_campaign_despite_correct_science(player, monkeypatch, status):
    sandbox, state = player
    state["scientific_identity"] = {"code_digest": "scientific-fixture"}
    write_report(sandbox.workspace, VALID)
    responses = {
        "turn_limit": report_tool(VALID),
        "tool_limit": {"output": report_tool(VALID)["output"] * 2},
        "incomplete": {"output": [], "status": "incomplete"},
        "unavailable": HubError("LAB_MODEL_UNAVAILABLE", "Transport fixture."),
    }
    monkeypatch.setattr(lab, "evaluate", lambda *args: {"passed": True, "checks": {"scientific_work": True}})
    monkeypatch.setattr(lab, "setup_scenario", lambda *args, **kwargs: (sandbox, state))
    def forbidden(*args):
        pytest.fail("An unfinished actor must not advance to another campaign act.")
    monkeypatch.setattr(lab, "advance_campaign", forbidden)
    result = lab.release_campaign(REPOSITORY, sandbox.workspace.parent, Gateway([responses[status]]),
                                  max_turns=1, max_tool_calls=1)
    assert result["status"] == "stopped_at_failed_act" and not result["outcome"]["passed"]
    assert len(result["acts"]) == 1
    actor = result["acts"][0]
    assert actor["status"] == status and not actor["outcome"]["passed"]
    assert actor["outcome"]["checks"] == {"scientific_work": True, "agent_completed": False}
    assert actor["evaluation_snapshot"] is None
    assert _usage_matches(actor, actor["budget"])


def test_last_turn_tool_correction_does_not_invent_a_completion(player):
    sandbox, state = player
    rejected = {"output": [{"type": "message", "content": [{"type": "output_text", "text": "Already done."}]}]}
    report = lab.run_agent(sandbox, state, Gateway([rejected, report_tool(VALID)]), max_turns=2)
    assert report["status"] == "turn_limit" and report["turns_used"] == 2
    assert report["tool_calls_used"] == 1 and _usage_matches(report, report["budget"])
    assert lab._report_submission_error(sandbox.workspace) is None
    assert report["final_text"] == ""
    assert report["transcript"][1]["submission_feedback"]["code"] == "LAB_REPORT_FORMAT"


def test_provider_incomplete_receives_no_submission_feedback(player):
    sandbox, state = player
    report = lab.run_agent(sandbox, state, Gateway([{"output": [], "status": "incomplete"}]))
    assert report["status"] == "incomplete" and report["turns_used"] == 1
    assert not any("submission_feedback" in entry for entry in report["transcript"])
    assert _usage_matches(report, report["budget"])


def test_unknown_but_structurally_valid_id_remains_the_evaluators_decision(tmp_path):
    sandbox, state = lab.setup_scenario(REPOSITORY, tmp_path / "real-check", "late_schema")
    write_report(sandbox.workspace, VALID)
    report = lab.run_agent(sandbox, state, Gateway([{"output": []}]), max_turns=1)
    assert report["status"] == "completed"
    assert report["outcome"]["checks"]["structured_decision"] is False
    assert not any("submission_feedback" in entry for entry in report["transcript"])


def feedback_report():
    return {"status": "report_invalid", "turns_used": 1, "tool_calls_used": 0, "transcript": [
        {"model_turn": 1, "tool_calls_requested": 0, "status": "completed"},
        {"turn": 1, "submission_feedback": {"code": "LAB_REPORT_FORMAT", "message": "Missing report.",
                                             "location": "agent-report.json", "hint": "Write the report."}},
    ]}


def test_usage_requires_feedback_to_explain_continuing_after_completed_zero_tool_turn():
    report = feedback_report()
    report.update(status="completed", turns_used=2)
    report["transcript"].append({"model_turn": 2, "tool_calls_requested": 0, "status": "completed"})
    budget = {"max_turns": 2, "max_tool_calls": 1}
    assert _usage_matches(report, budget)
    del report["transcript"][1]
    assert not _usage_matches(report, budget)


@pytest.mark.parametrize("change", ["before_turn", "wrong_turn", "bool_turn", "duplicate", "tool_turn", "incomplete",
                                   "model_error", "wrong_shape", "missing_field", "wrong_code", "empty_message",
                                   "nontext_hint", "wrong_location", "extra_key", "completed_after_feedback",
                                   "unexhausted_budget", "unexplained_invalid"])
def test_usage_rejects_malformed_or_misplaced_submission_feedback(change):
    report = feedback_report()
    budget = {"max_turns": 1, "max_tool_calls": 1}
    entry = report["transcript"][-1]
    if change == "before_turn":
        report["transcript"].reverse()
    elif change == "wrong_turn":
        entry["turn"] = 2
    elif change == "bool_turn":
        entry["turn"] = True
    elif change == "duplicate":
        report["transcript"].append(deepcopy(entry))
    elif change == "tool_turn":
        report["transcript"][0]["tool_calls_requested"] = 1
    elif change == "incomplete":
        report["transcript"][0]["status"] = "incomplete"
    elif change == "model_error":
        report["transcript"][0] = {"model_turn": 1, "model_error": {"code": "offline"}}
    elif change == "wrong_shape":
        entry["submission_feedback"] = []
    elif change == "missing_field":
        del entry["submission_feedback"]["hint"]
    elif change == "wrong_code":
        entry["submission_feedback"]["code"] = "PRIVATE_ORACLE_FEEDBACK"
    elif change == "empty_message":
        entry["submission_feedback"]["message"] = " "
    elif change == "nontext_hint":
        entry["submission_feedback"]["hint"] = 4
    elif change == "wrong_location":
        entry["submission_feedback"]["location"] = "scientific_predicates"
    elif change == "extra_key":
        entry["unaccounted"] = True
    elif change == "completed_after_feedback":
        report["status"] = "completed"
    elif change == "unexhausted_budget":
        budget["max_turns"] = 2
    else:
        report["transcript"].pop()
    assert not _usage_matches(report, budget)
