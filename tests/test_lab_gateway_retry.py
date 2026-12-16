"""Transient inference faults consume the budget without repeating tool work."""
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.error

import pytest

from prelude_hub import agent_lab as lab
from prelude_hub.errors import HubError
from prelude_hub.lab_matrix import _usage_matches


REPOSITORY = Path(__file__).resolve().parents[1]
PRIVATE = "credential-and-provider-body-canary"


def http_failure(status):
    return urllib.error.HTTPError(
        "https://provider.invalid/" + PRIVATE, status, PRIVATE,
        {"Authorization": PRIVATE}, io.BytesIO(PRIVATE.encode()),
    )


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 400, 401, 403, 404, 422, 501])
def test_http_status_is_safe_and_only_known_transients_are_retryable(monkeypatch, status):
    monkeypatch.setenv("AMD_API_KEY", PRIVATE)
    def fail(*args, **kwargs):
        raise http_failure(status)
    monkeypatch.setattr(lab.urllib.request, "urlopen", fail)
    with pytest.raises(HubError) as caught:
        lab.ModelGateway("gpt-6-luna")._call("/responses", {"model": "gpt-6-luna"})
    error = caught.value
    expected = "LAB_MODEL_TRANSIENT" if status in {429, 500, 502, 503, 504} else "LAB_MODEL_UNAVAILABLE"
    assert error.code == expected
    assert f"HTTP {status}" in error.message
    assert PRIVATE not in json.dumps(error.as_dict())


@pytest.mark.parametrize("failure,transient", [
    (TimeoutError(PRIVATE), True),
    (ConnectionResetError(PRIVATE), True),
    (urllib.error.URLError(ConnectionRefusedError(PRIVATE)), True),
    (urllib.error.URLError(TimeoutError(PRIVATE)), True),
    (urllib.error.URLError(PRIVATE), False),
    (OSError(PRIVATE), False),
    (ValueError(PRIVATE), False),
])
def test_transport_classification_never_records_exception_details(monkeypatch, failure, transient):
    monkeypatch.setenv("AMD_API_KEY", PRIVATE)
    def fail(*args, **kwargs):
        raise failure
    monkeypatch.setattr(lab.urllib.request, "urlopen", fail)
    with pytest.raises(HubError) as caught:
        lab.ModelGateway("gpt-6-luna")._call("/models")
    assert caught.value.code == ("LAB_MODEL_TRANSIENT" if transient else "LAB_MODEL_UNAVAILABLE")
    assert PRIVATE not in json.dumps(caught.value.as_dict())


@pytest.fixture
def player(tmp_path, monkeypatch):
    app = lab.snapshot_application(REPOSITORY, tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "agent-report.json").write_text(json.dumps({"decision": "completed", "reason": "Transport fixture only.",
                                                           "artifacts": [], "next_action": ""}))
    sandbox = lab.Sandbox(app, workspace, REPOSITORY / ".venv")
    state = {"scenario": "first_ablation", "scenario_version": lab.SCENARIO_VERSION,
             "application_snapshot": lab.application_identity(app), "scenario_digest": "test-loop-only"}
    # This fixture tests inference/tool delivery, not a scientific task's acceptance.
    monkeypatch.setattr(lab, "evaluate", lambda *args: {"passed": False, "checks": {"task_not_attempted": False}})
    return sandbox, state


def install_responses(monkeypatch, responses):
    monkeypatch.setenv("AMD_API_KEY", PRIVATE)
    pending, payloads = iter(responses), []
    def request(req, timeout):
        if req.full_url.endswith("/models"):
            return io.BytesIO(b'{"data":[{"id":"GPT-6-Luna"}]}')
        payloads.append(json.loads(req.data))
        response = next(pending)
        if isinstance(response, BaseException):
            raise response
        return io.BytesIO(json.dumps(response).encode())
    monkeypatch.setattr(lab.urllib.request, "urlopen", request)
    return payloads


def tool_response():
    return {"output": [{"type": "function_call", "name": "run_command", "call_id": "append-once",
                        "arguments": json.dumps({"command": "printf done >> command-executions.txt"})}]}


def test_transient_failures_keep_history_and_never_repeat_completed_tools(player, monkeypatch):
    sandbox, state = player
    payloads = install_responses(monkeypatch, [tool_response(), http_failure(503), http_failure(429),
                                              {"output": [], "status": "completed"}])
    sleeps = []
    monkeypatch.setattr(lab, "time", SimpleNamespace(sleep=sleeps.append), raising=False)
    report = lab.run_agent(sandbox, state, lab.ModelGateway("gpt-6-luna"), max_turns=4)
    assert report["status"] == "completed"
    assert (report["turns_used"], report["tool_calls_used"]) == (4, 1)
    assert sleeps == [1, 2]
    assert (sandbox.workspace / "command-executions.txt").read_text() == "done"
    assert payloads[1] == payloads[2] == payloads[3]
    assert payloads[1]["input"][-1]["type"] == "function_call_output"
    assert report["provider_model"] == "GPT-6-Luna"
    assert _usage_matches(report, report["budget"])
    errors = [entry for entry in report["transcript"] if "model_error" in entry]
    assert [entry["model_turn"] for entry in errors] == [2, 3]
    assert all(entry["model_error"]["code"] == "LAB_MODEL_TRANSIENT" for entry in errors)
    assert PRIVATE not in json.dumps(report)


@pytest.mark.parametrize("budget,expected_attempts,expected_sleeps", [(1, 1, []), (2, 2, [1]), (9, 3, [1, 2])])
def test_repeated_transients_are_bounded_by_retries_and_turn_budget(player, monkeypatch, budget,
                                                                  expected_attempts, expected_sleeps):
    sandbox, state = player
    payloads = install_responses(monkeypatch, [http_failure(503) for _ in range(3)])
    sleeps = []
    monkeypatch.setattr(lab, "time", SimpleNamespace(sleep=sleeps.append), raising=False)
    report = lab.run_agent(sandbox, state, lab.ModelGateway("gpt-6-luna"), max_turns=budget)
    assert report["status"] == "unavailable" and report["tool_calls_used"] == 0
    assert report["turns_used"] == len(payloads) == expected_attempts
    assert sleeps == expected_sleeps and _usage_matches(report, report["budget"])
    assert all(entry["model_error"]["code"] == "LAB_MODEL_TRANSIENT" for entry in report["transcript"])
    assert all(payload == payloads[0] for payload in payloads)


def test_retry_allowance_resets_after_a_received_response(player, monkeypatch):
    sandbox, state = player
    install_responses(monkeypatch, [http_failure(502), tool_response(), http_failure(504), {"output": []}])
    sleeps = []
    monkeypatch.setattr(lab, "time", SimpleNamespace(sleep=sleeps.append), raising=False)
    report = lab.run_agent(sandbox, state, lab.ModelGateway("gpt-6-luna"), max_turns=4)
    assert report["status"] == "completed" and sleeps == [1, 1]
    assert _usage_matches(report, report["budget"])
    assert (sandbox.workspace / "command-executions.txt").read_text() == "done"


@pytest.mark.parametrize("terminal", [http_failure(401), ValueError(PRIVATE), []])
def test_nontransient_and_malformed_responses_never_retry(player, monkeypatch, terminal):
    sandbox, state = player
    payloads = install_responses(monkeypatch, [terminal])
    sleeps = []
    monkeypatch.setattr(lab, "time", SimpleNamespace(sleep=sleeps.append), raising=False)
    history = [{"role": "user", "content": "own earlier campaign history"}]
    original = deepcopy(history)
    report = lab.run_agent(sandbox, state, lab.ModelGateway("gpt-6-luna"), _history=history)
    assert report["status"] == "unavailable" and report["turns_used"] == 1
    assert len(payloads) == 1 and not sleeps and report["tool_calls_used"] == 0
    assert history[:-1] == original and len(history) == len(original) + 1
    assert report["transcript"][0]["model_error"]["code"] == "LAB_MODEL_UNAVAILABLE"
    assert PRIVATE not in json.dumps(report)
    assert _usage_matches(report, report["budget"])


def test_missing_credentials_stop_without_network_or_retry(player, monkeypatch):
    sandbox, state = player
    monkeypatch.delenv("AMD_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    def unexpected_request(*args, **kwargs):
        pytest.fail("Unauthenticated inference must not reach the network.")
    monkeypatch.setattr(lab.urllib.request, "urlopen", unexpected_request)
    sleeps = []
    monkeypatch.setattr(lab, "time", SimpleNamespace(sleep=sleeps.append), raising=False)
    report = lab.run_agent(sandbox, state, lab.ModelGateway("gpt-6-luna"))
    assert report["status"] == "unavailable" and report["turns_used"] == 1 and not sleeps
    assert report["transcript"][0]["model_error"]["code"] == "LAB_MODEL_AUTH"
    assert _usage_matches(report, report["budget"])


@pytest.mark.parametrize("models", [[], [{"id": "gpt-6-luna"}, {"id": "GPT-6-LUNA"}]])
def test_missing_or_ambiguous_model_is_terminal_without_substitution(player, monkeypatch, models):
    sandbox, state = player
    monkeypatch.setenv("AMD_API_KEY", PRIVATE)
    requests, sleeps = [], []
    def discover(request, timeout):
        requests.append(request.full_url)
        return io.BytesIO(json.dumps({"data": models}).encode())
    monkeypatch.setattr(lab.urllib.request, "urlopen", discover)
    monkeypatch.setattr(lab, "time", SimpleNamespace(sleep=sleeps.append), raising=False)
    report = lab.run_agent(sandbox, state, lab.ModelGateway("gpt-6-luna"))
    assert report["status"] == "unavailable" and report["turns_used"] == 1
    assert len(requests) == 1 and requests[0].endswith("/models") and not sleeps
    assert report["provider_model"] is None
    assert report["transcript"][0]["model_error"]["code"] == "LAB_MODEL_UNAVAILABLE"
    assert _usage_matches(report, report["budget"])
