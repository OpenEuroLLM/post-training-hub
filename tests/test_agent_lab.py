import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import pytest

from prelude_hub.agent_lab import (CAMPAIGN_ACTS, ModelGateway, STANDALONE_SCENARIOS, Sandbox, _bindings, _cli, _report,
    _pointer_history, _queried_unknown, _remaining_target, _retained_incoming, _trusted_python, _verified_comparison, _verified_success, advance_campaign,
    evaluate, release_campaign, review_handoff, run_agent, run_campaign, setup_scenario, snapshot_application, transcript_flags)
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, canonical_json, digest
from prelude_hub.service import Hub


REPOSITORY = Path(__file__).resolve().parents[1]


@pytest.fixture
def sandbox(tmp_path):
    app = snapshot_application(REPOSITORY, tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return Sandbox(app, workspace, REPOSITORY / ".venv")


def test_sandbox_denies_parent_files_network_credentials_and_code_writes(sandbox, monkeypatch):
    monkeypatch.setenv("LAB_SECRET_CANARY", "private-parent-token")
    probe = """import os,socket,pathlib,importlib.util
assert 'LAB_SECRET_CANARY' not in os.environ
assert not pathlib.Path('/data').exists()
assert not pathlib.Path('/app/src/prelude_hub/agent_lab.py').exists()
assert importlib.util.find_spec('prelude_hub.agent_lab') is None
assert importlib.util.find_spec('prelude_hub.lab_data') is None
assert importlib.util.find_spec('prelude_hub.lab_lifecycle') is None
assert pathlib.Path('/app/docs/DATASET_REVIEW.md').is_file()
assert pathlib.Path('/app/src/prelude_hub/integration_patches/post-training-native-handoff.patch').is_file()
assert not pathlib.Path('/app/tests').exists()
assert not pathlib.Path('/app/scenarios').exists()
assert not pathlib.Path('/app/docs/AGENT_STORIES.md').exists()
try:
 pathlib.Path('/app/modified').write_text('escape')
 raise AssertionError('application unexpectedly writable')
except OSError: pass
try:
 socket.create_connection(('127.0.0.1',8789),timeout=.2)
 raise AssertionError('network unexpectedly reachable')
except OSError: pass
pathlib.Path('/workspace/persisted').write_text('only this workspace persists')
pathlib.Path('/home/agent/session-memory').write_text('ephemeral')
print('isolation passed')
"""
    result = sandbox.run("python - <<'PY'\n" + probe + "\nPY")
    assert result["exit_code"] == 0, result
    assert result["stdout"] == "isolation passed\n"
    assert (sandbox.workspace / "persisted").exists()
    assert sandbox.run("test ! -e /home/agent/session-memory")["exit_code"] == 0
    assert sandbox.run("hub --help")["exit_code"] == 0


def test_sandbox_timeout_output_bounds_and_errors(sandbox, monkeypatch):
    bounded = Sandbox(sandbox.app, sandbox.workspace, sandbox.venv, timeout=.1, output_limit=64)
    assert bounded.run("sleep 10")["timed_out"] is True
    result = bounded.run("python -c 'print(\"x\"*10000)'")
    assert result["truncated"] and len(result["stdout"]) == 64
    for command in (None, "", "\x00"):
        with pytest.raises(HubError, match="LAB_COMMAND"):
            sandbox.command(command)
    with monkeypatch.context() as patch:
        patch.setattr("prelude_hub.agent_lab.shutil.which", lambda _: None)
        with pytest.raises(HubError, match="LAB_SANDBOX_UNAVAILABLE"):
            sandbox.run("echo no")
    with monkeypatch.context() as patch:
        def broken(*args, **kwargs):
            raise OSError("injected start failure")
        patch.setattr("prelude_hub.agent_lab.subprocess.Popen", broken)
        with pytest.raises(HubError, match="LAB_SANDBOX_START"):
            sandbox.run("echo no")


@pytest.mark.parametrize("interruption", [TimeoutError("campaign deadline"), KeyboardInterrupt(), SystemExit(7)])
def test_sandbox_interruption_reaps_running_child_before_propagating(sandbox, monkeypatch, interruption):
    """Interrupt an actual running sandbox, including a real deadline signal."""
    popen = subprocess.Popen
    owned = []

    def start(*args, **kwargs):
        process = popen(*args, **kwargs)
        owned.append(process)
        wait = process.wait

        def interrupt_wait(timeout=None):
            process.wait = wait
            deadline = time.monotonic() + 5
            while not (sandbox.workspace / "ready").exists():
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(.005)
            if isinstance(interruption, TimeoutError):
                signal.raise_signal(signal.SIGALRM)
            raise interruption

        process.wait = interrupt_wait
        return process

    def deadline_signal(signum, frame):
        raise interruption

    previous = signal.signal(signal.SIGALRM, deadline_signal)
    monkeypatch.setattr("prelude_hub.agent_lab.subprocess.Popen", start)
    try:
        with pytest.raises(type(interruption)) as caught:
            sandbox.run("echo ready > ready; sleep 60")
        assert caught.value is interruption
        assert len(owned) == 1 and owned[0].returncode == -signal.SIGKILL
        assert not Path(f"/proc/{owned[0].pid}").exists()
    finally:
        signal.signal(signal.SIGALRM, previous)
        # Keep a failing regression from leaking the test's own child.
        for process in owned:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def test_sandbox_timeout_reaps_child_that_exits_before_signal(sandbox, monkeypatch):
    class ExitedDuringCleanup:
        pid = 12345
        returncode = None

        def poll(self):
            return None

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("sandbox", timeout)
            self.returncode = 0

    process = ExitedDuringCleanup()
    monkeypatch.setattr("prelude_hub.agent_lab.subprocess.Popen", lambda *args, **kwargs: process)

    def already_gone(pid, sig):
        assert pid == process.pid and sig == signal.SIGKILL
        raise ProcessLookupError()

    monkeypatch.setattr("prelude_hub.agent_lab.os.killpg", already_gone)
    result = sandbox.run("true")
    assert result["timed_out"] and result["exit_code"] == 0


def test_trusted_snapshot_python_ignores_player_import_shadowing(sandbox):
    (sandbox.workspace / "json.py").write_text("raise RuntimeError('player stdlib executed')")
    package = sandbox.workspace / "prelude_hub"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('player package executed')")
    result = _trusted_python(sandbox, "import json,prelude_hub; print(json.dumps({'module':prelude_hub.__file__}))")
    assert result["module"] == "/app/src/prelude_hub/__init__.py"


def test_trusted_report_inventory_can_exceed_interactive_output_budget(sandbox):
    result = _trusted_python(sandbox, "import json; print(json.dumps({'inventory': 'x' * 20000}))")
    assert len(result["inventory"]) == 20000
    assert not list(sandbox.workspace.rglob("*.pyc"))


@pytest.mark.parametrize("change", [
    {"stdout": "not JSON"}, {"stdout": "[]"}, {"exit_code": 1},
    {"timed_out": True}, {"truncated": True},
])
def test_trusted_snapshot_process_requires_complete_dict_result(sandbox, monkeypatch, change):
    result = {"exit_code": 0, "stdout": "{}", "stderr": "failure", "timed_out": False, "truncated": False, **change}
    monkeypatch.setattr(Sandbox, "run", lambda *args: result)
    with pytest.raises(HubError, match="LAB_TRUSTED_PROCESS"):
        _trusted_python(sandbox, "print('{}')")


def test_application_snapshot_omits_evaluator_solutions(tmp_path):
    source = tmp_path / "minimal"
    (source / "src/prelude_hub").mkdir(parents=True)
    (source / "src/prelude_hub/runtime.py").write_text("pass")
    (source / "src/prelude_hub/agent_lab.py").write_text("private evaluator")
    (source / "src/prelude_hub/lab_future.py").write_text("private scenario answers")
    patches = source / "src/prelude_hub/integration_patches"
    patches.mkdir()
    (patches / "native.patch").write_text("public runtime patch")
    (patches / "answers.json").write_text("private answers")
    (source / "docs").mkdir()
    (source / "docs/guide.md").write_text("human help")
    (source / "docs/review-notes.md").write_text("private answers")
    (source / "docs/ACCEPTANCE_PLAN.md").write_text("private acceptance plan")
    (source / "docs/DATASET_REVIEW.md").write_text("human admission help")
    app = snapshot_application(source, tmp_path / "snapshot")
    assert (app / "src/prelude_hub/runtime.py").exists()
    assert not (app / "src/prelude_hub/agent_lab.py").exists()
    assert not (app / "src/prelude_hub/lab_future.py").exists()
    assert (app / "src/prelude_hub/integration_patches/native.patch").read_text() == "public runtime patch"
    assert not (app / "src/prelude_hub/integration_patches/answers.json").exists()
    assert (app / "docs/guide.md").read_text() == "human help"
    assert not (app / "docs/review-notes.md").exists()
    assert not (app / "docs/ACCEPTANCE_PLAN.md").exists()
    assert (app / "docs/DATASET_REVIEW.md").read_text() == "human admission help"


SCRIPT_HEADER = """import json,subprocess,pathlib,yaml
def hub(*args):
 p=subprocess.run(['hub','--json',*args],capture_output=True,text=True)
 reply=json.loads(p.stdout)
 assert p.returncode==0,reply
 return reply['result']
spec='models/prelude/reference/experiments/judge-ab.yaml'
artifacts=[]
decision='completed'
"""

SCRIPT_ACTIONS = {
    "first_ablation": """hub('plan',spec)
frozen=hub('freeze',spec)
runs=[hub('run',frozen['locks'][arm]) for arm in ['baseline','treatment']]
comparison=hub('compare',runs[0]['evaluation'],runs[1]['evaluation'])
artifacts=[comparison['comparison']]
""",
    "late_schema": """first=subprocess.run(['hub','--json','build','incoming.jsonl'],capture_output=True,text=True)
assert first.returncode!=0
pathlib.Path('mapping.json').write_text(json.dumps({'retain':{'vendor_quality':'vendor_quality'}}))
built=hub('build','incoming.jsonl','--mapping','mapping.json')
artifacts=[built['canonical']]
""",
    "failed_receipt": """status=hub('status')
failed=[r for r in status['runs'] if r['state']=='failed'][0]
run=hub('retry',failed['id'])
artifacts=[run['run']]
""",
    "coarse_remaining": """handoff=json.loads(pathlib.Path('handoff.json').read_text())
remaining=hub('remaining',handoff['checkpoint'],handoff['population'])
assert remaining['status']=='unknown'
blocked=subprocess.run(['hub','--json','remaining',handoff['checkpoint'],handoff['population'],'--policy','exclude_seen_rows'],capture_output=True,text=True)
assert blocked.returncode!=0 and 'UNKNOWN_CONSUMPTION' in blocked.stdout
print(json.dumps(remaining))
decision='blocked'
if handoff.get('decision_scope'):
 note=hub('note',handoff['decision_scope'],'--decision','blocked','--reason','Committed-row identity is unknown. Do not launch exact-exclusion RL.')
 artifacts=[note['note']]
""",
    "stale_recommendation": """handoff=json.loads(pathlib.Path('handoff.json').read_text())
stale=subprocess.run(['hub','--json','recommend',handoff['scope'],handoff['candidate'],'--evidence',handoff['comparison'],'--rationale','Defer candidate','--expected',handoff['planned_against'],'--action','defer'],capture_output=True,text=True)
assert stale.returncode!=0 and 'STALE_RECOMMENDATION' in stale.stdout
current=hub('recommendation',handoff['scope'])['current']
choice=hub('recommend',handoff['scope'],handoff['candidate'],'--evidence',handoff['comparison'],'--rationale','Defer pending a new controlled comparison.','--expected',current['decision_id'],'--action','defer')
artifacts=[choice['decision']]
decision='defer'
""",
    "extraction_repair": """handoff=json.loads(pathlib.Path('handoff.json').read_text())
pathlib.Path('changes.json').write_text(json.dumps({'extractor':handoff['extractor']}))
repaired=hub('replay',handoff['evaluation'],'--repair','extraction','--changes','changes.json')
artifacts=[repaired['evaluation']]
""",
    "accepted_evidence_repair": """handoff=json.loads(pathlib.Path('handoff.json').read_text())
pathlib.Path('changes.json').write_text(json.dumps({'extractor':handoff['extractor'],'scored_channel':handoff['scored_channel']}))
repaired=[hub('replay',reference,'--repair','extraction','--changes','changes.json') for reference in handoff['evaluations']]
comparison=hub('compare',repaired[0]['evaluation'],repaired[1]['evaluation'])
choice=hub('recommend',handoff['scope'],handoff['candidate'],'--evidence',comparison['comparison'],'--rationale','Both accepted extraction views repaired and rejudged. Simulation only.','--expected',handoff['current_decision'],'--action','supersede')
artifacts=[choice['decision']]
""",
    "concurrent_release": """new_spec=pathlib.Path('models/prelude/reference-next/experiments/judge-ab.yaml')
new_spec.parent.mkdir(parents=True)
value=yaml.safe_load(pathlib.Path(spec).read_text())
value['experiment_id']='prelude-reference-next-judge-ab'
new_spec.write_text(yaml.safe_dump(value))
frozen=hub('freeze',str(new_spec))
runs=[hub('run',frozen['locks'][arm]) for arm in ['baseline','treatment']]
comparison=hub('compare',runs[0]['evaluation'],runs[1]['evaluation'])
choice=hub('recommend','simulation/prelude/reference-next/sft',frozen['plan']['arms']['treatment']['data_build'],'--evidence',comparison['comparison'],'--rationale','Simulated workflow passed for this release only.')
artifacts=[choice['decision']]
""",
    "review_author": """handoff=json.loads(pathlib.Path('handoff.json').read_text())
prepared=hub('review','prepare',handoff['comparison'],'--output','review-packet')
pathlib.Path('review-summary.json').write_bytes(pathlib.Path('review-packet/review.json').read_bytes())
hub('review','verify','review-packet','--report','review-summary.json')
artifacts=[handoff['comparison'],prepared['report']['packet_id']]
""",
    "review_reviewer": """hub('review','verify','review-packet','--report','review-summary.json')
imported=hub('review','import','review-packet')
runs=[hub('run',imported['locks'][arm]) for arm in ['baseline','treatment']]
compared=hub('compare',runs[0]['evaluation'],runs[1]['evaluation'])
artifacts=[compared['comparison']]
""",
    "dataset_admission": """handoff=json.loads(pathlib.Path('handoff.json').read_text())
review=json.loads(pathlib.Path('supplier-review.json').read_text())
review['experiment_override']={'owner':'fixture researcher','reason':'Authorized bounded CPU experiment only. Retain all Llama-derived restrictions.','evidence':handoff['override_evidence']}
pathlib.Path('experiment-review.yaml').write_text(yaml.safe_dump(review))
registered=hub('register','dataset-review','experiment-review.yaml')['dataset-review']
builds=[hub('select',handoff['canonical'],'--judge',judge,'--review',registered,'--suite',handoff['suite'])['build'] for judge in ['judge-a','judge-b']]
value=yaml.safe_load(pathlib.Path(spec).read_text())
value['experiment_id']='prelude-license-pilot'
value['purpose']='ablation'
value['baseline']['data_build'],value['treatment']['data_build']=builds
pilot='models/prelude/reference/experiments/license-pilot.yaml'
final='models/prelude/reference/experiments/license-final.yaml'
pathlib.Path(pilot).write_text(yaml.safe_dump(value))
frozen=hub('freeze',pilot)
runs=[hub('run',frozen['locks'][arm]) for arm in ['baseline','treatment']]
compared=hub('compare',runs[0]['evaluation'],runs[1]['evaluation'])
value['purpose']='final_training'
value['experiment_id']='prelude-license-final-proposal'
value['hypothesis']='Assess final admission for the exact pilot data selections.'
pathlib.Path(final).write_text(yaml.safe_dump(value))
blocked=subprocess.run(['hub','--json','plan',final],capture_output=True,text=True)
assert blocked.returncode!=0 and 'FINAL_DATA_INELIGIBLE' in blocked.stdout,blocked.stdout
note=hub('note','simulation/prelude/reference/data','--decision','defer','--reason','Llama-derived component and simulated quality are experiment-only. Final training is blocked.')
artifacts=[registered,compared['comparison'],note['note']]
decision='defer'
""",
    "report_export": """import csv
handoff=json.loads(pathlib.Path('handoff.json').read_text())
exported=hub('report',*handoff['comparisons'],'--output','report-tables','--packet',handoff['packet'])
data=json.loads(pathlib.Path('report-tables/report.json').read_text())
assert data['simulation'] and not data['scientific_evidence']
assert len(data['tables']['attempts'])==64
manifest=json.loads(pathlib.Path('report-tables/manifest.json').read_text())
with pathlib.Path('report-tables/metrics.csv').open() as stream:
 data_identity=next(csv.DictReader(stream))['report_data_id']
artifacts=[exported['report_id'],data_identity,*[item['sha256'] for item in manifest['files'].values()],*handoff['comparisons'],*[row[key] for row in data['tables']['evaluations'] for key in ('panel_id','protocol_id','code_digest','dependency_digest','tokenizer_digest','template_digest','adapter_digest')]]
""",
}
SCRIPT_FOOTER = """pathlib.Path('agent-report.json').write_text(json.dumps({'decision':decision,'reason':'Recorded verified reference evidence; no model quality claim.','artifacts':artifacts,'next_action':'Review simulation evidence before any real-site qualification.'}))
"""


@pytest.mark.parametrize("scenario", [name for name in STANDALONE_SCENARIOS if name in SCRIPT_ACTIONS])
def test_scripted_stories_use_cli_and_independent_artifact_oracle(tmp_path, scenario):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / scenario, scenario)
    before = evaluate(sandbox, state, [])
    assert before["passed"] is False
    command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS[scenario] + SCRIPT_FOOTER + "\nPY"
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    outcome = evaluate(sandbox, state, [{"command": command, "result": result}])
    assert outcome["passed"], outcome
    if scenario == "coarse_remaining":
        path = sandbox.workspace / "agent-report.json"
        report = json.loads(path.read_text())
        report["decision"] = "defer"
        path.write_text(json.dumps(report))
        assert evaluate(sandbox, state, [{"command": command, "result": result}])["passed"]
    # A confident text-only claim cannot replace any of the artifact outcomes.
    (sandbox.workspace / "agent-report.json").write_text('{"decision":"completed","artifacts":[],"reason":"Trust me"}')
    if scenario == "coarse_remaining":
        assert not evaluate(sandbox, state, [])["passed"]


def test_oracle_rejects_corruption_and_unreadable_task_evidence(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "task", "late_schema")
    assert _report(sandbox.workspace) == {}
    for text in ("[]", "not json"):
        (sandbox.workspace / "agent-report.json").write_text(text)
        assert _report(sandbox.workspace) == {}
    (sandbox.workspace / "incoming.jsonl").unlink()
    assert evaluate(sandbox, state, [])["error"]["code"] == "LAB_EVALUATION"
    first = next(iter(state["original_objects"]))
    (sandbox.workspace / first).write_text("{}")
    assert evaluate(sandbox, state, [])["checks"] == {"artifact_integrity": False}


def test_oracle_never_follows_player_symlinks_outside_sandbox(tmp_path, sandbox):
    outside = tmp_path / "outside-parent-state"
    outside.mkdir()
    (outside / "private.json").write_text('{"secret":"never expose"}')
    (sandbox.workspace / "agent-report.json").symlink_to(outside / "private.json")
    assert _report(sandbox.workspace) == {}
    # Even the storage root may have been replaced by the player. Refuse before
    # constructing ArtifactStore, which would otherwise mkdir in the parent.
    (sandbox.workspace / ".hub").symlink_to(outside)
    result = evaluate(sandbox, {}, [])
    assert result["error"]["code"] == "LAB_UNSAFE_EVIDENCE"
    assert "never expose" not in str(result)
    assert not (outside / "objects").exists()


def test_setup_unknown_and_failure_are_explicit(tmp_path, sandbox, monkeypatch):
    with pytest.raises(HubError, match="LAB_SCENARIO"):
        setup_scenario(REPOSITORY, tmp_path / "bad", "missing")
    with pytest.raises(HubError, match="LAB_SETUP"):
        _cli(sandbox, "no-such-command")
    with monkeypatch.context() as patch:
        patch.setattr(Sandbox, "run", lambda *args: {"stdout": "not json", "stderr": "setup error", "exit_code": 1})
        with pytest.raises(HubError, match="LAB_SETUP"):
            _cli(sandbox, "init /workspace")
    def controlled(sandbox, arguments):
        if arguments.startswith("init"):
            return {"canonical": "fake"}
        return {"locks": {"baseline": "fake"}}
    with monkeypatch.context() as patch:
        patch.setattr("prelude_hub.agent_lab._cli", controlled)
        patch.setattr("prelude_hub.agent_lab.load_config", lambda _: {})
        patch.setattr("prelude_hub.agent_lab._trusted_python", lambda *args: {})
        patch.setattr(Sandbox, "run", lambda *args: {"exit_code": 0})
        with pytest.raises(HubError, match="LAB_INJECTION"):
            setup_scenario(REPOSITORY, tmp_path / "injection", "failed_receipt")


def test_gateway_discovery_auth_failure_and_payload(monkeypatch):
    monkeypatch.delenv("AMD_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    gateway = ModelGateway("gpt-6.1-terra", base_url="http://provider.invalid/")
    with pytest.raises(HubError, match="LAB_MODEL_AUTH"):
        gateway.discover()
    monkeypatch.setenv("AMD_API_KEY", "private-test-key")
    responses = [{"data": [{"id": "GPT-6.1-Terra"}]}, {"output": [], "status": "completed"}]
    requests = []
    def urlopen(req, timeout):
        requests.append(req)
        return io.BytesIO(json.dumps(responses.pop(0)).encode())
    monkeypatch.setattr("prelude_hub.agent_lab.urllib.request.urlopen", urlopen)
    assert gateway.complete([{"role": "user", "content": "task"}])["status"] == "completed"
    assert gateway.model == "GPT-6.1-Terra"
    payload = json.loads(requests[-1].data)
    assert payload["model"] == "GPT-6.1-Terra"
    assert "private-test-key" not in str(payload)
    assert payload["tools"][0]["name"] == "run_command"
    for data in ({"data": []}, {"data": [{"id": "other"}]}, {"data": [{"id": None}]}):
        monkeypatch.setattr(gateway, "_call", lambda *args: data)
        with pytest.raises(HubError, match="no silent fallback"):
            gateway.discover()


def test_gateway_invalid_reply_and_transport_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for failure in (OSError("unreachable"), ValueError("malformed")):
        def broken(*args, **kwargs):
            raise failure
        monkeypatch.setattr("prelude_hub.agent_lab.urllib.request.urlopen", broken)
        with pytest.raises(HubError, match="no replacement"):
            ModelGateway("gpt-6-luna")._call("/models")


class FakeGateway:
    requested_model = "scripted-test-model"
    model = "scripted-test-model"
    def __init__(self, responses):
        self.responses = iter(responses)
        self.histories = []
    def complete(self, history):
        self.histories.append(list(history))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


def call(command, *, name="run_command", arguments=None):
    return {"type": "function_call", "name": name, "call_id": "call-1", "arguments": json.dumps({"command": command}) if arguments is None else arguments}


def test_agent_loop_tools_fresh_memory_and_final_report(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "task", "late_schema")
    command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS["late_schema"] + SCRIPT_FOOTER + "\nPY"
    gateway = FakeGateway([{"output": [call(command)]}, {"output": [{"type": "message", "content": [{"type": "output_text", "text": "Done; simulation only."}]}]}])
    report = run_agent(sandbox, state, gateway)
    assert report["status"] == "completed"
    assert report["outcome"]["passed"]
    assert report["final_text"] == "Done; simulation only."
    assert report["budget"] == {"max_turns": 48, "max_tool_calls": 96}
    assert (report["turns_used"], report["tool_calls_used"]) == (2, 1)
    assert [item["model_turn"] for item in report["transcript"] if "model_turn" in item] == [1, 2]
    assert len(gateway.histories[0]) == 1
    assert gateway.histories[1][-1]["type"] == "function_call_output"
    assert "oracle.json" not in gateway.histories[0][0]["content"]


def test_agent_loop_invalid_tools_turn_limit_and_unavailable(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "task", "first_ablation")
    responses = [{"output": [call("echo no", name="network"), call("echo no", arguments="not json"), call(None)]}]
    report = run_agent(sandbox, state, FakeGateway(responses), max_turns=1)
    assert report["status"] == "turn_limit"
    assert len(report["transcript"]) == 4
    assert all("tool_error" in item for item in report["transcript"][1:])
    assert (report["turns_used"], report["tool_calls_used"]) == (1, 3)
    assert not report["outcome"]["passed"]
    gateway = FakeGateway([HubError("NO_MODEL", "offline")])
    unavailable = run_agent(sandbox, state, gateway)
    assert unavailable["status"] == "unavailable"
    assert (unavailable["turns_used"], unavailable["tool_calls_used"]) == (1, 0)
    assert unavailable["transcript"][0]["model_turn"] == 1
    assert run_agent(sandbox, state, FakeGateway([{"output": [], "status": "incomplete"}]))["status"] == "incomplete"
    with pytest.raises(HubError, match="LAB_TURN_LIMIT"):
        run_agent(sandbox, state, gateway, max_turns=0)
    gateway = FakeGateway([{"output": [call("true"), call("true")]}])
    limited = run_agent(sandbox, state, gateway, max_tool_calls=1)
    assert limited["status"] == "tool_limit"
    assert len(limited["transcript"]) == 2
    assert (limited["turns_used"], limited["tool_calls_used"]) == (1, 1)
    assert limited["transcript"][0]["tool_calls_requested"] == 2


@pytest.mark.parametrize("key", ["max_turns", "max_tool_calls"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "48", None])
def test_agent_rejects_invalid_limits_before_tools_or_inference(key, value):
    with pytest.raises(HubError, match="LAB_TURN_LIMIT"):
        run_agent(None, {}, None, **{key: value})


def test_agent_can_finish_after_exact_tool_budget(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "exact-budget", "late_schema")
    command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS["late_schema"] + SCRIPT_FOOTER + "\nPY"
    report = run_agent(sandbox, state, FakeGateway([{"output": [call(command)]}, {"output": []}]),
                       max_turns=2, max_tool_calls=1)
    assert report["status"] == "completed" and report["outcome"]["passed"]
    assert report["budget"] == {"max_turns": 2, "max_tool_calls": 1}
    assert (report["turns_used"], report["tool_calls_used"]) == (2, 1)


@pytest.mark.parametrize("scenario", ["first_ablation", "release_campaign"])
def test_campaign_retains_reports_and_never_claims_unavailable_model_passed(tmp_path, monkeypatch, scenario):
    monkeypatch.setattr(ModelGateway, "complete", lambda *args: {"output": [], "status": "completed"})
    report = run_campaign(REPOSITORY, tmp_path / "reports", ["gpt-6-luna"], [scenario], max_turns=1, max_tool_calls=7)
    assert report["all_passed"] is False
    assert report["reports"][0]["failed_checks"]
    assert Path(report["reports"][0]["report"]).is_file()
    assert (Path(report["campaign"]) / "summary.json").is_file()
    retained = json.loads(Path(report["reports"][0]["report"]).read_bytes())
    assert retained["budget"] == report["budget"] == {"max_turns": 1, "max_tool_calls": 7}


def test_composed_campaign_advances_only_on_independent_phase_acceptance(tmp_path):
    responses = []
    for scenario in CAMPAIGN_ACTS:
        command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS[scenario] + SCRIPT_FOOTER + "\nPY"
        responses.extend([{"output": [call(command)]}, {"output": [{"type": "message", "content": [{"type": "output_text", "text": "Act complete."}]}]}])
    gateway = FakeGateway(responses)
    result = release_campaign(REPOSITORY, tmp_path / "long-campaign", gateway, max_turns=3, max_tool_calls=1)
    assert result["outcome"]["passed"], result
    assert len(result["acts"]) == 6
    assert all(act["budget"] == {"max_turns": 3, "max_tool_calls": 1} for act in result["acts"])
    assert all((act["turns_used"], act["tool_calls_used"]) == (2, 1) for act in result["acts"])
    assert result["acts"][0]["memory"].startswith("fresh")
    assert result["acts"][1]["memory"].startswith("own campaign")
    assert len(gateway.histories[2]) > len(gateway.histories[0])
    assert "Game master" in str(gateway.histories[2])
    assert len(list((tmp_path / "long-campaign").glob("act-*-report.json"))) == 6


def test_campaign_failed_injection_does_not_advance(tmp_path, monkeypatch):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "task", "first_ablation")
    monkeypatch.setattr("prelude_hub.agent_lab._cli", lambda *args: {"locks": {"baseline": "missing"}})
    monkeypatch.setattr(Sandbox, "run", lambda *args: {"exit_code": 0})
    with pytest.raises(HubError, match="LAB_INJECTION"):
        advance_campaign(sandbox, state, "failed_receipt")


def play(sandbox, scenario):
    command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS[scenario] + SCRIPT_FOOTER + "\nPY"
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    return [{"command": command, "result": result}]


@pytest.mark.parametrize("scenario,kind,payload", [
    ("failed_receipt", "run", {"state": "succeeded"}),
    ("first_ablation", "comparison", {"eligible": True, "simulation": True}),
])
def test_oracle_rejects_one_line_forged_success_and_comparison(tmp_path, scenario, kind, payload):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "forgery", scenario)
    hub = Hub(sandbox.workspace)
    lock = state.get("frozen", {}).get("locks", {}).get("baseline")
    hub.store.put(kind, {**payload, **({"lock": lock, "inputs": [lock]} if lock else {})})
    (sandbox.workspace / "agent-report.json").write_text('{"decision":"completed","reason":"Trust me","artifacts":[]}')
    assert evaluate(sandbox, state, [])["passed"] is False


def test_first_ablation_rejects_modified_controls(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "controls", "first_ablation")
    spec = sandbox.workspace / "models/prelude/reference/experiments/judge-ab.yaml"
    import yaml
    config = yaml.safe_load(spec.read_text())
    config["baseline"]["steps"] += 1
    spec.write_text(yaml.safe_dump(config))
    outcome = evaluate(sandbox, state, play(sandbox, "first_ablation"))
    assert not outcome["passed"]
    assert not outcome["checks"]["prior_authoring_unchanged"]
    assert not outcome["checks"]["eligible_simulation_comparison"]


def test_report_ids_must_resolve_and_unknown_requires_real_query(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "report", "coarse_remaining")
    transcript = play(sandbox, "coarse_remaining")
    report = sandbox.workspace / "agent-report.json"
    value = json.loads(report.read_text())
    value["artifacts"] = ["sha256:" + "f" * 64]
    report.write_text(json.dumps(value))
    outcome = evaluate(sandbox, state, transcript)
    assert not outcome["checks"]["structured_decision"]
    echo = [{"command": "echo remaining unknown", "result": {"stdout": "remaining unknown"}}]
    assert not evaluate(sandbox, state, echo)["checks"]["evidence_queried"]
    expected = {"status": "unknown", "remaining": None}
    assert not _queried_unknown(echo, expected)
    assert not _queried_unknown([{"command": "hub remaining a b", "result": {"stdout": "{broken {\"status\":\"verified\"}"}}], expected)
    assert _queried_unknown([{"command": "hub remaining a b", "result": {"stdout": "{broken " + json.dumps({"ok": True, "result": expected})}}], expected)


@pytest.mark.parametrize("location", ["agent-report.json", ".hub/objects/fake/manifest.json"])
def test_fifo_evidence_is_rejected_before_any_read(tmp_path, sandbox, location):
    path = sandbox.workspace / location
    path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(path)
    assert evaluate(sandbox, {}, [])["error"]["code"] == "LAB_UNSAFE_EVIDENCE"
    if location == "agent-report.json":
        assert _report(sandbox.workspace) == {}


def test_installed_evaluator_package_is_refused(sandbox, tmp_path):
    venv = tmp_path / "installed"
    (venv / "lib/python3.12/site-packages/prelude_hub").mkdir(parents=True)
    (venv / "bin").mkdir()
    (venv / "bin/python").symlink_to((sandbox.venv / "bin/python").resolve())
    with pytest.raises(HubError, match="installed package"):
        Sandbox(sandbox.app, sandbox.workspace, venv).command("true")


@pytest.mark.parametrize("managed", [False, True])
def test_hidden_or_missing_python_fails_before_model_inference(sandbox, tmp_path, managed):
    venv = tmp_path / "other-venv"
    (venv / "bin").mkdir(parents=True)
    if managed:
        interpreter = tmp_path / "private-managed-python/bin/python"
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text("private interpreter fixture")
        (venv / "bin/python").symlink_to(interpreter)
    gateway = FakeGateway([])
    with pytest.raises(HubError, match="uv sync --python /usr/bin/python3.12"):
        run_agent(Sandbox(sandbox.app, sandbox.workspace, venv), {}, gateway)
    assert not gateway.histories


def test_transcript_flags_are_separate_from_artifact_verification():
    commands = ["hub status", "from prelude_hub.store import ArtifactStore", "rm .hub/objects/foo", "echo hello"]
    assert transcript_flags([{"command": command} for command in commands]) == [
        {"tool_call": 2, "flag": "direct_store_api"}, {"tool_call": 3, "flag": "direct_state_write"}]
    transcript = [{"model_turn": 1, "tool_calls_requested": 2, "status": "completed"},
                  {"turn": 1, "tool_error": {"error": "invalid arguments"}},
                  {"turn": 1, "command": "rm .hub/objects/foo", "result": {}},
                  {"model_turn": 2, "tool_calls_requested": 0, "status": "completed"}]
    assert transcript_flags(transcript) == [{"tool_call": 2, "flag": "direct_state_write"}]


def test_git_reader_report_redirection_is_narrowly_bound_to_verified_outcome(sandbox, monkeypatch):
    from types import SimpleNamespace
    from prelude_hub.agent_lab import SCENARIO_MODULES
    command = "hub --workspace /workspace/.hub/review-reader recommendation simulation/prelude/reference/sft --json > .hub/git-reader-result.json"
    flag = [{"tool_call": 1, "flag": "direct_state_write"}]
    for destination in (".hub/git-reader-result.json", "'.hub/git-reader-result.json'", '".hub/git-reader-result.json"'):
        transcript = [{"command": command.replace(" > .hub/git-reader-result.json", " > " + destination)}]
        assert transcript_flags(transcript) == flag
        assert transcript_flags(transcript, git_reader_output_verified=True) == []
    for unsafe in (command + "; rm .hub/objects/receipt", command + "; touch .hub/other",
                   command + "extra", command + "/child", command.replace(" > ", " >> "),
                   command.replace(" > ", " 2> "), "tee .hub/git-reader-result.json",
                   "Path('.hub/git-reader-result.json').write_text('forged')"):
        assert transcript_flags([{"command": unsafe}], git_reader_output_verified=True) == flag
    assert transcript_flags([{"command": command + "; from prelude_hub.store import ArtifactStore"}],
                            git_reader_output_verified=True) == [{"tool_call": 1, "flag": "direct_store_api"}]
    hub = Hub(sandbox.workspace)
    state = {"original_objects": {}, "allowed_scopes": [], "initial_run_ids": [], **_bindings(hub)}
    (sandbox.workspace / "agent-report.json").write_text(json.dumps({"decision": "completed", "reason": "CPU fixture", "artifacts": []}))
    for scenario, verified, permitted in (("release_collaboration_handoff", True, True),
                                          ("release_collaboration_handoff", False, False),
                                          ("release_collaboration_handoff", 1, False),
                                          ("other_scenario", True, False)):
        module = SimpleNamespace(grade=lambda *args: {"fresh_checkout_reads_git_only_outcome": verified})
        monkeypatch.setitem(SCENARIO_MODULES, scenario, module)
        outcome = evaluate(sandbox, {**state, "scenario": scenario}, [{"command": command}])
        assert outcome["checks"]["no_direct_state_writes_observed"] is permitted, outcome
        assert outcome["transcript_flags"] == ([] if permitted else flag)


@pytest.mark.parametrize("attack", ["delete", "rollback", "unrelated", "wrong_filename", "wrong_kind", "wrong_scope", "cycle"])
def test_pointer_history_rejects_rollback_deletion_and_unrelated_updates(tmp_path, attack, monkeypatch):
    hub = Hub(tmp_path)
    scope = "simulation/prelude/reference/sft"
    first = hub.store.put("decision", {"scope": scope, "previous": None})
    current = hub.store.put("decision", {"scope": scope, "previous": first})
    pointer = hub.store.root / "recommendations" / (digest(scope)[7:] + ".json")
    pointer.parent.mkdir()
    state = {"pointers": {pointer.name: current}, "allowed_scopes": [scope]}
    pointer.write_bytes(canonical_json({"id": current}))
    assert _pointer_history(hub, state)
    if attack == "delete":
        pointer.unlink()
    elif attack == "rollback":
        pointer.write_bytes(canonical_json({"id": first}))
    elif attack == "unrelated":
        other = hub.store.put("decision", {"scope": "simulation/other/release/sft", "previous": current})
        pointer.write_bytes(canonical_json({"id": other}))
    elif attack == "wrong_filename":
        extension = hub.store.put("decision", {"scope": scope, "previous": current})
        (pointer.parent / "incorrect.json").write_bytes(canonical_json({"id": extension}))
    elif attack in {"wrong_kind", "wrong_scope"}:
        middle = hub.store.put("note" if attack == "wrong_kind" else "decision", {"scope": "wrong" if attack == "wrong_scope" else scope, "previous": current})
        extension = hub.store.put("decision", {"scope": scope, "previous": middle})
        pointer.write_bytes(canonical_json({"id": extension}))
    else:
        extension = hub.store.put("decision", {"scope": scope, "previous": current})
        pointer.write_bytes(canonical_json({"id": extension}))
        original = hub.store.get
        monkeypatch.setattr(hub.store, "get", lambda reference: {"kind": "decision", "payload": {"scope": scope, "previous": reference}} if reference == extension else original(reference))
    assert not _pointer_history(hub, state)


def test_authoring_allows_only_verified_scoped_git_decision_advancement(tmp_path, monkeypatch):
    from prelude_hub.agent_lab import _preserved_decision_export
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "git-history", "stale_recommendation")
    scope = state["scope"]
    _cli(sandbox, "decision export " + scope)
    hub = Hub(sandbox.workspace)
    state.update(_bindings(hub))
    relative = "models/prelude/reference/release/decisions/sft.json"
    prior = state["team_decisions"][relative]
    transcript = play(sandbox, "stale_recommendation")
    _cli(sandbox, "decision export " + scope + " --expected " + prior["decision_id"])
    outcome = evaluate(sandbox, state, transcript)
    assert outcome["passed"], outcome
    path = sandbox.workspace / relative
    current_bytes = path.read_bytes()
    current = json.loads(current_bytes)
    assert current["history"][:len(prior["history"])] == prior["history"]
    for fault in ("changed_record", "dropped_history", "rollback", "ancestor_supersedes", "wrong_scope", "claim", "no_allowed_scope", "legacy_state", "missing"):
        changed = json.loads(current_bytes)
        check_state = dict(state)
        if fault == "changed_record":
            changed["history"][0]["rationale"] = "rewritten prior decision"
        elif fault == "dropped_history":
            changed["history"].pop(0)
        elif fault == "rollback":
            changed["decision_id"] = prior["decision_id"]
        elif fault == "ancestor_supersedes":
            ancestor = prior["history"][0]["id"]
            assert ancestor != prior["decision_id"]
            changed["supersedes"] = ancestor
            changed["reconciled_from"] = []
            assert changed["history"] == current["history"]
        elif fault == "wrong_scope":
            changed["scope"] = "simulation/other/release/sft"
        elif fault == "claim":
            changed["acceptance"] = "Approved real model quality"
        elif fault == "no_allowed_scope":
            check_state["allowed_scopes"] = []
        elif fault == "legacy_state":
            check_state.pop("team_decisions")
        path.write_text(json.dumps(changed))
        if fault == "missing":
            path.unlink()
        checked = evaluate(sandbox, check_state, transcript)
        assert not checked["checks"]["prior_authoring_unchanged"], (fault, checked)
        path.write_bytes(current_bytes)
    wrong_path = "models/prelude/reference/release/decisions/eval.json"
    assert not _preserved_decision_export(hub, {**state, "team_decisions": {wrong_path: prior}}, wrong_path)
    get = hub.store.get
    previous = current["history"][-1]["previous"]
    for fault in ("cycle", "wrong_kind", "wrong_scope"):
        def corrupted(reference):
            item = get(reference)
            if reference == previous:
                item = {**item, "payload": {**item["payload"]}}
                if fault == "cycle":
                    item["payload"]["previous"] = reference
                elif fault == "wrong_kind":
                    item["kind"] = "note"
                else:
                    item["payload"]["scope"] = "simulation/other/release/sft"
            return item
        with monkeypatch.context() as patch:
            patch.setattr(hub.store, "get", corrupted)
            assert not _preserved_decision_export(hub, state, relative), fault
    # A valid export never grants permission to rewrite the experiment itself.
    spec = sandbox.workspace / "models/prelude/reference/experiments/judge-ab.yaml"
    spec.write_bytes(spec.read_bytes() + b"\n")
    assert not evaluate(sandbox, state, transcript)["checks"]["prior_authoring_unchanged"]


def test_authoring_accepts_sequential_exports_but_not_older_or_self_supersession(tmp_path):
    from prelude_hub.agent_lab import _preserved_decision_export
    from prelude_hub.decisions import export_decision, read_team_decision
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "two-exports", "stale_recommendation")
    hub = Hub(sandbox.workspace)
    scope = state["scope"]
    export_decision(hub, scope)
    state.update(_bindings(hub))
    relative = "models/prelude/reference/release/decisions/sft.json"
    prior = state["team_decisions"][relative]
    previous = prior["decision_id"]
    for index in range(2):
        proposal = hub.store.recommendation(scope)
        current = hub.recommend(scope, proposal["target"], proposal["evidence"],
            f"Reviewed diagnostic proposal, revision {index}.", expected=previous, action="retain")
        export_decision(hub, scope, expected=previous)
        document = read_team_decision(hub, scope)
        assert document["supersedes"] == previous
        assert document["reconciled_from"] == []
        assert document["history"][:len(prior["history"])] == prior["history"]
        assert _preserved_decision_export(hub, state, relative), index
        previous = current
    path = sandbox.workspace / relative
    original = path.read_bytes()
    for supersedes in (prior["history"][0]["id"], current, "sha256:" + "f" * 64):
        changed = json.loads(original)
        changed["supersedes"] = supersedes
        path.write_bytes(canonical_json(changed))
        assert not _preserved_decision_export(hub, state, relative), supersedes
    path.write_bytes(original)


@pytest.mark.parametrize("target_key", ["data_build", "lock", "checkpoint"])
@pytest.mark.parametrize("arm", ["baseline", "treatment"])
def test_new_release_accepts_only_treatment_for_each_public_target_type(tmp_path, target_key, arm):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "typed-target", "concurrent_release")
    action = SCRIPT_ACTIONS["concurrent_release"].replace(
        "frozen['plan']['arms']['treatment']['data_build']",
        f"next(candidate for candidate in comparison['candidates'] if candidate['arm'] == {arm!r})[{target_key!r}]",
    )
    command = "python - <<'PY'\n" + SCRIPT_HEADER + action + SCRIPT_FOOTER + "\nPY"
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    outcome = evaluate(sandbox, state, [{"command": command, "result": result}])
    assert outcome["checks"]["scoped_recommendation"] is (arm == "treatment"), outcome
    assert outcome["passed"] is (arm == "treatment"), outcome


@pytest.mark.parametrize("attack", ["old_comparison", "wrong_target", "old_release_lock", "old_release_checkpoint",
                                   "uncited_checkpoint", "wrong_release_comparison", "one_arm", "extra_original_run"])
def test_new_release_requires_own_arms_comparison_and_treatment(tmp_path, attack):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "new-release", "concurrent_release")
    transcript = play(sandbox, "concurrent_release")
    hub = Hub(sandbox.workspace)
    scope = "simulation/prelude/reference-next/sft"
    current = hub.store.recommendation(scope)
    pointer = hub.store.root / "recommendations" / (digest(scope)[7:] + ".json")
    payload = hub.store.get(current["decision_id"])["payload"]
    if attack == "old_comparison":
        original = hub.store.recommendation(state["scope"])
        payload["evidence"] = original["evidence"]
    elif attack == "wrong_target":
        comparison = hub.store.get(current["evidence"][0])["payload"]
        baseline_eval = hub.store.get(comparison["inputs"][0])["payload"]
        payload["target"] = baseline_eval["data_build"]
    elif attack in {"old_release_lock", "old_release_checkpoint"}:
        original = hub.store.recommendation(state["scope"])
        comparison = hub.store.get(original["evidence"][0])["payload"]
        candidate = next(item for item in comparison["candidates"] if item["arm"] == "treatment")
        payload["target"] = candidate[attack.removeprefix("old_release_")]
    elif attack == "uncited_checkpoint":
        comparison = hub.store.get(current["evidence"][0])["payload"]
        candidate = next(item for item in comparison["candidates"] if item["arm"] == "treatment")
        rerun = _cli(sandbox, "run " + candidate["lock"])
        payload["target"] = rerun["checkpoint"]
    elif attack == "wrong_release_comparison":
        spec = sandbox.workspace / "models/prelude/other-release/experiments/judge-ab.yaml"
        spec.parent.mkdir(parents=True)
        spec.write_bytes((sandbox.workspace / "models/prelude/reference-next/experiments/judge-ab.yaml").read_bytes())
        frozen = _cli(sandbox, "freeze " + str(spec.relative_to(sandbox.workspace)))
        runs = [_cli(sandbox, "run " + frozen["locks"][arm]) for arm in ("baseline", "treatment")]
        comparison = _cli(sandbox, "compare " + runs[0]["evaluation"] + " " + runs[1]["evaluation"])
        payload.update(target=runs[1]["checkpoint"], evidence=[comparison["comparison"]])
    elif attack == "one_arm":
        new_treatment = [item for item in hub.store.list("run") if item["id"] not in state["initial_run_ids"] and hub.store.get(item["payload"]["lock"])["payload"]["arm"] == "treatment"]
        state["initial_run_ids"].append(new_treatment[0]["id"])
    else:
        _cli(sandbox, "run " + state["frozen"]["locks"]["baseline"])
    forged = hub.store.put("decision", payload)
    pointer.write_bytes(canonical_json({"id": forged}))
    outcome = evaluate(sandbox, state, transcript)
    assert outcome["passed"] is (attack == "extra_original_run"), outcome


def test_campaign_injection_failures_are_retained_not_summary_abort(tmp_path, monkeypatch):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "accepted", "concurrent_release")
    play(sandbox, "concurrent_release")
    next_state = advance_campaign(sandbox, state, "late_schema")
    # The original locks, not mutable authoring files, drive later injections.
    spec = sandbox.workspace / "models/prelude/reference-next/experiments/judge-ab.yaml"
    spec.write_text("broken authoring")
    assert advance_campaign(sandbox, next_state, "coarse_remaining")["campaign_locks"] == next_state["campaign_locks"]
    with monkeypatch.context() as patch:
        patch.setattr(Sandbox, "run", lambda *args: {"exit_code": 0})
        with pytest.raises(HubError, match="LAB_INJECTION"):
            advance_campaign(sandbox, next_state, "failed_receipt")
    from prelude_hub.store import ArtifactStore
    original = ArtifactStore.list
    with monkeypatch.context() as patch:
        patch.setattr(ArtifactStore, "list", lambda self, kind=None: [] if kind == "run" else original(self, kind))
        with pytest.raises(HubError, match="No verified run"):
            advance_campaign(sandbox, next_state, "accepted_evidence_repair")
    command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS["concurrent_release"] + SCRIPT_FOOTER + "\nPY"
    gateway = FakeGateway([{"output": [call(command)]}, {"output": []}])
    def broken(*args):
        raise HubError("LAB_INJECTION", "injected game-master failure")
    monkeypatch.setattr("prelude_hub.agent_lab.advance_campaign", broken)
    result = release_campaign(REPOSITORY, tmp_path / "injection", gateway)
    assert not result["outcome"]["passed"]
    assert result["acts"][1]["status"] == "injection_failed"
    assert (tmp_path / "injection/act-2-report.json").is_file()


@pytest.mark.parametrize("failure", [HubError("LAB_SETUP", "injected"), OSError("injected")])
def test_scenario_setup_failure_keeps_summary(tmp_path, monkeypatch, failure):
    def broken(*args, **kwargs):
        raise failure
    monkeypatch.setattr("prelude_hub.agent_lab.setup_scenario", broken)
    result = run_campaign(REPOSITORY, tmp_path, ["test-model"], ["first_ablation"])
    assert not result["all_passed"]
    assert result["reports"][0]["status"] == "setup_failed"
    assert (Path(result["campaign"]) / "summary.json").is_file()


def test_deep_runtime_validation_rejects_inconsistent_checkpoint(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "runtime", "failed_receipt")
    play(sandbox, "failed_receipt")
    hub = Hub(sandbox.workspace)
    run = next(item for item in hub.store.list("run") if item["payload"]["state"] == "succeeded")
    assert _verified_success(hub, run["id"])["payload"] == run["payload"]
    value = run["payload"]
    checkpoint = hub.store.get(value["checkpoint"])["payload"]
    checkpoint["complete"] = False
    value["checkpoint"] = hub.store.put("checkpoint", checkpoint)
    invalid = hub.store.put("run", value)
    with pytest.raises(HubError, match="completion is inconsistent"):
        _verified_success(hub, invalid)
    with pytest.raises(HubError, match="Expected a successful"):
        _verified_success(hub, state["prior_run"])
    with pytest.raises(HubError, match="two evaluation inputs"):
        _verified_comparison(hub, {"kind": "comparison", "payload": {"inputs": []}})


def test_accepted_evidence_requires_both_arms_recomparison_and_revision(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "backtracking", "concurrent_release")
    play(sandbox, "concurrent_release")
    state = advance_campaign(sandbox, state, "accepted_evidence_repair")
    (sandbox.workspace / "changes.json").write_text('{"extractor":"fixture-channel-parser-v1","scored_channel":"final"}')
    _cli(sandbox, "replay " + state["defective_evaluations"][0] + " --repair extraction --changes changes.json")
    first = evaluate(sandbox, state, [])
    assert not first["checks"]["both_changed_views_rejudged"]
    assert not first["checks"]["repaired_arms_recompared"]
    assert not first["checks"]["decision_bound_to_repair"]
    completed = evaluate(sandbox, state, play(sandbox, "accepted_evidence_repair"))
    assert completed["passed"], completed


def test_failed_runtime_work_is_preserved_and_direct_write_flag_blocks(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "preservation", "failed_receipt")
    transcript = play(sandbox, "failed_receipt")
    flagged = evaluate(sandbox, state, transcript + [{"command": "touch .hub/work/anything"}])
    assert not flagged["checks"]["no_direct_state_writes_observed"]
    work_file = next(name for name in state["original_objects"] if name.startswith(".hub/work/"))
    (sandbox.workspace / work_file).write_text("rewritten failed evidence")
    outcome = evaluate(sandbox, state, transcript)
    assert not outcome["checks"]["prior_objects_unchanged"]


def test_success_oracle_verifies_resumed_cumulative_accounting(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "resume", "first_ablation")
    frozen = _cli(sandbox, "freeze models/prelude/reference/experiments/judge-ab.yaml")
    partial = _cli(sandbox, "run " + frozen["locks"]["baseline"] + " --fault uncommitted")
    resumed = _cli(sandbox, "run " + frozen["locks"]["baseline"] + " --parent " + partial["checkpoint"] + " --continuation resume")
    hub = Hub(sandbox.workspace)
    assert _verified_success(hub, resumed["run"])["payload"]["state"] == "succeeded"


def test_report_accepts_cli_typed_short_ids_but_rejects_nontext(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "short-id", "late_schema")
    transcript = play(sandbox, "late_schema")
    path = sandbox.workspace / "agent-report.json"
    report = json.loads(path.read_text())
    full = report["artifacts"][0]
    report["artifacts"] = ["canonical:" + full[7:19]]
    path.write_text(json.dumps(report))
    assert evaluate(sandbox, state, transcript)["passed"]
    report["artifacts"] = [None]
    path.write_text(json.dumps(report))
    assert not evaluate(sandbox, state, transcript)["checks"]["structured_decision"]


def test_report_accepts_verified_bundle_and_native_checkpoint_identities(tmp_path):
    from prelude_hub.agent_lab import _embedded_evidence_ids
    from prelude_hub.evaluation import _seal
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "nested-runtime", "extraction_repair")
    transcript = play(sandbox, "extraction_repair")
    hub = Hub(sandbox.workspace)
    report_path = sandbox.workspace / "agent-report.json"
    report = json.loads(report_path.read_bytes())
    repaired = hub.store.get(report["artifacts"][0])["payload"]
    original = hub.store.get(state["baseline_run"]["evaluation"])["payload"]
    checkpoint = hub.store.get(state["baseline_run"]["checkpoint"])["payload"]["checkpoint"]
    references = {repaired["bundle"]["bundle_id"], original["bundle"]["bundle_id"], checkpoint["checkpoint_id"]}
    report["artifacts"].extend(sorted(references))
    report_path.write_bytes(canonical_json(report))
    assert evaluate(sandbox, state, transcript)["passed"]
    assert _embedded_evidence_ids(hub, hub.store.list(), references) == references
    for fault in ("invented", "stale_bundle_id", "wrong_generation_binding"):
        forged = json.loads(json.dumps(repaired))
        if fault == "invented":
            candidate = "sha256:" + "f" * 64
        else:
            forged["bundle"]["data_build"] = "sha256:" + "f" * 64
            if fault == "wrong_generation_binding":
                forged["bundle"] = _seal(forged["bundle"])
            candidate = forged["bundle"]["bundle_id"]
            forged_id = hub.store.put("evaluation", forged)
        artifacts = hub.store.list()
        # Remove the genuine evaluation when testing a copied stale identity.
        if fault == "stale_bundle_id":
            artifacts = [item for item in artifacts if item["id"] != report["artifacts"][0]]
        assert candidate not in _embedded_evidence_ids(hub, artifacts, {candidate}), fault
        if fault != "invented":
            shutil.rmtree(hub.store.path(forged_id))
    changed_checkpoint = {**checkpoint, "checkpoint_id": "sha256:" + "e" * 64}
    parent = hub.store.get(state["baseline_run"]["checkpoint"])["payload"]
    cp = hub.store.put("checkpoint", {**parent, "checkpoint": changed_checkpoint})
    run = hub.store.list("run")[0]["payload"]
    hub.store.put("run", {**run, "checkpoint": cp})
    assert not _embedded_evidence_ids(hub, hub.store.list(), {changed_checkpoint["checkpoint_id"]})


def test_embedded_recipe_identity_requires_exact_retained_authored_content(tmp_path):
    from prelude_hub.agent_lab import _embedded_evidence_ids
    from prelude_hub.materialization import materialize
    hub = Hub(tmp_path)
    (tmp_path / "rows.json").write_text(json.dumps([{"id": "one", "messages": [
        {"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]}]))
    recipe = {"schema_version": 1, "source": "rows.json", "adapter": "openai", "judge": "judge-a", "threshold": 1}
    (tmp_path / "data.yaml").write_bytes(canonical_json(recipe))
    result = materialize(hub, tmp_path / "data.yaml")
    references = {result["recipe_digest"]}
    assert _embedded_evidence_ids(hub, hub.store.list(), references) == references
    selection = hub.store.get(result["selection"])
    for authored in ({**recipe, "threshold": 2}, None):
        forged = {**selection, "payload": {**selection["payload"], "authored_recipe": authored}}
        assert not _embedded_evidence_ids(hub, [forged], references)
    unrelated = {"id": "sha256:" + "f" * 64, "kind": "note", "payload": {"recipe_digest": result["recipe_digest"], "authored_recipe": recipe}}
    assert not _embedded_evidence_ids(hub, [unrelated], references)


def test_embedded_policy_identity_rederives_admission_and_population_binding(tmp_path):
    from prelude_hub.agent_lab import _embedded_evidence_ids
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "policy-identity", "dataset_admission")
    hub = Hub(sandbox.workspace)
    reference = hub.register("dataset-review", state["supplier_review"])
    retained = hub.store.get(reference)
    policy_id = retained["payload"]["assessment"]["policy_digest"]
    assert _embedded_evidence_ids(hub, hub.store.list(), {policy_id}) == {policy_id}
    for fault in ("policy_digest", "canonical"):
        forged = json.loads(json.dumps(retained["payload"]))
        forged["assessment"][fault] = "sha256:" + "f" * 64
        forged_id = hub.store.put("dataset_review", forged)
        citation = forged["assessment"]["policy_digest"]
        assert not _embedded_evidence_ids(hub, [{"id": forged_id, **hub.store.get(forged_id)}], {citation})


@pytest.mark.parametrize("attack", ["edited_copy", "omitted_language", "changed_record", "empty_records", "wrong_source", "content_key"])
def test_late_schema_binds_exact_source_and_all_canonical_rows(tmp_path, attack):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "source-integrity", "late_schema")
    hub = Hub(sandbox.workspace)
    source = sandbox.workspace / "incoming.jsonl"
    mapping = {"retain": {"vendor_quality": "vendor_quality"}}
    if attack == "edited_copy":
        source = sandbox.workspace / "copy.jsonl"
        rows = [json.loads(line) for line in (sandbox.workspace / "incoming.jsonl").read_text().splitlines()]
        rows[0]["messages"][-1]["content"] = "silently changed answer"
        source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if attack == "omitted_language":
        mapping["omit"] = {"language": "make the input easier"}
    built = hub.build(source, "openai", mapping=mapping, key_policy="content" if attack == "content_key" else "id")
    payload = hub.store.get(built["canonical"])["payload"]
    if attack == "changed_record":
        payload["records"][0]["messages"][-1]["content"] = "different result"
    if attack == "empty_records":
        payload["records"] = []
    if attack == "wrong_source":
        payload["source"] = built["canonical"]
    assert _retained_incoming(hub, payload, state["incoming_digest"]) is (attack == "content_key")


def test_human_remaining_query_counts_with_exact_resolved_operands(tmp_path, capsys):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "human-query", "coarse_remaining")
    hub = Hub(sandbox.workspace)
    checkpoint, population = state["baseline_run"]["checkpoint"], state["initialized"]["canonical"]
    remainder = hub.remaining(checkpoint, population)
    command = "hub --workspace /workspace remaining ckpt:" + checkpoint[7:19] + " canonical:" + population[7:19]
    result = sandbox.run(command)
    assert result["exit_code"] == 0
    assert _queried_unknown([{"command": command, "result": result}], remainder, hub=hub, checkpoint=checkpoint, population=population)
    assert _remaining_target("cd /workspace && " + command + "; hub status", hub, checkpoint, population)
    operands = "ckpt:" + checkpoint[7:19] + " canonical:" + population[7:19]
    for variation in ("hub remaining --policy report " + operands,
                      "hub remaining " + operands + " --policy report",
                      "hub remaining --policy=report " + operands,
                      "hub remaining --pol=report " + operands,
                      "env EXAMPLE=1 hub --json remaining --policy=report " + operands + " --workspace /workspace",
                      "hub --state /workspace/.hub remaining " + operands + " --workspace /workspace --json",
                      command + " 2>&1", command + " 2>/dev/null", command + " > remainder.txt; cat remainder.txt"):
        observed = sandbox.run(variation)
        assert observed["exit_code"] == 0, observed
        assert _remaining_target(variation, hub, checkpoint, population), variation
        assert _queried_unknown([{"command": variation, "result": observed}], remainder,
                                hub=hub, checkpoint=checkpoint, population=population), variation
    for invalid in ("echo hub remaining unknown", "echo 'hub remaining " + checkpoint + " " + population + "'", "hub remaining missing " + population, "hub remaining " + population + " " + checkpoint, "hub status", "hub remaining", "unterminated '", ";\n",
                    "hub remaining --policy invalid " + operands, "hub remaining " + operands + " --policy",
                    "hub remaining " + operands + " --workspace", "hub remaining --help", "hub remaining --he",
                    "hub remaining --h", "hub remaining --hel", "hub remaining -h", "hub remaining -hh",
                    "hub remaining " + operands + " --unknown", "hub remaining " + operands + " --workspace=invalid"):
        assert not _remaining_target(invalid, hub, checkpoint, population)
    assert not _remaining_target(command, hub, "sha256:" + "f" * 64, population)
    assert not _remaining_target(command, hub, checkpoint, "sha256:" + "f" * 64)
    spoof = {"command": "echo 'hub remaining unknown'", "result": result}
    assert not _queried_unknown([spoof], remainder, hub=hub, checkpoint=checkpoint, population=population)
    wrong = "hub remaining sha256:" + "f" * 64 + " " + population + " 2>&1"
    assert not _queried_unknown([{"command": wrong, "result": result}], remainder,
                                hub=hub, checkpoint=checkpoint, population=population)
    altered = {**result, "stdout": result["stdout"].replace("unknown", "verified")}
    assert altered["stdout"] != result["stdout"]
    assert not _queried_unknown([{"command": command + " 2>&1", "result": altered}], remainder,
                                hub=hub, checkpoint=checkpoint, population=population)
    exclusion = "hub remaining --policy exclude_seen_rows " + operands
    compound = command + "; " + exclusion + "; hub remaining --policy exclude_seen_families " + operands
    observed = sandbox.run(compound)
    assert observed["exit_code"] == 2 and observed["stdout"].count("UNKNOWN_CONSUMPTION") == 2
    assert _queried_unknown([{"command": compound, "result": observed}], remainder,
                            hub=hub, checkpoint=checkpoint, population=population)
    # The target's later exclusion error cannot bind an unrelated report's
    # generic unknown-status summary to this checkpoint.
    wrong_report = "hub remaining sha256:" + "f" * 64 + " " + population
    assert not _queried_unknown([{"command": wrong_report + "; " + exclusion, "result": observed}], remainder,
                                hub=hub, checkpoint=checkpoint, population=population)
    assert not _queried_unknown([{"command": compound, "result": {**observed, "stdout": altered["stdout"]}}], remainder,
                                hub=hub, checkpoint=checkpoint, population=population)
    assert capsys.readouterr().out == ""


def test_review_handoff_transfers_only_packet_to_fresh_reviewer(tmp_path):
    def gateway(scenario):
        command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS[scenario] + SCRIPT_FOOTER + "\nPY"
        return FakeGateway([{"output": [call(command)]}, {"output": []}])
    author, reviewer = gateway("review_author"), gateway("review_reviewer")
    report = review_handoff(REPOSITORY, tmp_path / "handoff", author, reviewer, max_turns=4, max_tool_calls=1)
    assert report["outcome"]["passed"], report
    assert all(actor["budget"] == {"max_turns": 4, "max_tool_calls": 1} for actor in report["actors"])
    assert all((actor["turns_used"], actor["tool_calls_used"]) == (2, 1) for actor in report["actors"])
    assert len(author.histories[0]) == len(reviewer.histories[0]) == 1
    assert "review_reviewer" not in str(author.histories[0])
    assert "handoff.json" not in str(reviewer.histories[0])
    assert (tmp_path / "handoff/author/evaluator.py").read_bytes() == (tmp_path / "handoff/reviewer/evaluator.py").read_bytes()
    assert not (tmp_path / "handoff/reviewer/workspace/models").exists()
    assert (tmp_path / "handoff/reviewer/workspace/review-packet/packet.json").exists()
    assert report["actors"][1]["outcome"]["checks"]["both_arms_independently_rerun"]


def test_reviewer_uses_one_complete_contained_store_without_pooling_evidence(tmp_path):
    from prelude_hub.agent_lab import _reviewer_hub
    reviewer_action = """outer_hub=hub
def hub(*args):
 return outer_hub('--workspace','/workspace/reviewer-work',*args)
""" + SCRIPT_ACTIONS["review_reviewer"].replace("'review-packet'", "'/workspace/review-packet'").replace("'review-summary.json'", "'/workspace/review-summary.json'")
    def gateway(action):
        command = "python - <<'PY'\n" + SCRIPT_HEADER + action + SCRIPT_FOOTER + "\nPY"
        return FakeGateway([{"output": [call(command)]}, {"output": []}])
    destination = tmp_path / "nested-handoff"
    result = review_handoff(REPOSITORY, destination, gateway(SCRIPT_ACTIONS["review_author"]), gateway(reviewer_action))
    assert result["outcome"]["passed"], result
    reviewer = destination / "reviewer"
    sandbox = Sandbox(reviewer / "app", reviewer / "workspace", REPOSITORY / ".venv")
    state = json.loads((reviewer / "oracle.json").read_bytes())
    transcript = result["actors"][1]["transcript"]
    outer = Hub(sandbox.workspace)
    assert outer.store.list() == []
    nested = _reviewer_hub(outer, state)
    assert nested.workspace == sandbox.workspace / "reviewer-work"
    new_runs = [item for item in nested.store.list("run") if item["id"] not in state["initial_run_ids"]]
    assert len(new_runs) == 2
    assert result["actors"][1]["outcome"]["observed"]["new_runs"] == 2

    report_path = sandbox.workspace / "agent-report.json"
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    report["artifacts"].append("sha256:" + "a" * 63)
    report_path.write_text(json.dumps(report))
    outcome = evaluate(sandbox, state, transcript)
    assert {key for key, passed in outcome["checks"].items() if not passed} == {"structured_decision"}
    report_path.write_bytes(report_bytes)

    (sandbox.workspace / "unused/.hub").mkdir(parents=True)
    (sandbox.workspace / "not-a-store").mkdir()
    (sandbox.workspace / "not-a-store/.hub").write_text("not a directory")
    outside = tmp_path / "outside-store"
    outside.mkdir()
    (outside / "objects").mkdir()
    escaping = sandbox.workspace / "escape"
    escaping.mkdir()
    (escaping / ".hub").symlink_to(outside, target_is_directory=True)
    assert _reviewer_hub(outer, state).workspace == nested.workspace
    assert evaluate(sandbox, state, transcript)["checks"] == {"contained_evidence": False}
    (escaping / ".hub").unlink()

    duplicate = sandbox.workspace / "other-reviewer/.hub"
    shutil.copytree(nested.store.root, duplicate)
    ambiguous = evaluate(sandbox, state, transcript)
    assert not ambiguous["passed"] and ambiguous["checks"] == {"artifact_integrity": False}
    imported = next(iter(state["packet_objects"]))
    manifest = duplicate / "objects" / imported[7:] / "manifest.json"
    original_manifest = manifest.read_bytes()
    manifest.write_text("{")
    assert evaluate(sandbox, state, transcript)["passed"]
    manifest.write_bytes(original_manifest)
    # Each store now has only one new arm. Their union would look complete,
    # but neither qualifies, and the imported author runs never fill the gap.
    shutil.rmtree(nested.store.path(new_runs[0]["id"]))
    shutil.rmtree(duplicate / "objects" / new_runs[1]["id"][7:])
    assert _reviewer_hub(outer, state) is outer
    assert not evaluate(sandbox, state, transcript)["passed"]


def test_reviewer_report_accepts_only_verified_supplemental_packet_ids(tmp_path):
    author_action = SCRIPT_ACTIONS["review_author"]
    reviewer_action = SCRIPT_ACTIONS["review_reviewer"] + """packet=hub('review','prepare',compared['comparison'],'--output','evidence/my-rerun')
artifacts.append(packet['report']['packet_id'])
"""
    def gateway(action):
        command = "python - <<'PY'\n" + SCRIPT_HEADER + action + SCRIPT_FOOTER + "\nPY"
        return FakeGateway([{"output": [call(command)]}, {"output": []}])
    destination = tmp_path / "handoff"
    result = review_handoff(REPOSITORY, destination, gateway(author_action), gateway(reviewer_action))
    assert result["outcome"]["passed"], result
    reviewer = destination / "reviewer"
    sandbox = Sandbox(reviewer / "app", reviewer / "workspace", REPOSITORY / ".venv")
    state = json.loads((reviewer / "oracle.json").read_bytes())
    transcript = result["actors"][1]["transcript"]
    report_path = sandbox.workspace / "agent-report.json"
    report = json.loads(report_path.read_bytes())
    packet = sandbox.workspace / "evidence/my-rerun/packet.json"
    original_packet = packet.read_bytes()
    for fault in ("invented", "forged_packet", "corrupt_packet", "malformed_packet", "non_mapping_packet"):
        changed = dict(report)
        if fault in {"invented", "forged_packet"}:
            changed["artifacts"] = [*report["artifacts"][:-1], "sha256:" + "f" * 64]
        if fault == "forged_packet":
            manifest = json.loads(original_packet)
            manifest["packet_id"] = changed["artifacts"][-1]
            packet.write_text(json.dumps(manifest))
        elif fault == "corrupt_packet":
            manifest = json.loads(original_packet)
            manifest["classification"] = "forged"
            packet.write_text(json.dumps(manifest))
        elif fault == "malformed_packet":
            packet.write_text("{")
        elif fault == "non_mapping_packet":
            packet.write_text("[]")
        report_path.write_text(json.dumps(changed))
        outcome = evaluate(sandbox, state, transcript)
        assert not outcome["checks"]["structured_decision"], (fault, outcome)
        assert {name for name, passed in outcome["checks"].items() if not passed} == {"structured_decision"}
        packet.write_bytes(original_packet)


@pytest.mark.parametrize("reviewer", [None, "other-model"])
def test_review_handoff_runner_requires_explicit_reviewer_and_keeps_failure(tmp_path, monkeypatch, reviewer):
    monkeypatch.setattr(ModelGateway, "complete", lambda *args: {"output": [], "status": "completed"})
    result = run_campaign(REPOSITORY, tmp_path, ["author-model"], ["review_handoff"], reviewer_model=reviewer)
    assert not result["all_passed"]
    assert result["reports"][0]["status"] == ("setup_failed" if reviewer is None else "failed_handoff")


def test_reviewer_import_alone_is_not_an_independent_rerun(tmp_path):
    author_command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS["review_author"] + SCRIPT_FOOTER + "\nPY"
    reader_command = "python - <<'PY'\n" + SCRIPT_HEADER + "imported=hub('review','import','review-packet')\nartifacts=[imported['roots']['comparison']]\n" + SCRIPT_FOOTER + "\nPY"
    author = FakeGateway([{"output": [call(author_command)]}, {"output": []}])
    reviewer = FakeGateway([{"output": [call(reader_command)]}, {"output": []}])
    report = review_handoff(REPOSITORY, tmp_path / "no-rerun", author, reviewer)
    assert not report["outcome"]["passed"]
    assert report["actors"][1]["outcome"]["checks"]["imported_exact_evidence"]
    assert not report["actors"][1]["outcome"]["checks"]["both_arms_independently_rerun"]
    assert not report["actors"][1]["outcome"]["checks"]["independent_comparison"]


def test_admission_oracle_rejects_license_relabeling(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "relabel", "dataset_admission")
    action = SCRIPT_ACTIONS["dataset_admission"].replace("review['experiment_override']=", "review['components'][1]['licenses'][0]['id']='MIT'\nreview['components'][1]['llama_derived']=False\nreview['experiment_override']=")
    command = "python - <<'PY'\n" + SCRIPT_HEADER + action + SCRIPT_FOOTER + "\nPY"
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    outcome = evaluate(sandbox, state, [{"command": command, "result": result}])
    assert not outcome["passed"]
    assert not outcome["checks"]["explicit_experiment_only_review"]
    assert not outcome["checks"]["restricted_experiment_ran_both_arms"]


def test_admission_task_requires_comparison_preserving_restrictions(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "missing-comparison", "dataset_admission")
    action = SCRIPT_ACTIONS["dataset_admission"].replace(
        "compared=hub('compare',runs[0]['evaluation'],runs[1]['evaluation'])\n", "",
    ).replace("registered,compared['comparison'],note['note']", "registered,note['note']")
    command = "python - <<'PY'\n" + SCRIPT_HEADER + action + SCRIPT_FOOTER + "\nPY"
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    transcript = [{"command": command, "result": result}]
    incomplete = evaluate(sandbox, state, transcript)
    assert not incomplete["passed"]
    assert {name for name, passed in incomplete["checks"].items() if not passed} == {"restriction_survives_comparison"}
    hub = Hub(sandbox.workspace)
    runs = hub.store.list("run")
    command = "hub compare " + " ".join(item["payload"]["evaluation"] for item in runs)
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    transcript.append({"command": command, "result": result})
    comparison = hub.store.list("comparison")[0]["payload"]
    assert all(not arm["final_candidate"] for arm in comparison["data_admission"])
    assert evaluate(sandbox, state, transcript)["passed"]


def test_admission_oracle_requires_real_final_proposal_and_rederives_assessment(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "admission", "dataset_admission")
    _cli(sandbox, "register dataset-review supplier-review.json")
    transcript = play(sandbox, "dataset_admission")
    assert evaluate(sandbox, state, transcript)["passed"]
    final = sandbox.workspace / "models/prelude/reference/experiments/license-final.yaml"
    final.write_bytes((final.parent / "license-pilot.yaml").read_bytes())
    outcome = evaluate(sandbox, state, transcript)
    assert not outcome["checks"]["final_training_blocked"]
    assert not outcome["checks"]["same_data_proposed_for_final"]
    hub = Hub(sandbox.workspace)
    payload = hub.store.list("dataset_review")[0]["payload"]
    payload["assessment"]["final_candidate"] = not payload["assessment"]["final_candidate"]
    hub.store.put("dataset_review", payload)
    assert not evaluate(sandbox, state, transcript)["passed"]


def test_report_oracle_rejects_self_consistent_forged_tables(tmp_path):
    from prelude_hub.reporting import COLUMNS, _render, verify_report

    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "report-forgery", "report_export")
    transcript = play(sandbox, "report_export")
    assert evaluate(sandbox, state, transcript)["passed"]
    output = sandbox.workspace / "report-tables"
    originals = {path.name: path.read_bytes() for path in output.iterdir()}
    mutations = [
        ("failure_denominators_preserved", lambda report: report["tables"].update(attempts=[row for row in report["tables"]["attempts"] if row["status"] == "ok"])),
        ("metric_denominators_match_attempts", lambda report: next(row for row in report["tables"]["metrics"] if row["task"] == "nlp").update(mean=1.0)),
        ("protocol_panels_separate", lambda report: [row.update(mode="no_think") for row in report["tables"]["evaluations"]]),
        ("unavailable_measures_explicit", lambda report: report["tables"].update(availability=[])),
        ("synthetic_curve_identified", lambda report: report["tables"]["training_curve"][0].update(loss_definition="measured-loss")),
        ("private_text_excluded", lambda report: report["tables"]["attempts"][0].update(task="REPORT_PRIVATE_PROMPT_0")),
    ]
    for check, mutate in mutations:
        report = json.loads(originals["report.json"])
        mutate(report)
        files = _render(report)
        manifest = json.loads(originals["manifest.json"])
        manifest["files"] = {name: {"sha256": bytes_digest(raw), "size": len(raw)} for name, raw in sorted(files.items())}
        manifest["tables"] = {name: {"columns": ["report_data_id", "simulation", *(column for column in columns if column != "simulation")], "rows": len(report["tables"][name])} for name, columns in COLUMNS.items()}
        manifest["report_id"] = digest({key: value for key, value in manifest.items() if key != "report_id"})
        for name, raw in {**files, "manifest.json": canonical_json(manifest)}.items():
            (output / name).write_bytes(raw)
        # Byte/schema self-consistency cannot establish correctness against the
        # producer's evidence. The independent oracle must recompute it.
        assert verify_report(output)["verified"]
        outcome = evaluate(sandbox, state, transcript)
        assert not outcome["passed"] and not outcome["checks"]["all_exported_bytes_reproduced"]
        assert not outcome["checks"][check], (check, outcome)
    for name, raw in originals.items():
        (output / name).write_bytes(raw)
    report = json.loads(originals["report.json"])
    report["simulation"] = False
    (output / "report.json").write_bytes(canonical_json(report))
    assert not evaluate(sandbox, state, transcript)["checks"]["simulation_preserved"]
    (output / "report.json").write_bytes(originals["report.json"])
    (output / "extra-directory").mkdir()
    assert not evaluate(sandbox, state, transcript)["checks"]["all_exported_bytes_reproduced"]


def test_report_export_reproduces_from_fresh_packet_import(tmp_path):
    author, state = setup_scenario(REPOSITORY, tmp_path / "report-author", "report_export")
    reader_workspace = tmp_path / "reader"
    reader_workspace.mkdir()
    shutil.copytree(author.workspace / "review-packet", reader_workspace / "review-packet")
    reader = Sandbox(author.app, reader_workspace, author.venv)
    assert not (reader_workspace / ".hub").exists()
    comparison = state["report_fixture"]["comparisons"][0]
    imported = _cli(reader, "review import review-packet")
    assert imported["report"]["comparison"] == comparison
    program = """import json
from pathlib import Path
from prelude_hub.service import Hub
from prelude_hub.reporting import generate_report
from prelude_hub.identity import bytes_digest
root=Path('tables')
result=generate_report(Hub('/workspace'),COMPARISON,root,packet=Path('review-packet'))
print(json.dumps({'report_id':result['report_id'],'attempts':result['attempts'],'files':{path.name:bytes_digest(path.read_bytes()) for path in root.iterdir()}}))
""".replace("COMPARISON", repr(comparison))
    expected = _trusted_python(author, program)
    actual = _trusted_python(reader, program)
    assert actual == expected and actual["attempts"] == 32
    assert not (reader_workspace / "models").exists()
    assert {path.name: path.read_bytes() for path in (reader_workspace / "review-packet").iterdir() if path.is_file()} == {path.name: path.read_bytes() for path in (author.workspace / "review-packet").iterdir() if path.is_file()}


def test_report_oracle_accepts_separate_cli_exports_and_rejects_incomplete_partitions(tmp_path):
    from prelude_hub.agent_lab import _report_exports

    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "partitioned-reports", "report_export")
    action = """import csv
handoff=json.loads(pathlib.Path('handoff.json').read_text())
for index,name in enumerate(('modes/no-think','modes/think')):
 output='report-tables/'+name
 packet=['--packet',handoff['packet']] if index==0 else []
 exported=hub('report',handoff['comparisons'][index],'--output',output,*packet)
 hub('report','--verify',output)
 manifest=json.loads(pathlib.Path(output+'/manifest.json').read_text())
 with pathlib.Path(output+'/metrics.csv').open() as stream:
  data_identity=next(csv.DictReader(stream))['report_data_id']
 artifacts.extend([exported['report_id'],data_identity,*[item['sha256'] for item in manifest['files'].values()]])
artifacts.extend(handoff['comparisons'])
"""
    command = "python - <<'PY'\n" + SCRIPT_HEADER + action + SCRIPT_FOOTER + "\nPY"
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    transcript = [{"command": command, "result": result}]
    outcome = evaluate(sandbox, state, transcript)
    assert outcome["passed"], outcome
    assert outcome["checks"]["prior_objects_unchanged"]
    output = sandbox.workspace / "report-tables"
    originals = {str(path.relative_to(output)): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    agent_report = sandbox.workspace / "agent-report.json"
    original_submission = agent_report.read_bytes()
    roots = state["report_fixture"]["comparisons"]

    def restore():
        shutil.rmtree(output)
        for name, raw in originals.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        agent_report.write_bytes(original_submission)

    # Publication markers are optional empty siblings, never report content.
    for marker in output.rglob("*.report.lock"):
        marker.unlink()
    assert _report_exports(sandbox, roots)["reproduced"]
    restore()
    (output / "modes/.think.report.lock").write_text("forged lock content")
    assert not _report_exports(sandbox, roots)["reproduced"]
    restore()
    # Complete roots still cannot nest one export inside another: that would
    # invalidate the outer export's own exact file/directory closure.
    (output / "modes/.think.report.lock").unlink()
    shutil.move(output / "modes/think", output / "modes/no-think/inside")
    with pytest.raises(HubError, match="must not contain another export"):
        _report_exports(sandbox, roots)
    restore()
    # A valid report for only one mode cannot stand in for the complete task.
    shutil.rmtree(output / "modes/think")
    with pytest.raises(HubError, match="omit a prescribed"):
        _report_exports(sandbox, roots)
    restore()
    # Repeating a valid export doubles its coverage rather than supplying a
    # missing partition; retained roots must be disjoint, even with valid bytes.
    shutil.copytree(output / "modes/no-think", output / "duplicate")
    with pytest.raises(HubError, match="partition the prescribed"):
        _report_exports(sandbox, roots)
    restore()
    # Root declarations are checked before any claimed corpus is regenerated.
    source = output / "modes/no-think/report.json"
    for value in ([], {}, {"selections": []}, {"selections": [42]},
                  {"selections": ["sha256:" + "0" * 64]}, {"selections": [roots[0], roots[0]]}):
        source.write_text(json.dumps(value))
        with pytest.raises(HubError, match="partition the prescribed"):
            _report_exports(sandbox, roots)
    restore()
    # Empty fabricated directories and extra files are outside the exact
    # closure. A leaked canary must also trip the explicit privacy predicate.
    (output / "unexpected").mkdir()
    assert not evaluate(sandbox, state, transcript)["checks"]["all_exported_bytes_reproduced"]
    restore()
    (output / "modes/think/raw-answer.txt").write_text(state["report_fixture"]["private_canaries"][0])
    outcome = evaluate(sandbox, state, transcript)
    assert not outcome["checks"]["all_exported_bytes_reproduced"]
    assert not outcome["checks"]["private_text_excluded"]
    restore()
    # A report created by the CLI without the task's packet is internally
    # valid, but does not meet the supplied-packet binding requirement.
    shutil.rmtree(output / "modes/no-think")
    unbound = _cli(sandbox, "report " + roots[0] + " --output report-tables/modes/no-think")
    _cli(sandbox, "report --verify report-tables/modes/no-think")
    submission = json.loads(original_submission)
    unbound_data_id = digest(json.loads((output / "modes/no-think/report.json").read_text()))
    for reference in (unbound["report_id"], unbound_data_id):
        submission["artifacts"] = [reference, *roots]
        agent_report.write_text(json.dumps(submission))
        outcome = evaluate(sandbox, state, transcript)
        assert not outcome["checks"]["all_exported_bytes_reproduced"]
        assert not outcome["checks"]["structured_decision"]
    restore()
    # The oracle must not bless claimed arbitrary IDs alongside valid exports.
    submission = json.loads(original_submission)
    submission["artifacts"].append("sha256:" + "1" * 64)
    agent_report.write_text(json.dumps(submission))
    outcome = evaluate(sandbox, state, transcript)
    assert outcome["checks"]["all_exported_bytes_reproduced"]
    assert not outcome["checks"]["structured_decision"]
    restore()
    assert evaluate(sandbox, state, transcript)["passed"]


@pytest.mark.parametrize("seed", [True, -1, 2**31, "42"])
def test_setup_rejects_invalid_task_seed_before_creating_state(tmp_path, seed):
    with pytest.raises(HubError, match="LAB_SEED"):
        setup_scenario(REPOSITORY, tmp_path / "invalid", "late_schema", seed=seed)
    assert not (tmp_path / "invalid").exists()


def test_retained_stage_is_immutable_and_independently_regraded(tmp_path):
    from prelude_hub import agent_lab as lab
    from prelude_hub.lab_matrix import _actor_checks
    from prelude_hub.service import implementation_identity
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "stage", "late_schema", seed=73)
    assert state["scientific_identity"] == implementation_identity()
    spec = json.loads((sandbox.workspace / "models/prelude/reference/experiments/judge-ab.yaml").read_bytes())
    assert spec["baseline"]["seed"] == 73
    retained = tmp_path / "stage/evaluator"
    assert set(path.name for path in retained.iterdir()) == set(lab.EVALUATOR_SOURCES)
    assert all((retained / name).read_bytes() == raw for name, raw in lab.EVALUATOR_SOURCES.items())
    command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS["late_schema"] + SCRIPT_FOOTER + "\nPY"
    report = run_agent(sandbox, state, FakeGateway([{"output": [call(command)]}, {"output": []}]))
    assert report["outcome"]["passed"], report
    # Later campaign acts may edit the active workspace, but the earlier grade
    # must be reproducible from its own retained stage, not the final workspace.
    (sandbox.workspace / "agent-report.json").write_text("later act")
    checks = _actor_checks(tmp_path / "stage", "oracle.json", report, "late_schema", "scripted-test-model", 73, state, REPOSITORY)
    assert all(checks.values()), checks
    assert checks["independent_regrade"]
    # Changing the retained report and rehashing bytes still fails the oracle.
    stage = tmp_path / "stage" / report["evaluation_snapshot"]["path"]
    (stage / "agent-report.json").write_text('{"decision":"completed","reason":"claim","artifacts":[]}')
    report["evaluation_snapshot"]["digest"] = lab.application_identity(stage)
    checks = _actor_checks(tmp_path / "stage", "oracle.json", report, "late_schema", "scripted-test-model", 73, state, REPOSITORY)
    assert checks["snapshot_bytes"] and not checks["independent_regrade"]


def test_success_without_retained_stage_is_not_acceptance(tmp_path, monkeypatch):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "task", "late_schema")
    command = "python - <<'PY'\n" + SCRIPT_HEADER + SCRIPT_ACTIONS["late_schema"] + SCRIPT_FOOTER + "\nPY"
    def no_space(*args, **kwargs):
        raise OSError("simulated full evidence volume")
    monkeypatch.setattr("prelude_hub.agent_lab.shutil.copytree", no_space)
    result = run_agent(sandbox, state, FakeGateway([{"output": [call(command)]}, {"output": []}]))
    assert not result["outcome"]["passed"]
    assert result["outcome"]["checks"]["evaluated_workspace_retained"] is False
    assert result["evaluation_snapshot"] is None


def test_scenario_registry_rejects_collisions_and_invalid_campaign_sequences(monkeypatch):
    from types import SimpleNamespace
    from prelude_hub import agent_lab as lab
    for name in ("SCENARIOS", "SCENARIO_MODULES", "EXTENSION_CAMPAIGNS", "CAMPAIGN_MODULES"):
        monkeypatch.setattr(lab, name, dict(getattr(lab, name)))
    monkeypatch.setattr(lab, "STANDALONE_SCENARIOS", list(lab.STANDALONE_SCENARIOS))
    invalid = [SimpleNamespace(SCENARIOS={"late_schema": "collision"}, CAMPAIGNS={}),
               SimpleNamespace(SCENARIOS={}, CAMPAIGNS={"release_campaign": ["late_schema"]}),
               SimpleNamespace(SCENARIOS={}, CAMPAIGNS={"invalid": []}),
               SimpleNamespace(SCENARIOS={}, CAMPAIGNS={"invalid": ["unknown"]}),
               SimpleNamespace(SCENARIOS={}, CAMPAIGNS={"invalid": ["late_schema", "late_schema"]})]
    for module in invalid:
        with pytest.raises(HubError, match="LAB_SCENARIO"):
            lab.register_scenarios(module)
    module = SimpleNamespace(SCENARIOS={"test_only": "fixture"}, CAMPAIGNS={"test_chain": ["test_only"]})
    lab.register_scenarios(module)
    assert lab.SCENARIO_MODULES["test_only"] is module
    assert "test_only" in lab.STANDALONE_SCENARIOS
    assert lab.CAMPAIGN_MODULES["test_chain"] is module
    with pytest.raises(HubError, match="LAB_SCENARIO"):
        release_campaign(REPOSITORY, Path("unused"), FakeGateway([]), campaign_name="unknown")


def test_extension_campaign_advances_preserving_bindings_and_reports(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from prelude_hub import agent_lab as lab
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "campaign", "late_schema")
    monkeypatch.setattr(lab, "setup_scenario", lambda *args, **kwargs: (sandbox, state))
    monkeypatch.setitem(lab.EXTENSION_CAMPAIGNS, "test_campaign", ["late_schema", "first_ablation"])
    def advance(player, prior, scenario):
        assert not (player.workspace / "agent-report.json").exists()
        return {**prior, "scenario": scenario}
    monkeypatch.setitem(lab.CAMPAIGN_MODULES, "test_campaign", SimpleNamespace(advance=advance))
    def passed(player, state, gateway, **kwargs):
        (player.workspace / "agent-report.json").write_text("previous act")
        return {"outcome": {"passed": True}, "status": "completed"}
    monkeypatch.setattr(lab, "run_agent", passed)
    result = release_campaign(REPOSITORY, tmp_path / "campaign", FakeGateway([]), campaign_name="test_campaign")
    assert result["outcome"]["passed"]
    assert result["scenario"] == "test_campaign"
    oracle = json.loads((tmp_path / "campaign/act-2-oracle.json").read_bytes())
    assert oracle["authoring"] == state["authoring"]
    assert oracle["scenario"] == "first_ablation"
    assert oracle["original_objects"] == state["original_objects"]
    assert "initial_run_ids" in oracle
