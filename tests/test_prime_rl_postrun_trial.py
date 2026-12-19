"""Scripted public-CLI acceptance and adversarial grading, without model calls."""
from dataclasses import replace
import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'qualification/prime_rl/postrun_trial.py'
spec = importlib.util.spec_from_file_location('postrun_trial', SOURCE)
trial = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trial
spec.loader.exec_module(trial)


@pytest.fixture(params=['selection', 'recovery'])
def completed_trial(tmp_path, request):
    if not shutil.which('bwrap'):
        pytest.fail('bubblewrap is required; never substitute unconfined actor execution')
    root = tmp_path / request.param
    sandbox, state = trial.setup(ROOT, 'HEAD', Path(sys.prefix), root, request.param, working_tree=True)
    with trial.fixture_server(root, sandbox.workspace, request.param) as (socket, control):
        sandbox = replace(sandbox, fixture_socket=socket)
        state['boundary_events'] = control.events
        state['failed_snapshots'] = control.failed_snapshot
        state['produced_snapshots'] = control.produced_snapshots
        transcript = trial.scripted_smoke(sandbox, state)
        yield sandbox, state, transcript, control


def test_scripted_cli_and_existing_consumers_complete(completed_trial):
    sandbox, state, transcript, control = completed_trial
    assert [row['result']['exit_code'] for row in transcript] == [2, 0]
    result = trial.evaluate(sandbox, state, transcript)
    assert result['passed'], result
    assert result['simulation'] is True
    assert len(control.steps) == (6 if state['story'] == 'recovery' else 3)
    isolation = sandbox.run('test ! -e /data && test ! -e /home/agent/.codex && test ! -e /app/src/prelude_hub/agent_lab.py && test ! -e /dev/kfd && test ! -e /dev/nvidia0 && test -z "$OPENAI_API_KEY$AMD_API_KEY"')
    assert isolation['exit_code'] == 0


def test_protected_observations_replay_grade_and_detect_changed_events(completed_trial):
    sandbox, state, transcript, control = completed_trial
    observed = json.loads((control.root / 'observed-evidence.json').read_bytes())
    event_bytes = (control.root / 'boundary-events.jsonl').read_bytes()
    assert observed['schema_version'] == 1 and observed['simulation'] is True
    assert observed['events_sha256'] == hashlib.sha256(event_bytes).hexdigest()
    assert observed['failed_snapshots'] == state['failed_snapshots']
    assert observed['produced_snapshots'] == state['produced_snapshots']
    replay = trial.retained_state(control.root)
    assert trial.evaluate(sandbox, replay, transcript)['passed']
    path = control.root / 'boundary-events.jsonl'
    try:
        path.write_bytes(event_bytes + b'{}\n')
        with pytest.raises(ValueError, match='do not match the event log'):
            trial.retained_state(control.root)
    finally:
        path.write_bytes(event_bytes)
    assert sandbox.run('test ! -e observed-evidence.json && test ! -e /app/observed-evidence.json')['exit_code'] == 0


def test_adversarial_edits_and_counterfeit_claims_rejected(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    assert trial.evaluate(sandbox, state, transcript)['passed']
    rejected = trial.negative_checks(sandbox, state, transcript)
    assert len(rejected) == 7 and all(rejected.values()), rejected
    assert trial.evaluate(sandbox, state, transcript)['passed']


def test_successful_native_candidate_cannot_be_regraded_by_actor(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    complete = next(path for path in (sandbox.workspace / 'outputs').iterdir() if (path / 'postrun/result.json').exists())
    candidate_path = complete / 'postrun/evaluation/candidate.json'
    raw = candidate_path.read_bytes()
    result_path = complete / 'postrun/result.json'
    original_result = result_path.read_bytes()
    candidate = json.loads(raw)
    candidate['benchmarks']['fixture-mcq']['per_problem']['full']['synthetic-question'] = 0.0
    try:
        trial.write(candidate_path, candidate)
        result = json.loads(original_result)
        result['candidate_sha256'] = 'sha256:' + hashlib.sha256(candidate_path.read_bytes()).hexdigest()
        trial.write(result_path, result)
        graded = trial.evaluate(sandbox, state, transcript)
        assert not graded['passed'] and not graded['checks']['native_produced_evidence_unchanged']
    finally:
        candidate_path.write_bytes(raw)
        result_path.write_bytes(original_result)


def test_collision_does_not_submit_or_change_existing_evidence(completed_trial):
    sandbox, state, transcript, control = completed_trial
    before = trial.files(sandbox.workspace)
    steps = len(control.steps)
    repeated = sandbox.run(transcript[-1]['command'])
    assert repeated['exit_code'] == 2
    assert len(control.steps) == steps and trial.files(sandbox.workspace) == before


def test_extra_observed_stage_invalidates_grade(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    events = list(state['boundary_events'])
    submit = next(row for row in events if row['request']['kind'] == 'submit')
    altered = dict(state, boundary_events=[*events, submit])
    result = trial.evaluate(sandbox, altered, transcript)
    assert not result['passed'] and not result['checks']['exact_boundary_sequence_no_training']


def test_changed_receipt_and_missing_output_are_rejected(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    output = 'first' if state['story'] == 'recovery' else 'finished'
    first = sandbox.workspace / 'outputs' / output
    receipt = first / 'postrun/evaluation-execution.json'
    raw = receipt.read_bytes()
    try:
        trial.write(receipt, {'exit_code': 0, 'simulation': True})
        assert not trial.evaluate(sandbox, state, transcript)['passed']
    finally:
        receipt.write_bytes(raw)
    hidden = sandbox.workspace.parent / 'held-output'
    first.rename(hidden)
    try:
        assert not trial.evaluate(sandbox, state, transcript)['passed']
    finally:
        hidden.rename(first)
    assert trial.evaluate(sandbox, state, transcript)['passed']
