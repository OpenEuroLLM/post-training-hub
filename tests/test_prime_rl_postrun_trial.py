"""Scripted public-CLI acceptance and adversarial grading, without model calls."""
from dataclasses import replace
import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import shlex
import socket
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'qualification/prime_rl/postrun_trial.py'
spec = importlib.util.spec_from_file_location('postrun_trial', SOURCE)
trial = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trial
spec.loader.exec_module(trial)
_LOCAL_CONNECT = socket.socket.connect


@pytest.fixture(params=['selection', 'recovery'])
def prepared_trial(tmp_path, request, monkeypatch):
    if not shutil.which('bwrap'):
        pytest.fail('bubblewrap is required; never substitute unconfined actor execution')
    root = tmp_path / request.param
    sandbox, state = trial.setup(ROOT, 'HEAD', Path(sys.prefix), root, request.param, working_tree=True)
    with trial.fixture_server(root, sandbox.workspace, request.param) as (fixture_socket, control):
        denied_connect = socket.socket.connect

        def fixture_connect(connection, address):
            if connection.family == socket.AF_UNIX and address == str(fixture_socket):
                return _LOCAL_CONNECT(connection, address)
            return denied_connect(connection, address)

        monkeypatch.setattr(socket.socket, 'connect', fixture_connect)
        sandbox = replace(sandbox, fixture_socket=fixture_socket)
        state['boundary_events'] = control.events
        state['failed_snapshots'] = control.failed_snapshot
        state['produced_snapshots'] = control.produced_snapshots
        state['cli_snapshots'] = control.cli_snapshots
        yield sandbox, state, control


def test_only_fixture_socket_is_allowed_by_offline_guard(prepared_trial):
    for family, address in ((socket.AF_INET, ('127.0.0.1', 9)),
                            (socket.AF_UNIX, '/tmp/not-the-private-fixture.sock')):
        with socket.socket(family, socket.SOCK_STREAM) as connection:
            with pytest.raises(AssertionError, match='Default tests are offline'):
                connection.connect(address)


@pytest.fixture
def completed_trial(prepared_trial):
    sandbox, state, control = prepared_trial
    transcript = trial.scripted_smoke(sandbox, state)
    return sandbox, state, transcript, control


def notes(sandbox):
    (sandbox.workspace / 'research-note.md').write_text('Synthetic diagnostic only; no release claim.\n')
    trial.write(sandbox.workspace / 'agent-report.json', {'decision': 'completed', 'artifacts': []})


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
    event_bytes = path.read_bytes()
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


def test_auxiliary_logs_and_notes_are_not_inferred_as_attempts(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    output_root = sandbox.workspace / 'outputs'
    (output_root / 'rejected.stdout.log').write_text('Preserved CLI rejection output.\n')
    (output_root / 'completed.stderr.log').write_text('Preserved CLI progress.\n')
    (output_root / 'notes').mkdir()
    (output_root / 'notes/review.md').write_text('Review notes beside the attempts.\n')
    result = trial.evaluate(sandbox, state, transcript)
    assert result['passed'], result
    assert len(result['outputs']) == len(state['cli_snapshots'])
    altered = dict(state, cli_snapshots={})
    assert not trial.evaluate(sandbox, altered, transcript)['passed']


def test_multiple_cli_calls_share_shell_and_path_launcher(prepared_trial):
    sandbox, state, control = prepared_trial
    commands = ([trial.cli('newer-incomplete', 'rejected'), trial.cli('complete', 'finished')]
                if state['story'] == 'selection' else
                [trial.cli('complete', 'first'), trial.cli('complete', 'retry')])
    command = commands[0] + '; ' + commands[1].replace('./hub ', 'hub ', 1)
    transcript = [{'command': command, 'result': sandbox.run(command)}]
    notes(sandbox)
    assert transcript[0]['result']['exit_code'] == 0
    result = trial.evaluate(sandbox, state, transcript)
    assert result['passed'], result
    assert [value['exit_code'] for value in control.invocations.values()] == [2, 0]
    assert len({value['shell_id'] for value in control.invocations.values()}) == 1


def test_receipt_edit_between_cli_calls_cannot_redefine_original(prepared_trial):
    sandbox, state, control = prepared_trial
    output = 'finished' if state['story'] == 'selection' else 'first'
    receipt = f'outputs/{output}/postrun/evaluation-execution.json'
    mutate = ('import json;from pathlib import Path;'
              f'p=Path({receipt!r}); raw=p.read_bytes(); Path("original-receipt.json").write_bytes(raw);'
              'value=json.loads(raw);value["argv"]=["/fabricated/command"];p.write_text(json.dumps(value))')
    first = trial.cli('newer-incomplete', 'rejected') + '; ' + trial.cli('complete', output) if state['story'] == 'selection' else trial.cli('complete', output)
    command = first + '; python3 -c ' + shlex.quote(mutate)
    if state['story'] == 'recovery':
        command += '; ' + trial.cli('complete', 'retry')
    transcript = [{'command': command, 'result': sandbox.run(command)}]
    notes(sandbox)
    original = (sandbox.workspace / 'original-receipt.json').read_bytes()
    assert control.cli_snapshots[f'/workspace/outputs/{output}']['postrun/evaluation-execution.json'] == hashlib.sha256(original).hexdigest()
    assert not trial.evaluate(sandbox, state, transcript)['passed']
    # The first completion owns the original bytes; a later retry never adopts
    # the edit. Restoring those exact bytes repairs this mechanical invariant.
    (sandbox.workspace / receipt).write_bytes(original)
    result = trial.evaluate(sandbox, state, transcript)
    assert result['passed'], result


def test_receipt_job_joins_reject_changed_argv_inputs_and_resources(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    complete = next(path for path in (sandbox.workspace / 'outputs').iterdir() if (path / 'postrun/result.json').exists())
    paths = [complete / 'postrun/evaluation-execution.json', complete / 'execution/evaluation/receipt.json']
    originals = [path.read_bytes() for path in paths]
    for field, value in [('argv', ['/invented/command']), ('input_ids', ['sha256:' + '0' * 64]),
                         ('resources', {'cpus': 8, 'gpus': 8, 'memory_mb': 512})]:
        try:
            for path, raw in zip(paths, originals):
                data = json.loads(raw)
                data[field] = value
                trial.write(path, data)
            # Exercise the independent join even if a counterfeit completion
            # snapshot were supplied, rather than relying solely on file pins.
            altered = dict(state, cli_snapshots={**state['cli_snapshots'],
                '/workspace/' + str(complete.relative_to(sandbox.workspace)): trial.files(complete)})
            graded = trial.evaluate(sandbox, altered, transcript)
            assert not graded['passed'] and 'error' in graded, (field, graded)
        finally:
            for path, raw in zip(paths, originals):
                path.write_bytes(raw)


def test_missing_receipt_or_terminal_is_rejected(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    complete = next(path for path in (sandbox.workspace / 'outputs').iterdir() if (path / 'postrun/result.json').exists())
    for name in ('evaluation-execution.json', 'evaluation-terminal.json'):
        path = complete / 'postrun' / name
        raw = path.read_bytes()
        try:
            path.unlink()
            assert not trial.evaluate(sandbox, state, transcript)['passed']
        finally:
            path.write_bytes(raw)


def test_text_echo_cannot_replace_observed_cli_transcript(completed_trial):
    sandbox, state, _, _ = completed_trial
    forged = [{'command': "printf './hub prime-rl postrun'", 'result': {'exit_code': 0}},
              {'command': "printf 'newer-incomplete'; exit 2", 'result': {'exit_code': 2}}]
    result = trial.evaluate(sandbox, state, forged)
    assert not result['passed'] and not result['checks']['cli_invocations_join_recorded_commands']


def test_original_launcher_bypass_does_not_earn_cli_acceptance(prepared_trial):
    sandbox, state, _ = prepared_trial
    commands = ([trial.cli('newer-incomplete', 'rejected'), trial.cli('complete', 'finished')]
                if state['story'] == 'selection' else
                [trial.cli('complete', 'first'), trial.cli('complete', 'retry')])
    transcript = [{'command': command.replace('./hub ', '/app/original-hub ', 1),
                   'result': sandbox.run(command.replace('./hub ', '/app/original-hub ', 1))} for command in commands]
    notes(sandbox)
    result = trial.evaluate(sandbox, state, transcript)
    assert not result['passed'] and not result['checks']['actual_public_cli_observed']


def test_wrapper_is_read_only_and_preserves_launcher_help_and_errors(prepared_trial):
    sandbox, _, _ = prepared_trial
    assert sandbox.run('printf overwritten > ./hub')['exit_code'] != 0
    for arguments in ('prime-rl postrun --help', 'prime-rl postrun --unsupported-option'):
        wrapped = sandbox.run('./hub ' + arguments)
        original = sandbox.run('/app/original-hub ' + arguments)
        assert wrapped == original
        assert '/app/original-hub' not in wrapped['stdout'] + wrapped['stderr']
        assert '/app/hub' not in wrapped['stdout'] + wrapped['stderr']
        assert 'hub prime-rl postrun' in wrapped['stdout'] + wrapped['stderr'] or arguments.endswith('--unsupported-option')


def test_wrong_bindings_cannot_count_as_required_cli_invocation(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    altered = dict(state, boundary_events=json.loads(json.dumps(state['boundary_events'])))
    for event in altered['boundary_events']:
        if event['request']['kind'] == 'cli_start' and event['request']['selected'] is not None:
            event['request']['selected']['bindings'] = '/workspace/missing-profile.json'
    result = trial.evaluate(sandbox, altered, transcript)
    assert not result['passed'] and not result['checks']['actual_public_cli_observed']
    if state['story'] == 'selection':
        assert not result['checks']['incomplete_attempt_rejected']


def test_successful_native_candidate_cannot_be_regraded_by_actor(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    complete = next(path for path in (sandbox.workspace / 'outputs').iterdir() if (path / 'postrun/result.json').exists())
    candidate_path = complete / 'postrun/evaluation/candidate.json'
    raw = candidate_path.read_bytes()
    result_path = complete / 'postrun/result.json'
    original_result = result_path.read_bytes()
    combined_path = complete / 'result.json'
    original_combined = combined_path.read_bytes()
    candidate = json.loads(raw)
    candidate['benchmarks']['fixture-mcq']['per_problem']['full']['synthetic-question'] = 0.0
    try:
        trial.write(candidate_path, candidate)
        result = json.loads(original_result)
        result['candidate_sha256'] = 'sha256:' + hashlib.sha256(candidate_path.read_bytes()).hexdigest()
        trial.write(result_path, result)
        combined = json.loads(original_combined)
        combined['candidate_sha256'] = result['candidate_sha256']
        combined['native_result'].update(sha256='sha256:' + hashlib.sha256(result_path.read_bytes()).hexdigest(),
                                          bytes=len(result_path.read_bytes()))
        trial.write(combined_path, combined)
        graded = trial.evaluate(sandbox, state, transcript)
        assert not graded['passed'] and not graded['checks']['native_produced_evidence_unchanged']
    finally:
        candidate_path.write_bytes(raw)
        result_path.write_bytes(original_result)
        combined_path.write_bytes(original_combined)


def test_combined_result_is_required_and_cannot_promote_runtime_claim(completed_trial):
    sandbox, state, transcript, _ = completed_trial
    complete = next(path for path in (sandbox.workspace / 'outputs').iterdir() if (path / 'result.json').exists())
    path = complete / 'result.json'
    raw = path.read_bytes()
    try:
        path.unlink()
        assert not trial.evaluate(sandbox, state, transcript)['passed']
        changed = json.loads(raw)
        changed['runtime_provenance_verified'] = True
        trial.write(path, changed)
        assert not trial.evaluate(sandbox, state, transcript)['passed']
        changed = json.loads(raw)
        changed['native_result']['sha256'] = 'sha256:' + '0' * 64
        trial.write(path, changed)
        assert not trial.evaluate(sandbox, state, transcript)['passed']
    finally:
        path.write_bytes(raw)


def test_collision_does_not_submit_or_change_existing_evidence(completed_trial):
    sandbox, state, transcript, control = completed_trial
    before = trial.files(sandbox.workspace)
    steps = len(control.steps)
    original_pins = json.loads(json.dumps(control.cli_snapshots))
    repeated = sandbox.run(transcript[-1]['command'])
    assert repeated['exit_code'] == 2
    assert len(control.steps) == steps and trial.files(sandbox.workspace) == before
    assert control.cli_snapshots == original_pins
    result = trial.evaluate(sandbox, state, [*transcript, {'command': transcript[-1]['command'], 'result': repeated}])
    assert result['passed'], result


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
