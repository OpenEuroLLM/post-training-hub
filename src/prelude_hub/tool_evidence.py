"""Optional bounded multiturn capture with an actual isolated CPU tool process.

The reference language models a scratch counter, resources and timeouts. It does
not execute arbitrary model-supplied code. Verification checks retained facts and
state-machine consistency; it does not authenticate an external producer.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import os
import re
import signal
import subprocess
import tempfile
import time

from .errors import HubError
from .identity import canonical_json, digest
from .tool_worker import transition

PROFILE = 'reference-tools-v1'
CONSTRAINTS = ['allowlisted-operation@1', 'integer-counter-range-0-100@1', 'compare-before-write@1']
CALL_FIELDS = {'add': {'delta', 'expected_before'}, 'read': set(), 'resource': {'name'}, 'sleep': set()}


def _need(condition, message):
    if not condition:
        raise HubError('TOOL_EVIDENCE', message, 'evaluation.tool_evidence',
                       'Retain exact tool generation, all turns, sandbox outcomes and state hashes; rerun generation when tool calls change.')


def _program(raw):
    if len(raw.encode()) > 65536:
        return None, 'schema_invalid'
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None, 'parse_invalid'
    if (not isinstance(value, dict) or set(value) != {'turns'} or not isinstance(value['turns'], list)
            or not 1 <= len(value['turns']) <= 16
            or any(not isinstance(call, dict) or set(call) != {'op', 'args'}
                   or not isinstance(call['op'], str) or not isinstance(call['args'], dict) for call in value['turns'])):
        return None, 'schema_invalid'
    return value['turns'], None


def _valid_ast(call):
    operation, args = call['op'], call['args']
    if operation not in CALL_FIELDS or set(args) != CALL_FIELDS[operation]:
        return False
    if operation == 'add':
        return all(type(value) is int and -100 <= value <= 100 for value in args.values())
    if operation == 'resource':
        return isinstance(args['name'], str) and 0 < len(args['name']) <= 64
    return True


def _run_call(call, state):
    """Only system Python, this worker and per-call scratch are mounted."""
    worker = Path(__file__).with_name('tool_worker.py').resolve()
    with tempfile.TemporaryDirectory(prefix='hub-tool-') as directory:
        root = Path(directory)
        (root / 'request.json').write_bytes(canonical_json(call))
        (root / 'state.json').write_bytes(canonical_json(state))
        argv = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--clearenv',
                '--ro-bind', '/usr', '/usr', '--symlink', 'usr/bin', '/bin',
                '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
                '--proc', '/proc', '--dev', '/dev', '--ro-bind', str(worker), '/worker.py',
                '--bind', str(root), '/scratch', '--chdir', '/scratch', '--setenv', 'LANG', 'C.UTF-8',
                '/usr/bin/python3', '-I', '/worker.py', '/scratch/request.json', '/scratch/state.json']
        started = time.monotonic()
        try:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       env={'PATH': '/usr/bin:/bin'}, start_new_session=True)
        except OSError as exc:
            raise HubError('TOOL_SANDBOX_UNAVAILABLE', 'The optional tool profile requires bubblewrap and system Python.',
                           PROFILE, 'Install bubblewrap or use the default no-tools suite; the profile never falls back to host execution.') from exc
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=.25)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        execution = {'profile': PROFILE, 'exit_code': process.returncode, 'timed_out': timed_out,
                     'wall_seconds': time.monotonic() - started, 'stdout_digest': digest(stdout.hex()),
                     'stderr_digest': digest(stderr.hex())}
        after = json.loads((root / 'state.json').read_text())
        if timed_out:
            return 'timeout', after, execution, None
        if process.returncode != 0:
            return 'sandbox_error', after, execution, None
        result = json.loads(stdout)
        _need(result['state'] == after, 'Worker stdout and retained side effects disagree.')
        return result['status'], after, execution, result['isolation']


def _generation(attempt):
    return digest({'raw': attempt['raw_output'], 'tools': attempt['channels']['tools']})


def _row(index, call, before, status, after, execution=None, isolation=None):
    return {'turn': index, 'call': call, 'call_digest': digest(call), 'active_constraints': CONSTRAINTS.copy(),
            'parse_valid': status != 'parse_invalid', 'schema_valid': status not in {'parse_invalid', 'schema_invalid'},
            'ast_valid': call is not None and _valid_ast(call), 'status': status,
            'before_state': before, 'after_state': after, 'before_hash': digest(before), 'after_hash': digest(after),
            'side_effect': before != after, 'execution': execution, 'isolation': isolation}


def reference_capture(bundle):
    records = []
    for attempt in bundle['attempts']:
        calls, error = _program(attempt['raw_output'])
        state = {'counter': 0}
        rows = []
        if error:
            rows.append(_row(0, None, state, error, state))
        else:
            for index, call in enumerate(calls):
                before = deepcopy(state)
                if not _valid_ast(call):
                    rows.append(_row(index, call, before, 'ast_invalid', state))
                    continue
                status, state, execution, isolation = _run_call(call, state)
                rows.append(_row(index, call, before, status, state, execution, isolation))
        records.append({'attempt_id': attempt['attempt_id'], 'generation_digest': _generation(attempt),
                        'conversation_id': digest([attempt['item_id'], attempt['sample'], attempt['retry']]),
                        'turns': rows, 'success': all(row['status'] == 'success' for row in rows)})
    return {'schema_version': 1, 'producer': 'reference-tool-runtime@1', 'profile': PROFILE, 'simulation': True,
            'protocol_digest': digest(bundle['effective']['protocol']), 'records': records}


def validate_capture(value, bundle):
    _need(isinstance(value, dict) and set(value) == {'schema_version', 'producer', 'profile', 'simulation', 'protocol_digest', 'records'}
          and type(value['schema_version']) is int and value['schema_version'] == 1
          and value['producer'] == 'reference-tool-runtime@1' and value['profile'] == PROFILE
          and value['simulation'] is True and bundle['simulation'] is True
          and value['protocol_digest'] == digest(bundle['effective']['protocol'])
          and bundle['effective']['protocol']['sandbox'] == PROFILE, 'Tool capture must bind its version, profile, protocol and simulation.')
    attempts = {attempt['attempt_id']: attempt for attempt in bundle['attempts']}
    _need(isinstance(value['records'], list) and len(value['records']) == len(attempts), 'Retain every expected tool attempt.')
    seen, keys = set(), set()
    for record in value['records']:
        _need(isinstance(record, dict) and set(record) == {'attempt_id', 'generation_digest', 'conversation_id', 'turns', 'success'}
              and isinstance(record['attempt_id'], str) and record['attempt_id'] in attempts and record['attempt_id'] not in seen,
              'Duplicate, unknown or malformed tool attempt.')
        seen.add(record['attempt_id'])
        attempt = attempts[record['attempt_id']]
        key = (attempt['item_id'], attempt['sample'], attempt['retry'])
        _need(key not in keys, 'Duplicate tool item/sample/retry key.')
        keys.add(key)
        _need(record['generation_digest'] == _generation(attempt)
              and record['conversation_id'] == digest([attempt['item_id'], attempt['sample'], attempt['retry']]), 'Tool generation or conversation binding differs.')
        calls, error = _program(attempt['raw_output'])
        expected = [None] if error else calls
        _need(isinstance(record['turns'], list) and len(record['turns']) == len(expected), 'Every turn must be retained in order.')
        state = {'counter': 0}
        for index, (call, row) in enumerate(zip(expected, record['turns'])):
            execution = row.get('execution') if isinstance(row, dict) else None
            isolation = row.get('isolation') if isinstance(row, dict) else None
            status = error or ('ast_invalid' if not _valid_ast(call) else None)
            after = state
            if status is None:
                _need(isinstance(execution, dict) and set(execution) == {'profile', 'exit_code', 'timed_out', 'wall_seconds', 'stdout_digest', 'stderr_digest'}
                      and execution['profile'] == PROFILE and type(execution['exit_code']) is int and type(execution['timed_out']) is bool
                      and type(execution['wall_seconds']) in (int, float) and math.isfinite(execution['wall_seconds']) and execution['wall_seconds'] >= 0
                      and all(isinstance(execution[key], str) and re.fullmatch(r'sha256:[0-9a-f]{64}', execution[key])
                              for key in ('stdout_digest', 'stderr_digest')), 'A valid call needs complete sandbox process evidence.')
                if execution['timed_out']:
                    _need(execution['exit_code'] < 0 and isolation is None, 'Timeout cannot claim successful tool execution.')
                    status = 'timeout'
                elif execution['exit_code'] != 0:
                    _need(isolation is None, 'Failed sandbox must preserve its unavailable execution observations.')
                    status = 'sandbox_error'
                else:
                    _need(isolation == {'network_interfaces': ['lo'], 'environment_names': ['LANG', 'PWD']}, 'Tool process isolation observations differ from the profile.')
                    status, after = transition(call, state)
                    _need(status != 'timeout', 'The bounded sleep fixture must retain a real timeout.')
            else:
                _need(execution is None and isolation is None, 'Invalid programs cannot claim executed tools.')
            _need(row == _row(index, call, state, status, after, execution, isolation), 'Tool validity, constraints or ordered state transitions differ.')
            state = after
        success = all(row['status'] == 'success' for row in record['turns'])
        _need(type(record['success']) is bool and record['success'] == success
              and (success or attempt['score'] is None or attempt['score'] <= 0), 'Failed tools cannot receive positive scalar scores.')
    return value


def rebind_capture(value, bundle):
    result = deepcopy(value)
    result['protocol_digest'] = digest(bundle['effective']['protocol'])
    validate_capture(result, bundle)
    return result
