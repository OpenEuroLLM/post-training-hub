"""Standalone stdlib worker: a bounded fixture language, never generated Python."""
import json
import os
from pathlib import Path
import socket
import sys
import time


def transition(call, state):
    """Pure oracle for the allowlisted state machine; sleep is a harness timeout."""
    operation, args = call['op'], call['args']
    if operation == 'add':
        if args['expected_before'] != state['counter']:
            return 'state_conflict', state
        value = state['counter'] + args['delta']
        if not 0 <= value <= 100:
            return 'constraint_violation', state
        return 'success', {'counter': value}
    if operation == 'resource' and args['name'] != 'fixture':
        return 'missing_resource', state
    if operation == 'sleep':
        return 'timeout', state
    return 'success', state


def main(argv=None):
    request_path, state_path = map(Path, sys.argv[1:] if argv is None else argv)
    request = json.loads(request_path.read_text())
    before = json.loads(state_path.read_text())
    status, after = transition(request, before)
    if request['op'] == 'sleep':
        time.sleep(5)
    state_path.write_text(json.dumps(after, sort_keys=True))
    print(json.dumps({'status': status, 'state': after,
                      'isolation': {'network_interfaces': [name for _, name in socket.if_nameindex()],
                                    'environment_names': sorted(os.environ)}}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
