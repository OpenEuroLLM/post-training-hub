"""Synthetic Slurm commands for isolated CLI trials; never installed in production."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def event(kind, **values):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect('/run/native-fixture.sock')
        connection.sendall((json.dumps({'kind': kind, **values}) + '\n').encode())
        with connection.makefile('rb') as stream:
            result = json.loads(stream.readline())
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result


def main():
    name, args = sys.argv[1], sys.argv[2:]
    if name != 'srun':
        reply = event('control', name=name, argv=args)
        print(reply['stdout'], end='')
        return reply.get('exit_code', 0)
    script = Path(args[-1])
    role = script.parent.name
    cpus = next(arg.split('=', 1)[1] for arg in args if arg.startswith('--cpus-per-task='))
    gpus = int(next(arg.split('=', 1)[1] for arg in args if arg.startswith('--gpus=')))
    reply = event('submit', role=role, script=str(script), argv=args)
    environment = dict(os.environ, SLURM_JOB_ID='42', SLURM_STEP_ID=reply['step'],
        SLURMD_NODENAME='fixture-node', SLURM_CPUS_PER_TASK=cpus,
        SLURM_STEP_GPUS=','.join(map(str, range(gpus))), ROCR_VISIBLE_DEVICES=','.join(map(str, range(gpus))))
    result = subprocess.run(['/bin/bash', str(script)], env=environment, capture_output=True, check=False)
    for flag, content in (('--output=', result.stdout), ('--error=', result.stderr)):
        pattern = next(arg[len(flag):] for arg in args if arg.startswith(flag))
        path = Path(pattern.replace('%N', 'fixture-node').replace('%t', '0'))
        path.write_bytes(content)
    event('finished', step=reply['step'], exit_code=result.returncode)
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
