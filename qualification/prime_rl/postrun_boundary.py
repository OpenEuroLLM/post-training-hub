"""Synthetic Slurm commands for isolated CLI trials; never installed in production."""
import json
from contextlib import redirect_stdout, redirect_stderr
import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import signal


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
    if name == 'hub':
        # Reuse the frozen public parser only to identify observed paths. The
        # original launcher below still owns execution, validation and errors.
        sys.path.insert(0, '/app/src')
        from prelude_hub.native_cli import normalized, parser
        from prelude_hub.errors import HubError
        selected = None
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                options, rest = normalized(args)
                parsed = parser().parse_args(options + (rest or ['--help']))
            if parsed.command == 'prime-rl' and parsed.action == 'postrun':
                selected = {'action': 'postrun', 'attempt': str((parsed.workspace / parsed.path).resolve()),
                            'output': str((parsed.workspace / parsed.output).resolve()),
                            'bindings': str((parsed.workspace / parsed.bindings).resolve()),
                            'evaluation_options': str((parsed.workspace / parsed.evaluation_options).resolve()),
                            'allocation': parsed.allocation}
            elif parsed.command == 'prime-rl' and parsed.action == 'run':
                prepared = str((parsed.workspace / parsed.path).resolve())
                selected = {'action': 'run', 'attempt': prepared, 'output': prepared,
                            'bindings': str((parsed.workspace / parsed.bindings).resolve()), 'allocation': parsed.allocation}
        except (SystemExit, HubError):
            pass
        invocation = event('cli_start', argv=args, cwd=os.getcwd(),
                           shell_id=os.environ.get('POSTRUN_TRIAL_SHELL_ID'), selected=selected)
        # Execute the frozen checkout launcher unchanged, inheriting all three
        # streams. Completion acknowledgement seals output before returning to
        # the shell, including when several calls share one tool invocation.
        result = subprocess.run(['/app/original-hub', *args], check=False)
        event('cli_complete', invocation=invocation['id'], exit_code=result.returncode)
        if result.returncode < 0:
            signum = -result.returncode
            if signum not in (signal.SIGKILL, signal.SIGSTOP):
                signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
        return result.returncode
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
