"""Test-only native/Slurm ports for the memoryless execution trial.

This file is mounted read-only only by execution_trial.py. Production commands
have no environment hook or dependency on it. Fault state and audit stay in the
external controller; this module contains no evaluator or expected answer.
"""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import yaml


def fixture_event(event, **fields):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect('/run/native-fixture.sock')
        connection.sendall((json.dumps({'event': event, **fields}) + '\n').encode())
        with connection.makefile('rb') as stream:
            response = json.loads(stream.readline())
    if 'error' in response:
        raise RuntimeError(response['error'])
    return response


def install():
    from prelude_hub import campaign, native_handoff, sft_execution, sft_worker
    from prelude_hub.errors import HubError
    from prelude_hub.identity import canonical_json

    campaign._git = lambda _, *args: campaign.REVISION if args[0] == 'rev-parse' else ''

    def source(checkout, target, patch):
        producer = target / 'producer'
        (producer / 'src/post_training').mkdir(parents=True)
        (producer / 'src/post_training/__init__.py').write_bytes(b'')
        (producer / 'scripts').mkdir()
        (producer / 'scripts/train.py').write_text('# Synthetic native producer boundary.\n')
        return producer

    def prepare(argv, cwd):
        config = yaml.safe_load(Path(argv[argv.index('--config') + 1]).read_text())
        if '--check' in argv:
            return b'Synthetic producer schema boundary checked.\n'
        run = Path(config['paths']['output_base']) / config['run_name']
        new = not run.exists()
        run.mkdir(exist_ok=True)
        if new:
            for directory in ('src', 'scripts'):
                shutil.copytree(cwd / directory, run / directory)
        (run / 'config.yaml').write_text(yaml.safe_dump(config))
        launch = Path(argv[argv.index('--launch-directory') + 1])
        launch.mkdir()
        (launch / 'launch.sh').write_text('#!/bin/sh\nprintf "Synthetic native worker: no GPU work\\n"\nexit "$FIXTURE_NATIVE_EXIT"\n')
        (launch / 'launch.env').write_text('export HF_HOME=/tmp/hf\n')
        return b'PREPARE_RUN_RESULT ' + canonical_json({
            'run_dir': str(run), 'launch_script': str(launch / 'launch.sh'), 'new_run': new,
            'num_nodes': config['slurm']['num_nodes'], 'gpus_per_node': config['slurm']['gpus_per_node']}) + b'\n'

    native_handoff._source, native_handoff._run = source, prepare

    class Backend:
        def __init__(self, site, allocation, **kwargs):
            self.site, self.allocation = site, allocation

        def submit(self, job):
            self.job = job
            self.train = self.site.container is None
            request = None if self.train else json.loads(Path(job.argv[-1]).read_text())
            action = 'train' if self.train else request['action']
            self.response = fixture_event('submit', action=action, allocation=self.allocation,
                cwd=str(job.cwd), argv=list(job.argv), resources=job.resources)
            self.identifier = self.response['identifier']
            job.log_directory.mkdir()
            log = job.log_directory / 'stdout-node0-0.log'
            if self.train:
                handoff = Path(job.argv[1]).parent
                manifest = json.loads((handoff / 'manifest.json').read_text())
                run = Path(manifest['run_directory'])
                self.exit_code = self.response['exit_code']
                env = dict(os.environ, SLURM_JOB_ID=self.allocation, SLURM_STEP_ID=self.response['step_id'],
                    SLURM_RESTART_COUNT='0', SLURM_NODEID='0', SLURM_PROCID='0', SLURM_LOCALID='0',
                    SLURM_STEP_NUM_NODES='1', SLURM_STEP_NUM_TASKS='1', SLURMD_NODENAME='node0',
                    FIXTURE_NATIVE_EXIT=str(self.exit_code))
                completed = subprocess.run(job.argv, env=env, capture_output=True, text=True, check=False)
                log.write_text(completed.stdout + completed.stderr)
                if completed.returncode != self.exit_code:
                    raise RuntimeError('Native guard failed outside deliberate fixture failure: ' + completed.stderr)
                step = yaml.safe_load((handoff / 'config.yaml').read_text())['training']['max_steps']
                step = max(1, step // 2) if self.exit_code else step
                checkpoint = run / 'checkpoints' / f'checkpoint-{step}'
                checkpoint.mkdir(parents=True, exist_ok=True)
                for name, value in {'trainer_state.json': {'global_step': step},
                    'config.json': {'model_type': 'synthetic'}, 'tokenizer_config.json': {}, 'tokenizer.json': {}}.items():
                    (checkpoint / name).write_text(json.dumps(value))
                (checkpoint / 'model.safetensors').write_bytes(b'opaque synthetic checkpoint; no tensor/loadability claim')
                if self.exit_code == 0:
                    (run / 'checkpoints/train_results.json').write_text('{"train_loss":1}')
            else:
                self.exit_code = 0
                result = sft_worker.execute(request)
                log.write_text(json.dumps({'fixture': True, 'action': action, 'result': result}) + '\n')
            return self.identifier

        def submission(self, identifier):
            return {'job_id': identifier, 'allocation_id': self.allocation,
                    'cwd': str(self.job.cwd), 'argv': list(self.job.argv)}

        def wait(self, identifier):
            return {'state': 'failed' if self.exit_code else 'completed', 'exit_code': self.exit_code,
                    'scheduler': {'allocation_id': self.allocation, 'fixture_step_id': self.response['step_id'], 'step': {'step_id': self.response['step_id']}, 'allocation': {'restart_count': 0}},
                    'stdout': 'Synthetic execution boundary; real application preparation/collection.\n', 'stderr': ''}

        def cancel(self, identifier):
            fixture_event('cancel', identifier=identifier)
            return True

        def terminal_from_receipt(self, receipt, output):
            output.mkdir()
            response = fixture_event('terminal', allocation=self.allocation,
                                     step_id=receipt['scheduler']['fixture_step_id'])
            if response.get('pending'):
                raise HubError('execution_terminal', 'Synthetic accounting delay; retry observation, not training.')
            return {'schema_version': 1, 'job_id': self.allocation,
                'step_id': receipt['scheduler']['fixture_step_id'], 'restart_count': 0,
                'state': 'FAILED' if receipt['exit_code'] else 'COMPLETED',
                'exit_code': {'status': receipt['exit_code'], 'signal': 0},
                'ended_at': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(), 'node_names': ['node0'],
                'observation_sha256': 'sha256:' + 'a' * 64, 'proctrack': 'proctrack/cgroup'}

    sft_execution.SlurmAllocationBackend = Backend
    sft_execution.time.sleep = lambda seconds: None


def main():
    install()
    from prelude_hub.entrypoint import main as command
    return command(sys.argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
