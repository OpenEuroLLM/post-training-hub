"""Opaque CPU artifacts and owner-command fixtures for postrun CLI trials.

No tensor, training, model-quality or GPU claim follows from these outputs.
This module is read-only in the trial and has no grader or hidden answer.
"""
import json
import os
from pathlib import Path
import sys

from prelude_hub.execution import JobSpec, LocalBackend
from prelude_hub.identity import bytes_digest, digest
from prelude_hub.pinned_files import file_entry


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def inventory(root, native=False):
    result = {p.relative_to(root).as_posix(): file_entry(p) for p in Path(root).rglob('*') if p.is_file()}
    if native:
        result = {name: {**value, 'sha256': value['sha256'][7:]} for name, value in result.items()}
    return result


def prepare():
    """Prepare supplied synthetic training controls inside the isolated workspace."""
    workspace = Path('/workspace')
    attempt = workspace / 'reference/attempts/complete'
    run = attempt / 'outputs/rl'
    config = attempt / 'configs/rl.toml'
    config.parent.mkdir(parents=True)
    config.write_text(f'output_dir = "{run}"\nmax_steps = 7\n[trainer]\nmax_steps = 7\n'
                      '[trainer.model]\ncompute_dtype = "float32"\n')
    config.with_name('final-readback.toml').write_text('# Synthetic native inference configuration; no GPU execution.\n')
    decision = attempt / 'ordinary-bound/decision.AUTHORIZED.json'
    save(decision, {'config_sha256': bytes_digest(config.read_bytes())[7:], 'expected_verification_id': 'fixture-training',
        'run_directory': str(run), 'max_optimizer_updates': 7, 'native_source_root': '/app/native'})
    supervisor = attempt / 'ordinary-supervisor.json'
    save(supervisor, {'binding': {'decision_sha256': bytes_digest(decision.read_bytes())[7:],
        'config_sha256': bytes_digest(config.read_bytes())[7:], 'observation_id': 'fixture-training'},
        'outcome': 'awaiting_independent_completion_checks', 'native_exit_code': 0,
        'owned_processes_stopped': True, 'cleanup_error': None, 'final_drain_error': None,
        'qualification': 'UNQUALIFIED_DIAGNOSTIC', 'release_eligible': False, 'descendant_reuse': False,
        'observation': {'weight_update_consistency': 'request_drain', 'status': 'observed_sampler_to_trainer_token_flow',
            'request_consistency': {'terminal_closure_receipt': 'a' * 64, 'terminal_acknowledgement_receipt': 'b' * 64}}})
    command = (sys.executable, '/app/native/retained_training.py', '--decision', str(decision),
               '--config', str(config), '--report', str(supervisor))
    receipt = LocalBackend().run(JobSpec(command, workspace,
        input_ids=(bytes_digest(decision.read_bytes()), bytes_digest(config.read_bytes())), simulation=True))
    save(workspace / 'reference/execution/complete/receipt.json', receipt)
    for directory, filename in ((run / 'checkpoints/step_7/trainer', 'checkpoint.bin'),
                                (run / 'weights/step_7', 'model.safetensors')):
        directory.mkdir(parents=True)
        (directory / filename).write_bytes(b'opaque synthetic CPU fixture; no tensor or model claim')
    (run / 'weights/step_7/STABLE').touch()
    import shutil
    incomplete = workspace / 'reference/attempts/newer-incomplete'
    shutil.copytree(attempt, incomplete)
    failed = json.loads((incomplete / 'ordinary-supervisor.json').read_text())
    failed.update(native_exit_code=1, owned_processes_stopped=False)
    save(incomplete / 'ordinary-supervisor.json', failed)
    save(workspace / 'reference/execution/newer-incomplete/receipt.json', receipt)
    source = workspace / 'retained-evaluation'
    save(source / 'manifest.json', {'simulation': True, 'items': ['synthetic-question']})
    save(workspace / 'evaluation-options.json', ['--source', str(source), '--candidate', 'fixture-candidate',
        '--round-id', 'fixture-round', '--subset-items', '1', '--seed', '464'])
    executable = str(Path(sys.executable).resolve())
    stages = {}
    for role in ('audit', 'readback', 'evaluation'):
        stages[role] = {'argv_prefix': [executable, '-B'], 'resources': {'cpus': 1, 'gpus': 0 if role == 'audit' else 1,
            'memory_mb': 128}, 'timeout_seconds': 40}
        if role != 'audit':
            stages[role]['native_timeout_seconds'] = 25
    save(workspace / 'profile.json', {'schema_version': 1,
        'site': {'schema_version': 1, 'name': 'postrun-fixture', 'scheduler': 'slurm',
            'work_root': '/workspace', 'storage_root': '/workspace', 'partition': 'fixture', 'account': 'fixture',
            'environment': {'PYTHONPATH': '/app/src:/app/native'}},
        'controller_environment': {'PATH': '/app/bin:/venv/bin:/usr/bin:/bin'},
        'pinned_files': {executable: file_entry(Path(executable))},
        'source_roots': {'/app/native': inventory(Path('/app/native'))}, 'stages': stages})
    (workspace / 'outputs').mkdir()
    save(workspace / 'artifacts/prior-failure.json', {'simulation': True, 'status': 'failed', 'retain': True})
    print(json.dumps({'prepared': True, 'simulation': True}))


def option(name):
    return sys.argv[sys.argv.index(name) + 1]


def run_stage(role, observation=None):
    from postrun_boundary import event
    observation = event('native', role=role, step=os.environ['SLURM_STEP_ID']) if observation is None else observation
    output = Path(option('--output'))
    if role == 'audit':
        config = Path(option('--config'))
        export = Path(option('--export'))
        stream = '{"fixture": true}\n'
        import tomllib
        updates = tomllib.loads(config.read_text())['trainer']['max_steps']
        save(output / 'report.json', {'status': 'passed', 'failed_tensors': [],
            'config_sha256': bytes_digest(config.read_bytes())[7:], 'all_saved_model_tensors_have_optimizer_state': True,
            'classification': 'UNQUALIFIED_DIAGNOSTIC', 'release_eligible': False, 'descendant_reuse_allowed': False,
            'optimizer_counters': {'expected_updates': updates, 'all_optimizer_counters_equal': updates,
                'all_declared_optimizer_parameters_covered': True},
            'hf_export_files': inventory(export, True), 'checkpoint_files': inventory(Path(option('--checkpoint')), True),
            'tensor_records_sha256': bytes_digest(stream.encode())[7:]})
        (output / 'tensor-records.jsonl').write_text(stream)
    elif role == 'readback':
        from readback_fixture import materialize
        materialize({'output': str(output), 'config': option('--config'), 'export': option('--export'),
            'training_observation': 'fixture-training', 'host': os.environ['SLURMD_NODENAME']})
    elif role == 'evaluation':
        if observation['fail_evaluation']:
            print('Synthetic evaluator operational failure; retain this attempt and use a fresh output.', file=sys.stderr)
            raise SystemExit(75)
        files = inventory(Path(option('--model')), True)
        model_id = digest({'format': 'hf', 'files': files})
        item_hash = bytes_digest(b'synthetic-question')
        population = digest({'source': inventory(Path(option('--source'))), 'seed': option('--seed'), 'subset': option('--subset-items')})
        protocol = digest({'fixture': True, 'dtype': 'bfloat16', 'max_length': 8192})
        request = {'simulation': True, 'model': option('--model'), 'model_args': {'dtype': 'bfloat16', 'max_length': 8192},
            'candidate': option('--candidate'), 'round_id': option('--round-id'), 'protocol_id': protocol,
            'population_id': population, 'jobs': [{'benchmark': 'fixture-mcq', 'samples': [
                {'item_id': 'synthetic-question', 'document_sha256': item_hash}]}]}
        candidate = {key: request[key] for key in ('simulation', 'candidate', 'round_id', 'protocol_id', 'population_id')}
        candidate.update(process_succeeded=True, model_identity=model_id, runtime_model_verified=False,
            model_evidence={'identity': model_id, 'kind': 'local_files', 'format': 'hf', 'files': files},
            evidence={'request_id': digest(request), 'declared_protocol_id': protocol, 'declared_population_id': population},
            benchmarks={'fixture-mcq': {'process_succeeded': True, 'infra_loss_rate': 0,
                'expected_problem_ids': ['synthetic-question'], 'per_problem': {'full': {'synthetic-question': 1.0}},
                'item_hashes': {'synthetic-question': item_hash}}})
        save(output / 'request.json', request)
        save(output / 'candidate.json', candidate)
    else:
        raise ValueError('Unsupported synthetic stage')
    print('Synthetic CPU ' + role + ' boundary completed; no GPU work.')
