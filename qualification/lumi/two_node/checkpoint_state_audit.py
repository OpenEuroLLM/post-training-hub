"""Read retained scheduler/RNG evidence without changing or resuming training.

Scheduler state is loaded with Torch's restricted weights-only loader. RNG files
are inspected as bounded ZIP containers only; their pickled payload is not loaded.
This verifies retained state/progression, not in-memory RNG or row-exact resume.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

import torch
import yaml


def pin(path):
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def json_state(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite scheduler state")
        return value
    if isinstance(value, (list, tuple)):
        return [json_state(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: json_state(item) for key, item in value.items()}
    raise ValueError("Unsupported scheduler state value: " + type(value).__name__)


def rng_zip(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing regular rank RNG file: " + str(path))
    if path.stat().st_size > 2_000_000:
        raise ValueError("Rank RNG state exceeds this bounded qualification's 2 MB limit")
    result = pin(path)
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (len(members) > 100 or sum(info.file_size for info in members) > 2_000_000
                or len({info.filename for info in members}) != len(members)):
            raise ValueError("Unexpected RNG ZIP size or duplicate members")
        if archive.testzip() is not None:
            raise ValueError("RNG ZIP CRC failure")
        names = [info.filename for info in members]
        if not any(name.endswith('/data.pkl') for name in names):
            raise ValueError("RNG ZIP has no Torch data.pkl member")
        result['members'] = [{"name": info.filename, "bytes": info.file_size} for info in members]
    result['payload_deserialized'] = False
    return result


def close(a, b):
    return (isinstance(a, (int, float)) and not isinstance(a, bool)
            and math.isfinite(a) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-14))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume-step', type=int, default=1000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load((args.handoff / 'config.yaml').read_text())
    manifest = json.loads((args.handoff / 'manifest.json').read_text())
    run = Path(manifest['run_directory'])
    final_step = config['training']['max_steps']
    ranks = config['slurm']['num_nodes'] * config['slurm']['gpus_per_node']
    if not 0 < args.resume_step < final_step or ranks != 2:
        raise ValueError('This bounded audit requires two ranks and a prior resume checkpoint')
    report = {'schema_version': 1, 'simulation': True, 'real_gpu_execution': False,
        'scope': 'Read-only audit of artifacts from separately recorded GPU execution',
        'handoff_id': manifest['handoff_id'], 'worker_sha256': pin(Path(__file__))['sha256'],
        'source_config': pin(args.handoff / 'config.yaml'), 'torch_version': torch.__version__,
        'checkpoints': {}, 'failures': [], 'unknowns': [],
        'exact_rng_restore_verified': False, 'row_exact_sampler_restore_verified': False}
    for step in (args.resume_step, final_step):
        checkpoint = run / 'checkpoints' / f'checkpoint-{step}'
        record = {'step': step, 'rng': {}}
        report['checkpoints'][str(step)] = record
        try:
            trainer = json.loads((checkpoint / 'trainer_state.json').read_text())
            record['trainer_state'] = {'global_step': trainer.get('global_step'),
                                      'epoch': trainer.get('epoch')}
            if trainer.get('global_step') != step:
                report['failures'].append(f'checkpoint-{step}: trainer global step mismatch')
            scheduler_path = checkpoint / 'scheduler.pt'
            if scheduler_path.is_symlink() or not scheduler_path.is_file() or scheduler_path.stat().st_size > 2_000_000:
                raise ValueError('Missing/nonregular/oversize scheduler.pt')
            scheduler = json_state(torch.load(scheduler_path, map_location='cpu', weights_only=True))
            if not isinstance(scheduler, dict):
                raise ValueError('Scheduler state is not a mapping')
            record['scheduler'] = {'file': pin(scheduler_path), 'state': scheduler}
            record['learning_rate_history'] = [{'step': row.get('step'), 'learning_rate': row['learning_rate']}
                for row in trainer.get('log_history', []) if isinstance(row, dict) and 'learning_rate' in row]
            for rank in range(ranks):
                record['rng'][str(rank)] = rng_zip(checkpoint / f'rng_state_{rank}.pth')
        except Exception as exc:
            report['failures'].append(f'checkpoint-{step}: {type(exc).__name__}: {exc}')
    before = report['checkpoints'][str(args.resume_step)].get('scheduler', {}).get('state', {})
    after = report['checkpoints'][str(final_step)].get('scheduler', {}).get('state', {})
    training = config['training']
    linear = training.get('lr_scheduler_type', 'linear') == 'linear'
    no_warmup = training.get('warmup_steps', 0) == 0
    if before and after:
        if before.get('base_lrs') != after.get('base_lrs'):
            report['failures'].append('Scheduler base learning rates changed across continuation')
        if linear:
            for step, state in ((args.resume_step, before), (final_step, after)):
                if type(state.get('last_epoch')) is not int or state['last_epoch'] != step:
                    report['failures'].append(f'checkpoint-{step}: linear scheduler last_epoch does not match global step')
        else:
            report['unknowns'].append('Non-linear scheduler progression semantics are not covered by this audit')
        if linear and no_warmup:
            for step, state in ((args.resume_step, before), (final_step, after)):
                expected = float(training['learning_rate']) * max(0., 1. - step / final_step)
                actual = state.get('_last_lr')
                matched = isinstance(actual, list) and bool(actual) and all(close(lr, expected) for lr in actual)
                report['checkpoints'][str(step)]['schedule_interpretation'] = {
                    'hypothesis': 'Linear decay, zero warmup, scheduler advanced once per optimizer update',
                    'expected_last_lr': expected, 'observed_last_lr': actual, 'matches': matched}
                if not matched:
                    report['unknowns'].append(f'checkpoint-{step}: _last_lr differs from linear/no-warmup interpretation; inspect actual scheduler/log semantics')
        else:
            report['unknowns'].append('Warmup or non-linear LR numeric interpretation remains unaudited')
    parent_history = report['checkpoints'][str(args.resume_step)].get('learning_rate_history', [])
    final_history = report['checkpoints'][str(final_step)].get('learning_rate_history', [])
    if final_history[:len(parent_history)] != parent_history:
        report['failures'].append('Retained learning-rate history changed before the resume checkpoint')
    report['resumed_learning_rate_history'] = [row for row in final_history
        if isinstance(row.get('step'), int) and row['step'] > args.resume_step]
    if not report['resumed_learning_rate_history']:
        report['failures'].append('No resumed learning-rate history retained')
    report['status'] = 'failed' if report['failures'] else 'passed_with_unknowns' if report['unknowns'] else 'passed'
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if report['failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
