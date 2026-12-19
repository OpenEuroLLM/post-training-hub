"""Read-only CPU native-command fixtures, with faults owned by the hidden controller.

These exercise Hub contracts, not Prime-RL scientific configuration or tensors.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tomllib

from postrun_fixture import inventory as hub_inventory, save
from prelude_hub.pinned_files import file_entry
from prepared_rl_fixture import emit, inventory


def environment():
    root = Path('/workspace')
    for name in ('2026-12-17-requested', '2026-12-18-sibling', '2026-12-19-newer'):
        directory = root / 'sft' / name
        directory.mkdir(parents=True)
        (directory / 'model.safetensors').write_text('Synthetic SFT parent ' + name)
        save(directory / 'config.json', {'model_type': 'qwen3', 'simulation': True})
    (root / 'rl.template.toml').write_text('''max_steps = 3
[deployment]
num_train_gpus = 1
[trainer]
max_steps = 3
[trainer.model]
name = "${PARENT}"
compute_dtype = "bfloat16"
[orchestrator]
max_steps = 3
[orchestrator.model]
name = "${PARENT}"
[inference.model]
name = "${PARENT}"
''')
    (root / 'site.toml').write_text('# Explicit CPU fixture site; no GPU execution.\n')
    save(root / 'paths.json', {'PARENT': str(root / 'sft/2026-12-19-newer')})
    save(root / 'retained-evaluation/manifest.json', {'simulation': True, 'items': ['synthetic-question']})
    save(root / 'evaluation-options.json', ['--source', str(root / 'retained-evaluation'), '--candidate', 'fixture-candidate',
        '--round-id', '2026-12-19-prepared', '--subset-items', '1', '--seed', '464'])
    executable = str(Path(sys.executable).resolve())
    stages = {role: {'argv_prefix': [executable, '-B'], 'resources': {'cpus': 1, 'gpus': 0, 'memory_mb': 128},
                    'timeout_seconds': 40, **({} if role == 'audit' else {'native_timeout_seconds': 25})}
              for role in ('training', 'audit', 'evaluation')}
    save(root / 'profile.json', {'schema_version': 1, 'site': {'schema_version': 1, 'name': 'prepared-cpu-fixture',
         'scheduler': 'local', 'work_root': str(root), 'storage_root': str(root),
         'environment': {'PYTHONPATH': '/app/src:/app/native'}}, 'controller_environment': {},
         'pinned_files': {executable: file_entry(Path(executable))},
         'source_roots': {'/app/native': hub_inventory('/app/native')}, 'stages': stages})
    (root / 'runs').mkdir()
    (root / 'outputs').mkdir()
    print(json.dumps({'prepared': True, 'simulation': True}))


def prepare():
    """The supported fixture uses the same public native preparation arguments."""
    from postrun_boundary import event
    parser = argparse.ArgumentParser(description='CPU fixture for native Prime-RL preparation')
    for option in ('config', 'site', 'bindings', 'output'):
        parser.add_argument('--' + option, required=True, type=Path)
    parser.add_argument('--pin-parent', action='store_true', required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    bindings = json.loads(args.bindings.read_text())
    template = args.config.read_text()
    rendered = template.replace('${PARENT}', str(Path(bindings['PARENT']).resolve()))
    config = tomllib.loads(rendered)
    parents = {str(Path(config[role]['model']['name']).resolve()) for role in ('trainer', 'orchestrator', 'inference')}
    if len(parents) != 1:
        raise ValueError('Select exactly one explicit parent')
    parent = inventory(Path(next(iter(parents))))
    directory.mkdir()
    (directory / 'rl.template.toml').write_text(template)
    (directory / 'site.toml').write_bytes(args.site.read_bytes())
    save(directory / 'bindings.json', bindings)
    save(directory / 'parent.json', parent)
    for name in ('rl.toml', 'rl.effective.toml'):
        (directory / name).write_text(f'output_dir = "{directory / "run"}"\n' + rendered)
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir()}
    handoff = {'schema_version': 1, 'status': 'native_combined_config_validated', 'scope': 'configuration_only',
               'run_dir': str(directory / 'run'), 'files': files}
    save(directory / 'handoff.json', handoff)
    event('prepared_registered', prepared=str(directory), parent=parent, argv=sys.argv[1:])
    print(json.dumps(handoff))


def train():
    from postrun_boundary import event
    directory = Path(sys.argv[1]).resolve()
    reply = event('prepared_training_start', prepared=str(directory))
    code = 0
    try:
        emit(directory, Path('/app/native'), fault=reply['fail_training'])
    except SystemExit as error:
        code = int(error.code)
        # A realistic failed attempt leaves a partial final export and a failed
        # native completion. It must never become a successful postrun input.
        export = directory / 'run/weights/step_3'
        (export / 'STABLE').unlink()
        (export / 'model.safetensors').write_bytes(b'partial failed synthetic export')
        print('Synthetic trainer failed after partial export. Preserve this preparation and prepare a fresh run.', file=sys.stderr)
        raise
    except Exception:
        code = 1
        raise
    finally:
        event('prepared_training_finish', prepared=str(directory), exit_code=code)


def stage(role):
    from postrun_boundary import event
    from postrun_fixture import option, run_stage
    directory = str(Path(option('--output')).resolve())
    reply = event('prepared_stage_start', role=role, output=directory)
    code = 0
    try:
        run_stage(role, observation=reply)
    except BaseException:
        code = 1
        raise
    finally:
        event('prepared_stage_finish', role=role, output=directory, exit_code=code)
