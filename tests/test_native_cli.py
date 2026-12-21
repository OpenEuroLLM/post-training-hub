"""The daily run interface must work before loading scientific dependencies."""
import builtins
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from prelude_hub import entrypoint, native_cli, native_config_io
from prelude_hub.errors import HubError


@pytest.mark.parametrize('args,expected', [([], True), (['--help'], True), (['sft'], True),
    (['sft', 'run', 'x'], True), (['sft', 'check', 'x'], False), (['demo'], False),
    (['--workspace', '/tmp', 'sft', 'resume', 'x'], True), (['--allocation'], False),
    (['sft', 'run', '--allocation'], True), (['sft', 'status', '--workspace', '--json'], True),
    (['prime-rl'], True), (['prime-rl', 'postrun', 'attempt'], True),
    (['prime-rl', 'postrun', '--allocation'], True), (['prime-rl', 'unknown'], True)])
def test_routing(args, expected):
    assert native_cli.handles(args) is expected


def test_common_options_work_anywhere():
    assert native_cli.normalized(['sft', 'run', 'x', '--workspace=/tmp', '--json', '--allocation', '42']) == (
        ['--workspace=/tmp', '--json', '--allocation', '42'], ['sft', 'run', 'x'])


@pytest.mark.parametrize('args', [[], ['--help'], ['sft', '--help'], ['sft', 'run', '--help'],
                                ['prime-rl', '--help'], ['prime-rl', 'postrun', '--help']])
def test_lightweight_help(args, capsys):
    with pytest.raises(SystemExit) as exc:
        entrypoint.main(args)
    assert exc.value.code == 0
    assert 'usage:' in capsys.readouterr().out


def test_native_cli_dispatch_and_phase_streams(tmp_path, monkeypatch, capsys):
    calls = []
    state = {'status': 'completed'}
    def operation(*args, **kwargs):
        calls.append((args, kwargs))
        if kwargs.get('progress'):
            kwargs['progress']('training', tmp_path / 'attempt')
        return {'kind': 'native_sft_attempt', 'status': state['status'], 'phase': 'recorded',
                'attempt': str(tmp_path / 'attempt'), 'selected': {'data': 'chosen.jsonl'},
                'logs': ['stdout.log'], 'collection': 'collection', 'run_directory': 'outputs',
                'next': 'Inspect this attempt'}
    from prelude_hub import sft_execution
    for name in ('run_sft', 'resume_sft', 'finish_sft', 'status_sft'):
        monkeypatch.setattr(sft_execution, name, operation)
    run = tmp_path / 'experiment'
    run.mkdir()
    prefix = ['--workspace', str(tmp_path), '--json']
    assert entrypoint.main(prefix + ['sft', 'run', 'experiment', '--bindings', 'profile.json', '--data', 'chosen.jsonl', '--allocation', '42']) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)['result']['status'] == 'completed'
    assert 'training:' in output.err
    assert calls[-1][0] == (run / 'run.yaml', tmp_path / 'profile.json', '42')
    assert calls[-1][1]['data'] == tmp_path / 'chosen.jsonl'
    assert native_cli.main(prefix + ['sft', 'run', 'experiment/run.yaml', '--bindings', 'profile.json', '--allocation', '42']) == 0
    assert calls[-1][1]['data'] is None
    for action in ('resume', 'finish'):
        assert native_cli.main(['sft', action, str(tmp_path / 'attempt'), '--allocation', '43']) == 0
        assert calls[-1][0] == (tmp_path / 'attempt', '43')
    state['status'] = 'failed'
    assert native_cli.main(['sft', 'status', str(tmp_path / 'attempt')]) == 0
    assert native_cli.main(prefix + ['sft', 'resume', 'attempt', '--allocation', '44']) == 1
    assert 'Run outputs: outputs' in capsys.readouterr().out


def test_minimal_summary():
    assert native_cli.summary({'attempt': 'a', 'status': 'unknown'}) == 'SFT attempt: unknown\nAttempt: a'


def test_human_summary_discloses_collection_site_override():
    assert 'Collection site receipt: a/worker/collection-site/receipt.json' in native_cli.summary({
        'attempt': 'a', 'status': 'completed',
        'collection_site': {'receipt': 'a/worker/collection-site/receipt.json'}})


@pytest.mark.parametrize('args', [['sft', 'run', 'x', '--bindings', 'b'], ['sft', 'run', 'x'],
    ['sft', 'status', 'x', '--workspace'], ['sft', 'run', 'x', '--bindings', 'b', '--allocation', '--json']])
def test_usage_never_launches(args, capsys):
    assert native_cli.main(args + ['--json']) == 2
    assert json.loads(capsys.readouterr().out)['error']['code'] == 'USAGE'


@pytest.mark.parametrize('error', [HubError('BLOCKED', 'missing terminal evidence'), OSError('missing evidence')])
@pytest.mark.parametrize('machine', [True, False])
def test_preserved_errors(error, machine, monkeypatch, capsys):
    def fail(*args):
        raise error
    monkeypatch.setattr('prelude_hub.sft_execution.status_sft', fail)
    args = ['sft', 'status', 'attempt'] + (['--json'] if machine else [])
    assert native_cli.main(args) == 2
    text = capsys.readouterr().out
    assert 'BLOCKED' in text if isinstance(error, HubError) else 'OPERATION_FAILED' in text


def test_installed_full_cli_passthrough_and_help(monkeypatch):
    from prelude_hub import cli
    calls = []
    monkeypatch.setattr(cli, 'main', lambda args: calls.append(args) or 19)
    assert entrypoint.main(['demo']) == 19
    assert entrypoint.main(['--help-all']) == 19
    assert calls == [['demo'], ['--help']]


@pytest.mark.parametrize('machine', [True, False])
def test_full_cli_dependency_failure(monkeypatch, capsys, machine):
    original = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == 'cli':
            raise ModuleNotFoundError('No yaml', name='yaml')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    assert entrypoint.main(['demo'] + (['--json'] if machine else [])) == 2
    assert 'CONTROLLER_DEPENDENCY' in capsys.readouterr().out


def test_module_uses_argv_without_site_packages(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    env = {'PATH': '/usr/bin:/bin', 'PYTHONPATH': str(repo / 'src'), 'PYTHONDONTWRITEBYTECODE': '1'}
    result = subprocess.run([sys.executable, '-S', '-m', 'prelude_hub', '--json', 'sft', 'status', str(tmp_path / 'absent')],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert json.loads(result.stdout)['error']['code'] == 'CONFIG_READ'
    assert 'ModuleNotFoundError' not in result.stderr


@pytest.mark.parametrize('owner', ['post_training_checkout', 'megatron_checkout', 'both', 'neither'])
def test_sft_run_routes_json_bindings_without_site_packages_or_yaml_authoring_reads(tmp_path, owner):
    from prelude_hub.sft_bindings import MEGATRON_PATHS, TRL_PATHS

    repo = Path(__file__).resolve().parents[1]
    run = tmp_path / 'run.yaml'
    run.write_text('normal: YAML authoring is reserved for the configured worker\n')
    image, environment, data = [tmp_path / name for name in ('image.sif', 'env.sh', 'data.jsonl')]
    for path in (image, environment, data):
        path.write_text('fixture')
    site = tmp_path / 'site.json'
    site.write_text(json.dumps({'container': {'image': str(image), 'env_file': str(environment)},
                               'slurm': {'mem': 'invalid', 'wall_time': '00:01:00'}}))
    paths = MEGATRON_PATHS if owner == 'megatron_checkout' else TRL_PATHS
    value = {'schema_version': 2, **{key: str(tmp_path / key) for key in paths},
             'train_data': str(data), 'site_config': str(site), 'output_root': str(tmp_path / 'runs')}
    if owner == 'both':
        value['megatron_checkout'] = str(tmp_path / 'native')
    elif owner == 'neither':
        value.pop('post_training_checkout')
    binding = tmp_path / 'bindings.json'
    binding.write_text(json.dumps(value))
    result = subprocess.run([sys.executable, '-S', '-B', '-m', 'prelude_hub', '--json', 'sft', 'run', str(run),
                             '--bindings', str(binding), '--allocation', 'no-site-fixture'],
                            env={'PATH': '/usr/bin:/bin', 'PYTHONPATH': str(repo / 'src')},
                            capture_output=True, text=True)
    assert result.returncode == 2 and 'Traceback' not in result.stderr
    error = json.loads(result.stdout)['error']
    assert error['code'] == 'SFT_EXECUTION'
    attempts = list((tmp_path / 'runs').glob('.hub-sft-attempts/*'))
    if owner in {'both', 'neither'}:
        assert 'exactly one native owner path' in error['message'] and not attempts
    else:
        assert 'Set site mem' in error['message'] and len(attempts) == 1
        meta = json.loads((attempts[0] / 'attempt.json').read_text())
        expected = 'megatron-prelude' if owner == 'megatron_checkout' else 'post-training-trl'
        assert meta.get('implementation', 'post-training-trl') == expected
        assert not (attempts[0] / 'authored').exists()


@pytest.mark.parametrize('python_name', ['python3', 'python3.12', 'python3.11'])
@pytest.mark.parametrize('args,error_code', [
    (['--help'], None),
    (['--json', 'sft', 'status', 'absent'], 'CONFIG_READ'),
    (['--json', 'prime-rl', 'run', 'absent', '--bindings', 'absent-profile.json',
      '--allocation', '42'], 'PRIME_RUN_INPUT'),
    (['--json', 'prime-rl', 'postrun', 'absent', '--bindings', 'absent-profile.json',
      '--evaluation-options', 'absent-evaluation.json', '--output', 'new'], 'PRIME_POSTRUN_INPUT'),
])
def test_checkout_launcher_preserves_pristine_sources_without_site_packages(tmp_path, python_name,
                                                                           args, error_code):
    repo = Path(__file__).resolve().parents[1]
    checkout = tmp_path / 'checkout with spaces'
    shutil.copytree(repo / 'src', checkout / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(repo / 'hub', checkout / 'hub')
    binaries = tmp_path / 'bin'
    binaries.mkdir()
    for name in ['python3', 'python3.12', 'python3.11']:
        interpreter = binaries / name
        command = f'exec {shlex.quote(sys.executable)} -S "$@"' if name == python_name else 'exit 1'
        interpreter.write_text('#!/bin/sh\n' + command + '\n')
        interpreter.chmod(0o755)

    def inventory():
        return {str(path.relative_to(checkout)): path.read_bytes() if path.is_file() else None
                for path in checkout.rglob('*')}

    before = inventory()
    result = subprocess.run([str(checkout / 'hub'), *args], cwd=tmp_path,
                            env={'PATH': f'{binaries}:/usr/bin:/bin'}, capture_output=True, text=True)
    assert result.returncode == (2 if error_code else 0), result.stderr
    if error_code:
        assert json.loads(result.stdout)['error']['code'] == error_code
    else:
        assert 'usage:' in result.stdout
    assert 'ModuleNotFoundError' not in result.stderr
    assert inventory() == before


def test_explicit_argv_default(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['hub', 'sft', 'run', 'x', '--bindings', 'y'])
    assert native_cli.main() == 2
    assert entrypoint.main() == 2
    assert '--allocation' in capsys.readouterr().out


@pytest.mark.parametrize('text', ['{"a":1,"a":2}', '{"a":{"b":1,"b":2}}', '[1]', '{"a":NaN}', '{"a":Infinity}'])
def test_json_refuses_ambiguous_or_nonfinite_config(tmp_path, text):
    path = tmp_path / 'site.json'
    path.write_text(text)
    with pytest.raises(HubError):
        native_config_io.load_mapping(path)


def test_json_and_yaml_share_meaning(tmp_path):
    path = tmp_path / 'profile.json'
    path.write_text('{"name":"on","mode":"no","nodes":2,"flag":true}')
    expected = native_config_io.load_mapping(path)
    path.write_text('name: on\nmode: no\nnodes: 2\nflag: true\n')
    assert native_config_io.load_mapping(path) == expected
    path.write_text('name: a\nname: b\n')
    with pytest.raises(HubError, match='unique'):
        native_config_io.load_mapping(path)


@pytest.mark.parametrize('raw', [None, b'\xff'])
def test_config_read_error(tmp_path, raw):
    path = tmp_path / 'bad'
    if raw is not None:
        path.write_bytes(raw)
    with pytest.raises(HubError, match='CONFIG_READ'):
        native_config_io.load_mapping(path)


@pytest.mark.parametrize('missing', ['yaml', 'unrelated'])
def test_optional_yaml_dependency(tmp_path, monkeypatch, missing):
    path = tmp_path / 'profile.yaml'
    path.write_text('key: value\n')
    original = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == 'config':
            raise ModuleNotFoundError('missing', name=missing)
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    with pytest.raises(HubError if missing == 'yaml' else ModuleNotFoundError):
        native_config_io.load_mapping(path)


def test_startup_shows_selected_inputs_and_live_log_directory(tmp_path, monkeypatch, capsys):
    from prelude_hub import sft_execution
    def run(*args, progress, **kwargs):
        progress('created', tmp_path)
        progress('train', tmp_path)
        return {'status': 'completed', 'attempt': str(tmp_path)}
    monkeypatch.setattr(sft_execution, 'run_sft', run)
    monkeypatch.setattr(sft_execution, 'status_sft', lambda path: {'selected': {'data': 'reviewed.jsonl', 'model': 'model-pinned'}})
    assert native_cli.main(['--json', 'sft', 'run', 'r', '--bindings', 'b', '--allocation', '42']) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)['result']['status'] == 'completed'
    assert 'reviewed.jsonl' in output.err and 'model-pinned' in output.err and 'Live logs:' in output.err


@pytest.fixture(params=['checkout', 'outside', 'installed', 'nonexecutable'])
def invocation(request, tmp_path, monkeypatch):
    checkout = tmp_path / 'checkout with spaces'
    checkout.mkdir()
    source = checkout / 'src/prelude_hub/native_cli.py'
    monkeypatch.setattr(native_cli, '__file__', str(source))
    if request.param in {'checkout', 'outside', 'nonexecutable'}:
        script = checkout / 'hub'
        script.write_text('#!/bin/sh\n')
        script.chmod(0o644 if request.param == 'nonexecutable' else 0o755)
    monkeypatch.chdir(checkout if request.param == 'checkout' else tmp_path)
    expected = './hub' if request.param == 'checkout' else shlex.quote(str(checkout / 'hub')) if request.param == 'outside' else 'hub'
    return expected


@pytest.mark.parametrize('machine', [False, True])
def test_recovery_command_uses_available_launcher(invocation, machine, monkeypatch, capsys):
    original = {'status': 'failed', 'attempt': 'retained-attempt',
                'next': 'hub sft resume retained-attempt --allocation 42'}
    monkeypatch.setattr('prelude_hub.sft_execution.status_sft', lambda path: original)
    assert native_cli.main(['sft', 'status', 'retained-attempt'] + (['--json'] if machine else [])) == 0
    text = capsys.readouterr().out
    shown = json.loads(text)['result']['next'] if machine else text
    assert invocation + ' sft resume retained-attempt --allocation 42' in shown
    assert original['next'] == 'hub sft resume retained-attempt --allocation 42'


@pytest.mark.parametrize('machine', [False, True])
@pytest.mark.parametrize('failure', ['native', 'generic'])
def test_recovery_error_uses_available_launcher(invocation, machine, failure, monkeypatch, capsys):
    error = HubError('ACCOUNTING', 'Pending accounting', 'attempt', 'Run hub sft finish attempt --allocation 42.')
    def fail(path):
        raise error if failure == 'native' else OSError('Unreadable attempt')
    monkeypatch.setattr('prelude_hub.sft_execution.status_sft', fail)
    assert native_cli.main(['sft', 'status', 'attempt'] + (['--json'] if machine else [])) == 2
    text = capsys.readouterr().out
    shown = json.loads(text)['error']['hint'] if machine else text
    action = 'finish' if failure == 'native' else 'status'
    assert invocation + ' sft ' + action in shown
    assert error.hint == 'Run hub sft finish attempt --allocation 42.'


def test_help_and_usage_use_available_launcher(invocation, capsys):
    with pytest.raises(SystemExit):
        native_cli.main(['--help'])
    assert invocation + ' sft run --help' in capsys.readouterr().out
    assert native_cli.main(['sft', 'run', 'missing-bindings', '--json']) == 2
    assert invocation + ' sft --help' in json.loads(capsys.readouterr().out)['error']['hint']


def test_command_rendering_preserves_prose_and_existing_paths(invocation):
    text = 'Use an installed hub environment. Run hub sft status a, or ./hub sft status a.'
    assert native_cli.command_text(text) == 'Use an installed hub environment. Run ' + invocation + ' sft status a, or ./hub sft status a.'


@pytest.mark.parametrize('machine', [True, False])
@pytest.mark.parametrize('allocation', ['42', None])
def test_prime_postrun_dispatch_uses_explicit_paths(tmp_path, monkeypatch, capsys, machine, allocation):
    from prelude_hub import prime_rl_postrun_entrypoint

    calls = []
    expected = {'kind': 'native_prime_postrun', 'status': 'complete',
                'result_path': str(tmp_path / 'new evidence/result.json'),
                'classification': 'UNQUALIFIED_DIAGNOSTIC', 'simulation': allocation is None,
                'release_eligible': False, 'descendant_reuse_allowed': False}

    def run(path, **kwargs):
        calls.append((path, kwargs))
        print('audit starting', file=sys.stderr)
        return expected

    monkeypatch.setattr(prime_rl_postrun_entrypoint, 'run_native_postrun', run)
    args = ['prime-rl', 'postrun', 'chosen attempt', '--workspace', str(tmp_path),
            '--bindings', 'site.json', '--evaluation-options', 'eval.json', '--output', 'new evidence']
    if allocation:
        args += ['--allocation', allocation, '--inference', 'inference.toml']
    if machine:
        args += ['--json']
    assert entrypoint.main(args) == 0
    captured = capsys.readouterr()
    assert captured.err == 'audit starting\n'
    if machine:
        assert json.loads(captured.out) == {'ok': True, 'result': expected}
    else:
        assert 'Prime-RL postrun: complete' in captured.out
        assert expected['result_path'] in captured.out
        assert 'UNQUALIFIED_DIAGNOSTIC' in captured.out
        assert 'SFT' not in captured.out
    assert calls == [(tmp_path / 'chosen attempt', {
        'bindings': tmp_path / 'site.json', 'evaluation_options': tmp_path / 'eval.json',
        'output': tmp_path / 'new evidence', 'allocation': allocation,
        'inference': tmp_path / 'inference.toml' if allocation else None})]


@pytest.mark.parametrize('error', [HubError('PRIME_POSTRUN_INPUT', 'Training is incomplete'),
                                 OSError('Unreadable runtime profile')])
def test_prime_postrun_failure_keeps_native_diagnostic_guidance(tmp_path, monkeypatch, capsys, error):
    from prelude_hub import prime_rl_postrun_entrypoint

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(prime_rl_postrun_entrypoint, 'run_native_postrun', fail)
    args = ['--json', 'prime-rl', 'postrun', str(tmp_path), '--bindings', 'site.json',
            '--evaluation-options', 'eval.json', '--output', 'fresh']
    assert native_cli.main(args) == 2
    document = json.loads(capsys.readouterr().out)
    assert document['ok'] is False
    assert document['error']['message'] == (str(error) if isinstance(error, OSError) else error.message)
    assert 'sft status' not in document['error']['hint']
    if isinstance(error, OSError):
        assert 'fresh --output' in document['error']['hint']


@pytest.mark.parametrize('args', [[], ['--evaluation-options', 'eval.json'], ['--output', 'new']])
def test_prime_missing_options_never_launch_and_offer_correct_help(args, monkeypatch, capsys):
    from prelude_hub import prime_rl_postrun_entrypoint

    def unexpected(*args, **kwargs):
        raise AssertionError('An incomplete command must not reach execution.')

    monkeypatch.setattr(prime_rl_postrun_entrypoint, 'run_native_postrun', unexpected)
    assert native_cli.main(['--json', 'prime-rl', 'postrun', 'a', '--bindings', 'profile', *args]) == 2
    document = json.loads(capsys.readouterr().out)
    assert document['error']['code'] == 'USAGE'
    assert 'prime-rl --help' in document['error']['hint']


def test_prime_postrun_checks_missing_input_without_installed_packages(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    env = {'PATH': '/usr/bin:/bin', 'PYTHONPATH': str(repo / 'src'), 'PYTHONDONTWRITEBYTECODE': '1'}
    result = subprocess.run([sys.executable, '-S', '-m', 'prelude_hub', '--json', 'prime-rl', 'postrun',
                             str(tmp_path / 'absent'), '--bindings', 'absent-profile.json',
                             '--evaluation-options', 'absent-evaluation.json', '--output', 'new'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert json.loads(result.stdout)['error']['code'] == 'PRIME_POSTRUN_INPUT'
    assert 'ModuleNotFoundError' not in result.stderr


def test_finish_dispatch_resolves_collection_site_and_help(tmp_path, monkeypatch, capsys):
    calls = []
    def finish(*args, **kwargs):
        calls.append((args, kwargs))
        return {'status': 'completed', 'attempt': str(args[0])}
    monkeypatch.setattr('prelude_hub.sft_execution.finish_sft', finish)
    assert native_cli.main(['sft', 'finish', 'attempt', '--collection-site', 'recovery.json',
                            '--workspace', str(tmp_path), '--allocation', '99', '--json']) == 0
    assert calls[0][0] == (tmp_path / 'attempt', '99')
    assert calls[0][1]['collection_site'] == tmp_path / 'recovery.json'
    with pytest.raises(SystemExit) as result:
        native_cli.main(['sft', 'finish', '--help'])
    assert result.value.code == 0
    assert '--collection-site' in capsys.readouterr().out


@pytest.mark.parametrize('action', ['run', 'resume', 'status'])
def test_collection_site_is_available_only_for_finish(action, capsys):
    args = ['sft', action, 'attempt', '--collection-site', 'site.json', '--json']
    if action == 'run':
        args += ['--bindings', 'bindings.json']
    assert native_cli.main(args) == 2
    assert json.loads(capsys.readouterr().out)['error']['code'] == 'USAGE'
