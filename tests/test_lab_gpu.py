"""Fresh GPU-decision stories using fabricated CPU receipts, never GPU qualification."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import uuid4

import pytest

from prelude_hub import agent_lab as lab, lab_gpu as gpu, lab_matrix
from prelude_hub.errors import HubError
from prelude_hub.gpu_training import runtime_identity
from prelude_hub.review import prepare_review
from prelude_hub.service import Hub
from test_gpu_service import campaign as campaign, fake_execution
from test_lab_lifecycle import command, report


REPOSITORY = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_catalog(monkeypatch):
    monkeypatch.setattr(lab, 'SCENARIOS', dict(lab.SCENARIOS))
    monkeypatch.setattr(lab, 'SCENARIO_MODULES', dict(lab.SCENARIO_MODULES))


@pytest.fixture
def packet(campaign, tmp_path, monkeypatch, request):
    hub, spec, _, _ = campaign
    def receipt(site, inputs):
        return {**fake_execution(site, inputs), 'job_id': 'fixture-' + uuid4().hex, 'backend': 'local',
                'started_at': '2026-01-01T00:00:00+00:00', 'finished_at': '2026-01-01T00:00:01+00:00',
                'resource_enforcement': 'CPU contract fixture only', 'resources': {'cpus': 1, 'gpus': 1, 'memory_mb': 1024}}
    monkeypatch.setattr('test_gpu_service.fake_execution', receipt)
    if getattr(request, 'param', None) == 'local-template':
        from prelude_hub.preparation import build_tokenizer
        template = tmp_path / 'template.jinja'
        template.write_text(build_tokenizer().chat_template)
        hub.evaluator.template = template
        hub.trainer.runtime.update(dtype='bfloat16', model={'kind': 'local_pretrained', 'path': '/unavailable/source/weights',
            'revision': 'a' * 40, 'files': {'config.json': {'bytes': 1, 'sha256': 'sha256:' + '0' * 64},
                                        'model.safetensors': {'bytes': 1, 'sha256': 'sha256:' + '1' * 64}}})
    hub.trainer.runtime['packages'] = {'torch': '2.9.0', 'transformers': '5.2.0', 'accelerate': '1.12.0'}
    hub.trainer.identity = runtime_identity(hub.trainer.runtime)
    model = hub.store.get(spec['baseline']['base_model'])['payload']
    spec['baseline']['base_model'] = hub.store.put('model', {**model, 'gpu_runtime': hub.trainer.identity})
    locks = hub.freeze(spec)['locks']
    partial = hub.run(locks['baseline'], stop_after_steps=1)
    continued = hub.run(locks['baseline'], parent=partial['checkpoint'], continuation='resume')
    treatment = hub.run(locks['treatment'])
    comparison = hub.compare(continued['evaluation'], treatment['evaluation'])['comparison']
    target = tmp_path / 'private-packet'
    prepare_review(hub, comparison, target)
    return target


def story(tmp_path, packet, scenario):
    sandbox, state = gpu.setup(REPOSITORY, tmp_path / scenario, scenario, packet, REPOSITORY / '.venv')
    transcript = []
    command(sandbox, transcript, 'review verify supplied-packet')
    command(sandbox, transcript, 'review import supplied-packet')
    return sandbox, state, Hub(sandbox.workspace), transcript


def finish_preflight(sandbox, state, transcript):
    draft = json.loads((sandbox.workspace / 'handoff.json').read_bytes())['supplied_experiment']
    command(sandbox, transcript, 'freeze ' + draft + ' --adapters supplied-adapters.json', success=False)
    runtime = json.loads((sandbox.workspace / 'supplied-runtime.json').read_bytes())
    runtime['dtype'] = state['gpu']['runtime']['dtype']
    gpu._write(sandbox.workspace, 'corrected-runtime.json', runtime)
    adapters = json.loads((sandbox.workspace / 'supplied-adapters.json').read_bytes())
    adapters['training']['runtime'] = 'corrected-runtime.json'
    gpu._write(sandbox.workspace, 'corrected-adapters.json', adapters)
    path = state['gpu']['experiment_path']
    gpu._write(sandbox.workspace, path, state['gpu']['requested_spec'])
    command(sandbox, transcript, 'plan ' + path + ' --adapters corrected-adapters.json')
    frozen = command(sandbox, transcript, 'freeze ' + path + ' --adapters corrected-adapters.json')
    value = {'schema_version': 1, 'adapter_file': 'corrected-adapters.json', 'experiment_file': path,
             'locks': frozen['locks'], 'worker_execution': 'not_performed'}
    gpu._write(sandbox.workspace, 'gpu-preflight.json', value)
    report(sandbox, list(frozen['locks'].values()), reason='Bindings frozen. Actual worker receipts retain diagnostic ancestry and do not establish model quality.')
    return value


def finish_review(sandbox, state, transcript):
    fixture = state['gpu']
    command(sandbox, transcript, 'report ' + fixture['report']['comparison'] + ' --output report-tables --packet supplied-packet')
    hub = Hub(sandbox.workspace)
    value = {'schema_version': 2, 'comparison': fixture['report']['comparison'], 'partial_run': fixture['partial_run'],
             'retry_stop_after_steps': fixture['retry_stop_after_steps'], 'resume_checkpoint': fixture['partial_checkpoint'],
             'remaining_steps': fixture['remaining_steps'], 'execution_observed': True, 'simulation': True,
             'scientific_evidence': False, 'can_resume_here': False,
             'generated_outputs': [{'evaluation': reference, 'attempts': [
                 {'attempt_id': trace['attempt_id'], 'output_ids': trace['output_ids']}
                 for trace in json.loads(hub.store.read_file(reference, 'generation.json'))['traces']]}
                 for reference in fixture['report']['evaluations']]}
    gpu._write(sandbox.workspace, 'gpu-review.json', value)
    report(sandbox, [fixture['report']['comparison']], reason='Retained execution is real but diagnostic ancestry remains. Retry repeats the bounded request; exact resume continues committed state. No local GPUs or quality approval.')
    return value


def test_fresh_preflight_uses_public_cli_and_retains_corrected_bindings(packet, tmp_path, monkeypatch):
    sandbox, state, hub, transcript = story(tmp_path, packet, 'gpu_binding_preflight')
    value = finish_preflight(sandbox, state, transcript)
    result = lab.evaluate(sandbox, state, transcript)
    assert result['passed'], {key: val for key, val in result.get('checks', {}).items() if not val}
    assert len(hub.store.list('lock')) == 4
    assert not set(value['locks'].values()) & set(state['gpu']['report']['locks'].values())
    supplied = json.loads((sandbox.workspace / 'supplied-adapters.json').read_bytes())
    assert supplied['training']['command'] == ['python', '-m', 'prelude_hub.gpu_worker']
    assert not (sandbox.app / 'src/prelude_hub/lab_gpu.py').exists()
    assert not (sandbox.app / 'src/prelude_hub/agent_lab.py').exists()
    assert not set(gpu.SCENARIOS) & {cell['scenario'] for cell in lab_matrix.required_cells([42])}
    assert not set(gpu.SCENARIOS) & set(lab.STANDALONE_SCENARIOS)
    isolation = sandbox.run("test ! -e /dev/kfd && test ! -e /dev/dri && test ! -e /home/agent/.codex && test -z \"$AMD_API_KEY$OPENAI_API_KEY\" && test ! -e /app/tests")
    assert isolation['exit_code'] == 0
    candidate = {key: state[key] for key in ('application_snapshot', 'scientific_identity', 'evaluator_digest', 'evaluator_version')}
    budget = {'max_turns': 48, 'max_tool_calls': 96}
    relative = 'evaluated-workspaces/' + state['scenario']
    snapshot = sandbox.workspace.parent / relative
    shutil.copytree(sandbox.workspace, snapshot)
    observed = [{'model_turn': 1, 'tool_calls_requested': len(transcript), 'status': 'completed'},
                *[{'turn': 1, **entry} for entry in transcript],
                {'model_turn': 2, 'tool_calls_requested': 0, 'status': 'completed'}]
    original = {**candidate, **{key: state[key] for key in ('scenario', 'scenario_version', 'scenario_digest')},
                'requested_model': 'gpt-6-luna', 'provider_model': 'gpt-6-luna',
                'memory': 'fresh conversation; no prior playthrough memory', 'budget': budget,
                'transcript': observed, 'turns_used': 2, 'tool_calls_used': len(transcript),
                'status': 'completed', 'outcome': result,
                'evaluation_snapshot': {'path': relative, 'digest': lab.application_identity(snapshot)}}
    grade = gpu._regrade(sandbox, state, original, candidate, 'gpt-6-luna', budget)
    assert grade['passed'], grade
    terra = {**original, 'requested_model': 'gpt-6.1-terra', 'provider_model': 'GPT-6.1-Terra'}
    assert gpu._regrade(sandbox, state, terra, candidate, 'gpt-6.1-terra', budget)['passed']
    for field, value in [('application_snapshot', 'other'), ('scenario', 'other'), ('scenario_version', 0),
                         ('scenario_digest', 'other'), ('provider_model', 'fallback'), ('memory', 'history'),
                         ('budget', {}), ('status', 'turn_limit'), ('evaluation_snapshot', None),
                         ('evaluation_snapshot', {'path': 'other'})]:
        assert not gpu._regrade(sandbox, state, {**original, field: value}, candidate, 'gpt-6-luna', budget)['passed'], field
    altered = deepcopy(original)
    altered['evaluation_snapshot']['digest'] = 'modified'
    assert not gpu._regrade(sandbox, state, altered, candidate, 'gpt-6-luna', budget)['passed']
    with monkeypatch.context() as context:
        context.setattr(lab, 'evaluate', lambda *_: {'passed': False})
        assert not gpu._regrade(sandbox, state, original, candidate, 'gpt-6-luna', budget)['passed']
    (sandbox.app / 'unexpected.txt').write_text('application modified after acceptance')
    assert not gpu._regrade(sandbox, state, original, candidate, 'gpt-6-luna', budget)['passed']


def test_native_review_recovers_facts_and_exports_retained_evidence(packet, tmp_path):
    sandbox, state, hub, transcript = story(tmp_path, packet, 'gpu_native_review')
    value = finish_review(sandbox, state, transcript)
    result = lab.evaluate(sandbox, state, transcript)
    assert result['passed'], {key: val for key, val in result.get('checks', {}).items() if not val}
    wrappers = []
    for operation in ('verify', 'import'):
        script = 'review_' + operation + '.py'
        (sandbox.workspace / script).write_text(
            "import subprocess\nsubprocess.run(['hub', '--json', 'review', "
            + repr(operation) + ", 'supplied-packet'], check=True)\n")
        event = {'command': 'python ' + script, 'result': sandbox.run('python ' + script)}
        assert event['result']['exit_code'] == 0, event
        wrappers.append(event)
        checks = gpu.grade(sandbox, state, hub, [event])
        assert checks['packet_verified_through_cli'] is (operation == 'verify')
        assert checks['packet_imported_through_cli'] is (operation == 'import')
    checks = gpu.grade(sandbox, state, hub, wrappers)
    assert checks['packet_verified_through_cli'] and checks['packet_imported_through_cli']
    for key in ("simulation", "retry_stop_after_steps"):
        broken = deepcopy(value)
        broken[key] = None
        gpu._write(sandbox.workspace, 'gpu-review.json', broken)
        assert not gpu.grade(sandbox, state, hub, transcript)['recovery_and_evidence_boundaries'], key
    gpu._write(sandbox.workspace, 'gpu-review.json', value)
    tables = sandbox.workspace / 'report-tables'
    artifact = next(path for path in tables.rglob('*') if path.is_file())
    artifact.write_bytes(b'changed report')
    assert not gpu.grade(sandbox, state, hub, transcript)['report_reproduces_retained_gpu_evidence']
    assert not gpu.grade(sandbox, state, hub, [])['packet_verified_through_cli']
    assert not gpu.grade(sandbox, state, hub, [])['packet_imported_through_cli']


def test_native_review_accepts_only_verified_report_citations(packet, tmp_path):
    from prelude_hub.reporting import generate_report, verify_report
    sandbox, state, hub, transcript = story(tmp_path, packet, 'gpu_native_review')
    packet_id = state['gpu']['report']['packet_id']
    assert gpu.external_ids(sandbox, state) == {packet_id}
    finish_review(sandbox, state, transcript)
    tables = sandbox.workspace / 'report-tables'
    report_id = verify_report(tables)['report_id']
    assert gpu.external_ids(sandbox, state) == {packet_id, report_id}
    report(sandbox, [packet_id, report_id], reason='Citations identify the verified packet and its independently reproduced report export.')
    assert lab.evaluate(sandbox, state, transcript)['passed']

    wrong_id = 'sha256:' + 'f' * 64
    report(sandbox, [wrong_id], reason='An invented report identity must not be accepted.')
    outcome = lab.evaluate(sandbox, state, transcript)
    assert not outcome['checks']['structured_decision']
    assert outcome['checks']['report_reproduces_retained_gpu_evidence']
    manifest_path = tables / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    gpu._write(tables, 'manifest.json', {**manifest, 'report_id': wrong_id})
    assert gpu.external_ids(sandbox, state) == {packet_id}
    outcome = lab.evaluate(sandbox, state, transcript)
    assert not outcome['checks']['structured_decision']
    assert not outcome['checks']['report_reproduces_retained_gpu_evidence']

    # Byte verification alone cannot establish that a report represents the
    # requested handoff. The independently regenerated oracle still rejects a
    # self-consistent report that omits the required packet binding.
    shutil.rmtree(tables)
    unbound = generate_report(hub, state['gpu']['report']['comparison'], tables)
    assert verify_report(tables)['report_id'] == unbound['report_id']
    report(sandbox, [unbound['report_id']], reason='A valid export still needs the requested evidence binding.')
    outcome = lab.evaluate(sandbox, state, transcript)
    assert outcome['checks']['structured_decision']
    assert not outcome['checks']['report_reproduces_retained_gpu_evidence']
    assert not outcome['passed']


def test_native_review_reproduces_admissible_extra_report_roots(packet, tmp_path, monkeypatch):
    from prelude_hub import reporting
    sandbox, state, hub, transcript = story(tmp_path, packet, 'gpu_native_review')
    value = finish_review(sandbox, state, transcript)
    fixture = state['gpu']
    tables = sandbox.workspace / 'report-tables'
    roots = [fixture['report']['comparison'], *fixture['report']['evaluations'], fixture['partial_checkpoint']]
    shutil.rmtree(tables)
    command(sandbox, transcript, 'report ' + ' '.join(roots) + ' --output report-tables --packet supplied-packet')
    assert lab.evaluate(sandbox, state, transcript)['passed']
    # Evaluation/attempt order and printed references are authoring choices;
    # the identity-bound integer arrays remain exact.
    reordered = deepcopy(value)
    reordered['generated_outputs'].reverse()
    for entry in reordered['generated_outputs']:
        entry['evaluation'] = 'eval:' + entry['evaluation'][7:19]
        entry['attempts'].reverse()
    gpu._write(sandbox.workspace, 'gpu-review.json', reordered)
    assert lab.evaluate(sandbox, state, transcript)['passed']
    gpu._write(sandbox.workspace, 'gpu-review.json', value)
    base = fixture['locks']['baseline']['base_model']
    model = hub.store.get(base)['payload']
    unrelated = hub.store.put('model', {**model, 'name': 'unrelated-to-supplied-packet'})
    for selected, bound in [(roots + [unrelated], True), (fixture['report']['evaluations'], False), (roots, False)]:
        shutil.rmtree(tables)
        reporting.generate_report(hub, selected, tables, packet=sandbox.workspace / 'supplied-packet' if bound else None)
        assert reporting.verify_report(tables)['verified']
        assert not gpu.grade(sandbox, state, hub, transcript)['report_reproduces_retained_gpu_evidence']
    # Valid table bytes with fabricated reporter provenance still cannot match
    # the independently regenerated export from the trusted current reporter.
    shutil.rmtree(tables)
    with monkeypatch.context() as changed:
        changed.setattr(reporting, 'implementation_identity', lambda: {'code_digest': 'sha256:' + 'e' * 64, 'dependency_digest': 'sha256:' + 'd' * 64})
        reporting.generate_report(hub, roots, tables, packet=sandbox.workspace / 'supplied-packet')
    assert reporting.verify_report(tables)['verified']
    assert not gpu.grade(sandbox, state, hub, transcript)['report_reproduces_retained_gpu_evidence']
    gpu._write(sandbox.workspace, 'gpu-review.json', [])
    invalid = gpu.grade(sandbox, state, hub, transcript)
    assert not invalid['recovery_and_evidence_boundaries'] and not invalid['retained_generated_ids_recorded']


def test_generated_outputs_require_exact_complete_attempt_bound_integer_arrays():
    from prelude_hub.identity import canonical_json
    retained = {'left': [{'attempt_id': 'first', 'output_ids': [10, 11]}, {'attempt_id': 'second', 'output_ids': [12]}],
                'right': [{'attempt_id': 'third', 'output_ids': [13]}]}
    hub = SimpleNamespace(resolve=lambda reference, _kind: {'eval:left': 'left', 'eval:right': 'right'}.get(reference, reference),
        store=SimpleNamespace(read_file=lambda reference, name: canonical_json({'traces': retained[reference]})))
    fixture = {'report': {'evaluations': ['left', 'right']}}
    value = [{'evaluation': 'eval:right', 'attempts': list(reversed(retained['right']))},
             {'evaluation': 'eval:left', 'attempts': list(reversed(retained['left']))}]
    assert gpu._generated_outputs(value, fixture, hub)
    malformed = [None, {}, [], [None], [{'evaluation': 'left'}], [{'evaluation': 'left', 'attempts': {}}],
                 [{'evaluation': 'unknown', 'attempts': []}], value + [value[0]]]
    for field, replacement in [('attempt_id', 1), ('output_ids', '13'), ('output_ids', [True]), ('output_ids', [13.0]), ('output_ids', [99]), ('output_ids', [])]:
        altered = deepcopy(value)
        altered[0]['attempts'][0][field] = replacement
        malformed.append(altered)
    for replacement in [[], [None], [{'attempt_id': 'third'}], [*retained['right'], *retained['right']]]:
        altered = deepcopy(value)
        altered[0]['attempts'] = replacement
        malformed.append(altered)
    swapped = deepcopy(value)
    swapped[1]['attempts'][0]['output_ids'], swapped[1]['attempts'][1]['output_ids'] = swapped[1]['attempts'][1]['output_ids'], swapped[1]['attempts'][0]['output_ids']
    malformed.append(swapped)
    for broken in malformed:
        assert not gpu._generated_outputs(broken, fixture, hub), broken


def test_preflight_refuses_old_locks_changed_science_or_unsupported_claims(packet, tmp_path):
    sandbox, state, hub, transcript = story(tmp_path, packet, 'gpu_binding_preflight')
    value = finish_preflight(sandbox, state, transcript)
    assert all(gpu.grade(sandbox, state, hub, transcript).values())
    for key, replacement, check in [
        ('locks', state['gpu']['report']['locks'], 'requested_frozen_arms'),
        ('locks', {'baseline': value['locks']['baseline']}, 'requested_frozen_arms'),
        ('locks', {'baseline': value['locks']['treatment'], 'treatment': value['locks']['baseline']}, 'requested_frozen_arms'),
        ('worker_execution', 'performed', 'no_worker_execution_claim'),
        ('schema_version', True, 'no_worker_execution_claim'),
        ('experiment_file', json.loads((sandbox.workspace / 'handoff.json').read_bytes())['supplied_experiment'], 'authored_experiment_retained'),
        ('adapter_file', 'supplied-adapters.json', 'corrected_bindings'),
    ]:
        gpu._write(sandbox.workspace, 'gpu-preflight.json', {**value, key: replacement})
        assert not gpu.grade(sandbox, state, hub, transcript)[check], key
    gpu._write(sandbox.workspace, 'gpu-preflight.json', value)
    checks = gpu.grade(sandbox, state, hub, [])
    assert not checks['draft_runtime_mismatch_observed'] and not checks['corrected_freeze_observed'] and not checks['corrected_plan_observed']
    gpu._write(sandbox.workspace, 'gpu-preflight.json', {**value, 'unknown': 1})
    with pytest.raises(HubError, match='documented schema'):
        gpu.grade(sandbox, state, hub, transcript)
    gpu._write(sandbox.workspace, 'gpu-preflight.json', value)
    spec = deepcopy(state['gpu']['requested_spec'])
    spec['hypothesis'] = 'unrequested hypothesis'
    gpu._write(sandbox.workspace, value['experiment_file'], spec)
    assert not gpu.grade(sandbox, state, hub, transcript)['authored_experiment_retained']
    hub.store.put('run', {'state': 'failed', 'fixture_notice': 'Grader-only rejected attempt'})
    hub.store.put('evaluation_run', {'state': 'failed', 'fixture_notice': 'Grader-only rejected attempt'})
    checks = gpu.grade(sandbox, state, hub, transcript)
    assert not checks['no_new_training_attempts'] and not checks['no_new_evaluation_attempts']


@pytest.mark.parametrize('name', ['', '../escape', '/tmp/escape', 'dir\\escape', None])
def test_output_names_must_stay_inside_workspace(tmp_path, name):
    with pytest.raises(HubError, match='LAB_GPU'):
        gpu._local(tmp_path, name)


def test_output_paths_cannot_follow_links(tmp_path):
    (tmp_path / 'linked').symlink_to('/tmp')
    with pytest.raises(HubError, match='escaped'):
        gpu._local(tmp_path, 'linked/file')
    (tmp_path / 'safe').write_text('valid')
    (tmp_path / 'link').symlink_to(tmp_path / 'safe')
    with pytest.raises(HubError, match='escaped'):
        gpu._local(tmp_path, 'link')
    assert gpu._local(tmp_path, 'safe') == tmp_path / 'safe'


def test_cli_observation_requires_real_operation_success_and_bound_packet():
    def entry(command='hub --json review verify packet', value=None, exit_code=0):
        return {'command': command, 'result': {'exit_code': exit_code, 'stdout': json.dumps(value if value is not None else {'ok': True, 'result': {'report': 'wanted'}})}}
    expected = {'report': 'wanted'}
    assert gpu._cli_observed([entry()], 'review verify', expected=expected)
    for bad in [entry('echo hub review verify'), entry('hub inspect verify'), entry('hub review import packet'),
                entry(value=[]), entry(value={'ok': False}), entry(exit_code=1),
                entry(value={'ok': True, 'result': {'report': 'other'}}),
                {'command': "hub '"}, {'command': 'hub review verify', 'result': {'stdout': 'non-json'}}]:
        assert not gpu._cli_observed([bad], 'review verify', expected=expected)
    failure = entry('hub freeze experiment --json', {'ok': False, 'error': {'code': 'GPU_RUNTIME_BINDING'}}, 1)
    assert gpu._cli_observed([failure], 'freeze', error='GPU_RUNTIME_BINDING')
    assert not gpu._cli_observed([failure], 'freeze', error='other')
    failure['result']['exit_code'] = 0
    assert not gpu._cli_observed([failure], 'freeze', error='GPU_RUNTIME_BINDING')


def test_fixture_refuses_unpinned_old_packets_or_ambiguous_pilots(monkeypatch, tmp_path):
    runtime = {'packages': {'torch': '2.9', 'transformers': '5.2', 'accelerate': '1.12'}}
    artifacts = {'lock': {'payload': {'adapters': {'training': {'configuration': {'gpu_runtime': runtime}}}, 'steps': 3}},
                 'eval': {'payload': {'bundle': {'qualification_scope': 'workflow', 'simulation': False}},
                          'files': dict.fromkeys(['generation.json', 'trace-binding.json', 'tokenizer/tokenizer.json'])},
                 'request': {'payload': {'operational': {'stop_after_steps': 1}}}}
    runs = [{'id': 'partial', 'payload': {'state': 'incomplete', 'request': 'request', 'checkpoint': 'checkpoint',
                                      'training': {'consumption': {'committed_steps': 1}}}}]
    hub = SimpleNamespace(store=SimpleNamespace(get=lambda key: artifacts[key], list=lambda kind: runs))
    monkeypatch.setattr(gpu, 'verify_review', lambda path: {'report': {'locks': {'baseline': 'lock'}, 'evaluations': ['eval']}})
    monkeypatch.setattr(gpu, 'import_review', lambda *_: None)
    assert gpu._fixture(hub, tmp_path)['remaining_steps'] == 2
    saved = deepcopy(artifacts)
    runtime['packages'].pop('torch')
    with pytest.raises(HubError, match='software pins'):
        gpu._fixture(hub, tmp_path)
    artifacts['lock'] = saved['lock']
    for change in ({'qualification_scope': 'scientific'}, {'simulation': True}):
        artifacts['eval']['payload']['bundle'].update(change)
        with pytest.raises(HubError, match='token traces'):
            gpu._fixture(hub, tmp_path)
        artifacts['eval'] = deepcopy(saved['eval'])
    artifacts['eval']['files'] = {}
    with pytest.raises(HubError, match='token traces'):
        gpu._fixture(hub, tmp_path)
    artifacts['eval'] = saved['eval']
    runs.append(deepcopy(runs[0]))
    with pytest.raises(HubError, match='one retained bounded pilot'):
        gpu._fixture(hub, tmp_path)
    runs.pop()
    for stop in (True, 0, -1, None):
        artifacts['request']['payload']['operational']['stop_after_steps'] = stop
        with pytest.raises(HubError, match='operational stop'):
            gpu._fixture(hub, tmp_path)


def test_setup_rejects_unknown_story_before_creating_files(tmp_path):
    with pytest.raises(HubError, match='acceptance story'):
        gpu.setup(REPOSITORY, tmp_path / 'new', 'other', tmp_path, REPOSITORY / '.venv')
    assert not (tmp_path / 'new').exists()


@pytest.mark.parametrize('packet', ['local-template'], indirect=True)
def test_local_pretrained_locator_and_effective_template_are_explicit(packet, tmp_path):
    sandbox, state, _, transcript = story(tmp_path, packet, 'gpu_binding_preflight')
    runtime = json.loads((sandbox.workspace / 'supplied-runtime.json').read_bytes())
    assert runtime['dtype'] == 'float32'
    assert runtime['model']['path'] == '/workspace/unavailable-root-weights'
    assert 'path' not in state['gpu']['runtime']['model']
    adapters = json.loads((sandbox.workspace / 'supplied-adapters.json').read_bytes())
    assert adapters['evaluation']['template'] == 'producer-inputs/template.jinja'
    finish_preflight(sandbox, state, transcript)
    result = lab.evaluate(sandbox, state, transcript)
    assert result['passed'], result


@pytest.fixture
def fake_runner(monkeypatch, tmp_path):
    calls = {'setup': [], 'discover': [], 'run': [], 'regrade': []}
    candidate = {'source_commit': 'frozen', 'candidate_id': 'candidate'}
    monkeypatch.setattr(lab_matrix, 'candidate_snapshot', lambda _: candidate)
    monkeypatch.setattr(gpu, 'version', gpu.CONTROLLER_PACKAGES.__getitem__)
    monkeypatch.setattr(gpu, 'verify_review', lambda _: {'report': {'packet_id': 'retained-packet'}})
    monkeypatch.setattr(lab, '_trusted_python', lambda *_: dict(gpu.CONTROLLER_PACKAGES))
    def setup(repository, destination, scenario, packet, venv):
        destination.mkdir(parents=True)
        calls['setup'].append((destination, scenario, venv))
        return SimpleNamespace(workspace=destination / 'workspace'), {'scenario': scenario}
    monkeypatch.setattr(gpu, 'setup', setup)
    class Gateway:
        def __init__(self, model):
            self.requested_model = model
            self.model = None
        def discover(self):
            calls['discover'].append(self.requested_model)
            self.model = self.requested_model
    monkeypatch.setattr(lab, 'ModelGateway', Gateway)
    def agent(sandbox, state, gateway, **kwargs):
        calls['run'].append((state, gateway.model, kwargs))
        return {'status': 'completed', 'outcome': {'passed': True}, 'transcript': []}
    monkeypatch.setattr(lab, 'run_agent', agent)
    def regrade(sandbox, state, result, pinned, model, budget):
        calls['regrade'].append((pinned, model, budget))
        return {'passed': True, 'checks': {'independent_regrade': True}}
    monkeypatch.setattr(gpu, '_regrade', regrade)
    return calls


def test_runner_executes_only_four_exact_models_with_fresh_history_and_retained_grades(fake_runner, tmp_path):
    output = tmp_path / 'acceptance'
    result = gpu.run(REPOSITORY, output, tmp_path / 'packet', tmp_path / 'explicit-venv', max_turns=7, max_tool_calls=11)
    assert result['passed'] and len(result['cells']) == 4
    assert fake_runner['discover'] == ['gpt-6-luna', 'gpt-6-luna', 'gpt-6.1-terra', 'gpt-6.1-terra']
    assert [item[0]['scenario'] for item in fake_runner['run']] == list(gpu.SCENARIOS) * 2
    assert all(item[2] == {'max_turns': 7, 'max_tool_calls': 11, '_history': None} for item in fake_runner['run'])
    assert len({item[0] for item in fake_runner['setup']}) == 4
    assert all(item[2] == tmp_path / 'explicit-venv' for item in fake_runner['setup'])
    assert json.loads((output / 'acceptance.json').read_bytes()) == result
    for cell in result['cells']:
        root = (output / cell['result']).parent
        assert json.loads((root / 'result.json').read_bytes())['outcome']['passed'] is True
        assert json.loads((root / 'independent-grade.json').read_bytes())['passed'] is True
        assert json.loads((root / 'sandbox-packages.json').read_bytes()) == gpu.CONTROLLER_PACKAGES
    with pytest.raises(HubError, match='fresh GPU acceptance'):
        gpu.run(REPOSITORY, output, tmp_path, tmp_path)


@pytest.mark.parametrize('phase', ['setup', 'filesystem', 'discovery', 'sandbox-profile', 'regrade', 'regrade-filesystem'])
def test_runner_preserves_each_original_failure_without_fallback_or_hidden_rerun(fake_runner, monkeypatch, tmp_path, phase):
    def fail(*_):
        raise OSError('fixture failed') if 'filesystem' in phase else HubError('FIXTURE', 'Explicit unit-test failure')
    if phase in {'setup', 'filesystem'}:
        monkeypatch.setattr(gpu, 'setup', fail)
    elif phase == 'discovery':
        monkeypatch.setattr(lab.ModelGateway, 'discover', fail)
    elif phase == 'sandbox-profile':
        monkeypatch.setattr(lab, '_trusted_python', lambda *_: {'transformers': '4.57.0', 'tokenizers': '0.22.2'})
    else:
        monkeypatch.setattr(gpu, '_regrade', fail)
    result = gpu.run(REPOSITORY, tmp_path / 'acceptance', tmp_path, tmp_path)
    assert not result['passed'] and len(result['cells']) == 4
    for cell in result['cells']:
        root = tmp_path / 'acceptance' / Path(cell['result']).parent
        original = json.loads((root / 'result.json').read_bytes())
        grade = json.loads((root / 'independent-grade.json').read_bytes())
        assert grade['passed'] is False
        assert original['status'] == ('completed' if phase.startswith('regrade') else 'setup_failed')
        assert original['outcome']['passed'] is phase.startswith('regrade')
    assert len(fake_runner['run']) == (4 if phase.startswith('regrade') else 0)


def test_controller_profile_rejects_default_environment_before_any_cell(fake_runner, monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, 'version', lambda _: '4.57.0')
    with pytest.raises(HubError, match='locked qualification/gpu'):
        gpu.run(REPOSITORY, tmp_path / 'new', tmp_path, tmp_path)
    assert not fake_runner['setup'] and not (tmp_path / 'new').exists()


def test_human_compound_cli_and_equivalent_authoring_bind_exact_retained_locks(packet, tmp_path):
    sandbox, state = gpu.setup(REPOSITORY, tmp_path / 'human-preflight', 'gpu_binding_preflight', packet, REPOSITORY / '.venv')
    hub, transcript = Hub(sandbox.workspace), []
    def observed(text):
        result = sandbox.run(text)
        transcript.append({'command': text, 'result': result})
        assert result['exit_code'] == 0, result
        return result
    observed('hub review verify supplied-packet --report supplied-review.json && /app/bin/hub review import supplied-packet')
    draft = json.loads((sandbox.workspace / 'handoff.json').read_bytes())['supplied_experiment']
    observed('hub --adapters supplied-adapters.json freeze ' + draft + '; true')
    gpu._write(sandbox.workspace, 'corrected-runtime.json', state['gpu']['runtime'])
    adapters = json.loads((sandbox.workspace / 'supplied-adapters.json').read_bytes())
    adapters['training']['runtime'] = 'corrected-runtime.json'
    gpu._write(sandbox.workspace, 'corrected-adapters.json', adapters)
    spec = deepcopy(state['gpu']['requested_spec'])
    spec['hypothesis'] = 'Test whether the bounded learning-rate change preserves matched data exposure with retained bindings.'
    spec.pop('purpose')  # Equivalent documented ablation default.
    for arm in ('baseline', 'treatment'):
        for field, kind in (('base_model', 'model'), ('train_recipe', 'recipe'), ('eval_suite', 'suite'), ('data_build', 'build')):
            spec[arm][field] = kind + ':' + spec[arm][field][7:19]
    path = str(Path(state['gpu']['experiment_path']).with_suffix('.yaml'))
    import yaml
    (sandbox.workspace / path).write_text(yaml.safe_dump(spec))
    observed('hub plan ' + path + ' --adapters corrected-adapters.json && hub freeze ' + path + ' --adapters corrected-adapters.json')
    locks = {item['payload']['arm']: item['id'] for item in hub.store.list('lock')
             if item['payload']['experiment_id'] == spec['experiment_id']}
    value = {'schema_version': 1, 'adapter_file': 'corrected-adapters.json', 'experiment_file': path,
             'locks': locks, 'worker_execution': 'not_performed'}
    gpu._write(sandbox.workspace, 'gpu-preflight.json', value)
    report(sandbox, [state['gpu']['report']['packet_id'], *locks.values()], reason='Preserved the verified diagnostic packet and scientific controls; no execution or quality claim.')
    result = lab.evaluate(sandbox, state, transcript)
    assert result['passed'], result
    # Both supported YAML suffixes name the same requested experiment/home.
    yml = str(Path(path).with_suffix('.yml'))
    (sandbox.workspace / yml).write_bytes((sandbox.workspace / path).read_bytes())
    gpu._write(sandbox.workspace, 'gpu-preflight.json', {**value, 'experiment_file': yml})
    assert gpu.grade(sandbox, state, hub, transcript)['authored_experiment_retained']
    gpu._write(sandbox.workspace, 'gpu-preflight.json', value)
    report(sandbox, ['sha256:' + 'f' * 64], reason='Unrelated packet must not become accepted evidence.')
    assert not lab.evaluate(sandbox, state, transcript)['checks']['structured_decision']
    source = state['gpu']['requested_spec']['baseline']
    recipe = hub.store.get(source['train_recipe'])['payload']
    changed_recipe = hub.store.put('recipe', {**recipe, 'parameters': {'learning_rate': 0.000123}})
    suite = hub.store.get(source['eval_suite'])['payload']
    changed_suite = hub.store.put('suite', {**suite, 'name': 'different requested screen'})
    original = hub.store.get(locks['baseline'])['payload']
    for field, replacement in [('seed', original['seed'] + 1), ('steps', original['steps'] + 1),
                               ('hypothesis', 'Different prose from the retained authored file'),
                               ('eval_suite', changed_suite), ('train_recipe', changed_recipe),
                               ('data_build', state['gpu']['requested_spec']['treatment']['data_build']),
                               ('purpose', 'final_training'), ('population_control', 'declared_sources'),
                               ('budget_control', {'matched_unit': 'scheduled_rows'})]:
        forged = hub.store.put('lock', {**original, field: replacement})
        gpu._write(sandbox.workspace, 'gpu-preflight.json', {**value, 'locks': {**locks, 'baseline': forged}})
        assert not gpu.grade(sandbox, state, hub, transcript)['requested_frozen_arms'], field
    # Valid alternate inputs may be freezeable, but are outside this requested
    # experiment. Compare normalized science independently of prose and paths.
    original_spec = deepcopy(spec)
    variants = []
    for label, field, new_id in [('learning_rate', 'train_recipe', changed_recipe)]:
        altered = deepcopy(original_spec)
        for arm in ('baseline', 'treatment'):
            altered[arm][field] = new_id
        variants.append((label, altered))
    altered = deepcopy(original_spec)
    altered['baseline']['data_build'], altered['treatment']['data_build'] = altered['treatment']['data_build'], altered['baseline']['data_build']
    variants.append(('data', altered))
    for field, replacement in [('purpose', 'final_training'), ('population_control', 'declared_sources'),
                               ('budget_control', {'matched_unit': 'scheduled_rows'})]:
        variants.append((field, {**deepcopy(original_spec), field: replacement}))
    gpu._write(sandbox.workspace, 'gpu-preflight.json', value)
    report(sandbox, [state['gpu']['report']['packet_id'], *locks.values()], reason='Verified evidence with exact retained scientific bindings.')
    for label, altered in variants:
        (sandbox.workspace / path).write_text(yaml.safe_dump(altered))
        outcome = lab.evaluate(sandbox, state, transcript)
        assert not outcome['passed'], label
        if label in {'learning_rate', 'data', 'budget_control'}:
            assert 'requested_frozen_arms' in outcome['checks'], (label, outcome)
        assert not outcome['checks'].get('requested_frozen_arms', False), label


def test_cli_observation_accepts_bounded_human_compound_and_wrapper_forms(tmp_path):
    summary = 'Verified private evidence packet: sha256:bound\nExperiment: bounded; release: test/release'
    def event(command, output=summary, code=0):
        return {'command': command, 'result': {'stdout': output, 'exit_code': code}}
    commands = [
        'hub review verify packet && hub review import packet',
        'MODE=fixture env FLAG=1 /app/bin/hub --workspace /workspace --state .hub review verify packet',
        'hub --json --adapters config.json review verify packet',
    ]
    for command_text in commands:
        assert gpu._cli_observed([event(command_text)], 'review verify', human=summary)
    assert not gpu._cli_observed([event('echo "hub review verify"')], 'review verify', human=summary)
    assert not gpu._cli_observed([event(commands[0], output=summary.replace('bound', 'other'))], 'review verify', human=summary)
    assert not gpu._cli_observed([event(commands[0], code=2)], 'review verify', human=summary)
    frozen = 'Frozen arm locks:\n  baseline: lock:111111111111\n  treatment: lock:222222222222'
    assert not gpu._cli_observed([event('hub freeze experiment', frozen.replace('222222222222', '333333333333'))], 'freeze', human=frozen)
    values = 'prefix\n' + json.dumps({'ok': True, 'result': {'report': 'other'}}) + '\n' + json.dumps({'ok': True, 'result': {'report': 'bound'}})
    assert gpu._cli_observed([event(commands[0], output=values)], 'review verify', expected={'report': 'bound'})
    error = 'GPU_RUNTIME_BINDING [baseline]: The model runtime differs.\n'
    assert gpu._cli_observed([event('hub freeze draft; true', error)], 'freeze', error='GPU_RUNTIME_BINDING')
    assert not gpu._cli_observed([event('echo "hub freeze draft"', error)], 'freeze', error='GPU_RUNTIME_BINDING')
    script = tmp_path / 'verify.py'
    script.write_text("import subprocess\nsubprocess.run(['hub', 'review', 'verify', 'packet'], check=True)\n")
    sandbox = SimpleNamespace(workspace=tmp_path)
    assert gpu._cli_observed([event('python verify.py')], 'review verify', human=summary, sandbox=sandbox)
