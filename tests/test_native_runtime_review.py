"""Portable evidence and failure/recovery contracts; no GPU or site access."""
from copy import deepcopy
import json
import shutil
import tracemalloc
import pytest
from prelude_hub import native_runtime_review as review
from prelude_hub.campaign import REVISION, UPSTREAM
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from prelude_hub.native_training import _inventory
from prelude_hub.pinned_files import file_entry


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))


def observation():
    # Schema emitted by native3392082; private integration also runs its emitter.
    return {
        'observation_schema': 1, 'scope': 'loaded_runtime_observation_not_qualification',
        'model_implementation': {'class': 'synthetic.Model', 'configured_attention': 'sdpa'},
        'deepspeed_plugin_config': {'status': 'unavailable'},
        'deepspeed_engine_input_config': {'status': 'unavailable'},
        'fsdp_plugin_settings': {'status': 'unavailable'},
        'wrapped_model': {'status': 'unavailable'},
        'model_config': {'status': 'observed', 'value': {'hidden_size': 16}},
        'trainer_args': {'status': 'observed', 'value': {'max_steps': 2}},
        'deepspeed_engine_effective': {'status': 'not_constructed_or_not_used'},
        'import_origins': {**{name: {'status': 'not_loaded_or_no_file'} for name in (
            'transformers', 'trl', 'accelerate', 'deepspeed', 'flash_attn', 'liger_kernel', 'post_training')}, 'torch': {'path': '/private/CANARY_IMPORT', 'size_bytes': 32,
            'mtime_ns': 1, 'stat_device': 2, 'stat_inode': 3,
            'content_sha256': None, 'content_identity': 'not_observed'}},
        'loaded_libraries': {'status': 'observed', 'files': [{
            'path': '/private/CANARY_LIBRARY.so', 'mapped_device': '00:00', 'mapped_inode': '1',
            'deleted': False, 'filesystem_stat': 'not_observed', 'content_identity': 'not_observed'}],
            'executed_kernels': 'not_observed'},
        'environment': {**{name: None for name in (
            'CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL',
            'NCCL_SOCKET_IFNAME', 'NCCL_NET_GDR_LEVEL', 'NCCL_P2P_DISABLE', 'NCCL_IB_DISABLE', 'GLOO_SOCKET_IFNAME',
            'HSA_FORCE_FINE_GRAIN_PCIE', 'HSA_OVERRIDE_GFX_VERSION', 'HIP_FORCE_DEV_KERNARG',
            'TORCH_BLAS_PREFER_HIPBLASLT', 'LD_PRELOAD', 'PYTHONPATH', 'SINGULARITY_CONTAINER', 'APPTAINER_CONTAINER')},
            'LD_LIBRARY_PATH': '/private/CANARY_ENV'},
        'hardware': {'status': 'not_initialized'},
        'driver': {'kernel_release': 'CANARY_DRIVER',
            'amdgpu_version': {'status': 'observation_failed', 'error_type': 'FileNotFoundError'},
            'amdgpu_srcversion': {'status': 'observation_failed', 'error_type': 'FileNotFoundError'},
            'nvidia_version': {'status': 'observed', 'value': 'CANARY_DRIVER'}},
        'mounts': {'status': 'not_observed'}, 'optimizer_update_observed': False,
        'attention_kernel_execution': 'not_observed', 'runtime_verified': None,
        'architecture_verified': None,
    }


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b''.join(canonical_json(row) + b'\n' for row in values))


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def trace(root, rank=0, *, attempt=None, job='777', step='2', restart='0', world=2):
    attempt = attempt or f'{rank + 1:032x}'
    base = {'schema_version': 1, 'attempt': attempt, 'rank': rank,
            'microstep': 0, 'monotonic_seconds': 1.0}
    values = [{**base, 'event': 'runtime', 'hostname': 'node0.CANARY_PRIVATE',
             'local_rank': str(rank), 'world_size': str(world),
             'scheduler': {'SLURM_JOB_ID': job, 'SLURM_STEP_ID': step, 'SLURM_RESTART_COUNT': restart}}]
    values.extend({**base, 'event': 'runtime_observation', 'stage': stage,
                   'microstep': index, 'monotonic_seconds': index + 2.0,
                   'elapsed_seconds': 0.001, 'observation': observation()}
                  for index, stage in enumerate(('trainer_attached_before_training', 'after_first_training_microstep')))
    path = root / 'native/qualification-trace' / f'rank-{rank}-{attempt}.jsonl'
    write_rows(path, values)
    return path


def change_json(path, callback):
    value = json.loads(path.read_text())
    callback(value)
    write(path, value)


def resign(root):
    """Rebind intentional synthetic changes through both retained manifests."""
    manifest = json.loads((root / 'handoff/manifest.json').read_text())
    manifest['files'] = {name: file_entry(root / 'handoff' / name)
                         for name in ('config.yaml', 'command.json')}
    manifest['handoff_id'] = digest({k: v for k, v in manifest.items() if k != 'handoff_id'})
    write(root / 'handoff/manifest.json', manifest)
    report = json.loads((root / 'report.json').read_text())
    report['handoff_id'] = manifest['handoff_id']
    report['run_directory'] = manifest['run_directory']
    report['training_owner'] = manifest['training_owner']
    report['submitted_configuration'] = json.loads((root / 'handoff/config.yaml').read_text())
    process = root / 'execution/process-result.json'
    if process.exists():
        receipt = json.loads(process.read_text())
        receipt['handoff_id'] = manifest['handoff_id']
        write(process, receipt)
        report['execution'] = receipt
    else:
        report['execution'] = None
    report['simulation'] = True if manifest.get('simulation') is True else (
        report['execution']['simulation'] if report['execution'] else None)
    report['retained_files'] = {name: pin for name, pin in _inventory(root).items() if name != 'report.json'}
    report['collection_id'] = digest({k: v for k, v in report.items() if k != 'collection_id'})
    write(root / 'report.json', report)


def collection(root, *, ranks=2):
    write(root / 'handoff/config.yaml', {'slurm': {'num_nodes': 1, 'gpus_per_node': ranks}})
    write(root / 'handoff/command.json', {'nodes': 1, 'gpus_per_node': ranks, 'argv': ['synthetic']})
    write(root / 'handoff/manifest.json', {'schema_version': 2, 'kind': 'native_campaign_handoff',
        'training_owner': {'repository': UPSTREAM, 'revision': REVISION}, 'run_directory': '/private/CANARY_RUN',
        'simulation': True})
    write(root / 'execution/process-result.json', {'schema_version': 3, 'kind': 'native_process_result',
        'handoff_id': 'pending', 'run_directory': '/private/CANARY_RUN', 'exit_code': 0, 'simulation': True,
        'scheduler': {'schema_version': 1, 'job_id': '777', 'step_id': '2', 'restart_count': 0,
            'state': 'COMPLETED', 'exit_code': {'status': 0, 'signal': 0},
            'ended_at': '2026-12-19T00:00:00+00:00', 'node_names': ['node0'],
            'observation_sha256': 'sha256:' + 'a' * 64, 'proctrack': 'proctrack/cgroup'}})
    write(root / 'report.json', {'schema_version': 2, 'kind': 'native_training_collection',
                               'native_frozen_configuration': None, 'status': 'partial'})
    for rank in range(ranks):
        trace(root, rank, world=ranks)
    resign(root)
    return root


@pytest.fixture
def retained(tmp_path):
    return collection(tmp_path / 'collection')


def code_set(report):
    return {item['code'] for item in report['gaps']}


def test_complete_is_coverage_only_and_portable(retained, tmp_path):
    result = review.review_collection(retained)
    assert result['status'] == 'observations_complete'
    assert result['expected_ranks'] == 2
    assert result['observed_ranks'] == result['complete_ranks'] == [0, 1]
    assert result['gaps'] == []
    assert all(not result[field] for field in ('runtime_qualified', 'registry_eligible', 'release_eligible'))
    assert result['simulation'] is True
    assert result['qualification_gaps'] == review.QUALIFICATION_GAPS
    assert result['review_id'] == digest({k: v for k, v in result.items() if k != 'review_id'})
    assert 'CANARY' not in json.dumps(result)
    moved = tmp_path / 'moved'
    shutil.move(retained, moved)
    assert review.review_collection(moved) == result


def test_historical_attempts_never_fill_current_rank_or_stage(retained):
    for rank in range(4):
        trace(retained, rank, attempt=f'{rank + 40:032x}', step='1', world=4)
    for job, step, restart, attempt in (('778', '2', '0', 60), ('777', '2', '1', 61)):
        trace(retained, 0, attempt=f'{attempt:032x}', job=job, step=step, restart=restart)
    current = next((retained / 'native/qualification-trace').glob('rank-1-00000000000000000000000000000002*'))
    current.unlink()
    resign(retained)
    result = review.review_collection(retained)
    assert result['excluded_traces'] == 6
    assert len(result['excluded_trace_sha256']) == 6
    assert result['observed_ranks'] == [0]
    assert code_set(result) == {'rank_missing'}


@pytest.mark.parametrize('simulation', [False, None])
def test_simulation_lineage_preserves_unknown(retained, simulation):
    change_json(retained / 'handoff/manifest.json', lambda value: value.pop('simulation'))
    change_json(retained / 'execution/process-result.json', lambda value: value.update(simulation=simulation))
    resign(retained)
    assert review.review_collection(retained)['simulation'] is simulation


def test_missing_receipt_and_legacy_receipt_do_not_guess(retained):
    process = retained / 'execution/process-result.json'
    change_json(process, lambda value: (value.update(schema_version=2), value.pop('scheduler')))
    resign(retained)
    result = review.review_collection(retained)
    assert code_set(result) == {'terminal_scheduler_binding_missing', 'unattributed_traces', 'rank_missing'}
    assert result['unattributed_traces'] == 2
    process.unlink()
    resign(retained)
    assert review.review_collection(retained)['process_receipt_sha256'] is None


@pytest.mark.parametrize('mutation,code', [
    (lambda rs: rs.pop(), 'observation_stage_missing'),
    (lambda rs: rs[1].update(status='emission_failed', error_type='CANARY'), 'observation_emission_failed'),
    (lambda rs: rs[1]['observation'].update(observation_schema=2), 'unsupported_observation_schema'),
    (lambda rs: rs[1]['observation'].pop('hardware'), 'observation_sections_incomplete'),
    (lambda rs: rs[1]['observation'].update(hardware={'status': 'observation_failed', 'error_type': 'CANARY'}), 'observation_sections_incomplete'),
    (lambda rs: rs[1]['observation'].update(model_config={'status': 'observed'}), 'observation_sections_unsupported'),
    (lambda rs: rs[1]['observation'].update(hardware={}), 'observation_sections_unsupported'),
    (lambda rs: rs[1].update(stage='CANARY_UNKNOWN_STAGE'), 'unsupported_observation_stage'),
    (lambda rs: rs.insert(2, deepcopy(rs[1])), 'duplicate_observation_stage'),
    (lambda rs: rs[0].update(world_size='1'), 'world_size_mismatch'),
    (lambda rs: rs[0].update(local_rank=None), 'local_rank_invalid'),
    (lambda rs: rs[0].update(hostname='CANARY_FOREIGN'), 'scheduler_node_mismatch'),
    (lambda rs: rs[0].update(local_rank='1'), 'duplicate_rank_placement'),
    (lambda rs: rs.append({'schema_version': 2}), 'unsupported_trace_schema'),
])
def test_partial_observations_are_actionable_and_recover(retained, mutation, code):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    original = rows(path)
    changed = deepcopy(original)
    mutation(changed)
    if changed[1].get('status') == 'emission_failed':
        changed[1].pop('observation')
    write_rows(path, changed)
    resign(retained)
    report = review.review_collection(retained)
    assert report['status'] == 'observations_incomplete'
    assert code in code_set(report)
    assert 0 not in report['complete_ranks']
    assert 'CANARY' not in json.dumps(report)
    write_rows(path, original)
    resign(retained)
    assert review.review_collection(retained)['status'] == 'observations_complete'


def test_duplicate_rank_never_picks_latest(retained):
    trace(retained, 0, attempt='f' * 32)
    resign(retained)
    report = review.review_collection(retained)
    assert 'duplicate_rank' in code_set(report)
    assert report['complete_ranks'] == [1]
    assert len(report['current_attempt']) == 3


@pytest.mark.parametrize('mutation', [
    lambda rs: rs[0]['scheduler'].update(SLURM_RESTART_COUNT=None),
    lambda rs: rs[0].update(schema_version=2),
    lambda rs: rs.clear(),
])
def test_unattributed_trace_is_unknown(retained, mutation):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    values = rows(path)
    mutation(values)
    write_rows(path, values)
    resign(retained)
    report = review.review_collection(retained)
    assert report['unattributed_traces'] == 1
    assert code_set(report) == {'unattributed_traces', 'rank_missing'}


@pytest.mark.parametrize('mutation', [
    lambda rs: rs[0].update(rank=True), lambda rs: rs[0].update(rank=6),
    lambda rs: rs[1].update(attempt='f' * 32), lambda rs: rs[1].update(schema_version=True),
    lambda rs: rs[1].update(monotonic_seconds=0), lambda rs: rs[1].update(monotonic_seconds=True),
    lambda rs: rs[1].update(microstep=1), lambda rs: rs[2].update(event='runtime'),
    lambda rs: rs[1].update(stage=8), lambda rs: rs[1].update(status='unknown'),
    lambda rs: rs[1].update(status='emission_failed'),
    lambda rs: rs[1]['observation'].update(observation_schema=True),
    lambda rs: rs[1]['observation'].update(runtime_verified=True),
    lambda rs: rs[1]['observation'].update(hardware=[]),
    lambda rs: rs[0]['scheduler'].update(SLURM_RESTART_COUNT=0),
    lambda rs: rs[0]['scheduler'].update(SLURM_RESTART_COUNT='CANARY_BAD'),
])
def test_corrupt_known_trace_rejects_without_leaking(retained, mutation):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    value = rows(path)
    mutation(value)
    write_rows(path, value)
    resign(retained)
    with pytest.raises(HubError) as error:
        review.review_collection(retained)
    assert error.value.code == 'NATIVE_RUNTIME_REVIEW'
    assert 'CANARY' not in str(error.value)
    assert str(retained) not in str(error.value)


@pytest.mark.parametrize('raw', [b'{"schema_version":1,"schema_version":1}', b'NaN', b'Infinity',
    b'{"schema_version":1,"value":1e500}', b'{"schema_version":1', b'\xff', b'[]', b'\n'])
def test_invalid_jsonl_rejects_even_in_excluded_attempt(retained, raw):
    path = trace(retained, 0, attempt='f' * 32, step='1')
    with path.open('ab') as stream:
        stream.write(raw + b'\n')
    resign(retained)
    with pytest.raises(HubError):
        review.review_collection(retained)


@pytest.mark.parametrize('name', ['report.json', 'handoff/manifest.json', 'handoff/config.yaml',
    'handoff/command.json', 'execution/process-result.json'])
def test_control_mutation_rejects_then_recovers(retained, name):
    path = retained / name
    original = path.read_bytes()
    path.write_bytes(original + b' ')
    if name == 'report.json':
        change_json(path, lambda value: value.update(collection_id='sha256:' + '0' * 64))
    with pytest.raises(HubError):
        review.review_collection(retained)
    path.write_bytes(original)
    assert review.review_collection(retained)['status'] == 'observations_complete'


@pytest.mark.parametrize('mutation', [
    lambda root: change_json(root / 'handoff/command.json', lambda value: value.update(nodes=2)),
    lambda root: change_json(root / 'handoff/config.yaml', lambda value: value['slurm'].update(gpus_per_node=True)),
    lambda root: change_json(root / 'handoff/manifest.json', lambda value: value.update(training_owner={})),
    lambda root: change_json(root / 'execution/process-result.json', lambda value: value.update(run_directory='CANARY_OTHER')),
])
def test_jointly_repinned_control_disagreement_rejects(retained, mutation):
    mutation(retained)
    resign(retained)
    with pytest.raises(HubError):
        review.review_collection(retained)


def test_safe_names_and_unlisted_trace_reject(retained):
    report = retained / 'report.json'
    change_json(report, lambda value: value['retained_files'].update({'../CANARY': {'bytes': 1, 'sha256': 'sha256:' + '0' * 64}}))
    change_json(report, lambda value: value.update(collection_id=digest({k: v for k, v in value.items() if k != 'collection_id'})))
    with pytest.raises(HubError):
        review.review_collection(retained)
    resign(retained)
    trace(retained, 0, attempt='f' * 32)
    with pytest.raises(HubError):
        review.review_collection(retained)


def test_symlinks_rejected_without_reading_target(retained, tmp_path):
    link = tmp_path / 'linked'
    link.symlink_to(retained)
    with pytest.raises(HubError):
        review.review_collection(link)
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    target = tmp_path / 'private'
    shutil.move(path, target)
    path.symlink_to(target)
    with pytest.raises(HubError):
        review.review_collection(retained)


def test_native_config_is_bound(retained):
    value = json.loads((retained / 'handoff/config.yaml').read_text())
    write(retained / 'native/config.yaml', value)
    change_json(retained / 'report.json', lambda report: report.update(native_frozen_configuration=value))
    resign(retained)
    assert review.review_collection(retained)['status'] == 'observations_complete'
    change_json(retained / 'native/config.yaml', lambda config: config['slurm'].update(num_nodes=2))
    resign(retained)
    with pytest.raises(HubError):
        review.review_collection(retained)


def test_node_count_and_empty_trace_directory(retained):
    change_json(retained / 'execution/process-result.json', lambda value: value['scheduler'].update(node_names=['node0', 'node1']))
    resign(retained)
    assert 'scheduler_node_count_mismatch' in code_set(review.review_collection(retained))
    shutil.rmtree(retained / 'native/qualification-trace')
    resign(retained)
    assert review.review_collection(retained)['observed_ranks'] == []


def test_streams_large_jsonl_without_file_size_cap(retained):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    row = {**rows(path)[-1], 'event': 'native_extra_event', 'opaque': 'x' * 1024}
    line = canonical_json(row) + b'\n'
    with path.open('ab') as stream:
        for _ in range(18000):
            stream.write(line)
    assert path.stat().st_size > 16 * 1024 * 1024
    resign(retained)
    tracemalloc.start()
    try:
        result = review.review_collection(retained)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result['status'] == 'observations_complete'
    assert peak < 8 * 1024 * 1024


def test_complete_observations_preserve_failed_training_outcome(retained):
    change_json(retained / 'report.json', lambda value: value.update(status='failed'))
    change_json(retained / 'execution/process-result.json', lambda value: (
        value.update(exit_code=1), value['scheduler'].update(state='FAILED', exit_code={'status': 1, 'signal': 0})))
    resign(retained)
    report = review.review_collection(retained)
    assert report['status'] == 'observations_complete'
    assert report['training_status'] == 'failed' and report['process_exit_code'] == 1
    assert not report['runtime_qualified']


@pytest.mark.parametrize('target', ['trace', 'report', 'command'])
def test_mutation_during_review_rejects(retained, monkeypatch, target):
    original = review._trace
    once = False
    def mutate(path, pin):
        nonlocal once
        result = original(path, pin)
        if not once:
            once = True
            changed = path if target == 'trace' else retained / (
                'report.json' if target == 'report' else 'handoff/command.json')
            with changed.open('ab') as stream:
                stream.write(b' ')
        return result
    monkeypatch.setattr(review, '_trace', mutate)
    with pytest.raises(HubError):
        review.review_collection(retained)


def test_trace_pin_disagrees_after_initial_inventory(retained, monkeypatch):
    original = review._trace
    def mutate(path, pin):
        values = rows(path)
        values[0]['opaque'] = 'CANARY_CHANGED'
        write_rows(path, values)
        return original(path, pin)
    monkeypatch.setattr(review, '_trace', mutate)
    with pytest.raises(HubError):
        review.review_collection(retained)


def test_trace_file_metadata_changes_during_stream_rejects(retained, monkeypatch):
    original = review._unique_pairs
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    saved = path.read_bytes()
    def mutate(pairs):
        result = original(pairs)
        if result.get('event') == 'runtime':
            path.write_bytes(saved)
        return result
    monkeypatch.setattr(review, '_unique_pairs', mutate)
    with pytest.raises(HubError):
        review.review_collection(retained)


@pytest.mark.parametrize('value', [True, [], {'bytes': -1, 'sha256': 'bad'}])
def test_corrupt_inventory_is_safe(retained, value):
    report_path = retained / 'report.json'
    change_json(report_path, lambda report: report['retained_files'].update({'CANARY': value}))
    change_json(report_path, lambda report: report.update(collection_id=digest({k: v for k, v in report.items() if k != 'collection_id'})))
    with pytest.raises(HubError) as error:
        review.review_collection(retained)
    assert 'CANARY' not in str(error.value)


def test_deeply_nested_json_rejects_safely(retained):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    with path.open('ab') as stream:
        stream.write(b'[' * 2000 + b'1' + b']' * 2000 + b'\n')
    resign(retained)
    with pytest.raises(HubError):
        review.review_collection(retained)


@pytest.mark.parametrize('change', ['rank', 'name', 'simulation', 'native_config', 'event_type'])
def test_unsupported_or_inconsistent_values_reject(retained, change):
    if change == 'rank':
        trace(retained, 2)
    elif change == 'name':
        trace(retained).rename(retained / 'native/qualification-trace/CANARY.jsonl')
    elif change == 'simulation':
        change_json(retained / 'handoff/manifest.json', lambda value: value.update(simulation='true'))
    elif change == 'native_config':
        change_json(retained / 'report.json', lambda value: value.update(native_frozen_configuration={}))
    else:
        path = trace(retained)
        value = rows(path)
        value[1]['event'] = []
        write_rows(path, value)
    resign(retained)
    with pytest.raises(HubError):
        review.review_collection(retained)


# Exercise an actual retained collector report, without contacting native sites.
from test_native_training import (  # noqa: E402
    streamed_prepared as streamed_prepared, native_inputs as native_inputs,
    inputs as inputs, tokenizer as tokenizer,
)


def test_real_collector_output_supports_missing_observation_workflow(streamed_prepared):
    from prelude_hub.native_training import collect_training
    handoff, _, output = streamed_prepared
    collect_training(handoff, output)
    result = review.review_collection(output)
    assert result['status'] == 'observations_incomplete'
    assert result['observed_ranks'] == []
    assert 'terminal_scheduler_binding_missing' in code_set(result)


@pytest.mark.parametrize('name', ['report.json', 'handoff/manifest.json', 'handoff/config.yaml',
    'handoff/command.json', 'execution/process-result.json'])
def test_consumed_control_bytes_are_pinned_despite_reverted_swap(retained, monkeypatch, name):
    from contextlib import contextmanager
    original = review._json_stream
    target = retained / name
    saved = target.read_bytes()
    @contextmanager
    def swapped(path):
        if path == target:
            # Stable while read, then restored: before/after content checks alone
            # miss this swap. Even equivalent whitespace must fail its byte pin.
            target.write_bytes(saved + b' ')
            try:
                with original(path) as stream:
                    yield stream
            finally:
                target.write_bytes(saved)
        else:
            with original(path) as stream:
                yield stream
    monkeypatch.setattr(review, '_json_stream', swapped)
    with pytest.raises(HubError):
        review.review_collection(retained)
    assert target.read_bytes() == saved


def test_receipt_validator_cannot_substitute_a_different_document(retained, monkeypatch):
    original = review._receipt
    def substituted(*args):
        return {**original(*args), 'exit_code': 1}
    monkeypatch.setattr(review, '_receipt', substituted)
    with pytest.raises(HubError):
        review.review_collection(retained)


@pytest.mark.parametrize('section,value', [
    ('driver', {'status': 'unavailable'}), ('driver', {'status': None}), ('driver', {'error': 'CANARY'}),
    ('hardware', {'status': 'CANARY_UNKNOWN'}), ('hardware', {'status': {'CANARY': 1}}),
    ('hardware', {'status': 'observed', 'device_index': True, 'properties': {}}),
    ('loaded_libraries', {'status': 'observed', 'files': [], 'executed_kernels': 'claimed'}),
    ('fsdp_plugin_settings', {'status': 'observed', 'scope': 'CANARY_UNKNOWN', 'fields': {}}),
    ('model_implementation', {'class': 'synthetic.Model'}),
    ('import_origins', {'torch': {'status': 'not_loaded_or_no_file'}}),
    ('environment', {'CANARY': 'unknown'}),
    ('model_config', {'status': 'unavailable'}),
])
def test_unsupported_section_envelopes_cannot_complete(retained, section, value):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    values = rows(path)
    values[1]['observation'][section] = value
    write_rows(path, values)
    resign(retained)
    report = review.review_collection(retained)
    assert report['status'] == 'observations_incomplete'
    assert ('observation_sections_incomplete' if section == 'model_config'
            else 'observation_sections_unsupported') in code_set(report)
    assert 'CANARY' not in json.dumps(report)


@pytest.mark.parametrize('section,value', [
    ('hardware', {'status': 'observed', 'device_index': 0, 'properties': {'name': 'CANARY'}}),
    ('deepspeed_plugin_config', {'status': 'observed', 'value': {}}),
    ('deepspeed_engine_effective', {'status': 'observed', 'class': 'synthetic.Engine', 'accessors': {}, 'optimizer_class': None}),
    ('fsdp_plugin_settings', {'status': 'observed', 'scope': 'plugin_settings_not_resolved_runtime', 'fields': {}}),
    ('wrapped_model', {'status': 'observed', 'class': 'synthetic.Model', 'sharding_strategy': None, 'mixed_precision': None, 'first_parameter': None}),
    ('model_implementation', {'status': 'unavailable'}),
])
def test_known_lifecycle_envelopes_are_coverage_only(retained, section, value):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    values = rows(path)
    values[2]['observation'][section] = value
    write_rows(path, values)
    resign(retained)
    report = review.review_collection(retained)
    assert report['status'] == 'observations_complete'
    assert not report['registry_eligible'] and not report['runtime_qualified']


def test_import_failure_is_retained_unknown_content(retained):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    values = rows(path)
    values[1]['observation']['import_origins']['torch'] = {'status': 'observation_failed', 'error_type': 'CANARY'}
    write_rows(path, values)
    resign(retained)
    report = review.review_collection(retained)
    assert report['status'] == 'observations_complete'
    assert 'import_content_unverified' in report['qualification_gaps']
    assert 'CANARY' not in json.dumps(report)


@pytest.mark.parametrize('encoding', ['utf-16', 'utf-32', 'utf-8-sig'])
def test_json_controls_require_utf8_without_bom(retained, encoding):
    path = retained / 'handoff/command.json'
    path.write_bytes(path.read_text().encode(encoding))
    resign(retained)
    with pytest.raises(HubError):
        review.review_collection(retained)


@pytest.mark.parametrize('encoding', ['utf-16', 'utf-32', 'utf-8-sig'])
def test_jsonl_requires_utf8_without_bom(retained, encoding):
    path = next((retained / 'native/qualification-trace').glob('rank-0-*'))
    path.write_bytes(path.read_text().encode(encoding))
    resign(retained)
    with pytest.raises(HubError):
        review.review_collection(retained)
