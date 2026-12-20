"""Fabricated metadata tests only: no GPU/native library or scheduler execution."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

import audit_comparison as audit
import audit_lumi_wgrad as lumi
from test_audit_comparison import ROWS, records, saved_case, change_json


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def state(selected, runtime, library, calls, handles=1, pid=500):
    return {'initialized': True, 'pid': pid, 'library': library,
            'library_sha256': selected['expected_rocblas_sha256'], 'component_version': '4.4.1.fixture',
            'shape_allowlist': sorted(selected['matrix']['projections'].values()), 'open_handles': handles,
            'runtime_pins': runtime, 'mapped_rocblas_libraries': [library], 'atomics_mode': 0,
            'poisoned': None, 'calls': calls}


def call(selected, name='fc2', rank=3, stream=0, accumulate=False, count=1):
    m, n, k = selected['matrix']['projections'][name]
    return {'device': 0, 'stream': stream, 'm': m, 'n': n, 'k': k, 'accumulate': accumulate,
            'successful_enqueues': count, 'layout': 'NT', 'compute_datatype_argument': 151,
            'rocblas_status': 0, 'tensors': lumi.geometry(name, rank, selected)}


def matrix_case(tmp_path):
    selected = lumi.candidate(); directory = tmp_path / 'matrix'; directory.mkdir()
    runtime = {'hip_library_path': '/runtime/libamdhip64.so', 'hip_library_sha256': selected['expected_hip_sha256'],
               'tensile_directory': '/runtime/tensile', 'tensile_sha256': 'a' * 64}
    library = '/runtime/librocblas.so'
    prepared = {'candidate': selected, 'simulation': False, 'runtime_pins': runtime,
                'environment': {'NVTE_ROCM_BF16_WGRAD_LIBRARY': library}}
    prepared_file = tmp_path / 'prepared.json'; write(prepared_file, prepared)
    probe = lumi.read_pin(Path(lumi.__file__).with_name('te_wgrad_reproducer.py'))[1]['sha256']
    matrix = {'phase': 'native', 'passed': True, 'simulation': False,
              'candidate_source_revision': selected['source_revision'], 'candidate_patch_sha256': selected['patch_sha256'],
              'probe_sha256': probe, 'prepared_sha256': lumi.read_pin(prepared_file)[1]['sha256'], 'cells': []}
    for name in selected['matrix']['projections']:
        for rank in (2, 3):
            for choice in ('default', 'non-default'):
                stream = 0 if choice == 'default' else 4096; tensors = lumi.geometry(name, rank, selected)
                receipt = {'schema_version': 1, 'simulation': False, 'variant': 'te-native-opt-in', 'passed': True,
                           'outcome': 'passed', 'training_qualified': False, 'probe_sha256': probe,
                           'projection': name, 'stream_choice': choice, 'input_dtype': 'bfloat16', 'output_dtype': 'float32',
                           'compute_dtype': 'float32', 'layout': 'NT', 'atomics_mode': 0, 'workspace_bytes': 33554432,
                           'use_split_accumulator': True, 'runtime_pins': runtime,
                           'slurm_job': '42', 'slurm_step': '1', 'seed': 20261218,
                           'reference': 'full CPU FP32 B.T @ A from exactly the same quantized BF16 inputs',
                           'input_sha256': {'A': 'a' * 64, 'B': 'b' * 64},
                           'runtime': {'torch': '2.9.1+rocm6.4', 'hip': '6.4.43484-123eb5128',
                                       'device': 'AMD Instinct MI250X', 'gcn_architecture': 'gfx90a:sramecc+:xnack-',
                                       'transformer_engine': '2.4.0+51e3bf61',
                                       'environment': {'NVTE_ROCM_BF16_WGRAD': '1', 'NVTE_ROCM_BF16_WGRAD_LIBRARY': library,
                                           'NVTE_ROCM_BF16_WGRAD_SHA256': selected['expected_rocblas_sha256'],
                                           'NVTE_ROCM_BF16_WGRAD_RUNTIME': json.dumps(runtime),
                                           'NVTE_ROCM_BF16_WGRAD_SHAPES': json.dumps(list(selected['matrix']['projections'].values())),
                                           'ROCBLAS_TENSILE_LIBPATH': runtime['tensile_directory']}},
                           'loaded_te': {'extension_sha256': selected['original_extension_sha256'],
                                         'gemm_python_sha256': selected['source_files'][lumi.GEMM],
                                         'native_helper_sha256': selected['source_files'][lumi.HELPER]},
                           'shape': {key: value['shape'] for key, value in tensors.items()},
                           'actual_tensors': {key: {**value, 'device': 'cuda:0'} for key, value in tensors.items()},
                           'actual_streams': {'allocation': 0, 'compute': stream}, 'checks': [],
                           'mapped_gpu_libraries': [{'path': library, 'sha256': selected['expected_rocblas_sha256']},
                                                    {'path': runtime['hip_library_path'], 'sha256': selected['expected_hip_sha256']}]}
                for index in range(3):
                    calls = [call(selected, name, rank, stream)]
                    if index: calls.append(call(selected, name, rank, stream, True, index))
                    receipt['checks'].append({'passed': True, 'finite': True, 'failing_elements': 0,
                        'compared_elements': tensors['out']['shape'][0] * tensors['out']['shape'][1],
                        'accumulate': index > 0, 'rtol': 1e-4, 'atol': 1e-5,
                        'max_absolute_error': 1e-6, 'mean_absolute_error': 1e-8,
                        'native_dispatch': state(selected, runtime, library, calls)})
                receipt['native_dispatch_after_close'] = state(selected, runtime, library, calls, handles=0)
                filename = f'{name}-rank{rank}-{choice}.json'; path = directory / filename; write(path, receipt)
                path.with_suffix('.exit').write_bytes(b'0\n')
                matrix['cells'].append({'cell': filename, 'receipt_sha256': lumi.read_pin(path)[1]['sha256']})
    write(directory / 'matrix.json', matrix)
    return directory, prepared_file


def repin(directory):
    matrix = json.loads((directory / 'matrix.json').read_text())
    for entry in matrix['cells']:
        entry['receipt_sha256'] = lumi.read_pin(directory / entry['cell'])[1]['sha256']
    write(directory / 'matrix.json', matrix)


def training(qualification, counts=(2, 0, 2)):
    traces, completion = records('megatron', counts); selected = lumi.candidate()
    observed = completion['observed_sources']
    helper = {'path': '/runtime/rocm_bf16_wgrad.py', 'sha256': selected['source_files'][lumi.HELPER], 'bytes': 15398}
    observed['lumi_wgrad'] = helper
    for key, sha in [('te_linear', selected['source_files'][lumi.GEMM]), ('te_extension', selected['original_extension_sha256'])]:
        observed[key]['sha256'] = sha
        for events in traces.values(): events[0]['observed_sources'][key]['sha256'] = sha
    for rank, events in traces.items():
        events[0]['te_mode'] = lumi.MODE
        initial = {'kind': 'te-wgrad-initial-state', 'step': 0, 'native_state': {'initialized': False, 'calls': []}, 'helper_source': helper, 'pid': 500 + rank, 'local_rank': rank}
        calls = [{**call(selected, name, count=sum(counts) * 36), 'device': rank} for name in selected['matrix']['projections']]
        final_state = state(selected, qualification['runtime_pins'], qualification['library'], calls, pid=500 + rank)
        events.insert(1, deepcopy(initial))
        events.extend([{'kind': 'te-wgrad-final-state', 'step': sum(counts), 'native_state': final_state},
                       {'kind': 'te-wgrad-cleanup', 'step': sum(counts), 'native_state': {**deepcopy(final_state), 'open_handles': 0}}])
    completion.update(te_mode=lumi.MODE, te_runtime_observations=[deepcopy(event) for event in traces[0] if event['kind'].startswith('te-wgrad-')])
    return traces, completion


def saved_lumi(tmp_path, counts=(2, 0, 2)):
    directory, prepared = matrix_case(tmp_path)
    qualification = lumi.qualify_matrix(directory, prepared)
    case = saved_case(tmp_path, 'megatron')
    traces, completion = training(qualification, counts)
    for rank, events in traces.items():
        raw = ''.join(json.dumps(value) + '\n' for value in events).encode()
        (case['run'] / f'rank-{rank}.jsonl').write_bytes(raw)
        completion['rank_traces'][str(rank)] = {'path': f'/attempt/training/rank-{rank}.jsonl', 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    write(case['run'] / 'training-complete.json', completion)
    def worker(value):
        value['image']['sha256'] = qualification['candidate_image_sha256']; value['image_after']['sha256'] = qualification['candidate_image_sha256']
        value['argv'] += ['--te-mode', lumi.MODE, '--diagnostic-steps', str(counts[0]), '--warmup-steps', str(counts[1]), '--measured-steps', str(counts[2])]
    change_json(case['worker_exit'], worker)
    case.update(lumi_matrix=directory, lumi_prepared=prepared)
    return case, qualification


@pytest.mark.parametrize('counts', [(2, 0, 2), (2, 10, 20)])
def test_explicit_lumi_audit_keeps_stock_closed(tmp_path, counts):
    case, qualification = saved_lumi(tmp_path, counts)
    result = audit.audit_run(**case)
    assert result['status'] == 'fixture_pass', result['issues']
    assert result['native_mode'] == lumi.MODE and result['lumi_wgrad_qualification'] == qualification
    assert not result['gradient_parity_qualified'] and not result['checkpoint_readback_qualified']
    case.pop('lumi_matrix'); case.pop('lumi_prepared')
    assert audit.audit_run(**case)['status'] == 'incomplete'


@pytest.mark.parametrize('change', [
    lambda r: r['loaded_te'].update(native_helper_sha256='0' * 64),
    lambda r: r['loaded_te'].update(gemm_python_sha256='0' * 64),
    lambda r: r.update(workspace_bytes=1),
    lambda r: r.update(variant='rocblas-explicit'),
    lambda r: r['actual_streams'].update(compute=22),
    lambda r: r['actual_tensors']['A']['stride'].reverse(),
    lambda r: r['checks'][0].update(compared_elements=1),
    lambda r: r['checks'][1].update(failing_elements=1),
    lambda r: r['checks'][2]['native_dispatch']['calls'][1].update(successful_enqueues=1),
    lambda r: r['checks'][2]['native_dispatch']['calls'][1].update(stream=99),
    lambda r: r['checks'][1]['native_dispatch'].update(atomics_mode=1),
    lambda r: r['native_dispatch_after_close'].update(open_handles=1),
    lambda r: r['native_dispatch_after_close'].update(pid=999),
    lambda r: r['mapped_gpu_libraries'].append({'path': '/other/librocblas.so', 'sha256': 'a' * 64}),
    lambda r: r.update(error={'message': 'retained failure'}),
    lambda r: r['runtime'].update(torch='other'),
    lambda r: r['runtime']['environment'].update(NVTE_ROCM_BF16_WGRAD='0'),
    lambda r: r.update(slurm_step='9'),
    lambda r: r['input_sha256'].update(A='f'*64),
])
def test_native_matrix_faults_fail_even_with_rehashed_receipts(tmp_path, change):
    directory, prepared = matrix_case(tmp_path)
    path = directory / 'fc2-rank2-default.json'; change_json(path, change); repin(directory)
    with pytest.raises((ValueError, KeyError)): lumi.qualify_matrix(directory, prepared)


@pytest.mark.parametrize('change', [
    lambda t,c: t[7][1]['helper_source'].update(sha256='0' * 64),
    lambda t,c: t[4][-1]['native_state'].update(open_handles=1),
    lambda t,c: t[3][-2]['native_state'].update(poisoned=9),
    lambda t,c: t[2][-2]['native_state']['calls'][0].update(successful_enqueues=0),
    lambda t,c: t[2][-2]['native_state']['calls'][0].update(rocblas_status=7),
    lambda t,c: t[2][-2]['native_state']['calls'][0].update(k=1024),
    lambda t,c: t[2][-2]['native_state']['calls'][0]['tensors']['out'].update(dtype='torch.bfloat16'),
    lambda t,c: t[2][-2]['native_state']['calls'].append(deepcopy(t[2][-2]['native_state']['calls'][0])),
    lambda t,c: t[1].pop(1),
    lambda t,c: t[1].append(deepcopy(t[1][-1])),
    lambda t,c: t[1][-1].update(step=0),
    lambda t,c: c.update(te_runtime_observations=[]),
    lambda t,c: c['observed_sources']['te_extension'].update(sha256='0' * 64),
    lambda t,c: t[5][-2]['native_state']['calls'][0].update(successful_enqueues=1),
    lambda t,c: t[5][-2]['native_state']['calls'][0].update(device=999),
    lambda t,c: t[5][1].update(pid=500),
    lambda t,c: t[5][-2]['native_state'].update(pid=500),
    lambda t,c: t[5][1].update(local_rank=0),
])
def test_each_rank_fallback_evidence_is_required(tmp_path, change):
    directory, prepared = matrix_case(tmp_path); qualification = lumi.qualify_matrix(directory, prepared)
    traces, completion = training(qualification); change(traces, completion)
    with pytest.raises((ValueError, KeyError)): audit.audit_records(traces, completion, ROWS, 'megatron', qualification)


def test_qualification_raw_exit_missing_cell_symlink_and_race(tmp_path, monkeypatch):
    directory, prepared = matrix_case(tmp_path)
    path = directory / 'fc2-rank2-default.exit'; path.write_bytes(b'1\n')
    with pytest.raises(ValueError): lumi.qualify_matrix(directory, prepared)
    path.write_bytes(b'0\n')
    real = lumi.read_pin; seen = False
    def drift(source):
        nonlocal seen
        value = real(source)
        if Path(source).name == 'attention-rank3-non-default.exit' and not seen:
            seen = True; path.write_bytes(b'1\n')
        return value
    with monkeypatch.context() as patcher:
        patcher.setattr(lumi, 'read_pin', drift)
        with pytest.raises(ValueError, match='changed'): lumi.qualify_matrix(directory, prepared)
    path.write_bytes(b'0\n')
    change_json(directory / 'matrix.json', lambda v: v['cells'].pop())
    with pytest.raises(ValueError, match='Exact'): lumi.qualify_matrix(directory, prepared)
    link = tmp_path / 'link'; link.symlink_to(prepared)
    with pytest.raises(ValueError, match='regular'): lumi.read_pin(link)


def test_explicit_pair_and_mode_gate(tmp_path):
    native_root=tmp_path/'native';native_root.mkdir();case, qualification=saved_lumi(native_root)
    native=audit.audit_run(**case)
    trl_root=tmp_path/'trl';trl_root.mkdir();trl_case=saved_case(trl_root, 'trl')
    def same_image(value):
        value['image']['sha256']=qualification['candidate_image_sha256'];value['image_after']['sha256']=qualification['candidate_image_sha256']
    change_json(trl_case['worker_exit'],same_image);trl=audit.audit_run(**trl_case)
    assert not audit.compare_reports(trl,native)['passed']
    result=audit.compare_reports(trl,native,allow_lumi=True)
    assert result['passed'] and result['simulation'] and not result['production_ranking_qualified'], result['issues']
    native['lumi_wgrad_qualification']['cells']=1
    assert not audit.compare_reports(trl,native,allow_lumi=True)['passed']


def test_cli_lumi_flags_and_half_qualification_refusal(tmp_path):
    case,_=saved_lumi(tmp_path)
    argv=['run','--framework','megatron','--run',str(case['run']),'--execution-receipt',str(case['execution_receipt']),
          '--worker-exit',str(case['worker_exit']),'--lumi-wgrad-matrix',str(case['lumi_matrix']),
          '--lumi-wgrad-prepared',str(case['lumi_prepared']),'--output',str(tmp_path/'audit.json')]
    assert audit.main(argv)==0
    case.pop('lumi_prepared')
    assert audit.audit_run(**case)['status']=='incomplete'


def test_native_qualification_rechecked_after_training_audit(tmp_path,monkeypatch):
    case,_=saved_lumi(tmp_path);original=audit.execution_checks
    def drift(*args):
        result=original(*args)
        path=case['lumi_matrix']/'fc2-rank2-default.exit';path.write_bytes(b'1\n')
        return result
    monkeypatch.setattr(audit,'execution_checks',drift)
    assert audit.audit_run(**case)['status']=='incomplete'


@pytest.mark.parametrize('fault', ['low-count', 'copied-pid', 'wrong-device'])
def test_consistently_rebound_dispatch_corruption_rejected(tmp_path, fault):
    directory, prepared = matrix_case(tmp_path); qualification = lumi.qualify_matrix(directory, prepared)
    traces, completion = training(qualification)
    for rank, events in traces.items():
        if fault == 'copied-pid':events[1]['pid'] = 500
        for event in events[-2:]:
            current = event['native_state']
            if fault == 'copied-pid':current['pid'] = 500
            for enqueue in current['calls']:
                if fault == 'low-count':enqueue['successful_enqueues'] = 1
                if fault == 'wrong-device':enqueue['device'] = 999
    completion['te_runtime_observations'] = [deepcopy(event) for event in traces[0] if event['kind'].startswith('te-wgrad-')]
    message = {'low-count': 'enqueue count', 'copied-pid': 'process/local-device', 'wrong-device': "another rank's device"}[fault]
    with pytest.raises(ValueError, match=message):audit.audit_records(traces, completion, ROWS, 'megatron', qualification)
