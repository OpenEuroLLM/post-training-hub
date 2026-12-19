"""Retained-log fault injection; these are explicitly simulated control records."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

import audit_comparison as audit
import comparison_native
import comparison_trl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from prelude_hub.execution_evidence import observed_allocation

HERE = Path(__file__).parent
ROWS = [json.loads(line) for line in (HERE / 'common-rows-released.jsonl').read_text().splitlines()]


def source(name):
    path = HERE / (name + '.py')
    return {'path': str(path.resolve()), **audit.pin(path)[1]}


def groups():
    return [{'settings': {'lr': 1e-5, 'betas': [0.9, 0.999], 'eps': 1e-8, 'weight_decay': 0.0},
             'parameter_count': 1, 'parameter_elements': 9, 'parameter_dtypes': ['torch.float32']}]


def records(framework, counts=(2, 0, 2)):
    total = sum(counts)
    observer = 'comparison_trl' if framework == 'trl' else 'comparison_native'
    observed = {name: source(name) for name in ('comparison_control', observer)}
    for name in audit.SOURCE_ROLES[framework] - observed.keys():
        observed[name] = {'path': '/sources/' + name + '.py', 'sha256': 'c' * 64, 'bytes': 100}
    source_roles = ({'transformers/trainer.py': 'trainer_batch',
                     'transformers/loss/loss_utils.py': 'causal_loss',
                     'trl/trainer/sft_trainer.py': 'trainer', 'trl/trainer/utils.py': 'trl_pad'}
                    if framework == 'trl' else {'pretrain_gpt.py': 'native_entrypoint',
                     'megatron/core/pipeline_parallel/schedules.py': 'native_schedule',
                     'megatron/core/distributed/finalize_model_grads.py': 'native_finalize_grads'})
    pins = json.loads((HERE / 'gradient-source-pins.json').read_text())
    for path, identity in pins['python_packages' if framework == 'trl' else 'megatron'].items():
        observed[source_roles[path]] = {'path': '/sources/' + path, 'sha256': identity, 'bytes': 100}
    if framework == 'megatron':
        observed['native_entrypoint']['path'] = '/sources/megatron-native/pretrain_gpt.py'
    completion = {'schema_version': 1, 'kind': framework + '_comparison_training', 'status': 'completed',
                  'simulation': True, 'completed_steps': total,
                  'checkpoint': {'path': '/attempt/training/' + ('hf-final' if framework == 'trl' else 'native-final'), 'iteration': total},
                  'source_model': {'path': '/model', 'weight_sha256': audit.MODEL_SHA},
                  'world_size':8,'layout': {'TP':1,'PP':4,'DP':2,'CP':1} if framework=='megatron' else {'TP':1,'PP':1,'DP':8,'CP':1,'zero_stage':3},
                  'rows_sha256': audit.ROWS_SHA, 'timing_scope': audit.TIMING,
                  'step_windows': dict(zip(('diagnostic', 'warmup', 'measured'), counts)),
                  'observed_sources': observed, 'source_revisions': json.loads((HERE/'provenance.json').read_text())['source_repositories'],
                  'numerical_parity_qualified': False, 'gradient_parity_qualified': False}
    if framework=='megatron':
        completion.update(te_mode='stock',te_runtime_observations=[],parent_checkpoint_receipt={'path':'/conversion.json','sha256':'d'*64,'bytes':100})
    common = dict(kind='launch', step=0, counts=list(counts), timing_scope=audit.TIMING,
                  observed_sources=deepcopy(observed), numerical_parity_qualified=False, gradient_parity_qualified=False)
    observed['deepspeed_optimizer' if framework == 'trl' else 'native_optimizer'] = {
        'path': '/sources/optimizer.py', 'sha256': 'c' * 64, 'bytes': 100}
    args = SimpleNamespace(output=Path('/attempt/training'), root=Path('/sources'), tokenizer=Path('/tokenizer'),
                           rows=Path('/rows'), checkpoint=Path('/native-parent'),
                           diagnostic_steps=counts[0], warmup_steps=counts[1], measured_steps=counts[2])
    if framework == 'trl':
        common.update(config={**comparison_trl.trainer_config(args), 'fp16': False},
                      actual_model={'config': deepcopy(audit.ARCHITECTURE), 'norm_eps': {'norm': 1e-6}})
    else:
        common.update(argv=comparison_native.native_arguments(args), te_mode='stock',checkpoint_receipt=completion['parent_checkpoint_receipt'])
    traces = {}
    for rank in range(8):
        events = [deepcopy(common)]
        for step in range(total):
            denominator = (122, 124)[step % 2]
            dp, pp = rank % 2, rank // 2
            indices = [(step * 8 + rank) % 16] if framework == 'trl' else [(step * 8 + i * 2 + dp) % 16 for i in range(4)]
            def add(kind, **fields):
                events.append({'kind': kind, 'step': step, **fields})
            if step < counts[0]:
                if framework == 'trl':
                    row = ROWS[indices[0]]
                    add('actual-trainer-input', row_indices=indices, sample_ids=[row['id']], input_ids=[row['tokens'][:-1]],
                        labels=[[token if mask else -100 for token, mask in zip(row['tokens'][:-1], row['loss_mask'][:-1])]],
                        attention_mask=[[1] * 512], global_supervised_denominator=denominator)
                    add('loss', value=1.5)
                    add('actual-causal-loss',global_supervised_denominator=float(denominator),value=0.1875)
                    add('actual-trainer-loss-rescale',factor=8,raw_loss=0.1875,rescaled_loss=1.5)
                    add('actual-resolved-position-ids', position_ids=[list(range(512))])
                    add('actual-sdpa-attention', mask=None, is_causal=True, dropout=0.0,
                        query_shape=[1, 32, 512, 128], key_shape=[1, 8, 512, 128], value_shape=[1, 8, 512, 128])
                    add('actual-optimizer-groups', groups=groups(), wrapper='DeepSpeedZeroOptimizer_Stage3',
                        communication_dtype='torch.float32', accumulation_dtype='torch.float32',
                        dp_world_size=8, gradient_predivide_factor=1.0, postscale_gradients=True,
                        observation_scope='inside-base-optimizer-step', expected_subgroup_steps=1, subgroup_steps=1,
                        subgroup_group_indices=[0], subgroup_parameter_elements=[9])
                else:
                    add('actual-native-layout', data_parallel_rank=dp, pipeline_rank=pp,
                        data_parallel_ranks=[2 * pp, 2 * pp + 1], pipeline_ranks=list(range(dp, 8, 2)))
                    for index in indices:
                        row = ROWS[index]
                        add('actual-native-model-input', pipeline_rank=pp, row_index=index, sample_id=row['id'], attention_mask=None,
                            input_ids=[row['tokens'][:-1]] if pp in (0, 3) else None,
                            labels=[row['tokens'][1:]] if pp in (0, 3) else None,
                            position_ids=[list(range(512))] if pp in (0, 3) else None,
                            boundaries={name: [0, 512] if pp in (0, 3) or 'padded' not in name else None
                                        for name in ('cu_seqlens_q', 'cu_seqlens_kv', 'cu_seqlens_q_padded', 'cu_seqlens_kv_padded')},
                            norm_eps={'norm': 1e-6})
                        if pp == 3:
                            add('actual-applied-loss-mask', row_index=index,
                                mask=[[float(value) for value in row['loss_mask'][1:]]])
                    add('actual-optimizer-groups', groups=groups())
            add('actual-global-preclip-norm',value=0.5,gradient_parity_qualified=False,written_after_timer=True)
            if framework=='megatron':
                add('actual-gradient-scaling',expected_global_supervised_denominator=denominator,
                    grad_reduce_in_fp32=True,average_in_collective=False,scaling_factor=1/denominator,written_after_timer=True)
                for micro,index in enumerate(indices):
                    add('actual-sampler-indices',indices=[step*8+micro*2+dp])
                    add('actual-dataset-row',physical_row_index=index,sample_id=ROWS[index]['id'])
                    if pp==3:
                        add('actual-native-loss',row_index=index,supervised_tokens=sum(ROWS[index]['loss_mask'][1:]),loss_sum=2.0,written_after_timer=True)
            phase = 'diagnostic' if step < counts[0] else 'warmup' if step < sum(counts[:2]) else 'measured'
            add('step-complete', elapsed_seconds=1.0 + rank / 16, peak_allocated_bytes=1024 + rank,
                max_rank_elapsed_seconds=1.0 + 7 / 16, max_rank_peak_allocated_bytes=1031,
                phase=phase, measured=phase == 'measured', row_indices=indices,
                sample_ids=[ROWS[index]['id'] for index in indices], expected_global_supervised_denominator=denominator)
        if framework == 'trl':
            events.append({'kind': 'train-complete', 'step': total, 'metrics': {}})
        traces[rank] = events
    completion['rank_traces']={str(rank):{'path':f'/attempt/training/rank-{rank}.jsonl',
                    'sha256':hashlib.sha256(''.join(json.dumps(value)+'\n' for value in values).encode()).hexdigest(),
                    'bytes':len(''.join(json.dumps(value)+'\n' for value in values).encode())}
                    for rank,values in traces.items()}
    return traces, completion


def event(traces, kind, rank=0, step=0):
    return next(value for value in traces[rank] if value['kind'] == kind and value['step'] == step)


@pytest.mark.parametrize('framework', ['trl', 'megatron'])
@pytest.mark.parametrize('counts', [(2, 0, 2), (2, 10, 20), (3, 1, 1)])
def test_complete_windows(framework, counts):
    traces, completion = records(framework, counts)
    result = audit.audit_records(traces, completion, ROWS, framework)
    assert len(result['measured_step_maxima']) == counts[2]
    assert result['median_seconds'] == 1.4375
    assert result['simulation'] and not result['numerical_parity_qualified']


@pytest.mark.parametrize('mutation', [
    lambda t,c: t.pop(7),
    lambda t,c: t.update({8: t[0]}),
    lambda t,c: t[0].append({'kind':'unknown','step':0}),
    lambda t,c: t[0].reverse(),
    lambda t,c: t[0].remove(event(t,'step-complete',step=1)),
    lambda t,c: event(t,'step-complete',step=2).update(phase='warmup'),
    lambda t,c: event(t,'step-complete',step=2).update(measured=False),
    lambda t,c: event(t,'step-complete').update(elapsed_seconds=-1),
    lambda t,c: event(t,'step-complete').update(elapsed_seconds=float('nan')),
    lambda t,c: event(t,'step-complete').update(peak_allocated_bytes=True),
    lambda t,c: event(t,'step-complete').update(max_rank_elapsed_seconds=1),
    lambda t,c: event(t,'step-complete').update(max_rank_peak_allocated_bytes=1032),
    lambda t,c: event(t,'step-complete').update(row_indices=[6]),
    lambda t,c: event(t,'step-complete').update(sample_ids=['foreign']),
    lambda t,c: event(t,'step-complete').update(expected_global_supervised_denominator=123),
    lambda t,c: event(t,'actual-trainer-input').update(global_supervised_denominator=122.5),
    lambda t,c: event(t,'loss').update(value=-1),
    lambda t,c: event(t,'actual-resolved-position-ids').update(position_ids=[[0]*512]),
    lambda t,c: event(t,'actual-sdpa-attention').update(is_causal=False),
    lambda t,c: event(t,'actual-sdpa-attention').update(key_shape=[1,8,511,128]),
    lambda t,c: event(t,'actual-optimizer-groups')['groups'][0]['settings'].update(eps=1e-6),
    lambda t,c: event(t,'actual-optimizer-groups')['groups'][0].update(parameter_count=0),
    lambda t,c: event(t,'launch')['config'].update(learning_rate=1e-4),
    lambda t,c: event(t,'launch')['actual_model']['norm_eps'].update(norm=1e-5),
    lambda t,c: c.update(completed_steps=5),
    lambda t,c: c.update(simulation=None),
    lambda t,c: c['step_windows'].update(measured=0),
    lambda t,c: c['source_model'].update(weight_sha256='a'*64),
    lambda t,c: c.update(rows_sha256='b'*64),
    lambda t,c: c['observed_sources']['comparison_control'].update(sha256='c'*64),
])
def test_trl_faults_rejected(mutation):
    traces, completion = records('trl')
    mutation(traces, completion)
    with pytest.raises((ValueError, KeyError, TypeError)):
        audit.audit_records(traces, completion, ROWS, 'trl')


@pytest.mark.parametrize('mutation', [
    lambda t,c: event(t,'actual-native-layout').update(data_parallel_rank=2),
    lambda t,c: event(t,'actual-native-layout').update(data_parallel_ranks=[0,7]),
    lambda t,c: event(t,'actual-native-layout',step=1).update(pipeline_rank=1),
    lambda t,c: event(t,'actual-native-model-input').update(row_index=7),
    lambda t,c: event(t,'actual-native-model-input',rank=2).update(input_ids=[[1]*512]),
    lambda t,c: event(t,'actual-native-model-input')['boundaries'].update(cu_seqlens_q=[0,256,512]),
    lambda t,c: event(t,'actual-native-model-input')['boundaries'].update(cu_seqlens_q_padded=[0,511]),
    lambda t,c: event(t,'actual-native-model-input')['norm_eps'].update(norm=1e-5),
    lambda t,c: event(t,'actual-applied-loss-mask',rank=6).update(mask=[[0]*512]),
    lambda t,c: event(t,'actual-native-loss',rank=6).update(supervised_tokens=9.5),
    lambda t,c: event(t,'actual-native-loss',rank=6).update(loss_sum=-1),
    lambda t,c: event(t,'actual-gradient-scaling').update(scaling_factor=1/8),
    lambda t,c: event(t,'actual-global-preclip-norm').update(value=-1),
    lambda t,c: event(t,'launch').update(te_mode='unknown'),
    lambda t,c: event(t,'launch')['argv'].extend(['--bf16']),
])
def test_native_faults_rejected(mutation):
    traces, completion = records('megatron')
    mutation(traces, completion)
    with pytest.raises((ValueError, KeyError, TypeError)):
        audit.audit_records(traces, completion, ROWS, 'megatron')


def test_operational_rank_config_may_differ_but_science_may_not():
    traces, completion = records('trl')
    for rank, values in traces.items():
        values[0]['config'].update(local_rank=rank, logging_dir=f'/logs/{rank}', run_name=f'rank{rank}')
    audit.audit_records(traces, completion, ROWS, 'trl')
    traces[1][0]['config']['arbitrary_scientific_setting'] = True
    with pytest.raises(ValueError, match='differ across ranks'):
        audit.audit_records(traces, completion, ROWS, 'trl')


def saved_case(tmp_path, framework='trl'):
    run = tmp_path / 'training'; run.mkdir()
    traces, completion = records(framework)
    for rank, values in traces.items():
        (run / f'rank-{rank}.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in values))
    (run / 'training-complete.json').write_text(json.dumps(completion))
    receipt={'schema_version':2,'kind':'execution_receipt','state':'completed','simulation':True,'exit_code':0,
             'missing_outputs':[],'resources':{'cpus':16,'gpus':8,'memory_mb':1024,'nodes':1},
             'job_id':'local-fixture','site_id':'fixture','backend':'local','cwd':'/attempt',
             'input_ids':['sha256:'+'a'*64],'argv':['python','/worker.py','/attempt/request.json','a'*64],
             'executed_argv':['python','/worker.py','/attempt/request.json','a'*64],
             'started_at':'2026-12-19T00:00:00+00:00','finished_at':'2026-12-19T00:01:00+00:00'}
    receipt['allocation']=observed_allocation(receipt)
    worker={'schema_version':1,'simulation':True,'exit_code':0,'execution_inputs_unchanged':True,'host':'fixture-node',
            'image':{'path':'/image.sif','sha256':'b'*64,'bytes':100},
            'worker_launcher':{'path':'/apptainer','sha256':'c'*64,'bytes':100},
            'worker_script':{'path':'/worker.py','sha256':'d'*64,'bytes':100},
            'request':{'path':'/attempt/request.json','sha256':'a'*64,'bytes':100},
            'argv':['/apptainer','/image.sif','python',completion['observed_sources']['comparison_trl' if framework=='trl' else 'comparison_native']['path'],
                    '--output','/attempt/training','--hf-model','/model']}
    if framework == 'megatron':
        worker['argv'] += ['--root', '/sources', '--checkpoint', '/native-parent', '--tokenizer', '/tokenizer',
                           '--rows', '/rows', '--checkpoint-receipt', '/conversion.json']
    for key in ('image','worker_launcher','request'):worker[key+'_after']=deepcopy(worker[key])
    (tmp_path/'receipt.json').write_text(json.dumps(receipt));(tmp_path/'worker.json').write_text(json.dumps(worker))
    return dict(run=run,execution_receipt=tmp_path/'receipt.json',terminal=None,worker_exit=tmp_path/'worker.json',framework=framework)


def test_filesystem_audit_and_pair(tmp_path):
    reports=[]
    for framework in ('trl','megatron'):
        root=tmp_path/framework;root.mkdir()
        case=saved_case(root,framework)
        report=audit.audit_run(**case)
        assert report['status']=='fixture_pass',report['issues']
        reports.append(report)
    pair=audit.compare_reports(*reports)
    assert pair['passed'],pair['issues']
    assert pair['simulation'] and pair['ratio_trl_seconds_over_megatron_seconds']==1
    assert not pair['production_ranking_qualified']


@pytest.mark.parametrize('key,value', [('image','other'),('step_windows',{'diagnostic':2,'warmup':0,'measured':3}),
                                      ('population',{}),('median_seconds',99),('status','incomplete'),('simulation',False)])
def test_pairs_reject_incompatibility(tmp_path,key,value):
    reports=[]
    for framework in ('trl','megatron'):
        root=tmp_path/framework;root.mkdir();reports.append(audit.audit_run(**saved_case(root,framework)))
    if key=='image':reports[1]['runtime']['image']['sha256']='f'*64
    else:reports[1][key]=value
    assert not audit.compare_reports(*reports)['passed']


def change_json(path, edit):
    value=json.loads(path.read_text());edit(value);path.write_text(json.dumps(value))


@pytest.mark.parametrize('mutation', [
    lambda c: (c['run']/'rank-7.jsonl').unlink(),
    lambda c: (c['run']/'rank-8.jsonl').write_text('{}\n'),
    lambda c: (c['run']/'rank-0.jsonl').write_text('{"kind":"launch","kind":"other"}\n'),
    lambda c: (c['run']/'rank-0.jsonl').write_text('{"kind":"launch","extra":NaN}\n'),
    lambda c: change_json(c['execution_receipt'],lambda v:v.update(exit_code=1)),
    lambda c: change_json(c['execution_receipt'],lambda v:v.update(input_ids=['sha256:'+'f'*64])),
    lambda c: change_json(c['worker_exit'],lambda v:v.update(execution_inputs_unchanged=False)),
    lambda c: change_json(c['worker_exit'],lambda v:v['image_after'].update(sha256='e'*64)),
    lambda c: change_json(c['worker_exit'],lambda v:v['argv'].extend(['--measured-steps','5'])),
    lambda c: change_json(c['worker_exit'],lambda v:v['argv'].extend(['--output','/other'])),
    lambda c: change_json(c['worker_exit'],lambda v:v['argv'].remove('--output')),
])
def test_filesystem_execution_faults(tmp_path,mutation):
    case=saved_case(tmp_path);mutation(case)
    result=audit.audit_run(**case)
    assert result['status']=='incomplete' and result['issues']
    assert 'median_seconds' not in result


def real_schema(case):
    from prelude_hub.execution_evidence import observed_slurm_allocation
    receipt=json.loads(case['execution_receipt'].read_text())
    receipt.update(simulation=False,backend='slurm-allocation',resource_enforcement='slurm_job_step')
    receipt['executed_argv'] = ['srun', '--jobid', '42', '/bin/bash', '/attempt/launch.sh']
    receipt['scheduler']={'name':'slurm','simulation':False,'allocation_id':'42','step_error':None,'cancellation':None,
       'allocation':{'job_id':'42','user_id':1000,'state':'RUNNING','node_count':1,'node_list':'fixture-node',
                     'resources':{'cpus':16,'gpus':8,'memory_mb':1024},'partition':'fixture','account':'fixture','qos':'fixture',
                     'restart_count':0,'observed_at':receipt['started_at'],'observation_sha256':'sha256:'+'b'*64},
       'step':{'job_id':'42','step_id':'1','node_list':'fixture-node','cpus':16,'gpu_ids':[str(i) for i in range(8)],'observation_sha256':'sha256:'+'c'*64}}
    receipt['allocation']=observed_slurm_allocation(receipt)
    case['execution_receipt'].write_text(json.dumps(receipt))
    change_json(case['worker_exit'],lambda v:v.update(simulation=False))
    change_json(case['run']/'training-complete.json',lambda v:v.update(simulation=False))
    terminal={'schema_version':1,'job_id':'42','step_id':'1','restart_count':0,'state':'COMPLETED',
              'exit_code':{'status':0,'signal':0},'ended_at':receipt['finished_at'],'node_names':['fixture-node'],
              'observation_sha256':'sha256:'+'d'*64,'proctrack':'proctrack/cgroup'}
    case['terminal']=case['run'].parent/'terminal.json';case['terminal'].write_text(json.dumps(terminal))
    return case


def test_existing_real_slurm_schema_join(tmp_path):
    # Fabricated certificate only tests the existing schema; no scheduler was contacted.
    case=real_schema(saved_case(tmp_path))
    result=audit.audit_run(**case)
    assert result['status']=='observed_scope_pass',result['issues']
    change_json(case['terminal'],lambda v:v.update(step_id='2'))
    assert audit.audit_run(**case)['status']=='incomplete'


def test_worker_host_must_match_terminal(tmp_path):
    case=real_schema(saved_case(tmp_path))
    change_json(case['worker_exit'],lambda v:v.update(host='other-node'))
    assert audit.audit_run(**case)['status']=='incomplete'


def test_input_mutation_during_audit_rejected(tmp_path,monkeypatch):
    case=saved_case(tmp_path)
    original=audit.execution_checks
    def checks(*args):
        result=original(*args)
        (case['run']/'rank-0.jsonl').write_text('{}\n')
        return result
    monkeypatch.setattr(audit,'execution_checks',checks)
    result=audit.audit_run(**case)
    assert result['status']=='incomplete' and 'changed while auditing' in result['issues'][0]


def test_argument_rejects_missing_values():
    with pytest.raises(ValueError,match='Missing'):
        audit.argument(['--output'],'--output')


def test_cli_audit_compare_and_failure(tmp_path):
    files=[]
    for framework in ('trl','megatron'):
        root=tmp_path/framework;root.mkdir();case=saved_case(root,framework)
        out=root/'audit.json'
        argv=['run','--framework',framework,'--run',str(case['run']),
              '--execution-receipt',str(case['execution_receipt']),'--worker-exit',str(case['worker_exit']),'--output',str(out)]
        assert audit.main(argv)==0
        with pytest.raises(FileExistsError):audit.main(argv)
        files.append(out)
    output=tmp_path/'compare.json'
    assert audit.main(['compare','--trl',str(files[0]),'--megatron',str(files[1]),'--output',str(output)])==0
    assert json.loads(output.read_text())['audited_inputs']['trl']['sha256']==audit.pin(files[0])[1]['sha256']
    change_json(files[0],lambda value:value.update(status='incomplete'))
    assert audit.main(['compare','--trl',str(files[0]),'--megatron',str(files[1]),'--output',str(tmp_path/'failed.json')])==1


def test_module_entrypoint_retains_failed_audit(tmp_path,monkeypatch):
    import runpy
    case=saved_case(tmp_path);(case['run']/'rank-0.jsonl').unlink()
    monkeypatch.setattr(sys,'argv',['audit_comparison','run','--framework','trl','--run',str(case['run']),
                        '--execution-receipt',str(case['execution_receipt']),'--worker-exit',str(case['worker_exit']),
                        '--output',str(tmp_path/'failed.json')])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(Path(audit.__file__)),run_name='__main__')
    assert stop.value.code==1


@pytest.mark.parametrize('change', ['fallback','rotary','unknown'])
def test_native_global_variant_requires_separate_audit(change):
    traces,completion=records('megatron')
    for events in traces.values():
        launch=events[0]
        if change=='fallback':launch['te_mode']='lumi-bf16-wgrad'
        elif change=='rotary':launch['argv'][launch['argv'].index('--rotary-percent')+1]='0.5'
        else:launch['argv'].append('--fp8-hybrid')
    with pytest.raises(ValueError):audit.audit_records(traces,completion,ROWS,'megatron')


def test_stock_rejects_fallback_traces():
    traces,completion=records('megatron')
    traces[0].append({'kind':'te-wgrad-cleanup','step':4})
    with pytest.raises(ValueError,match='fallback'):audit.audit_records(traces,completion,ROWS,'megatron')


@pytest.mark.parametrize('framework,kind,change', [
    ('trl','actual-global-preclip-norm',{'value':float('nan')}),
    ('trl','actual-global-preclip-norm',{'written_after_timer':False}),
    ('megatron','actual-global-preclip-norm',{'value':-1}),
    ('megatron','actual-dataset-row',{'physical_row_index':6}),
    ('megatron','actual-dataset-row',{'sample_id':'wrong-duplicate-token-row'}),
    ('megatron','actual-sampler-indices',{'indices':[0]}),
    ('megatron','actual-gradient-scaling',{'scaling_factor':1/8}),
    ('megatron','actual-gradient-scaling',{'written_after_timer':False}),
])
def test_faults_in_measured_steps_rejected(framework,kind,change):
    traces,completion=records(framework)
    event(traces,kind,step=2).update(change)
    with pytest.raises(ValueError):audit.audit_records(traces,completion,ROWS,framework)


@pytest.mark.parametrize('kind,change', [
    ('actual-causal-loss',{'global_supervised_denominator':9.0}),
    ('actual-causal-loss',{'value':-1}),
    ('actual-trainer-loss-rescale',{'factor':1}),
    ('actual-trainer-loss-rescale',{'raw_loss':0.5}),
    ('actual-trainer-loss-rescale',{'rescaled_loss':0.1875}),
])
def test_actual_trl_loss_boundary_rejected(kind,change):
    traces,completion=records('trl')
    event(traces,kind).update(change)
    with pytest.raises(ValueError):audit.audit_records(traces,completion,ROWS,'trl')


def test_missing_measured_norm_rejected():
    traces,completion=records('trl')
    traces[0].remove(event(traces,'actual-global-preclip-norm',step=2))
    with pytest.raises(ValueError):audit.audit_records(traces,completion,ROWS,'trl')


def test_completion_trace_pins_are_required(tmp_path):
    case=saved_case(tmp_path)
    change_json(case['run']/'training-complete.json',lambda value:value['rank_traces']['0'].update(sha256='e'*64))
    result=audit.audit_run(**case)
    assert result['status']=='incomplete' and 'trace pin differs' in result['issues'][0]


@pytest.mark.parametrize('field,value',[('world_size',7),('layout',{}),('te_mode','lumi-bf16-wgrad'),('te_runtime_observations',[{}])])
def test_native_completion_protocol_rejected(field,value):
    traces,completion=records('megatron');completion[field]=value
    with pytest.raises(ValueError):audit.audit_records(traces,completion,ROWS,'megatron')


def test_native_parent_binding_rejected():
    traces,completion=records('megatron')
    completion['parent_checkpoint_receipt']={**completion['parent_checkpoint_receipt'],'sha256':'f'*64}
    with pytest.raises(ValueError,match='parent checkpoint'):audit.audit_records(traces,completion,ROWS,'megatron')


@pytest.mark.parametrize('framework,role', [('trl', 'causal_loss'), ('trl', 'trl_pad'),
                         ('megatron', 'native_schedule'), ('megatron', 'native_finalize_grads'),
                         ('megatron', 'native_low_level_dataset')])
def test_missing_source_role_rejected(framework, role):
    traces, completion = records(framework)
    for values in traces.values():
        del values[0]['observed_sources'][role]
    del completion['observed_sources'][role]
    with pytest.raises(ValueError, match='source roles'):
        audit.audit_records(traces, completion, ROWS, framework)


@pytest.mark.parametrize('change', ['hash', 'missing', 'ambiguous'])
def test_known_source_pin_cannot_be_vacuous(change):
    traces, completion = records('trl')
    for observed in [completion['observed_sources'], *(values[0]['observed_sources'] for values in traces.values())]:
        if change == 'hash':
            observed['causal_loss']['sha256'] = 'b' * 64
        elif change == 'missing':
            observed['causal_loss']['path'] = '/sources/unidentified.py'
        else:
            observed['conflicting_loss'] = {**observed['causal_loss'], 'path': '/foreign/transformers/loss/loss_utils.py'}
    with pytest.raises(ValueError, match='Known source'):
        audit.audit_records(traces, completion, ROWS, 'trl')


@pytest.mark.parametrize('field,value', [('dp_world_size', 4), ('gradient_predivide_factor', 8.0),
                                        ('postscale_gradients', False)])
def test_actual_deepspeed_scaling_rejected(field, value):
    traces, completion = records('trl')
    event(traces, 'actual-optimizer-groups')[field] = value
    with pytest.raises(ValueError, match='DeepSpeed runtime'):
        audit.audit_records(traces, completion, ROWS, 'trl')


def test_optimizer_source_required():
    traces, completion = records('trl')
    del completion['observed_sources']['deepspeed_optimizer']
    with pytest.raises(ValueError, match='optimizer source'):
        audit.audit_records(traces, completion, ROWS, 'trl')


def test_surplus_observation_after_completed_updates_rejected():
    traces, completion = records('trl')
    traces[0].insert(-1, {**event(traces, 'actual-global-preclip-norm'), 'step': 4})
    with pytest.raises(ValueError, match='invalid step'):
        audit.audit_records(traces, completion, ROWS, 'trl')


@pytest.mark.parametrize('field,value', [('native_mode', 'lumi-bf16-wgrad'), ('timing_scope', 'invented'),
                                       ('checkpoint_readback_qualified', True), ('quality_qualified', True)])
def test_pair_rejects_claims_outside_this_auditor(tmp_path, field, value):
    reports = []
    for framework in ('trl', 'megatron'):
        root = tmp_path / framework
        root.mkdir()
        reports.append(audit.audit_run(**saved_case(root, framework)))
    reports[1][field] = value
    assert not audit.compare_reports(*reports)['passed']


@pytest.mark.parametrize('target', ['request', 'script', 'launcher'])
def test_actual_worker_command_binding(tmp_path, target):
    case = real_schema(saved_case(tmp_path))
    if target == 'request':
        change_json(case['execution_receipt'], lambda v: v['argv'].__setitem__(-1, 'b' * 64))
    elif target == 'script':
        change_json(case['execution_receipt'], lambda v: v['argv'].__setitem__(-3, '/foreign.py'))
    else:
        change_json(case['worker_exit'], lambda v: v['argv'].__setitem__(0, '/foreign-launcher'))
    assert audit.audit_run(**case)['status'] == 'incomplete'


@pytest.mark.parametrize('option,value', [('--checkpoint', '/foreign-parent'), ('--tokenizer', '/foreign-tokenizer'),
    ('--rows', '/foreign-rows'), ('--checkpoint-receipt', '/foreign-conversion.json'), ('--root', '/foreign-source'),
    ('--te-mode', 'lumi-bf16-wgrad')])
def test_worker_native_scientific_bindings(tmp_path, option, value):
    case = saved_case(tmp_path, 'megatron')
    def change(worker):
        argv = worker['argv']
        if option in argv:
            argv[argv.index(option) + 1] = value
        else:
            argv += [option, value]
    change_json(case['worker_exit'], change)
    assert audit.audit_run(**case)['status'] == 'incomplete'


def test_native_fp32_mask_serialization_passes():
    traces, completion = records('megatron')
    mask = event(traces, 'actual-applied-loss-mask', rank=6)['mask'][0]
    assert set(mask) == {0.0, 1.0} and all(type(value) is float for value in mask)
    assert audit.audit_records(traces, completion, ROWS, 'megatron')['completed_steps'] == 4


@pytest.mark.parametrize('value', [False, True, 1, 0.5, -1.0, 2.0, float('nan')])
def test_native_mask_requires_exact_binary_values(value):
    traces, completion = records('megatron')
    event(traces, 'actual-applied-loss-mask', rank=6)['mask'][0][0] = value
    with pytest.raises(ValueError, match='Applied native mask'):
        audit.audit_records(traces, completion, ROWS, 'megatron')


def test_integer_binary_mask_fixtures_remain_supported():
    traces, completion = records('megatron')
    for events in traces.values():
        for value in events:
            if value['kind'] == 'actual-applied-loss-mask':
                value['mask'] = [[int(element) for element in value['mask'][0]]]
    assert audit.audit_records(traces, completion, ROWS, 'megatron')['completed_steps'] == 4


@pytest.mark.parametrize('field', ['input_ids', 'labels'])
def test_float_masks_do_not_admit_wrong_native_tokens(field):
    traces, completion = records('megatron')
    event(traces, 'actual-native-model-input', rank=6)[field][0][0] += 1
    with pytest.raises(ValueError, match='Native stage inputs'):
        audit.audit_records(traces, completion, ROWS, 'megatron')


def test_trl_applied_subgroups_can_share_an_optimizer_group():
    traces, completion = records('trl')
    for events in traces.values():
        for value in events:
            if value['kind'] == 'actual-optimizer-groups':
                value.update(groups=groups() + groups(), expected_subgroup_steps=2, subgroup_steps=2,
                             subgroup_group_indices=[0, 0], subgroup_parameter_elements=[9, 9])
    assert audit.audit_records(traces, completion, ROWS, 'trl')['completed_steps'] == 4


def test_actual_trl_observer_output_passes_consumer_after_json_serialization():
    class Parameter:
        dtype = 'torch.float32'

        def __init__(self, elements):
            self.elements = elements

        def numel(self):
            return self.elements

    flat_parameters = [Parameter(size) for size in (9, 6, 5)]
    mapping = {0: 0, 1: 1, 2: 0}
    settings = dict(lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    base = SimpleNamespace(param_groups=[dict(settings, params=[]), dict(settings, params=[])], step=lambda: None)
    zero = SimpleNamespace(optimizer=base, fp32_partitioned_groups_flat=flat_parameters,
                           fp16_groups=[[], [], []], sub_group_to_group_id=mapping, offload_optimizer=False)
    with comparison_trl.applied_optimizer_groups(zero) as observed:
        for index, parameter in enumerate(flat_parameters):
            group = base.param_groups[mapping[index]]
            group['params'] = [parameter]
            base.step()
            group['params'] = []
    payload = json.loads(json.dumps(observed))
    assert payload['subgroup_group_indices'] == [0, 1, 0]
    assert payload['subgroup_parameter_elements'] == [9, 6, 5]
    traces, completion = records('trl')
    for events in traces.values():
        for value in events:
            if value['kind'] == 'actual-optimizer-groups':
                value.update(payload)
    assert audit.audit_records(traces, completion, ROWS, 'trl')['completed_steps'] == 4


@pytest.mark.parametrize('field,value', [
    ('observation_scope', 'before-engine-step'), ('expected_subgroup_steps', True),
    ('expected_subgroup_steps', 0), ('expected_subgroup_steps', 2), ('subgroup_steps', 0),
    ('subgroup_steps', True), ('subgroup_group_indices', []), ('subgroup_group_indices', [True]),
    ('subgroup_group_indices', [-1]), ('subgroup_parameter_elements', []),
    ('subgroup_parameter_elements', [0]), ('subgroup_parameter_elements', [True]),
    ('subgroup_parameter_elements', [8]), ('groups', []),
])
def test_trl_missing_or_malformed_applied_subgroup_evidence_rejected(field, value):
    traces, completion = records('trl')
    event(traces, 'actual-optimizer-groups')[field] = value
    with pytest.raises(ValueError):
        audit.audit_records(traces, completion, ROWS, 'trl')


@pytest.mark.parametrize('field,value', [('parameter_count', 0), ('parameter_count', 2),
                                       ('parameter_elements', 0), ('parameter_dtypes', ['torch.bfloat16'])])
def test_trl_applied_subgroup_must_observe_one_nonempty_fp32_partition(field, value):
    traces, completion = records('trl')
    event(traces, 'actual-optimizer-groups')['groups'][0][field] = value
    with pytest.raises(ValueError):
        audit.audit_records(traces, completion, ROWS, 'trl')


def test_trl_duplicate_unaccounted_subgroup_rejected():
    traces, completion = records('trl')
    event(traces, 'actual-optimizer-groups')['groups'].extend(groups())
    with pytest.raises(ValueError, match='subgroup count'):
        audit.audit_records(traces, completion, ROWS, 'trl')


def test_trl_missing_applied_optimizer_event_rejected():
    traces, completion = records('trl')
    traces[0].remove(event(traces, 'actual-optimizer-groups'))
    with pytest.raises(ValueError):
        audit.audit_records(traces, completion, ROWS, 'trl')
