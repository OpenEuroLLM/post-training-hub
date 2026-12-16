"""Reports from whole releases, independent observations and typed metric facts."""
from copy import deepcopy
import json

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.evaluation import _seal, make_protocol, shim_bundle
from prelude_hub.identity import digest
from prelude_hub.observation import evaluate
from prelude_hub.producer_evidence import reference_capture
from prelude_hub.reporting import COLUMNS, _flat_values, _human_label, build_report, generate_report, verify_report
from prelude_hub.reporting_metrics import append_metric_evidence, append_paired_metrics
from prelude_hub.service import Hub, initialize


@pytest.fixture
def campaign(tmp_path):
    info=initialize(tmp_path/'workspace')
    return Hub(info['workspace']),load_config(info['experiment'])


def fixture_bundle():
    tasks=['safety','code','translation','nlp','fluency']
    protocol=make_protocol({'metrics':{task:{'name':'fixture_match','units':'fraction'} for task in tasks},
        'items':[{'id':task+str(i),'language':'en' if i==0 else 'fi','task':task,'prompt':'PRIVATE_PROMPT_CANARY',
                  'expected':'PRIVATE_ANSWER_CANARY'} for task in tasks for i in range(2)],
        'samples_per_item':2,'retries_per_sample':1,'sampling':{'temperature':.5,'top_p':1},'tolerated_errors':40})
    return shim_bundle({'lock_id':'lock','checkpoint_id':'checkpoint','data_build':'selection','protocol':protocol})


def test_metric_tables_include_every_family_macro_confusion_and_retry_units():
    from prelude_hub.reporting import _label, _identifier
    value=fixture_bundle()
    tables={name:[] for name in COLUMNS}
    append_metric_evidence('evaluation',value,tables,label=_label,identifier=_identifier)
    assert all(tables[name] for name in ['classification_outcomes','pairwise_outcomes','translation_statistics','code_outcomes','likelihood_candidates','confusion_matrices','pairwise_rankings'])
    aggregate=tables['metric_aggregates']
    assert {row['aggregation'] for row in aggregate}=={'pooled_items','per_language','language_macro'}
    assert any(row['interval_status']=='computed' for row in aggregate)
    assert any(row['interval_status']=='insufficient_items' for row in aggregate)
    assert all(row['denominator']==2 for row in aggregate if row['aggregation']=='language_macro')
    assert b'PRIVATE_PROMPT_CANARY' not in json.dumps(tables).encode()
    assert b'PRIVATE_ANSWER_CANARY' not in json.dumps(tables).encode()
    assert tables['pairwise_rankings'][0]['status']=='converged'
    for index,attempt in enumerate(value['attempts']):
        if attempt['task']=='fluency' or index%2==0:
            attempt.update(status='failed',finish_reason='error',verdict=None,score=None,error={'fixture':'error'})
    value['metric_evidence']=reference_capture(value)
    value=_seal(value)
    failed={name:[] for name in COLUMNS}
    append_metric_evidence('failed',value,failed,label=_label,identifier=_identifier)
    assert failed['pairwise_rankings'][0]['status']=='no_valid_comparisons'
    assert any(row['probability'] is None for row in failed['likelihood_candidates'])
    assert any(row['value'] is None for row in failed['metric_aggregates'] if row['aggregation']=='language_macro')


def test_pairwise_recipe_mismatch_never_gets_a_paired_delta(campaign):
    from prelude_hub.reporting import _label
    hub,_=campaign
    value=fixture_bundle()
    other=deepcopy(value)
    other['metric_evidence']['recipes']['nlp']['uncertainty']['seed']+=1
    left=hub.store.put('evaluation',{'bundle':value})
    right=hub.store.put('evaluation',{'bundle':other})
    tables={name:[] for name in COLUMNS}
    append_paired_metrics(hub,'comparison',{'inputs':[left,right]},tables,label=_label)
    assert len(tables['metric_differences'])==4
    assert any(row['measure']=='paired_metric:nlp' for row in tables['availability'])
    legacy=deepcopy(value)
    legacy.pop('metric_evidence')
    old=hub.store.put('evaluation',{'bundle':legacy})
    prior=deepcopy(tables)
    append_paired_metrics(hub,'legacy',{'inputs':[old,right]},tables,label=_label)
    assert tables["metric_differences"]==prior["metric_differences"]
    assert tables["availability"][-1]["reason"].startswith("missing_capture:")


def test_observational_model_report_has_no_invented_training_or_deltas(campaign,tmp_path):
    hub,spec=campaign
    observed=evaluate(hub,spec['baseline']['base_model'],spec['baseline']['eval_suite'])
    report=build_report(hub,observed['evaluation'])
    assert not report['comparisons'] and not report['tables']['training'] and not report['tables']['metric_differences']
    assert report['tables']['evaluations'][0]['evaluation_mode']=='observational'
    assert report['tables']['evaluations'][0]['arm']=='observation'
    assert report['selections']==[observed['evaluation']]
    by_model=build_report(hub,spec['baseline']['base_model'])
    assert by_model['tables']['evaluations']==report['tables']['evaluations']
    result=generate_report(hub,observed['evaluation'],tmp_path/'observation-report')
    assert verify_report(tmp_path/'observation-report')['report_id']==result['report_id']
    tex=(tmp_path/'observation-report'/'metrics.tex').read_text()
    assert 'all languages' in tex and 'observation' in tex


def complete(hub,spec):
    locks=hub.freeze(spec)['locks']
    runs=[hub.run(locks[arm]) for arm in ('baseline','treatment')]
    comparison=hub.compare(runs[0]['evaluation'],runs[1]['evaluation'])['comparison']
    return locks,runs,comparison


def test_release_decision_report_contains_stage_dag_and_new_suite_observation(campaign,tmp_path):
    hub,spec=campaign
    locks,runs,comparison=complete(hub,spec)
    scope='simulation/prelude/reference/sft'
    first=hub.recommend(scope,locks['baseline'],[comparison],'Original simulated baseline.')
    latest=hub.recommend(scope,runs[1]['checkpoint'],[comparison],'Revised simulated treatment.',expected=first,action='supersede')
    suite=deepcopy(hub.store.get(spec['baseline']['eval_suite'])['payload'])
    suite['protocol'].update(mode='think')
    suite_id=hub.store.put('suite',suite)
    observation=evaluate(hub,runs[1]['checkpoint'],suite_id)
    report=build_report(hub,scope)
    assert report['selections']==[latest]
    decisions=report['tables']['selections']
    assert {row['root_id'] for row in decisions}=={first,latest}
    chosen=next(row for row in decisions if row['root_id']==latest)
    assert chosen['selected_checkpoint']==runs[1]['checkpoint'] and chosen['selected_arm']=='treatment'
    assert {row['mode'] for row in report['tables']['evaluations']}=={'think','no_think'}
    assert any(row['evaluation_id']==observation['evaluation'] for row in report['tables']['evaluations'])
    assert {row['comparison_id'] for row in report['tables']['metric_differences']}=={comparison}
    assert report['tables']['training_configuration']
    assert {row['layer'] for row in report['tables']['training_configuration']}=={'submitted','resolved','effective','native'}
    assert report['tables']['execution_attempts']
    assert all(row['requested_gpus']==0 for row in report['tables']['execution_attempts'])
    assert build_report(hub,locks['baseline'])['tables']['training']
    assert build_report(hub,runs[0]['checkpoint'])['tables']['training']
    exported=generate_report(hub,scope,tmp_path/'release-report')
    assert verify_report(tmp_path/'release-report')['report_id']==exported['report_id']


def test_empty_unknown_scope_invalid_root_and_broken_decision_are_explicit(campaign):
    hub,spec=campaign
    for bad in ([],None,3,[None]):
        with pytest.raises(HubError,match='REPORT_INPUT'):
            build_report(hub,bad)
    with pytest.raises(HubError,match='REPORT_SCOPE'):
        build_report(hub,'simulation/prelude/missing/sft')
    with pytest.raises(HubError,match='REPORT_INPUT'):
        build_report(hub,spec['baseline']['train_recipe'])
    locks,_,comparison=complete(hub,spec)
    decision=hub.recommend('simulation/prelude/reference/sft',locks['baseline'],[comparison],'Fixture baseline.')
    payload=hub.store.get(decision)['payload']
    payload['target']=locks['treatment']
    invalid=hub.store.put('decision',payload)
    with pytest.raises(HubError,match='REPORT_DECISION'):
        build_report(hub,invalid)
    assert _human_label('unsafe\nlabel')==digest('unsafe\nlabel')
    assert dict(_flat_values({'optimizer':{'lr':.1},'pack':False}))=={'optimizer.lr':.1,'pack':False}


def test_source_mix_report_separates_member_capacity_and_actual_exposure(campaign,tmp_path):
    hub,spec=campaign
    source_ids=[]
    selections=[]
    for index in range(3):
        path=tmp_path/('source-'+str(index)+'.jsonl')
        path.write_text(json.dumps({'id':str(index),'language':'en','messages':[{'role':'user','content':'sum '+str(index)},
                         {'role':'assistant','content':'answer '+str(index)}]})+'\n')
        built=hub.build(path,'openai')
        source_ids.append(built['source'])
        selections.append(hub.select(built['canonical'],'judge-a'))
    baseline=hub.mix([{'selection':value,'weight':1} for value in selections])
    treatment=hub.mix([{'selection':value,'weight':index+1} for index,value in enumerate(selections)])
    spec['baseline']['data_build']=baseline
    spec['treatment']['data_build']=treatment
    spec['population_control']='declared_sources'
    _,_,comparison=complete(hub,spec)
    report=build_report(hub,comparison)
    assert set(source_ids)<={row['source_id'] for row in report['tables']['sources']}
    mixed=[row for row in report['tables']['data_counts'] if row['data_build']==treatment]
    assert {row['stage'] for row in mixed}=={'mixed_selected_members','selected'}
    from prelude_hub.review import prepare_review, verify_review
    packet=prepare_review(hub,comparison,tmp_path/'mixed-packet')
    assert all(len(policy['members'])==3 for policy in packet['report']['admission_policies'])
    assert verify_review(tmp_path/'mixed-packet')['report']==packet['report']
    assert sum(row['committed_occurrences'] for row in report['tables']['source_exposure'])==8


def test_weighted_merge_observation_fork_and_portable_review_report(campaign,tmp_path):
    from prelude_hub.merging import merge_checkpoints
    from prelude_hub.review import prepare_review,verify_review
    hub,spec=campaign
    _,parents,_=complete(hub,spec)
    merged=merge_checkpoints(hub,[run['checkpoint'] for run in parents],weights=[3,1])['checkpoint']
    evaluation=evaluate(hub,merged,spec['baseline']['eval_suite'])['evaluation']
    report=build_report(hub,merged)
    assert {row['coefficient'] for row in report['tables']['merges']}=={.25,.75}
    assert len(report['tables']['training'])==2
    assert any(row['evaluation_id']==evaluation for row in report['tables']['evaluations'])
    assert not report['tables']['metric_differences']
    child_spec=deepcopy(spec)
    child_spec['experiment_id']='weighted-fork-stage'
    child_spec['baseline']['steps']=2
    child_locks=hub.freeze(child_spec)['locks']
    children=[hub.run(child_locks[arm],parent=merged,continuation='fork') for arm in ('baseline','treatment')]
    comparison=hub.compare(children[0]['evaluation'],children[1]['evaluation'])['comparison']
    packet=prepare_review(hub,comparison,tmp_path/'weighted-packet')
    assert verify_review(tmp_path/'weighted-packet')['report']['comparison']==packet['report']['comparison']
    child_report=build_report(hub,comparison)
    assert len(child_report['tables']['training'])==4 and len(child_report['tables']['merges'])==2
    assert sum(row['committed_occurrences'] for row in child_report['tables']['source_exposure'])==12


def test_no_measurements_and_missing_checkpoint_run_are_not_fabricated(campaign):
    hub,spec=campaign
    empty=build_report(hub,spec['baseline']['base_model'])
    assert not empty['tables']['evaluations'] and not empty['tables']['training']
    locks=hub.freeze(spec)['locks']
    trained=hub.run(locks['baseline'])
    checkpoint=deepcopy(hub.store.get(trained['checkpoint'])['payload'])
    checkpoint['unverified_note']='not a recorded runtime checkpoint'
    fabricated=hub.store.put('checkpoint',checkpoint)
    with pytest.raises(HubError,match='REPORT_RUN_MISSING'):
        build_report(hub,fabricated)


def test_multiple_report_packets_are_bound_deduplicated_and_independently_verified(campaign,tmp_path):
    from prelude_hub.review import prepare_review
    hub,spec=campaign
    _,_,first=complete(hub,spec)
    spec['experiment_id']='second-report-comparison'
    _,_,second=complete(hub,spec)
    paths=[tmp_path/'packet-a',tmp_path/'packet-b']
    prepare_review(hub,first,paths[0])
    prepare_review(hub,second,paths[1])
    result=generate_report(hub,[first,second],tmp_path/'multi-packet-report',packet=[paths[1],paths[0],paths[0]])
    report=json.loads((tmp_path/'multi-packet-report'/'report.json').read_text())
    assert len(report['packet_bindings'])==2 and report['private_packet'] is None
    assert {binding['comparison_id'] for binding in report['packet_bindings']}=={first,second}
    assert verify_report(tmp_path/'multi-packet-report')['report_id']==result['report_id']
    with pytest.raises(HubError,match='REPORT_PACKET'):
        build_report(hub,first,packet=paths)


def test_review_v2_separates_tool_workspace_pins_and_gives_exact_replay_steps(campaign,tmp_path,monkeypatch):
    from prelude_hub import review
    hub,spec=campaign
    _,runs,comparison=complete(hub,spec)
    monkeypatch.setattr(review,'_source_checkout',lambda root=None:{'commit':('a' if root is None else 'b')*40,
                        'tracked_dirty':root is None,'untracked_code':False})
    packet=review.prepare_review(hub,comparison,tmp_path/'plain-packet')
    value=packet['report']
    assert value['schema_version']==2 and value['tool_checkout']['commit']=='a'*40 and value['workspace_checkout']['commit']=='b'*40
    assert value['rerun']['repairs']==[] and 'No evaluation repairs' in value['rerun']['requires']
    assert {entry['continuation'] for entry in value['rerun']['starts']}=={'fresh'}
    assert len((tmp_path/'plain-packet'/'review.json').read_text().splitlines())>10
    repaired=[hub.replay(run['evaluation'],'numeric',{'scorer':'fixture-score-v2'})['evaluation'] for run in runs]
    corrected=hub.compare(*repaired)['comparison']
    packet=review.prepare_review(hub,corrected,tmp_path/'repaired-packet')
    repairs=packet['report']['rerun']['repairs']
    assert len(repairs)==2 and all(item['changes']=={'scorer':'fixture-score-v2'} and not item['private_fields'] for item in repairs)
    assert review.verify_review(tmp_path/'repaired-packet')['report']==packet['report']


@pytest.mark.parametrize('change',[{'created_at':'not-a-date'},{'created_at':None},{'created_at':'2026-12-16T10:00:00'},
                                   {'schema_version':True},{'schema_version':3}])
def test_review_request_timestamp_and_version_are_exact(campaign,change):
    from prelude_hub.review import _validate_run
    hub,spec=campaign
    run=hub.run(hub.freeze(spec)['locks']['baseline'])
    payload=deepcopy(hub.store.get(run['run'])['payload'])
    request=hub.store.get(payload['request'])['payload']
    payload['request']=hub.store.put('run_request',{**request,**change})
    invalid=hub.store.put('run',payload)
    with pytest.raises(HubError,match='REVIEW_REQUEST'):
        _validate_run(hub,invalid)


def test_paired_missing_tasks_and_mismatched_keys_are_explicit(campaign):
    from prelude_hub.reporting import _label
    hub,_=campaign
    left=fixture_bundle()
    right=deepcopy(left)
    left['metric_evidence']['recipes'].pop('code')
    right['metric_evidence']['observations'][0]['item_id']='unpaired'
    ids=[hub.store.put('evaluation',{'bundle':value}) for value in (left,right)]
    tables={name:[] for name in COLUMNS}
    append_paired_metrics(hub,'comparison',{'inputs':ids},tables,label=_label)
    assert any(row['reason'].startswith('task_absent_in_left:') for row in tables['availability'])
    assert any(row['reason'].startswith('unpaired_keys:') for row in tables['availability'])
    assert all(row['delta_direction']=='right_minus_left' for row in tables['metric_differences'])
    assert all(row['delta']==row['right']-row['left'] for row in tables['metric_differences'])
    bound={name:[] for name in COLUMNS}
    append_paired_metrics(hub,'comparison',{'inputs':ids,'candidates':[
        {'evaluation':ids[1],'arm':'baseline'},{'evaluation':ids[0],'arm':'treatment'}]},bound,label=_label)
    assert any(row['reason'].startswith('task_absent_in_treatment:') for row in bound['availability'])


def test_reversed_compare_cli_exports_treatment_minus_baseline_and_intervals(campaign,tmp_path,capsys):
    from prelude_hub.cli import main
    from prelude_hub.evaluation import ShimEvaluationAdapter

    class DistinctSyntheticJudgments(ShimEvaluationAdapter):
        def run(self,lock,*args,**kwargs):
            bundle=super().run(lock,*args,**kwargs)
            for row in bundle['metric_evidence']['observations']:
                if row['task']=='fluency':
                    row['statistics']['outcome']='win' if lock['arm']=='treatment' else 'loss'
            return _seal(bundle)

    original,spec=campaign
    hub=Hub(original.workspace,evaluator=DistinctSyntheticJudgments())
    suite=deepcopy(hub.store.get(spec['baseline']['eval_suite'])['payload'])
    suite['protocol']['items'].append({'id':'fluency-en','language':'en','task':'fluency',
                                      'prompt':'Say hello.','expected':'Hello!'})
    suite_id=hub.store.put('suite',suite)
    spec['baseline']['eval_suite']=suite_id
    for arm,judge in [('baseline','judge-a'),('treatment','judge-b')]:
        canonical=hub.store.get(spec[arm]['data_build'])['payload']['population']
        spec[arm]['data_build']=hub.select(canonical,judge,suite=suite_id)
    locks=hub.freeze(spec)['locks']
    evaluations={arm:hub.run(locks[arm])['evaluation'] for arm in ('baseline','treatment')}
    rows=[]
    for index,order in enumerate([('baseline','treatment'),('treatment','baseline')]):
        inputs=[evaluations[arm] for arm in order]
        assert main(['compare',*inputs,'--workspace',str(hub.workspace),'--json'])==0
        comparison=json.loads(capsys.readouterr().out)['result']
        assert comparison['inputs']==inputs
        output=tmp_path/f'report-{index}'
        assert main(['report',comparison['comparison'],'--output',str(output),'--workspace',str(hub.workspace),'--json'])==0
        capsys.readouterr()
        report=json.loads((output/'report.json').read_text())
        exported=report['tables']['metric_differences']
        assert all(row['delta_direction']=='treatment_minus_baseline' for row in exported)
        row=next(row for row in exported if row['task']=='fluency')
        assert [row['left_evaluation'],row['right_evaluation']]==inputs
        assert row['delta']==row['lower']==row['upper']==1
        assert row['interval_status']=='computed'
        rows.append(row)
    assert [rows[0]['left'],rows[0]['right']]==[0,1]
    assert [rows[1]['left'],rows[1]['right']]==[1,0]
    # Old comparisons retain their authored order without inventing arm bindings.
    from prelude_hub.reporting import _label
    legacy={name:[] for name in COLUMNS}
    append_paired_metrics(hub,'legacy',{'inputs':comparison['inputs']},legacy,label=_label)
    row=next(row for row in legacy['metric_differences'] if row['task']=='fluency')
    assert row['delta_direction']=='right_minus_left'
    assert row['delta']==row['lower']==row['upper']==-1


def test_same_subject_reruns_do_not_enter_a_cross_evaluation_ranking(campaign):
    hub,spec=campaign
    model,suite=(spec['baseline'][key] for key in ('base_model','eval_suite'))
    first=hub.evaluate(model,suite)['evaluation']
    second=hub.evaluate(model,suite)['evaluation']
    assert first!=second
    report=build_report(hub,model)
    rankings=[row for row in report['tables']['pairwise_rankings'] if row['scope']=='report_panel']
    assert len(rankings)==1
    assert rankings[0]['status']=='duplicate_subject'
    assert rankings[0]['model'] is None and rankings[0]['rating'] is None
    assert rankings[0]['expected']==rankings[0]['valid']==2 and rankings[0]['invalid']==0
    gaps=[row for row in report['tables']['availability'] if row['measure']=='cross_evaluation_ranking:fluency']
    assert len(gaps)==1 and gaps[0]['reason'].startswith('duplicate_subject:')
    assert len([row for row in report['tables']['pairwise_rankings'] if row['scope']=='single_evaluation'])==4
    snapshot=build_report(hub,model,evaluation_snapshot=[second])
    assert not [row for row in snapshot['tables']['pairwise_rankings'] if row['scope']=='report_panel']


def test_release_ranking_uses_connected_cross_checkpoint_graph(campaign):
    from prelude_hub.reporting import _label, _identifier
    from prelude_hub.reporting_metrics import append_cross_rankings
    hub,_=campaign
    values=[]
    for checkpoint in ('candidate-a','candidate-b'):
        value=fixture_bundle()
        value['checkpoint_id']=checkpoint
        value['metric_evidence']=reference_capture(value)
        values.append(hub.store.put('evaluation',{'bundle':value}))
    legacy=fixture_bundle()
    legacy.pop('metric_evidence')
    values.append(hub.store.put('evaluation',{'bundle':legacy}))
    tables={name:[] for name in COLUMNS}
    append_cross_rankings(hub,values,tables,label=_label,identifier=_identifier)
    assert len(tables['pairwise_rankings'])==3
    assert {row['scope'] for row in tables['pairwise_rankings']}=={'report_panel'}
    assert all(row['status']=='converged' for row in tables['pairwise_rankings'])
    changed=deepcopy(hub.store.get(values[1])['payload']['bundle'])
    for layer in ('submitted','resolved','effective'):
        changed[layer]['protocol']['mode']='think'
    changed['metric_evidence']=reference_capture(changed)
    altered=hub.store.put('evaluation',{'bundle':changed})
    split={name:[] for name in COLUMNS}
    append_cross_rankings(hub,[values[0],altered],split,label=_label,identifier=_identifier)
    assert split['pairwise_rankings']==[]  # Same judge panel cannot pool different scientific protocols.
    for identity in values[:2]:
        item=hub.store.get(identity)['payload']['bundle']
        for row in item['metric_evidence']['observations']:
            if row['task']=='fluency':
                row['status']='failed'
                row['statistics']['outcome']='invalid'
        values[values.index(identity)]=hub.store.put('evaluation',{'bundle':item})
    tables={name:[] for name in COLUMNS}
    append_cross_rankings(hub,values,tables,label=_label,identifier=_identifier)
    assert len(tables['pairwise_rankings'])==1 and tables['pairwise_rankings'][0]['status']=='no_valid_comparisons'


def test_metric_and_tool_opt_in_suites_execute_through_registration_observation_and_reporting(campaign,tmp_path):
    from pathlib import Path
    import yaml
    hub,spec=campaign
    root=Path(__file__).resolve().parents[1]
    for name in ('reference-safety-code','reference-tools'):
        # The authored YAML is part of the installed source qualification fixture.
        config=yaml.safe_load((root/'examples'/'suites'/(name+'.yaml')).read_text())
        suite=hub.register('suite',config)
        result=hub.evaluate(spec['baseline']['base_model'],suite)
        report=build_report(hub,result['evaluation'])
        if name=='reference-safety-code':
            aggregates=report['tables']['metric_aggregates']
            assert any(row['metric']=='false_compliance' and row['value']==0 for row in aggregates)
            assert any(row['metric']=='pass_at_k' and row['value']==1 for row in aggregates)
        else:
            assert {row['status'] for row in report['tables']['tool_turns']}=={'success','state_conflict','missing_resource','timeout'}
        target=tmp_path/name
        generate_report(hub,result['evaluation'],target)
        assert verify_report(target)['verified']


def test_release_snapshot_reproduces_after_new_observations_arrive(campaign,tmp_path):
    hub,spec=campaign
    model=spec['baseline']['base_model']
    first=hub.evaluate(model,spec['baseline']['eval_suite'])['evaluation']
    initial=build_report(hub,model)
    hub.evaluate(model,spec['baseline']['eval_suite'])
    expanded=build_report(hub,model)
    assert len(expanded['evaluation_snapshot'])==2 and initial['evaluation_snapshot']==[first]
    restored=build_report(hub,initial['selections'],evaluation_snapshot=initial['evaluation_snapshot'])
    assert restored==initial
    result=generate_report(hub,model,tmp_path/'snapshot',evaluation_snapshot=initial['evaluation_snapshot'])
    assert verify_report(tmp_path/'snapshot')['report_id']==result['report_id']
    with pytest.raises(HubError,match='REPORT_SNAPSHOT'):
        build_report(hub,first,evaluation_snapshot=[])
    with pytest.raises(HubError,match='REPORT_SNAPSHOT'):
        build_report(hub,model,evaluation_snapshot=[model])
    from prelude_hub.reporting import _validate_report_shape
    restored['evaluation_snapshot']=[]
    with pytest.raises(HubError,match='REPORT_SNAPSHOT'):
        _validate_report_shape(restored)
    readme=(tmp_path/'snapshot'/'README.md').read_text()
    assert 'affected subjects' in readme and readme.count('**typed_metric_capture**')==1


def test_optional_capture_report_roots_retain_private_closure_and_export_counts(campaign,tmp_path):
    from prelude_hub.data_capture import PRODUCER, run_generation_shim, capture_replacement
    from prelude_hub.identity import canonical_json
    hub,spec=campaign
    selection=hub.store.get(spec['baseline']['data_build'])['payload']
    canonical=selection['population']
    population=hub.store.get(canonical)['payload']
    records=population['records']
    original=records+[item['record'] for item in population['rejected']]
    generation={'schema_version':1,'producer':{**PRODUCER,'weights':spec['baseline']['base_model']},
        'candidates':[{'id':row['record_id'],'record_id':row['record_id'],'prompt_messages':row['messages'][:-1],
                       'tools':row['tools'],'raw_response':canonical_json(row['messages'][-1]).decode(),'status':'generated'} for row in original],
        'scans':[],'eligible':[],'delivered':[]}
    generated=run_generation_shim(hub,canonical,generation)
    replacement=capture_replacement(hub,canonical,canonical,
        [{'operation':'retain','before':[row['record_id']],'after':[row['record_id']]} for row in records],
        recipe='identity-copy@1')
    value=build_report(hub,[generated,replacement])
    assert value['tables']['generation_counts'] and value['tables']['replacement_edges']
    assert any(row['phase']=='data_generation' for row in value['tables']['execution_attempts'])
    result=generate_report(hub,[generated,replacement],tmp_path/'captures')
    assert verify_report(tmp_path/'captures')['report_id']==result['report_id']
    assert b'PRIVATE' not in (tmp_path/'captures'/'report.json').read_bytes()


def test_undefined_pass_at_k_names_insufficient_item_digests():
    from prelude_hub.reporting import _label, _identifier
    value=fixture_bundle()
    value['metric_evidence']['recipes']['code']['parameters']['k']=3
    tables={name:[] for name in COLUMNS}
    append_metric_evidence('evaluation',value,tables,label=_label,identifier=_identifier)
    assert any(row['measure']=='pass_at_k_samples:code' and 'sha256:' in row['reason'] for row in tables['availability'])
    assert all(row['bootstrap_seed'] is None and row['confidence'] is None for row in tables['metric_aggregates'] if row['interval_status']=='primary_metric_only')


def test_reconciled_git_scope_retains_all_histories_and_pins_chosen_decision(campaign,tmp_path):
    from prelude_hub.decisions import export_decision
    from prelude_hub.review import prepare_review,import_review
    from prelude_hub.reporting import _validate_report_shape
    hub,spec=campaign
    locks,runs,comparison=complete(hub,spec)
    scope='simulation/prelude/reference/sft'
    first=hub.recommend(scope,locks['baseline'],[comparison],'First local proposal.')
    packet=tmp_path/'packet'
    prepare_review(hub,comparison,packet)
    colleague=Hub(hub.workspace,state=tmp_path/'colleague-state')
    import_review(colleague,packet)
    second=colleague.recommend(scope,runs[1]['checkpoint'],[comparison],'Independent colleague proposal.')
    export_decision(hub,scope)
    export_decision(colleague,scope,expected=first,reconcile=True)
    report=build_report(hub,scope)
    assert set(report['selections'])=={first,second}
    assert report['scope_snapshot']=={scope:second}
    assert {row['root_id'] for row in report['tables']['selections']}=={first,second}
    assert build_report(hub,report['selections'],evaluation_snapshot=report['evaluation_snapshot'],scope_snapshot=report['scope_snapshot'])==report
    generate_report(hub,report['selections'],tmp_path/'reconciled',evaluation_snapshot=report['evaluation_snapshot'],scope_snapshot=report['scope_snapshot'])
    assert verify_report(tmp_path/'reconciled')['verified']
    for roots,mapping in [([first],{scope:second}),([first],{'simulation/prelude/other/sft':first}),([locks['baseline']],{scope:locks['baseline']}),(scope,{scope:first})]:
        with pytest.raises(HubError,match='REPORT_SCOPE_SNAPSHOT'):
            build_report(hub,roots,scope_snapshot=mapping)
    report['scope_snapshot']={scope:locks['baseline']}
    with pytest.raises(HubError,match='REPORT_SCOPE_SNAPSHOT'):
        _validate_report_shape(report)


def test_legacy_configuration_receipt_does_not_claim_native_readback(campaign):
    from prelude_hub.training import ShimTrainer
    from prelude_hub.settings import configuration_receipt
    hub,spec=campaign
    class LegacyReceipt(ShimTrainer):
        def run(self,lock,*args,**kwargs):
            result=super().run(lock,*args,**kwargs)
            result['configuration_receipt']=configuration_receipt(lock['training_config'],'flat')
            return result
    hub.trainer=LegacyReceipt()
    frozen=hub.freeze(spec)['locks']['baseline']
    lock=hub.store.get(frozen)['payload']
    legacy=hub.store.put('lock',{**lock,'schema_version':1})
    run=hub.run(legacy)
    report=build_report(hub,run['checkpoint'])
    assert any(row['measure']=='native_configuration_readback' for row in report['tables']['availability'])
