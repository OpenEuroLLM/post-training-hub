"""Shared-source controls recurse through real authored mixes, not top-level labels."""
from copy import deepcopy
import json

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.populations import check_populations, signature
from prelude_hub.service import Hub, initialize


@pytest.fixture
def inputs(tmp_path):
    info=initialize(tmp_path/'workspace')
    hub=Hub(info['workspace'])
    spec=load_config(info['experiment'])
    suite=spec['baseline']['eval_suite']
    canonicals=[]
    for index in range(4):
        path=tmp_path/f'source-{index}.jsonl'
        path.write_text(json.dumps({'id':str(index),'messages':[{'role':'user','content':f'Compute a fixture value {index}.'},
            {'role':'assistant','content':f'Fixture answer {index}.'}]})+'\n')
        canonicals.append(hub.build(path,'openai')['canonical'])
    return hub,spec,suite,canonicals


def selection(hub, canonical, suite, *, judge='judge-a', threshold=2):
    return hub.select(canonical,judge,threshold,suite=suite)


def checked(hub, left, right, suite, control='declared_sources', **kwargs):
    arms={arm:{'data_build':value,'eval_suite':suite} for arm,value in [('baseline',left),('treatment',right)]}
    builds={arm:hub.store.get(value['data_build'])['payload'] for arm,value in arms.items()}
    return check_populations(hub,arms,builds,control,**kwargs)


def test_nested_source_ablation_reports_exact_add_drop_and_multiplied_weights(inputs):
    hub,_,suite,canonicals=inputs
    leaves=[selection(hub,c,suite) for c in canonicals]
    inner=hub.mix([{'selection':leaves[0],'weight':2},{'selection':leaves[1],'weight':1}])
    left=hub.mix([{'selection':inner,'weight':3},{'selection':leaves[2],'weight':1}])
    right=hub.mix([{'selection':inner,'weight':2},{'selection':leaves[3],'weight':1}])
    result=checked(hub,left,right,suite)
    sources=[hub.store.get(c)['payload']['source'] for c in canonicals]
    assert result['added_sources']==[sources[3]] and result['removed_sources']==[sources[2]]
    assert result['reweighted_sources']=={sources[0]:[6,4],sources[1]:[3,2]}
    with pytest.raises(HubError,match='POPULATION_CONTROL'):
        checked(hub,left,right,suite,'same_source')
    with pytest.raises(HubError,match='DIFFERENT_POPULATIONS'):
        checked(hub,left,right,suite,'same_canonical')


@pytest.mark.parametrize('change',['judge','threshold','cleaning','scope'])
def test_declared_source_changes_cannot_hide_shared_member_changes(inputs,change):
    hub,_,suite,canonicals=inputs
    leaves=[selection(hub,c,suite) for c in canonicals]
    changed=leaves[0]
    if change=='judge':
        changed=selection(hub,canonicals[0],suite,judge='judge-b')
    elif change=='threshold':
        changed=selection(hub,canonicals[0],suite,threshold=1)
    elif change=='scope':
        changed=selection(hub,canonicals[0],None)
    else:
        canonical=deepcopy(hub.store.get(canonicals[0])['payload'])
        canonical['cleaning']['policy']['reject_unused_tokens']=False
        changed=selection(hub,hub.store.put('canonical',canonical),suite)
    left=hub.mix([{'selection':leaves[0],'weight':1},{'selection':leaves[1],'weight':1}])
    nested=hub.mix([{'selection':changed,'weight':1},{'selection':leaves[1],'weight':1}])
    right=hub.mix([{'selection':nested,'weight':1},{'selection':leaves[2],'weight':1}])
    with pytest.raises(HubError,match='PLAN_POPULATION_UNDECLARED'):
        checked(hub,left,right,suite)


def test_nested_cleaner_controls_reject_member_judge_drift(inputs):
    hub,_,suite,canonicals=inputs
    leaves=[selection(hub,c,suite) for c in canonicals[:3]]
    left_inner=hub.mix([{'selection':leaves[0],'weight':1},{'selection':leaves[1],'weight':1}])
    left=hub.mix([{'selection':left_inner,'weight':1},{'selection':leaves[2],'weight':1}])
    changed=selection(hub,canonicals[0],suite,judge='judge-b')
    right_inner=hub.mix([{'selection':changed,'weight':1},{'selection':leaves[1],'weight':1}])
    right=hub.mix([{'selection':right_inner,'weight':1},{'selection':leaves[2],'weight':1}])
    with pytest.raises(HubError,match='PLAN_POPULATION_UNDECLARED'):
        checked(hub,left,right,suite,'same_source')


def test_missing_nested_scan_scope_names_the_exact_leaf_even_for_final_training(inputs):
    hub,_,suite,canonicals=inputs
    leaves=[selection(hub,c,None) for c in canonicals[:3]]
    inner=hub.mix([{'selection':leaves[0],'weight':1},{'selection':leaves[1],'weight':1}])
    outer=hub.mix([{'selection':inner,'weight':1},{'selection':leaves[2],'weight':1}])
    assert checked(hub,outer,outer,suite)['signatures']
    with pytest.raises(HubError,match='DECONTAMINATION_SCOPE') as exc:
        checked(hub,outer,outer,suite,final=True)
    assert exc.value.location==leaves[0]
    scoped=selection(hub,canonicals[2],suite)
    mixed=hub.mix([{'selection':inner,'weight':1},{'selection':scoped,'weight':1}])
    with pytest.raises(HubError,match='DECONTAMINATION_SCOPE') as exc:
        checked(hub,mixed,mixed,suite)
    assert exc.value.location==leaves[0]


def test_metadata_only_builds_are_not_a_data_treatment(inputs):
    hub,_,suite,canonicals=inputs
    left=selection(hub,canonicals[0],suite)
    payload=hub.store.get(left)['payload']
    right=hub.store.put('selection',{**payload,'authored_note':'different label only'})
    with pytest.raises(HubError,match='NO_DATA_TREATMENT'):
        checked(hub,left,right,suite)
    assert checked(hub,left,left,suite)['added_sources']==[]
    assert checked(hub,left,left,suite,'same_canonical')['signatures']


def test_legacy_judge_signature_and_ambiguous_source_are_explicit(inputs):
    hub,_,suite,canonicals=inputs
    left=selection(hub,canonicals[0],suite)
    payload=hub.store.get(left)['payload']
    payload.pop('judge')
    legacy=hub.store.put('selection',payload)
    source=hub.store.get(canonicals[0])['payload']['source']
    assert signature(hub,legacy)[source]['judge'][0]['kind']=='judge-a'
    ambiguous=hub.store.put('selection',{'mix_members':[{'selection':left,'weight':1},{'selection':legacy,'weight':1}]})
    with pytest.raises(HubError,match='POPULATION_AMBIGUOUS'):
        signature(hub,ambiguous)


def test_corrupt_adapter_cycle_is_not_recursed_forever(inputs,monkeypatch):
    hub,_,suite,canonicals=inputs
    leaf=selection(hub,canonicals[0],suite)
    original=hub.store.get
    def cyclic(reference,**kwargs):
        if reference==leaf:
            return {'kind':'selection','payload':{'mix_members':[{'selection':leaf,'weight':1}]}}
        return original(reference,**kwargs)
    monkeypatch.setattr(hub.store,'get',cyclic)
    with pytest.raises(HubError,match='LINEAGE_CYCLE'):
        signature(hub,leaf)


@pytest.mark.parametrize('spelling',[{'cleaning':{}},{'source':'./rows.json'},{'mapping':{}}])
def test_materialized_source_recipe_spelling_is_not_a_cleaner_treatment(tmp_path,spelling):
    from prelude_hub.materialization import materialize
    info=initialize(tmp_path/'workspace')
    hub=Hub(info['workspace'])
    experiment=load_config(info['experiment'])
    (tmp_path/'rows.json').write_text(json.dumps([{'id':'row','messages':[
        {'role':'user','content':'A retained fixture question.'},{'role':'assistant','content':'A retained fixture answer.'}]}]))
    authored={'schema_version':1,'source':'rows.json','adapter':'openai','judge':'judge-a','threshold':1,
              'suite':experiment['baseline']['eval_suite']}
    results=[]
    for index,recipe in enumerate((authored,{**authored,**spelling})):
        path=tmp_path/f'recipe-{index}.json'
        path.write_text(json.dumps(recipe))
        results.append(materialize(hub,path))
    assert results[0]['source']==results[1]['source']
    assert results[0]['canonical']!=results[1]['canonical']
    populations=[hub.store.get(result['canonical'])['payload'] for result in results]
    assert populations[0]['records']==populations[1]['records']
    assert populations[0]['rejected']==populations[1]['rejected']
    assert populations[0]['cleaning']==populations[1]['cleaning']
    experiment['population_control']='same_source'
    experiment['baseline']['data_build']=results[0]['selection']
    experiment['treatment']['data_build']=results[1]['selection']
    with pytest.raises(HubError,match='NO_DATA_TREATMENT'):
        hub.plan(experiment)


def test_materialized_cleaning_policy_and_membership_change_is_a_real_treatment(tmp_path):
    from prelude_hub.materialization import materialize
    info=initialize(tmp_path/'workspace')
    hub=Hub(info['workspace'])
    experiment=load_config(info['experiment'])
    rows=[{'id':identity,'messages':[{'role':'user','content':'Give the fixture answer.'},
                                   {'role':'assistant','content':answer}]} for identity,answer in [('short','OK'),('long','A longer fixture answer.')]]
    (tmp_path/'rows.json').write_text(json.dumps(rows))
    authored={'schema_version':1,'source':'rows.json','adapter':'openai','judge':'judge-a','threshold':1,
              'suite':experiment['baseline']['eval_suite']}
    results=[]
    for index,recipe in enumerate((authored,{**authored,'cleaning':{'assistant_max_chars':3}})):
        path=tmp_path/f'recipe-{index}.json'
        path.write_text(json.dumps(recipe))
        results.append(materialize(hub,path))
    experiment['population_control']='same_source'
    experiment['baseline']['data_build']=results[0]['selection']
    experiment['treatment']['data_build']=results[1]['selection']
    plan=hub.plan(experiment)
    assert plan['statistics']['baseline']['selected_rows']==2
    assert plan['statistics']['treatment']['selected_rows']==1
    assert plan['population_changes']['added_sources']==[] and plan['population_changes']['removed_sources']==[]
    assert plan['population_changes']['varied_controls']==['cleaning']


@pytest.mark.parametrize('control',['preparation','scope','weight'])
def test_same_canonical_selection_study_rejects_unrelated_controls(inputs,control):
    hub,spec,suite,canonicals=inputs
    canonical=canonicals[0]
    left=hub.select(canonical,'judge-a',1,suite=suite)
    right=hub.select(canonical,'judge-b',1,suite=None if control=='scope' else suite,
                     preparation={'reasoning':'strip'} if control=='preparation' else None)
    if control=='weight':
        other=hub.select(canonicals[1],'judge-a',1,suite=suite)
        leaves=[left,other]
        left=hub.mix([{'selection':leaf,'weight':1} for leaf in leaves])
        right=hub.mix([{'selection':leaf,'weight':index+1} for index,leaf in enumerate(leaves)])
    spec['baseline']['data_build']=left
    spec['treatment']['data_build']=right
    with pytest.raises(HubError,match='PLAN_POPULATION_UNDECLARED') as exc:
        hub.plan(spec)
    assert control in exc.value.message


@pytest.mark.parametrize('judge,expected',[('judge-a',['selection_policy']),('judge-b',['judge','selection_policy'])])
def test_same_canonical_selection_recipe_can_vary_threshold_and_judge(inputs,judge,expected):
    hub,spec,suite,_=inputs
    canonical=hub.store.get(spec['baseline']['data_build'])['payload']['population']
    left=hub.select(canonical,'judge-a',1,suite=suite)
    right=hub.select(canonical,judge,3,suite=suite)
    spec['baseline']['data_build']=left
    spec['treatment']['data_build']=right
    assert hub.plan(spec)['population_changes']['varied_controls']==expected


def test_same_source_allows_explicit_mapping_correction(tmp_path):
    from prelude_hub.materialization import materialize
    info=initialize(tmp_path/'workspace')
    hub=Hub(info['workspace'])
    spec=load_config(info['experiment'])
    (tmp_path/'rows.json').write_text(json.dumps([{'id':'row','question':'Give the fixture answer.',
        'old_answer':'An incorrect answer.','corrected_answer':'The corrected answer.'}]))
    recipe={'schema_version':1,'source':'rows.json','adapter':'alpaca','judge':'judge-a','threshold':1,
            'suite':spec['baseline']['eval_suite']}
    built=[]
    for answer in ('old_answer','corrected_answer'):
        path=tmp_path/f'{answer}.json'
        omitted='corrected_answer' if answer=='old_answer' else 'old_answer'
        path.write_text(json.dumps({**recipe,'mapping':{'rename':{'question':'instruction',answer:'output'},
                                                      'omit':{omitted:'Other source answer field.'}}}))
        built.append(materialize(hub,path))
    assert built[0]['source']==built[1]['source']
    spec['population_control']='same_source'
    spec['baseline']['data_build']=built[0]['selection']
    spec['treatment']['data_build']=built[1]['selection']
    assert hub.plan(spec)['population_changes']['varied_controls']==['canonicalizer']
