from copy import deepcopy
import json
import runpy
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub.evaluation import _seal, fixture_extractor, make_protocol, replay, shim_bundle, validate_bundle
from prelude_hub.reporting import COLUMNS, _tool_rows
from prelude_hub import tool_evidence as tools
from prelude_hub import tool_worker


def call(operation, **args):
    return {'op':operation,'args':args}


def bundle(raws=None):
    raws=raws or [json.dumps({'turns':[call('add',delta=3,expected_before=0),call('read'),call('add',delta=-1,expected_before=3)]})]
    protocol=make_protocol({'sandbox':tools.PROFILE,'items':[{'id':str(i),'language':'en','task':'nlp','prompt':'Execute the fixture turns.','expected':raw} for i,raw in enumerate(raws)]})
    return shim_bundle({'lock_id':'lock','checkpoint_id':'checkpoint','data_build':'data','protocol':protocol})


def test_real_isolated_multiturn_state_effects_and_all_failure_kinds():
    programs=[{'turns':[call('add',delta=2,expected_before=0),call('resource',name='fixture'),call('read')]},
              {'turns':[call('add',delta=-1,expected_before=0)]},
              {'turns':[call('add',delta=1,expected_before=4)]},
              {'turns':[call('resource',name='missing')]},{'turns':[call('sleep')]},
              {'turns':[call('__import__')]}, {'turns':[]}, '{broken']
    value=bundle([raw if isinstance(raw,str) else json.dumps(raw) for raw in programs])
    assert validate_bundle(value)['attempts']==8
    records=value['tool_evidence']['records']
    assert [record['turns'][-1]['status'] for record in records]==['success','constraint_violation','state_conflict','missing_resource','timeout','ast_invalid','schema_invalid','parse_invalid']
    assert records[0]['turns'][0]['after_state']=={'counter':2}
    assert records[0]['turns'][1]['before_hash']==records[0]['turns'][0]['after_hash']
    assert records[0]['turns'][0]['isolation']=={'environment_names':['LANG','PWD'],'network_interfaces':['lo']}
    assert value['attempts'][0]['score']==1 and all(row['score']==0 for row in value['attempts'][1:])
    tables={name:[] for name in COLUMNS}
    _tool_rows('evaluation',value,tables)
    assert len(tables['tool_turns'])==10 and sum(row['side_effect'] for row in tables['tool_turns'])==1
    assert any(row['execution_digest'] is None for row in tables['tool_turns'])


@pytest.mark.parametrize('raw',[' '*65537, '[]', '{}', '{"turns":{}}','{"turns":[{}]}', '{"turns":[{"op":3,"args":{}}]}', '{"turns":[{"op":"read","args":[]}]}'])
def test_program_schema_is_bounded_and_strict(raw):
    assert tools._program(raw)[1]=='schema_invalid'


@pytest.mark.parametrize('value',[call('add',delta=True,expected_before=0),call('add',delta=101,expected_before=0),call('add',delta=1),call('read',extra=1),call('resource',name=False),call('resource',name=''),call('resource',name='x'*65)])
def test_generated_ast_is_allowlisted(value):
    assert not tools._valid_ast(value)


def test_worker_pure_faults_and_entrypoint(tmp_path,monkeypatch):
    assert tool_worker.transition(call('sleep'),{'counter':0})==('timeout',{'counter':0})
    request,state=tmp_path/'request.json',tmp_path/'state.json'
    request.write_text(json.dumps(call('sleep')))
    state.write_text('{"counter":0}')
    monkeypatch.setattr(tool_worker.time,'sleep',lambda seconds:None)
    assert tool_worker.main([str(request),str(state)])==0
    request.write_text(json.dumps(call('add',delta=2,expected_before=0)))
    monkeypatch.setattr(sys,'argv',['worker',str(request),str(state)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(tool_worker.__file__,run_name='__main__')
    assert result.value.code==0 and json.loads(state.read_text())=={'counter':2}
    for value,status in [(call('add',delta=1,expected_before=3),'state_conflict'),(call('add',delta=-1,expected_before=0),'constraint_violation'),(call('resource',name='missing'),'missing_resource'),(call('read'),'success')]:
        assert tool_worker.transition(value,{'counter':0})[0]==status


def test_missing_sandbox_and_runtime_failures_never_run_on_host(monkeypatch):
    def unavailable(*args,**kwargs):
        raise FileNotFoundError('bwrap')
    monkeypatch.setattr(tools.subprocess,'Popen',unavailable)
    with pytest.raises(HubError,match='TOOL_SANDBOX_UNAVAILABLE'):
        tools._run_call(call('read'),{'counter':0})
    class Failed:
        returncode=1
        def __init__(self,*args,**kwargs): pass
        def communicate(self,**kwargs): return b'',b'sandbox unavailable'
    monkeypatch.setattr(tools.subprocess,'Popen',Failed)
    status,state,execution,isolation=tools._run_call(call('read'),{'counter':0})
    assert status=='sandbox_error' and state=={'counter':0} and isolation is None
    value=bundle()
    assert all(row['score'] is None and row['status']=='failed' for row in value['attempts'])
    assert not validate_bundle(value)['eligible']
    class Mismatch(Failed):
        returncode=0
        def communicate(self,**kwargs): return json.dumps({'state':{'counter':20}}).encode(),b''
    monkeypatch.setattr(tools.subprocess,'Popen',Mismatch)
    with pytest.raises(HubError,match='side effects disagree'):
        tools._run_call(call('read'),{'counter':0})


def test_replay_preserves_process_evidence_and_never_reexecutes_side_effects(monkeypatch):
    value=bundle([json.dumps({'turns':[call('resource',name='missing')]})])
    original=deepcopy(value['tool_evidence'])
    monkeypatch.setattr(tools,'_run_call',lambda *args:pytest.fail('Replay executed a side effect'))
    repaired=replay(value,'numeric',changes={'scorer':'tools-numeric-v2'},scorer=lambda verdict:1)
    assert repaired['attempts'][0]['score']==0
    assert repaired['tool_evidence']['records']==original['records']
    extracted=replay(repaired,'extraction',changes={'extractor':'tools-extraction-v2'},extractor=fixture_extractor)
    assert extracted['tool_evidence']['records']==original['records']
    def changed(attempt):
        return {**attempt['channels'],'tools':[{'forged':'call'}]}
    with pytest.raises(HubError,match='generation or conversation'):
        replay(value,'extraction',extractor=changed)


@pytest.fixture
def captured():
    return bundle()


@pytest.mark.parametrize('change',[{'schema_version':True},{'profile':'other'},{'simulation':False},{'protocol_digest':'old'}, {'records':[]}, {'records':[{}]}])
def test_tool_envelope_changes_fail(captured,change):
    with pytest.raises(HubError,match='TOOL_EVIDENCE'):
        tools.validate_capture(captured['tool_evidence']|change,captured)


@pytest.mark.parametrize('field,value',[('attempt_id','unknown'),('generation_digest','changed'),('conversation_id','wrong'),('turns',[]),('success',False)])
def test_attempt_bindings_fail(captured,field,value):
    capture=deepcopy(captured['tool_evidence'])
    capture['records'][0][field]=value
    with pytest.raises(HubError,match='TOOL_EVIDENCE'):
        tools.validate_capture(capture,captured)


@pytest.mark.parametrize('field,value',[('active_constraints',[]),('before_state',{'counter':4}),('after_hash','forged'),('parse_valid',False),('turn',3),('execution',None),('isolation',{'network_interfaces':['eth0'],'environment_names':['TOKEN']})])
def test_turn_effects_constraints_and_isolation_fail(captured,field,value):
    capture=deepcopy(captured['tool_evidence'])
    capture['records'][0]['turns'][0][field]=value
    with pytest.raises(HubError,match='TOOL_EVIDENCE'):
        tools.validate_capture(capture,captured)


def test_timeout_error_and_invalid_program_cannot_claim_success(captured):
    for changes in [{'timed_out':True,'exit_code':0},{'exit_code':1},{'wall_seconds':True},{'wall_seconds':float('nan')},{'stdout_digest':'bad'}]:
        capture=deepcopy(captured['tool_evidence'])
        capture['records'][0]['turns'][0]['execution'].update(changes)
        with pytest.raises(HubError,match='TOOL_EVIDENCE'):
            tools.validate_capture(capture,captured)
    value=bundle(['bad-json'])
    value['tool_evidence']['records'][0]['turns'][0]['execution']={}
    with pytest.raises(HubError,match='cannot claim executed'):
        tools.validate_capture(value['tool_evidence'],value)
    value=bundle(['bad-json'])
    value['attempts'][0]['score']=1
    with pytest.raises(HubError,match='positive scalar'):
        tools.validate_capture(value['tool_evidence'],value)
    value=bundle([json.dumps({'turns':[call('sleep')]})])
    row=value['tool_evidence']['records'][0]['turns'][0]
    row['execution'].update(timed_out=False,exit_code=0)
    row['isolation']={'network_interfaces':['lo'],'environment_names':['LANG','PWD']}
    with pytest.raises(HubError,match='real timeout'):
        tools.validate_capture(value['tool_evidence'],value)


def test_profile_requires_capture(captured):
    captured.pop('tool_evidence')
    with pytest.raises(HubError,match='eval_tool_capture'):
        validate_bundle(_seal(captured))
    protocol=make_protocol()
    plain=shim_bundle({'lock_id':'lock','checkpoint_id':'checkpoint','data_build':'data','protocol':protocol})
    tables={name:[] for name in COLUMNS}
    _tool_rows('evaluation',plain,tables)
    assert tables['availability'][0]['measure']=='tool_execution'
    plain['tool_evidence']={}
    with pytest.raises(HubError,match='eval_tool_capture'):
        validate_bundle(_seal(plain))


def test_tool_keys_are_unique_and_truncated_attempts_remain_in_expected_population():
    from prelude_hub.producer_evidence import reference_capture, reduce_observations
    value=bundle(['bad-json','bad-json'])
    first,second=value['attempts']
    second.update(item_id=first['item_id'],sample=first['sample'],retry=first['retry'])
    with pytest.raises(HubError,match='Duplicate tool item/sample/retry'):
        tools.validate_capture(value['tool_evidence'],value)
    value=bundle()
    value['attempts'][0].update(finish_reason='length',score=0)
    value['metric_evidence']=reference_capture(value)
    value=_seal(value)
    assert validate_bundle(value)['truncated']==1
    rows=value['metric_evidence']['observations']
    summary=reduce_observations(rows,value['metric_evidence']['recipes'][rows[0]['task']])
    assert summary['expected']==summary['invalid']==1 and summary['metrics']['accuracy']['value']==0


def test_successful_tools_and_failed_generations_replay_without_fabricated_scores():
    from prelude_hub.producer_evidence import reference_capture
    value=bundle()
    assert replay(value,'numeric')['attempts'][0]['score']==1
    value=bundle(['bad-json'])
    value['attempts'][0].update(status='failed',finish_reason='error',score=None,verdict=None,error={'code':'fixture_generation_failed'})
    value['metric_evidence']=reference_capture(value)
    value=_seal(value)
    assert replay(value,'numeric')['attempts'][0]['score'] is None
