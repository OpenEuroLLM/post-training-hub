"""Independent checkpoint/model evaluation, receipts and observational boundaries."""
from copy import deepcopy

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.evaluation import ShimEvaluationAdapter, _seal
from prelude_hub.execution import Site
from prelude_hub.lineage import merge
from prelude_hub.observation import NO_TRAINING_DATA, _site_config, _subject, evaluate, validate_observation
from prelude_hub.review import validate_evaluation_evidence
from prelude_hub.service import Hub, initialize


@pytest.fixture
def campaign(tmp_path):
    info=initialize(tmp_path/'workspace')
    return Hub(info['workspace']),load_config(info['experiment'])


@pytest.mark.parametrize('overlays', [(), ('/owned/eval.squashfs:ro', '/owned/additions.squashfs:ro')])
def test_observation_site_serialization_roundtrips_overlays(tmp_path, overlays):
    site = Site('overlay-eval', tmp_path, tmp_path, scheduler='slurm',
                container='/owned/runtime.sif', container_overlays=overlays)
    serialized = _site_config(site)
    assert serialized['container_overlays'] == list(overlays)
    restored = Site.from_dict(serialized)
    assert restored.container_overlays == overlays
    assert restored.identity() == site.identity()


def test_pretrained_model_observation_has_no_invented_training(campaign):
    hub,spec=campaign
    result=evaluate(hub,spec['baseline']['base_model'],spec['baseline']['eval_suite'])
    assert result['mode']=='observational' and result['state']=='succeeded'
    payload=hub.store.get(result['evaluation'])['payload']
    assert payload['checkpoint'] is None and payload['bundle']['data_build']==NO_TRAINING_DATA
    assert not hub.store.list('run') and not hub.store.list('checkpoint')
    assert validate_observation(hub,result['evaluation'])==[result['evaluation_run']]
    ordered,runs,successful=validate_evaluation_evidence(hub,[result['evaluation']])
    assert not runs and successful==[result['evaluation_run']]
    assert {result['evaluation'],result['evaluation_run'],result['evaluation_spec']}<=set(ordered)


def test_checkpoint_observation_new_suite_and_slurm_site_retains_training(campaign):
    hub,spec=campaign
    lock=hub.freeze(spec)['locks']['baseline']
    trained=hub.run(lock)
    suite=deepcopy(hub.store.get(spec['baseline']['eval_suite'])['payload'])
    suite['protocol']['seed']+=1
    suite_id=hub.store.put('suite',suite)
    site=Site('observation-slurm',hub.store.root/'second-site',hub.store.root,scheduler='slurm-shim')
    result=evaluate(hub,trained['checkpoint'],suite_id,site=site)
    payload=hub.store.get(result['evaluation'])['payload']
    assert payload['checkpoint']==trained['checkpoint'] and payload['suite']==suite_id
    assert payload['bundle']['execution']['backend']=='slurm-shim'
    assert payload['bundle']['effective']['protocol']==suite['protocol']
    ordered,runs,_=validate_evaluation_evidence(hub,[result['evaluation']])
    assert runs==[trained['run']] and trained['evaluation'] in ordered


def test_ancestry_merge_is_not_a_model_but_weighted_model_state_is(campaign):
    hub,spec=campaign
    locks=hub.freeze(spec)['locks']
    runs=[hub.run(locks[arm]) for arm in ('baseline','treatment')]
    merged=merge(hub.store,[run['checkpoint'] for run in runs])
    with pytest.raises(HubError,match='EVALUATION_STATE_UNAVAILABLE'):
        evaluate(hub,merged,spec['baseline']['eval_suite'])
    from prelude_hub.merging import merge_checkpoints
    weighted=merge_checkpoints(hub,[run['checkpoint'] for run in runs],weights=[3,1])['checkpoint']
    value=hub.store.get(weighted)['payload']
    assert _subject(hub,weighted)[3]==value['model_state']['state_id']
    observed=evaluate(hub,weighted,spec['baseline']['eval_suite'])
    assert validate_observation(hub,observed['evaluation'])==[observed['evaluation_run']]
    value['model_state']['simulation']=False
    invalid=hub.store.put('checkpoint',value)
    with pytest.raises(HubError,match='MERGE_EVIDENCE'):
        _subject(hub,invalid)
    value['model_state']['simulation']=True
    value['model_signature']='changed'
    invalid=hub.store.put('checkpoint',value)
    with pytest.raises(HubError,match='MERGE_EVIDENCE'):
        _subject(hub,invalid)


class BrokenEvaluator(ShimEvaluationAdapter):
    def __init__(self,fault):
        super().__init__()
        self.fault=fault
    def run(self,*args,**kwargs):
        if self.fault=='exception':
            raise RuntimeError('synthetic adapter exception')
        if self.fault=='exit':
            return super().run(*args,**kwargs,fault='exit')
        result=super().run(*args,**kwargs)
        result['data_build']='fabricated-training'
        return _seal(result)


@pytest.mark.parametrize('fault,code',[('exception','EVALUATION_ADAPTER_FAILURE'),('exit','eval_execution'),('mismatch','OBSERVATION_EVIDENCE')])
def test_failure_receipts_are_retained_and_retry_is_new_attempt(campaign,fault,code):
    hub,spec=campaign
    hub.evaluator=BrokenEvaluator(fault)
    with pytest.raises(HubError,match=code):
        evaluate(hub,spec['baseline']['base_model'],spec['baseline']['eval_suite'])
    failed=hub.store.list('evaluation_run')
    assert len(failed)==1 and failed[0]['payload']['state']=='failed' and failed[0]['payload']['error']['code']==code
    hub.evaluator=ShimEvaluationAdapter()
    result=evaluate(hub,spec['baseline']['base_model'],spec['baseline']['eval_suite'])
    assert result['evaluation_run']!=failed[0]['id']
    assert validate_observation(hub,result['evaluation'])==[result['evaluation_run']]


def test_subject_kind_simulation_and_tokenizer_mismatch_fail_before_launch(campaign):
    hub,spec=campaign
    with pytest.raises(HubError,match='ARTIFACT_KIND'):
        evaluate(hub,spec['baseline']['train_recipe'],spec['baseline']['eval_suite'])
    model=deepcopy(hub.store.get(spec['baseline']['base_model'])['payload'])
    model['simulation']=False
    reference=hub.store.put('model',model)
    with pytest.raises(HubError,match='OBSERVATION_EVIDENCE'):
        evaluate(hub,reference,spec['baseline']['eval_suite'])
    model['simulation']=True
    model['template']='different'
    reference=hub.store.put('model',model)
    with pytest.raises(HubError,match='OBSERVATION_EVIDENCE'):
        evaluate(hub,reference,spec['baseline']['eval_suite'])
    assert not hub.store.list('evaluation_run')


def test_self_consistent_evaluation_without_runtime_run_is_rejected(campaign):
    hub,spec=campaign
    result=evaluate(hub,spec['baseline']['base_model'],spec['baseline']['eval_suite'])
    value=deepcopy(hub.store.get(result['evaluation'])['payload'])
    value['bundle']['attempt_directory']='other'
    value['bundle']=_seal(value['bundle'])
    fabricated=hub.store.put('evaluation',value)
    with pytest.raises(HubError,match='OBSERVATION_EVIDENCE'):
        validate_observation(hub,fabricated)
    value['mode']='training'
    malformed=hub.store.put('evaluation',value)
    with pytest.raises(HubError,match='OBSERVATION_EVIDENCE'):
        validate_observation(hub,malformed)


def test_partial_observation_retains_completeness_and_never_becomes_controlled(campaign):
    hub,spec=campaign
    partial=hub.run(hub.freeze(spec)['locks']['baseline'],fault='uncommitted')
    result=hub.evaluate(partial['checkpoint'],spec['baseline']['eval_suite'])
    payload=hub.store.get(result['evaluation'])['payload']
    assert payload['schema_version']==2 and payload['subject_complete'] is False and result['subject_complete'] is False
    assert hub.store.get(result['evaluation_spec'])['payload']['subject_complete'] is False
    validate_observation(hub,result['evaluation'])
    forged=hub.store.put('evaluation',{**payload,'subject_complete':True})
    with pytest.raises(HubError,match='completeness differs'):
        validate_observation(hub,forged)
    with pytest.raises(HubError,match='OBSERVATIONAL_COMPARISON'):
        hub.compare(result['evaluation'],result['evaluation'])


def test_merged_observation_replay_needs_no_producer_and_preserves_subject(campaign,monkeypatch):
    from prelude_hub.evaluation import fixture_extractor
    from prelude_hub.merging import merge_checkpoints
    hub,spec=campaign
    locks=hub.freeze(spec)['locks']
    parents=[hub.run(locks[arm])['checkpoint'] for arm in ('baseline','treatment')]
    merged=merge_checkpoints(hub,parents)['checkpoint']
    original=hub.evaluate(merged,spec['baseline']['eval_suite'])['evaluation']
    monkeypatch.setattr(hub.evaluator,'run',lambda *args,**kwargs:pytest.fail('Repair reran the generation producer'))
    # Service-owned reference extractor is sufficient; existing raw output is retained.
    assert fixture_extractor({'raw_output':'hello','channels':{'tools':[]}})['final']=='hello'
    repaired=hub.replay(original,'extraction',{'extractor':'fixture-channel-parser-v1'})['evaluation']
    payload=hub.store.get(repaired)['payload']
    assert payload['subject']==merged and payload['subject_complete'] is True
    assert payload['bundle']['parent_bundle_id']==hub.store.get(original)['payload']['bundle']['bundle_id']
    validate_evaluation_evidence(hub,[repaired])


def test_legacy_observation_wrapper_without_completeness_stays_verifiable(campaign):
    """Deliberate schema-v1 compatibility fixture with consistent retained claims."""
    hub,spec=campaign
    result=hub.evaluate(spec['baseline']['base_model'],spec['baseline']['eval_suite'])
    payload=hub.store.get(result['evaluation'])['payload']
    observation=hub.store.get(result['evaluation_spec'])['payload']
    observation.pop('subject_complete')
    observation['schema_version']=1
    spec_id=hub.store.put('evaluation_spec',observation)
    payload.pop('subject_complete')
    payload.update(schema_version=1,evaluation_spec=spec_id,inputs=[payload['subject'],payload['suite'],spec_id])
    value=payload['bundle']
    value['lock_id']=spec_id
    for layer in ('submitted','resolved','effective'):
        value[layer]['lock_id']=spec_id
    value['execution']['input_ids'][0]=spec_id
    payload['bundle']=_seal(value)
    evaluation_id=hub.store.put('evaluation',payload)
    run=hub.store.get(result['evaluation_run'])['payload']
    request=hub.store.get(run['request'])['payload']
    request.update(evaluation_spec=spec_id,inputs=[spec_id])
    request_id=hub.store.put('evaluation_request',request)
    run.update(request=request_id,evaluation_spec=spec_id,evaluation=evaluation_id,inputs=[request_id,spec_id,evaluation_id])
    run_id=hub.store.put('evaluation_run',run)
    assert validate_observation(hub,evaluation_id)==[run_id]
