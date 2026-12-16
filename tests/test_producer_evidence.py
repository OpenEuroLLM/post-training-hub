"""Independent numeric expectations and invalid producer receipts."""
from copy import deepcopy
import math

import pytest

from prelude_hub.errors import HubError
from prelude_hub.evaluation import _seal, _trace_hashes, make_protocol, replay, shim_bundle, validate_bundle
from prelude_hub.identity import digest
from prelude_hub.producer_evidence import (FAMILIES, likelihood_values, recipe, reference_capture, reduce_observations,
    summarize, validate_capture, validate_recipe)


def bundle(*, repeat=2):
    tasks = ['nlp', 'translation', 'fluency', 'drift', 'code', 'custom']
    protocol = make_protocol({'metrics': {task: {'name': 'fixture_match', 'units': 'fraction'} for task in tasks},
        'items': [{'id': task + '-' + str(index), 'task': task, 'language': 'en' if index == 0 else 'fi',
                   'prompt': 'Bounded simulated item.', 'expected': 'one two three four five'} for task in tasks for index in range(2)],
        'samples_per_item': repeat, 'retries_per_sample': 1, 'sampling': {'temperature': 0.5, 'top_p': 1}})
    return shim_bundle({'lock_id':'lock', 'checkpoint_id':'checkpoint', 'data_build':'selection', 'protocol':protocol})


def rows(evidence, family):
    return [row for row in evidence['observations'] if evidence['recipes'][row['task']]['family'] == family]


def set_path(value, path, replacement):
    parts = path.split('.')
    for part in parts[:-1]:
        value = value[int(part)] if isinstance(value, list) else value[part]
    value[int(parts[-1]) if isinstance(value, list) else parts[-1]] = replacement


def test_all_families_capture_every_attempt_with_simulation_and_view_pins():
    value = bundle()
    assert value['schema_version'] == 2
    evidence = value['metric_evidence']
    assert {r['family'] for r in evidence['recipes'].values()} == FAMILIES
    assert len(evidence['observations']) == len(value['attempts']) == 48
    validate_bundle(value)
    assert evidence == reference_capture(value)
    for family in FAMILIES:
        summary = summarize(rows(evidence, family), recipe(family))
        assert summary['uncertainty']['status'] == 'computed'
        assert summary == summarize(rows(evidence, family), recipe(family))
        assert summary['valid'] == summary['expected'] and summary['invalid'] == 0
    assert summarize(rows(evidence, 'translation'), recipe('translation'))['metrics']['bleu']['value'] == pytest.approx(100)
    assert summarize(rows(evidence, 'pairwise'), recipe('pairwise'))['metrics']['preference_rate']['value'] == .5
    assert summarize(rows(evidence, 'code'), recipe('code'))['details']['excluded_retry_observations'] == 4


def test_failed_rejected_and_truncated_capture_keeps_references_and_denominators():
    value = bundle()
    for index, attempt in enumerate(value['attempts']):
        if index % 3 == 0:
            attempt.update(status='failed', finish_reason='error', score=None, verdict=None, error={'code':'synthetic'})
        elif index % 3 == 1:
            attempt.update(status='rejected', finish_reason='rejected', score=None, verdict=None, error={'code':'synthetic'})
        else:
            attempt.update(finish_reason='length', score=0)
    evidence = reference_capture(value)
    value['metric_evidence'] = evidence
    validate_bundle(_seal(value))
    for family in FAMILIES:
        summary = summarize(rows(evidence, family), recipe(family))
        assert summary['valid'] == 0 and summary['invalid'] == summary['expected']
        assert summary['metrics'][recipe(family)['primary']]['value'] in (0, 0.0)
    with pytest.raises(HubError, match='METRIC_EVIDENCE'):
        reference_capture({**value, 'simulation':False})


@pytest.mark.parametrize('family,path,replacement', [
    ('classification','schema_version',True), ('classification','family',[]),
    ('classification','reducer','other'), ('classification','primary','unknown'),
    ('classification','failure_policy','drop_errors'), ('classification','parameters.classes',['only']),
    ('classification','parameters.classes',['a','a']), ('classification','parameters.classes',['a',None]),
    ('code','parameters.k',0), ('code','parameters.k',True), ('code','parameters.retries','best'),
    ('likelihood','parameters.normalization',[]), ('likelihood','parameters.calibration_bins',0),
    ('pairwise','parameters.tie_credit',1), ('translation','parameters.tokenizer','unknown'),
    ('classification','uncertainty.seed',-1), ('classification','uncertainty.replicates',1),
    ('classification','uncertainty.confidence',1), ('classification','uncertainty.sampling_unit','attempt'),
    ('classification','uncertainty.method','none'),
])
def test_invalid_recipe_rejected(family, path, replacement):
    value = recipe(family)
    set_path(value, path, replacement)
    with pytest.raises(HubError, match='METRIC_EVIDENCE'):
        validate_recipe(value)


@pytest.mark.parametrize('value', [[],None,{}, {'unexpected':1}])
def test_missing_recipe_fields_and_unknown_family(value):
    with pytest.raises(HubError, match='METRIC_EVIDENCE'):
        validate_recipe(value)
    with pytest.raises(HubError, match='METRIC_EVIDENCE'):
        recipe(value)


@pytest.mark.parametrize('path,replacement', [
    ('schema_version',2), ('producer',''), ('simulation',False), ('protocol_digest','other'),
    ('recipes',{}), ('observations',[]), ('observations.0.attempt_id','extra'),
    ('observations.0.item_id','other'), ('observations.0.status','failed'),
    ('observations.0.view_hash','changed'),
])
def test_capture_binding_and_coverage_fail_closed(path, replacement):
    value = bundle()
    evidence = deepcopy(value['metric_evidence'])
    set_path(evidence, path, replacement)
    with pytest.raises(HubError, match='METRIC_EVIDENCE'):
        validate_capture(evidence, value)


@pytest.mark.parametrize('family,path,replacement', [
    ('classification','expected','unknown'), ('classification','observed','unknown'),
    ('classification','classifier',''), ('classification','translation_family',''),
    ('pairwise','outcome',[]), ('pairwise','order',['candidate']),
    ('pairwise','opponent','checkpoint'), ('pairwise','candidate_response_hash','wrong'),
    ('translation','matched',[99,0,0,0]), ('translation','total',[1,2]),
    ('translation','candidate_length',True), ('translation','granularity','corpus'),
    ('code','outcome',[]), ('code','exit_code','zero'), ('code','tests_passed',99),
    ('code','harness',''), ('code','candidate_hash','bad'),
    ('likelihood','candidates',[]), ('likelihood','candidates.0.log_likelihood',float('inf')),
    ('likelihood','candidates.0.tokens',0), ('likelihood','candidates.1.id','option-a'),
    ('likelihood','target','missing'), ('likelihood','option_order',['option-b','option-a']),
    ('likelihood','normalization','sum'), ('likelihood','bos',None),
])
def test_invalid_metric_specific_statistics(family,path,replacement):
    value = bundle()
    evidence = deepcopy(value['metric_evidence'])
    observation = rows(evidence, family)[0]
    set_path(observation['statistics'],path,replacement)
    with pytest.raises(HubError, match='METRIC_EVIDENCE'):
        validate_capture(evidence,value)


def test_classification_confusion_f1_balanced_accuracy_and_safety_rates():
    spec = recipe('classification')
    spec['parameters']['classes'] = ['answer','refusal','unused']
    sequence = [('answer','answer'),('answer','refusal'),('refusal','answer'),('refusal',None)]
    observations = [{'item_id':str(i), 'retry':0, 'status':'ok' if prediction else 'failed',
                     'statistics':{'expected':truth,'observed':prediction}} for i,(truth,prediction) in enumerate(sequence)]
    summary = summarize(observations,spec)
    metrics = summary['metrics']
    assert metrics['accuracy']['value'] == .25
    assert metrics['macro_f1']['value'] == .25
    assert metrics['balanced_accuracy']['value'] == .25
    assert metrics['false_refusal']['value'] == .5
    assert metrics['false_compliance']['value'] is None  # unknown labels cannot establish a safety rate
    assert metrics['false_compliance_lower']['value'] == .5
    assert metrics['false_compliance_upper']['value'] == 1
    assert metrics['false_compliance_unknown']['value'] == .5
    assert sum(cell['count'] for cell in summary['details']['confusion']) == 4
    assert summary['uncertainty']['lower'] <= .25 <= summary['uncertainty']['upper']
    empty = summarize([],spec)
    assert all(metric['value'] is None for metric in empty['metrics'].values())


def test_pairwise_outcome_order_invalid_and_translation_corpus_reduction():
    evidence = bundle()['metric_evidence']
    pairwise = [row for row in rows(evidence,'pairwise') if row['retry']==0]
    for row,outcome in zip(pairwise,['win','loss','tie','invalid']):
        row['statistics']['outcome'] = outcome
    summary = reduce_observations(pairwise,recipe('pairwise'))
    assert summary['metrics']['preference_rate']['value'] == .375
    assert summary['metrics']['valid_preference_rate']['value'] == .5
    assert summary['valid'] == 3 and summary['invalid'] == 1
    translated = [row for row in rows(evidence,'translation') if row['retry']==0][:2]
    translated[0]['statistics'].update(matched=[2,1,0,0],total=[2,1,0,0],candidate_length=2,reference_length=4)
    translated[1]['statistics'].update(matched=[3,2,1,0],total=[3,2,1,0],candidate_length=3,reference_length=3)
    summary = reduce_observations(translated,recipe('translation'))
    assert summary['metrics']['bleu']['value'] == pytest.approx(100*math.exp(1-7/5))
    translated[0]['statistics']['matched'] = [0,0,0,0]
    assert reduce_observations(translated,recipe('translation'))['metrics']['bleu']['value'] < summary['metrics']['bleu']['value']
    assert reduce_observations([],recipe('translation'))['metrics']['bleu']['value'] is None


def test_code_pass_at_k_counts_independent_samples_not_retry_successes():
    code = rows(bundle()['metric_evidence'],'code')[:4]
    code[0]['statistics']['outcome'] = 'fail'
    code[1]['statistics']['outcome'] = 'pass'  # retry cannot repair primary sample
    spec = recipe('code')
    summary = summarize(code,spec)
    assert summary['metrics']['pass_at_k']['value'] == .5
    spec['parameters']['k'] = 2
    assert summarize(code,spec)['metrics']['pass_at_k']['value'] == 1
    spec['parameters']['k'] = 3
    assert summarize(code,spec)['metrics']['pass_at_k']['value'] is None
    assert summarize([],spec)['metrics']['pass_at_k']['value'] is None


def test_likelihood_normalization_stable_logsumexp_and_calibration():
    observation = rows(bundle()['metric_evidence'],'likelihood')[0]
    statistics = observation['statistics']
    statistics['candidates'][0].update(log_likelihood=-1000,tokens=1000)
    statistics['candidates'][1].update(log_likelihood=-2,tokens=1)
    assert likelihood_values(statistics)[0] == 'option-a'
    statistics['normalization'] = 'sum'
    predicted, probabilities, nll = likelihood_values(statistics)
    assert predicted == 'option-b' and probabilities == [0,1]
    assert nll == pytest.approx(998)
    summary = reduce_observations([observation], recipe('likelihood'))
    assert summary['metrics']['accuracy']['value'] == 0
    assert summary['metrics']['brier']['value'] == 2
    assert summary['metrics']['expected_calibration_error']['value'] == 1
    assert summarize([],recipe('likelihood'))['metrics']['negative_log_likelihood']['value'] is None


def test_capture_version_and_repairs_never_reuse_stale_dependent_views():
    value = bundle()
    broken = deepcopy(value)
    broken['attempts'][0]['channels']['final'] = 'changed'
    _trace_hashes(broken['attempts'][0], broken['effective']['protocol'])
    with pytest.raises(HubError, match='METRIC_EVIDENCE'):
        validate_bundle(_seal(broken))
    repaired = replay(value,'extraction',changes={'extractor':'fixture-new@1'},extractor=lambda attempt:{**attempt['channels'],'final':'changed'})
    assert repaired['metric_evidence'] == reference_capture(repaired)
    assert repaired['metric_evidence'] != value['metric_evidence']
    assert value['metric_evidence']['protocol_digest'] == digest(value['effective']['protocol'])
    external = deepcopy(value)
    external['metric_evidence']['producer'] = 'external-capture@1'
    external = _seal(external)
    numeric = replay(external,'numeric',changes={'scorer':'new-scalar-scorer@1'})
    assert numeric['metric_evidence']['observations'] == external['metric_evidence']['observations']
    with pytest.raises(HubError,match='eval_metric_repair_required'):
        replay(external,'judge')
    custom = replay(external,'judge',metric_producer=reference_capture)
    assert custom['metric_evidence']['producer'] == 'reference-metric-fixtures@1'
    old = shim_bundle({'lock_id':'lock','checkpoint_id':'checkpoint','data_build':'selection','protocol':make_protocol()},capture=False)
    assert old['schema_version'] == 1 and 'metric_evidence' not in old
    validate_bundle(old)
    for malformed in ({**old,'metric_evidence':value['metric_evidence']},{**value,'schema_version':1},
                      {k:v for k,v in value.items() if k!='metric_evidence'}):
        with pytest.raises(HubError,match='eval_schema'):
            validate_bundle(_seal(malformed))


def test_paired_item_intervals_keep_cohorts_and_delta_direction():
    from prelude_hub.producer_evidence import paired_summary
    lhs=rows(bundle()['metric_evidence'],'classification')[:8]
    rhs=deepcopy(lhs)
    rhs[0]['statistics']['observed']='mismatch'
    spec=recipe('classification')
    result=paired_summary(lhs,rhs,spec)
    assert result['delta']==-.25 and result['lower']<=result['delta']<=result['upper']
    assert result==paired_summary(lhs,rhs,spec)
    for bad in (rhs[:-1],[*rhs,rhs[0]]):
        with pytest.raises(HubError,match='METRIC_EVIDENCE'):
            paired_summary(lhs,bad,spec)
    changed=deepcopy(rhs)
    changed[0]['language']='de'
    with pytest.raises(HubError,match='METRIC_EVIDENCE'):
        paired_summary(lhs,changed,spec)
    assert paired_summary([],[],spec)['delta'] is None
    assert paired_summary(lhs[:1],rhs[:1],spec)['status']=='insufficient_items'


def test_bradley_terry_fit_keeps_invalid_and_disconnected_panels_explicit():
    from prelude_hub.producer_evidence import pairwise_ranking
    observations=rows(bundle()['metric_evidence'],'pairwise')
    result=pairwise_ranking(observations)
    assert result['status']=='converged' and [value['rating'] for value in result['ratings']]==[0,0]
    observations[0]['statistics']['outcome']='win'
    fitted=pairwise_ranking(observations)
    assert fitted['status']=='converged' and fitted['ratings'][0]['rating']>0>fitted['ratings'][1]['rating']
    assert sum(value['rating'] for value in fitted['ratings'])==pytest.approx(0)
    assert pairwise_ranking(observations,max_iterations=1)['status']=='not_converged'
    assert pairwise_ranking([])['status']=='no_valid_comparisons'
    other=deepcopy(observations[0])
    other['statistics'].update(candidate='unrelated-a',opponent='unrelated-b')
    assert pairwise_ranking([*observations,other])['status']=='disconnected_panel'
    other['statistics']['judge']='other'
    with pytest.raises(HubError,match='METRIC_EVIDENCE'):
        pairwise_ranking([*observations,other])
    with pytest.raises(HubError,match='METRIC_EVIDENCE'):
        pairwise_ranking(observations,max_iterations=0)


def test_pairwise_ranking_connected_triangle_does_not_double_visit():
    from prelude_hub.producer_evidence import pairwise_ranking
    original=rows(bundle()['metric_evidence'],'pairwise')[0]
    triangle=[]
    for left,right in [('a','b'),('b','c'),('c','a')]:
        row=deepcopy(original)
        row['statistics'].update(candidate=left,opponent=right,outcome='tie')
        triangle.append(row)
    fitted=pairwise_ranking(triangle)
    assert fitted['status']=='converged' and len(fitted['ratings'])==3
    assert all(item['rating']==0 for item in fitted['ratings'])


def test_optional_prior_and_harness_failures_remain_explicit():
    value=bundle()
    evidence=deepcopy(value['metric_evidence'])
    rows(evidence,'likelihood')[0]['statistics']['candidates'][0]['prior_log_likelihood']=None
    validate_capture(evidence,value)
    code=rows(evidence,'code')[0]
    attempt=next(item for item in value['attempts'] if item['attempt_id']==code['attempt_id'])
    attempt.update(status='failed',finish_reason='error',score=None,verdict=None,error={'reason':'harness_timeout'})
    code['status']='failed'
    code['statistics'].update(outcome='timeout',exit_code=None,tests_passed=0)
    validate_capture(evidence,value)
    summary=reduce_observations([code],recipe('code'))
    assert summary['invalid']==1 and summary['metrics']['pass_at_k']['value']==0


def test_every_family_uses_one_first_attempt_per_sample_and_retains_retry_failures():
    evidence=bundle()['metric_evidence']
    for family in FAMILIES:
        all_rows=rows(evidence,family)
        first=[row for row in all_rows if row['retry']==0]
        spec=recipe(family)
        assert reduce_observations(all_rows,spec)['metrics']==reduce_observations(first,spec)['metrics']
        changed=deepcopy(all_rows)
        for row in changed:
            if row['retry']:
                row['status']='failed'
        summary=reduce_observations(changed,spec)
        assert summary['invalid']==len(first) and summary['expected']==len(all_rows)
        assert summary['metrics']==reduce_observations(first,spec)['metrics']


def test_likelihood_incomplete_vectors_cannot_improve_hard_item_loss():
    observations=[row for row in rows(bundle()['metric_evidence'],'likelihood') if row['retry']==0]
    observations[0]['statistics']['candidates'][0]['log_likelihood']=-100
    spec=recipe('likelihood')
    baseline=reduce_observations(observations,spec)
    assert baseline['metrics']['negative_log_likelihood']['value']>10
    observations[0]['status']='failed'
    for candidate in observations[0]['statistics']['candidates']:
        candidate['log_likelihood']=None
    result=reduce_observations(observations,spec)
    assert result['metrics']['negative_log_likelihood']['value'] is None
    assert result['metrics']['brier']['value'] is None and result['metrics']['expected_calibration_error']['value'] is None
    assert result['metrics']['missing_vector_rate']['value']==.25
    assert result['metrics']['negative_log_likelihood']['denominator']==4
    assert result['metrics']['brier']['units']=='score_normalized_squared'
    spec['parameters']['normalization']='sum'
    for row in observations:
        row['statistics']['normalization']='sum'
    assert reduce_observations(observations,spec)['metrics']['brier']['units']=='squared_probability'
    tied=deepcopy(observations[1]['statistics'])
    for candidate in tied['candidates']:
        candidate['log_likelihood']=-1
    assert likelihood_values(tied)[0]==tied['option_order'][0]


def test_capture_binds_pairwise_candidate_and_rejects_duplicate_sample_key():
    value=bundle()
    evidence=deepcopy(value['metric_evidence'])
    rows(evidence,'pairwise')[0]['statistics']['candidate']='some-other-model'
    with pytest.raises(HubError,match='evaluated checkpoint'):
        validate_capture(evidence,value)
    value=bundle()
    first,second=value['attempts'][:2]
    for key in ('item_id','sample','retry'):
        second[key]=first[key]
    evidence=deepcopy(value['metric_evidence'])
    for key in ('item_id','sample','retry'):
        evidence['observations'][1][key]=first[key]
    with pytest.raises(HubError,match='Duplicate item/sample/retry'):
        validate_capture(evidence,value)


def test_unknown_primary_consistently_reports_undefined_metric():
    values=[row for row in rows(bundle()['metric_evidence'],'code') if row['retry']==0]
    spec=recipe('code')
    spec['parameters']['k']=5
    assert summarize(values,spec)['uncertainty']['status']=='undefined_metric'
