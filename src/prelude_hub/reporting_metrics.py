"""Text-free projections of typed metric facts and declared estimators."""
from .errors import HubError
from .identity import digest
from .producer_evidence import likelihood_values, paired_summary, pairwise_ranking, summarize, validate_capture


COLUMNS = {
    'metric_observations': ('evaluation_id','panel_id','attempt_id','item_digest','task','language','family','status','output_hash','view_hash','statistics_digest'),
    'classification_outcomes': ('evaluation_id','attempt_id','expected_class','observed_class','classifier_digest','translation_family','translation_review','subgroup'),
    'pairwise_outcomes': ('evaluation_id','attempt_id','candidate','opponent','candidate_response_hash','opponent_response_hash','first','outcome','judge_digest','rubric_digest','judge_prompt_digest','panel_digest'),
    'translation_statistics': ('evaluation_id','attempt_id','matched_1','matched_2','matched_3','matched_4','total_1','total_2','total_3','total_4','candidate_length','reference_length','tokenizer_digest','direction','granularity'),
    'code_outcomes': ('evaluation_id','attempt_id','harness_digest','test_set_digest','sandbox_digest','candidate_hash','outcome','exit_code','tests_passed','tests_total'),
    'likelihood_candidates': ('evaluation_id','attempt_id','candidate_id','candidate_order','target','log_likelihood','tokens','prior_log_likelihood','normalization','tokenizer_digest','bos','probability'),
    'metric_aggregates': ('evaluation_id','panel_id','task','language','family','aggregation','recipe_digest','cohort_digest','metric','units','direction','expected_attempts','valid_attempts','invalid_attempts','denominator','value','sampling_unit','sampling_units','bootstrap_seed','bootstrap_replicates','confidence','lower','upper','interval_status'),
    'confusion_matrices': ('evaluation_id','task','language','recipe_digest','expected_class','observed_class','count'),
    'pairwise_rankings': ('evaluation_id','task','recipe_digest','panel_digest','evaluations_digest','scope','status','iterations','model','rating','opponents','expected','valid','invalid'),
    'metric_differences': ('comparison_id','left_evaluation','right_evaluation','task','metric','recipe_digest','cohort_digest','left','right','delta','delta_direction','sampling_unit','sampling_units','bootstrap_seed','bootstrap_replicates','confidence','lower','upper','interval_status'),
}


def append_metric_evidence(evaluation_id,bundle,tables,*,label,identifier):
    evidence=bundle.get('metric_evidence')
    if evidence is None:
        tables['availability'].append({'subject':evaluation_id,'requirement_id':'R15','measure':'typed_metric_capture',
            'status':'unavailable','reason':'Legacy scalar bundle has no metric-specific producer facts. Re-evaluate with a qualified capture adapter; historical missing measurements cannot be inferred.'})
        return
    validate_capture(evidence,bundle)
    protocol=bundle['effective']['protocol']
    panel=digest({key:value for key,value in protocol.items() if key!='serving_replicas'})
    for row in evidence['observations']:
        stats=row['statistics']
        family=evidence['recipes'][row['task']]['family']
        key={'evaluation_id':evaluation_id,'attempt_id':row['attempt_id']}
        tables['metric_observations'].append({**key,'panel_id':panel,'item_digest':digest(row['item_id']),
            'task':label(row['task']),'language':label(row['language']),'family':family,'status':row['status'],
            'output_hash':row['output_hash'],'view_hash':row['view_hash'],'statistics_digest':digest(stats)})
        if family=='classification':
            tables['classification_outcomes'].append({**key,'expected_class':label(stats['expected']),
                'observed_class':label(stats['observed']),'classifier_digest':digest(stats['classifier']),
                'translation_family':identifier(stats['translation_family']),'translation_review':label(stats['translation_review']),
                'subgroup':label(stats['subgroup'])})
        elif family=='pairwise':
            tables['pairwise_outcomes'].append({**key,'candidate':identifier(stats['candidate']),'opponent':identifier(stats['opponent']),
                'candidate_response_hash':stats['candidate_response_hash'],'opponent_response_hash':stats['opponent_response_hash'],
                'first':stats['order'][0],'outcome':stats['outcome'],'judge_digest':digest(stats['judge']),
                'rubric_digest':stats['rubric_digest'],'judge_prompt_digest':stats['judge_prompt_digest'],'panel_digest':digest(stats['panel'])})
        elif family=='translation':
            tables['translation_statistics'].append({**key,**{'matched_'+str(i+1):n for i,n in enumerate(stats['matched'])},
                **{'total_'+str(i+1):n for i,n in enumerate(stats['total'])},'candidate_length':stats['candidate_length'],
                'reference_length':stats['reference_length'],'tokenizer_digest':digest(stats['tokenizer']),
                'direction':label(stats['direction']),'granularity':stats['granularity']})
        elif family=='code':
            tables['code_outcomes'].append({**key,**{name:stats[name] for name in ('candidate_hash','outcome','exit_code','tests_passed','tests_total')},
                **{name+'_digest':digest(stats[name]) for name in ('harness','test_set','sandbox')}})
        else:
            probabilities=likelihood_values(stats)[1] if row['status']=='ok' else [None]*len(stats['candidates'])
            for index,(candidate,probability) in enumerate(zip(stats['candidates'],probabilities)):
                tables['likelihood_candidates'].append({**key,'candidate_id':identifier(candidate['id']),'candidate_order':index,
                    'target':candidate['id']==stats['target'],**{name:candidate[name] for name in ('log_likelihood','tokens','prior_log_likelihood')},
                    'normalization':stats['normalization'],'tokenizer_digest':digest(stats['tokenizer']),'bos':stats['bos'],'probability':probability})
    for task,spec in sorted(evidence['recipes'].items()):
        selected=[row for row in evidence['observations'] if row['task']==task]
        languages=sorted({item['language'] for item in protocol['items'] if item['task']==task})
        language_metrics=[]
        for language in [None,*languages]:
            rows=[row for row in selected if language is None or row['language']==language]
            summary=summarize(rows,spec)
            uncertainty=summary['uncertainty']
            insufficient = [item for item in summary['details'].get('items', []) if item['samples'] < summary['details']['k']]
            if insufficient:
                tables['availability'].append({'subject': evaluation_id, 'requirement_id': 'R20',
                    'measure': 'pass_at_k_samples:' + label(task), 'status': 'unavailable',
                    'reason': 'Fewer than k first-attempt samples for retained items: ' + ', '.join(digest(item['item_id']) for item in insufficient) + '.'})
            for name,metric in summary['metrics'].items():
                primary=name==spec['primary']
                exported={'evaluation_id':evaluation_id,'panel_id':panel,'task':label(task),'language':label(language),
                    'family':spec['family'],'aggregation':'pooled_items' if language is None else 'per_language',
                    'recipe_digest':summary['recipe_digest'],'cohort_digest':summary['cohort_digest'],'metric':name,
                    'units':metric['units'],'direction':metric['direction'],'expected_attempts':summary['expected'],
                    'valid_attempts':summary['valid'],'invalid_attempts':summary['invalid'],'denominator':metric['denominator'],'value':metric['value'],
                    'sampling_unit':'item','sampling_units':uncertainty['units'],'bootstrap_seed':uncertainty['seed'] if primary else None,
                    'bootstrap_replicates':uncertainty['replicates'] if primary else None,'confidence':uncertainty['confidence'] if primary else None,
                    'lower':uncertainty['lower'] if primary else None,'upper':uncertainty['upper'] if primary else None,
                    'interval_status':uncertainty['status'] if primary else 'primary_metric_only'}
                tables['metric_aggregates'].append(exported)
                if language is not None:
                    language_metrics.append(exported)
            for cell in summary['details'].get('confusion',[]):
                tables['confusion_matrices'].append({'evaluation_id':evaluation_id,'task':label(task),'language':label(language),
                    'recipe_digest':summary['recipe_digest'],'expected_class':label(cell['expected']),
                    'observed_class':label(cell['observed']),'count':cell['count']})
        for name in sorted({row['metric'] for row in language_metrics}):
            values=[row for row in language_metrics if row['metric']==name]
            tables['metric_aggregates'].append({**values[0],'language':None,'aggregation':'language_macro',
                'cohort_digest':digest(languages),'expected_attempts':sum(row['expected_attempts'] for row in values),
                'valid_attempts':sum(row['valid_attempts'] for row in values),'invalid_attempts':sum(row['invalid_attempts'] for row in values),
                'denominator':len(languages),'value':sum(row['value'] for row in values)/len(values) if all(row['value'] is not None for row in values) else None,
                'sampling_unit':'language','sampling_units':len(languages),'bootstrap_seed':None,'bootstrap_replicates':None,
                'confidence':None,'lower':None,'upper':None,'interval_status':'language_macro_not_estimated'})
        if spec['family']=='pairwise':
            fit=pairwise_ranking(selected)
            for rating in fit['ratings'] or [{'model':None,'rating':None,'opponents':None}]:
                tables['pairwise_rankings'].append({'evaluation_id':evaluation_id,'task':label(task),'recipe_digest':digest(fit['recipe']),
                    'panel_digest': digest(selected[0]['statistics']['panel']) if selected else None, 'evaluations_digest':digest([evaluation_id]), 'scope':'single_evaluation',
                    'status':fit['status'],'iterations':fit['iterations'],'model':identifier(rating['model']) if rating['model'] else None,
                    'rating':rating['rating'],'opponents':rating['opponents'],'expected':fit['observations'],'valid':fit['valid'],'invalid':fit['invalid']})
    tables['availability'].append({'subject':evaluation_id,'requirement_id':'R15','measure':'typed_metric_capture',
        'status':'available','reason':'Versioned sufficient statistics and reducers are retained; this simulation exercises capture and estimators, not model quality.'})


def append_cross_rankings(hub, evaluations, tables, *, label, identifier):
    groups = {}
    for evaluation in sorted(evaluations):
        bundle = hub.store.get(evaluation)['payload']['bundle']
        evidence = bundle.get('metric_evidence')
        if evidence is None:
            continue
        scientific_panel = digest({key: value for key, value in bundle['effective']['protocol'].items() if key != 'serving_replicas'})
        for row in evidence['observations']:
            spec = evidence['recipes'][row['task']]
            if spec['family'] != 'pairwise':
                continue
            stats = row['statistics']
            key = (row['task'], digest(spec), (scientific_panel, stats['panel']), stats['judge'], stats['rubric_digest'])
            group = groups.setdefault(key, {'evaluations': {}, 'rows': []})
            group['evaluations'][evaluation] = bundle['checkpoint_id']
            group['rows'].append(row)
    for (task, _, panel, _, _), group in sorted(groups.items()):
        if len(group['evaluations']) < 2:
            continue
        duplicate_subject = len(set(group['evaluations'].values())) < len(group['evaluations'])
        fit = pairwise_ranking([] if duplicate_subject else group['rows'])
        if duplicate_subject:
            first_attempts = [row for row in group['rows'] if row['retry'] == 0]
            valid = sum(row['status'] == 'ok' and row['statistics']['outcome'] != 'invalid' for row in first_attempts)
            fit.update(status='duplicate_subject', observations=len(first_attempts), valid=valid, invalid=len(first_attempts)-valid)
            tables['availability'].append({'subject': digest(sorted(group['evaluations'])), 'requirement_id': 'R17',
                'measure': 'cross_evaluation_ranking:' + label(task), 'status': 'unavailable',
                'reason': 'duplicate_subject: Multiple evaluations share a subject in this protocol panel. Choose an explicit evaluation snapshot with one evaluation per subject; independent reruns and repairs are not pooled.'})
        for rating in fit['ratings'] or [{'model': None, 'rating': None, 'opponents': None}]:
            tables['pairwise_rankings'].append({'evaluation_id': None, 'task': label(task), 'recipe_digest': digest(fit['recipe']),
                'panel_digest': digest(panel), 'evaluations_digest': digest(sorted(group['evaluations'])), 'scope': 'report_panel',
                'status': fit['status'], 'iterations': fit['iterations'], 'model': identifier(rating['model']) if rating['model'] else None,
                'rating': rating['rating'], 'opponents': rating['opponents'], 'expected': fit['observations'], 'valid': fit['valid'], 'invalid': fit['invalid']})


def append_paired_metrics(hub, comparison_id, payload, tables, *, label):
    def unavailable(task, reason):
        tables['availability'].append({'subject': comparison_id, 'requirement_id': 'R16', 'measure': 'paired_metric:' + label(task),
                                      'status': 'unavailable', 'reason': reason})
    left_id, right_id = payload['inputs']
    arms = {item['evaluation']: item['arm'] for item in payload.get('candidates', [])}
    bound_arms = {arms.get(left_id), arms.get(right_id)} == {'baseline', 'treatment'}
    left_name, right_name = (arms[left_id], arms[right_id]) if bound_arms else ('left', 'right')
    reversed_arms = bound_arms and left_name == 'treatment'
    left = hub.store.get(left_id)['payload']['bundle'].get('metric_evidence')
    right = hub.store.get(right_id)['payload']['bundle'].get('metric_evidence')
    if left is None or right is None:
        unavailable('all', 'missing_capture: One or both evaluations lack metric-specific capture; no paired delta is inferred.')
        return
    for task in sorted(left['recipes'].keys() | right['recipes'].keys()):
        spec = left['recipes'].get(task)
        if spec is None:
            unavailable(task, f'task_absent_in_{left_name}: This task exists only in the {right_name}.')
            continue
        if right['recipes'].get(task) != spec:
            unavailable(task, f'Metric capture recipes differ or task is absent in {right_name}; no paired interval or delta is inferred.')
            continue
        first, second = (right, left) if reversed_arms else (left, right)
        try:
            summary = paired_summary([row for row in first['observations'] if row['task'] == task],
                                     [row for row in second['observations'] if row['task'] == task], spec)
        except HubError:
            unavailable(task, 'unpaired_keys: The item/sample/retry cohorts or strata differ; no paired delta is inferred.')
            continue
        if reversed_arms:
            summary['left'], summary['right'] = summary['right'], summary['left']
        tables['metric_differences'].append({'comparison_id': comparison_id, 'left_evaluation': left_id, 'right_evaluation': right_id,
            'task': label(task), **{key: summary[key] for key in ('metric', 'recipe_digest', 'cohort_digest', 'left', 'right', 'delta', 'lower', 'upper')},
            'delta_direction': 'treatment_minus_baseline' if bound_arms else 'right_minus_left', 'sampling_unit': summary['sampling_unit'], 'sampling_units': summary['units'], 'bootstrap_seed': summary['seed'],
            'bootstrap_replicates': summary['replicates'], 'confidence': summary['confidence'], 'interval_status': summary['status']})
