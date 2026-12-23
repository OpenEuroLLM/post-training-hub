"""Evaluate an existing model or checkpoint without inventing a training ablation."""
from copy import deepcopy
from dataclasses import asdict
from uuid import uuid4

from .adapters import describe_adapters
from .errors import HubError
from .evaluation import validate_bundle
from .execution import Site
from .identity import digest


NO_TRAINING_DATA = 'reference:no-training-data@1'


def _need(condition, message, location='observation'):
    if not condition:
        raise HubError('OBSERVATION_EVIDENCE', message, location,
                       'Use retained evaluation requests, producer receipts and exact model/suite inputs.')


def _subject(hub, reference):
    reference = hub.resolve(reference)
    manifest = hub.store.get(reference)
    value = manifest['payload']
    if manifest['kind'] == 'model':
        binding = {'base_model':reference, **{key:value[key] for key in ('tokenizer','template')}}
        complete = True
        identity = digest({'model':reference,'pretrained_fixture':value.get('checkpoint_fixture','reference-cpu-weights@1')})
    elif manifest['kind'] == 'checkpoint':
        from .merging import checkpoint_complete
        if 'checkpoint' in value:
            native = value['checkpoint']
            lock = hub.store.get(hub.resolve(native['lock_id'],'lock'))['payload']
            binding = {key:lock[key] for key in ('base_model','tokenizer','template')}
            identity = native['checkpoint_id']
            if native.get('simulation') is False:
                from .gpu_adapters import retained_checkpoint
                retained_checkpoint(hub.store, reference)
                steps = native['full_state']['optimizer']['steps']
                planned = lock['steps']
                _need(type(steps) is int and 0 <= steps <= planned
                      and value.get('planned_steps') == planned and value.get('consumption') == native['consumption']
                      and value.get('total_consumption', {}).get('committed_steps') == steps
                      and native['runtime']['runtime_id'] == lock.get('gpu_runtime'),
                      'Native checkpoint progress or model runtime differs from its frozen target.',reference)
                complete = steps == planned
                _need(type(value.get('complete')) is bool and value['complete'] is complete,
                      'Native checkpoint completeness differs from its retained optimizer progress.',reference)
                hub._checkpoint_admission(reference)
            else:
                complete = checkpoint_complete(hub, reference)
        elif 'model_state' in value:
            from .merging import validate_merge
            receipt = validate_merge(hub, value)
            binding = value['model_binding']
            identity = receipt['state_id']
            complete = checkpoint_complete(hub, reference)
        else:
            raise HubError('EVALUATION_STATE_UNAVAILABLE', 'This checkpoint records ancestry without model state.',reference,
                           'Evaluate a trained checkpoint, registered pretrained model, or weighted merge with a model-state receipt.')
        _need(value.get('model_signature') == digest(binding), 'Checkpoint model binding differs from its retained family identity.',reference)
    else:
        raise HubError('ARTIFACT_KIND','Evaluate a checkpoint or registered pretrained model.',reference)
    _need(value.get('simulation') is True,'The reference retains explicit diagnostic subject provenance.',reference)
    return reference, manifest['kind'], binding, identity, complete


def _site_config(site):
    value = asdict(site)
    value.update(schema_version=1,work_root=str(site.work_root),storage_root=str(site.storage_root),modules=list(site.modules),
                      container_options=list(site.container_options), container_binds=list(site.container_binds),
                      container_overlays=list(site.container_overlays))
    return value


def evaluate(hub, reference, suite, *, site=None):
    from .service import _validate_adapter_execution, implementation_identity
    subject, kind, binding, identity, complete = _subject(hub,reference)
    suite = hub.resolve(suite,'suite')
    protocol = hub.store.get(suite)['payload']['protocol']
    _need(all(protocol[key] == binding[key] for key in ('tokenizer','template')),
          'Evaluation suite tokenizer/template differs from the subject model.',suite)
    adapter = describe_adapters(hub.trainer,hub.evaluator)['evaluation']
    simulation = adapter['simulation']
    checkpoint = {'checkpoint_id':identity,'simulation':True}
    evaluation_options = {}
    if not simulation:
        from .gpu_adapters import retained_checkpoint
        retained = hub.store.get(subject)['payload']
        if kind != 'checkpoint' or 'checkpoint' not in retained or retained['checkpoint'].get('simulation') is not False:
            raise HubError('EVALUATION_STATE_UNAVAILABLE', 'Real evaluation requires a retained native GPU checkpoint.',subject,
                           'Evaluate a trained native checkpoint; direct evaluation of registered root weights and CPU merged state is not implemented.')
        checkpoint = retained['checkpoint']
        evaluation_options['checkpoint_directory'] = retained_checkpoint(hub.store, subject)
    directory = site.work_root if site else hub.store.root/'work'
    site = site or Site('reference-local',directory,hub.store.root)
    execution_options = {'site':deepcopy(site)}
    if site.scheduler == 'slurm':
        from .execution import SlurmAllocationBackend
        if hub.allocation_id is None:
            raise HubError('SLURM_ALLOCATION', 'Supply --allocation JOB_ID for your running single-node allocation.')
        execution_options = {'backend':SlurmAllocationBackend(site,hub.allocation_id)}
    elif hub.allocation_id is not None:
        raise HubError('SLURM_ALLOCATION', 'An allocation ID requires an explicit Slurm site.')
    spec = {'schema_version':2,'mode':'observational','subject':subject,'subject_kind':kind,'subject_complete':complete,
            'model_binding':binding,'checkpoint_identity':identity,'suite':suite,'protocol':protocol,
            'adapter':adapter,**implementation_identity(),'simulation':True,'inputs':[subject,suite]}
    spec_id = hub.store.put('evaluation_spec',spec)
    request = {'schema_version':1,'request_id':uuid4().hex,'evaluation_spec':spec_id,
               'site':site.identity(),'site_config':_site_config(site),'simulation':True,'inputs':[spec_id]}
    request_id = hub.store.put('evaluation_request',request)
    try:
        lock = {'lock_id':spec_id,'eval_protocol':protocol,'data_build':NO_TRAINING_DATA}
        bundle = hub.evaluator.run(deepcopy(lock),deepcopy(checkpoint),directory,**execution_options,**evaluation_options)
        validate_bundle(bundle)
        _need(bundle['lock_id'] == spec_id and bundle['checkpoint_id'] == identity and bundle['data_build'] == NO_TRAINING_DATA
              and bundle['simulation'] is simulation and bundle['effective']['protocol'] == protocol,
              'Evaluation producer returned different frozen subject or protocol evidence.',spec_id)
        _validate_adapter_execution(bundle,site,[spec_id,identity],simulation=simulation)
        payload = {'schema_version':2,'mode':'observational','subject':subject,'subject_complete':complete,
                   'checkpoint':subject if kind=='checkpoint' else None,'model':binding['base_model'],'suite':suite,
                   'evaluation_spec':spec_id,'bundle':bundle,'simulation':True,'inputs':[subject,suite,spec_id]}
        files = None
        if not simulation:
            from .gpu_adapters import evaluation_files
            files = evaluation_files(bundle)
        evaluation_id = hub.store.put('evaluation',payload,files=files)
        run_id = hub.store.put('evaluation_run',{'schema_version':1,'state':'succeeded','request':request_id,
            'evaluation_spec':spec_id,'evaluation':evaluation_id,'simulation':True,'inputs':[request_id,spec_id,evaluation_id]})
    except Exception as exc:
        failure = exc if isinstance(exc,HubError) else HubError('EVALUATION_ADAPTER_FAILURE',f'{type(exc).__name__}: {exc}',request_id,
                    'Inspect the preserved evaluation request and worker logs; a new evaluate invocation creates a separate attempt.')
        hub.store.put('evaluation_run',{'schema_version':1,'state':'failed','request':request_id,'evaluation_spec':spec_id,
            'error':failure.as_dict(),'simulation':True,'inputs':[request_id,spec_id]})
        raise failure from exc
    return {'evaluation':evaluation_id,'evaluation_run':run_id,'evaluation_spec':spec_id,
            'subject':subject,'subject_complete':complete,'state':'succeeded','mode':'observational','simulation':True,
            'claim':'Independent diagnostic observation; not a controlled treatment comparison.'}


def validate_observation(hub, reference):
    """Verify a root observation against its immutable request and execution."""
    from .service import _validate_adapter_execution
    reference = hub.resolve(reference,'evaluation')
    item = hub.store.get(reference)
    payload = item['payload']
    required={'schema_version','mode','subject','checkpoint','model','suite','evaluation_spec','bundle','simulation','inputs'}
    if payload.get('schema_version') == 2:
        required.add('subject_complete')
    _need(set(payload)==required and type(payload['schema_version']) is int and payload['schema_version'] in (1,2) and payload['mode']=='observational'
          and payload['simulation'] is True,'Unsupported observation wrapper.',reference)
    subject,kind,binding,identity,complete = _subject(hub,payload['subject'])
    spec_item=hub.store.get(hub.resolve(payload['evaluation_spec']))
    spec=spec_item['payload']
    protocol=hub.store.get(hub.resolve(payload['suite'],'suite'))['payload']['protocol']
    expected={'schema_version':payload['schema_version'],'mode':'observational','subject':subject,'subject_kind':kind,'model_binding':binding,
              'checkpoint_identity':identity,'suite':payload['suite'],'protocol':protocol,'adapter':spec.get('adapter'),
              'code_digest':spec.get('code_digest'),'dependency_digest':spec.get('dependency_digest'),
              'simulation':True,'inputs':[subject,payload['suite']]}
    if payload['schema_version'] == 2:
        expected['subject_complete'] = complete
        _need(type(payload['subject_complete']) is bool and payload['subject_complete'] is complete, 'Observation subject completeness differs from retained state.',reference)
    _need(spec_item['kind']=='evaluation_spec' and spec==expected
          and isinstance(spec['adapter'],dict) and spec['adapter'].get('contract')=='prelude.evaluation@1'
          and type(spec['adapter'].get('simulation')) is bool
          and all(isinstance(spec[key],str) and spec[key].startswith('sha256:') for key in ('code_digest','dependency_digest')),
          'Evaluation specification differs from the retained model/suite inputs.',reference)
    bundle=payload['bundle']
    simulation=spec['adapter']['simulation']
    validate_bundle(bundle)
    _need(payload['checkpoint']==(subject if kind=='checkpoint' else None) and payload['model']==binding['base_model']
          and payload['inputs']==[subject,payload['suite'],payload['evaluation_spec']]
          and bundle['lock_id']==payload['evaluation_spec'] and bundle['checkpoint_id']==identity
          and bundle['data_build']==NO_TRAINING_DATA and bundle['simulation'] is simulation
          and bundle['effective']['protocol']==protocol and bundle['parent_bundle_id'] is None,
          'Observation bundle does not match its root specification.',reference)
    if not simulation:
        from .gpu_adapters import validate_evaluation_files
        retained=hub.store.get(subject)['payload']
        _need(kind=='checkpoint' and 'checkpoint' in retained and retained['checkpoint'].get('simulation') is False,
              'Real observation requires retained native checkpoint state.',reference)
        validate_evaluation_files(hub.store,reference,retained['checkpoint'])
    matches=[]
    for run in hub.store.list('evaluation_run'):
        value=run['payload']
        if value.get('state')!='succeeded' or value.get('evaluation')!=reference:
            continue
        expected_run={'schema_version':1,'state':'succeeded','request':value.get('request'),'evaluation_spec':payload['evaluation_spec'],
                      'evaluation':reference,'simulation':True,'inputs':[value.get('request'),payload['evaluation_spec'],reference]}
        _need(value==expected_run,'Evaluation run differs from its retained inputs.',run['id'])
        request_item=hub.store.get(value['request'])
        request=request_item['payload']
        _need(request_item['kind']=='evaluation_request' and set(request)=={'schema_version','request_id','evaluation_spec','site','site_config','simulation','inputs'}
              and request['schema_version']==1 and isinstance(request['request_id'],str) and bool(request['request_id'])
              and request['simulation'] is True and request['evaluation_spec']==payload['evaluation_spec']
              and request['inputs']==[payload['evaluation_spec']], 'Evaluation request binding is inconsistent.',run['id'])
        site=Site.from_dict(request['site_config'])
        _need(site.identity()==request['site'],'Evaluation site identity is inconsistent.',run['id'])
        _validate_adapter_execution(bundle,site,[payload['evaluation_spec'],identity],simulation=simulation)
        matches.append(run['id'])
    _need(bool(matches),'Observation needs its retained successful evaluation-run receipt.',reference)
    return matches
