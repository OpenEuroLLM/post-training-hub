"""Requested, allocated and consumed hardware units never substitute for each other."""
from copy import deepcopy
from datetime import datetime
import math
import re

from .errors import HubError
from .identity import digest


CAPACITY_UNITS = {'logical_cpu','accelerator_device','compute_die','MiB'}
USAGE_UNITS = {'process_wall_seconds','cpu_seconds','device_hours','die_hours','billing_unit_hours','MiB'}


def _need(condition,message):
    if not condition:
        raise HubError('ALLOCATION_EVIDENCE',message,'execution.allocation',
                       'Retain scheduler observations with explicit units; unknown allocation is not the requested capacity.')


def _time(value):
    try:
        result=datetime.fromisoformat(value)
    except (TypeError,ValueError) as exc:
        raise HubError('ALLOCATION_EVIDENCE','Allocation timestamps must be timezone-aware ISO dates.') from exc
    _need(result.tzinfo is not None,'Allocation timestamps must include their timezone.')
    return result


def observed_allocation(execution):
    """A local process has observed duration but no reserved CPU/GPU allocation."""
    duration=(_time(execution['finished_at'])-_time(execution['started_at'])).total_seconds()
    _need(duration>=0,'Execution finish precedes its start.')
    requested=[{'unit':unit,'quantity':execution['resources'][key]*execution['resources'].get('nodes',1),'hardware_model':None}
               for key,unit in (('cpus','logical_cpu'),('gpus','accelerator_device'),('memory_mb','MiB'))]
    return {'schema_version':1,'basis':'observed_cpu_process','simulation':execution['simulation'],
            'job_id':execution['job_id'],'site_id':execution['site_id'],'status':execution['state'],
            'timestamps':{'submitted':None,'allocated':None,'started':execution['started_at'],'finished':execution['finished_at']},
            'requested':requested,'allocated':None,
            'consumed':[{'unit':'process_wall_seconds','quantity':duration,'hardware_model':None}],
            'retry_of':None,'attempt_ordinal':None,
            'qualification':'Observed CPU process wall time; hardware reservation, device model and billing remain unknown.'}


def synthetic_allocation(execution, *, requested, allocated, consumed, retry_of=None, attempt_ordinal=1):
    """Explicit fake scheduler facts for CPU integration, never measured GPU use."""
    result={**observed_allocation(execution),'basis':'synthetic_scheduler','simulation':True,
            'timestamps':{key:execution['finished_at'] if key=='finished' else execution['started_at']
                          for key in ('submitted','allocated','started','finished')},
            'requested':deepcopy(requested),'allocated':deepcopy(allocated),'consumed':deepcopy(consumed),
            'retry_of':retry_of,'attempt_ordinal':attempt_ordinal,
            'qualification':'Synthetic scheduler fixture; no GPUs were reserved or used and no real hardware cost was measured.'}
    validate_allocation(result,execution)
    return result


def observed_slurm_allocation(execution):
    """Observed Slurm reservations stay separate from scientific simulation.

    The parent allocation is retained in the execution's scheduler observation;
    this record attributes only the CPU/GPU assignment verified for this step.
    Memory enforcement is requested but its per-step assignment is not measured.
    """
    scheduler=execution.get('scheduler')
    _need(isinstance(scheduler,dict) and set(scheduler)=={'name','simulation','allocation_id','allocation','step','step_error','cancellation'}
          and scheduler['name']=='slurm' and scheduler['simulation'] is False
          and isinstance(scheduler['allocation_id'],str) and re.fullmatch(r'[1-9][0-9]*',scheduler['allocation_id']) is not None
          and execution.get('backend')=='slurm-allocation' and execution.get('resource_enforcement')=='slurm_job_step',
          'Real Slurm observations require an explicit allocation binding and scheduler identity.')
    allocation=scheduler['allocation']
    _need(isinstance(allocation,dict) and set(allocation)==({'job_id','user_id','state','node_count','node_list','resources','partition','account','qos','observed_at','observation_sha256'} | ({'nodes'} if type(allocation.get('node_count')) is int and allocation['node_count']>1 else set()) | ({'restart_count'} if 'restart_count' in allocation else set()))
          and allocation['job_id']==scheduler['allocation_id'] and type(allocation['user_id']) is int and allocation['user_id']>=0
          and allocation['state']=='RUNNING' and type(allocation['node_count']) is int and allocation['node_count']>=execution['resources'].get('nodes',1)
          and isinstance(allocation['node_list'],str) and bool(allocation['node_list'])
          and all(allocation[key] is None or isinstance(allocation[key],str) and bool(allocation[key]) for key in ('partition','account','qos')),
          'Retain the observed owner, running state, node count and placement of the parent allocation.')
    _need('restart_count' not in allocation or type(allocation['restart_count']) is int and allocation['restart_count']>=0,
          'Observed restart count must be a nonnegative integer.')
    hosts=allocation.get('nodes',[allocation['node_list']])
    _need(isinstance(hosts,list) and len(hosts)==allocation['node_count'] and all(isinstance(host,str) and re.fullmatch(r'[A-Za-z0-9_.-]+',host) for host in hosts) and len(set(hosts))==len(hosts),
          'Retain each distinct allocated hostname.')
    capacity=allocation['resources']
    _need(isinstance(capacity,dict) and set(capacity)=={'cpus','gpus','memory_mb'}
          and all(type(capacity[key]) is int and capacity[key]>=execution['resources'][key]*execution['resources'].get('nodes',1) for key in capacity),
          'Observed parent capacity must cover the explicit step request.')
    _need(_time(allocation['observed_at'])<=_time(execution['started_at']),
          'Allocation validation must occur before the worker starts.')
    _need(isinstance(allocation['observation_sha256'],str) and re.fullmatch(r'sha256:[0-9a-f]{64}',allocation['observation_sha256']) is not None,
          'Retain the digest of the scheduler allocation observation.')
    step=scheduler['step']
    if step is None:
        _need(isinstance(scheduler['step_error'],str) and bool(scheduler['step_error']) and execution['state']!='completed',
              'Missing scheduler step evidence cannot qualify successful execution.')
        allocated=None
    elif execution['resources'].get('nodes',1)>1:
        allocated=_multi_node_step(step,allocation,execution['resources'],scheduler['step_error'])
    else:
        _need(isinstance(step,dict) and set(step)=={'job_id','step_id','node_list','cpus','gpu_ids','observation_sha256'}
              and step['job_id']==allocation['job_id'] and isinstance(step['step_id'],str) and re.fullmatch(r'[0-9]+',step['step_id']) is not None
              and step['node_list'] in hosts and type(step['cpus']) is int and step['cpus']==execution['resources']['cpus']
              and isinstance(step['gpu_ids'],list) and all(isinstance(gpu,str) and re.fullmatch(r'[A-Za-z0-9_.:-]+',gpu) is not None for gpu in step['gpu_ids'])
              and len(set(step['gpu_ids']))==len(step['gpu_ids'])==execution['resources']['gpus'] and scheduler['step_error'] is None
              and isinstance(step['observation_sha256'],str) and re.fullmatch(r'sha256:[0-9a-f]{64}',step['observation_sha256']) is not None,
              'Step evidence must identify the same allocation, node and requested CPU/GPU assignment.')
        allocated=[{'unit':'logical_cpu','quantity':step['cpus'],'hardware_model':None},
                   {'unit':'accelerator_device','quantity':len(step['gpu_ids']),'hardware_model':None}]
    cancellation=scheduler['cancellation']
    if cancellation is not None:
        _need(isinstance(cancellation,dict) and {'method','target','error'}<=set(cancellation)
              and not set(cancellation)-{'method','target','error','controller_forced_kill'}
              and cancellation.get('controller_forced_kill',True) is True
              and (cancellation['error'] is None or isinstance(cancellation['error'],str) and bool(cancellation['error']))
              and (cancellation['method']=='srun_interrupt' and cancellation['target'] is None
                   or cancellation['method']=='scancel_step' and step is not None
                   and cancellation['target']==f"{allocation['job_id']}.{step['step_id']}"),
              'Cancellation must target only this backend\'s srun or its observed step, never an allocation.')
    return {**observed_allocation(execution),'basis':'observed_slurm_step','simulation':False,'allocated':allocated,
            'qualification':'Observed parent allocation and worker step CPU/GPU assignment; consumed time is controller process wall time. '
                            'Per-step memory allocation, device model, GPU utilization and billing remain unknown. '
                            'Scientific simulation and source ancestry are recorded separately on the execution and artifact receipts.'}


def validate_terminal_step(value):
    """Validate a portable Slurm step-drain certificate; this does not authenticate its producer."""
    fields={'schema_version','job_id','step_id','restart_count','state','exit_code','ended_at','node_names','observation_sha256','proctrack'}
    _need(isinstance(value,dict) and set(value)==fields and type(value['schema_version']) is int and value['schema_version']==1,
          'Retain a complete versioned terminal-step observation.')
    _need(isinstance(value['job_id'],str) and re.fullmatch(r'[1-9][0-9]*',value['job_id']) is not None
          and isinstance(value['step_id'],str) and re.fullmatch(r'[0-9]+',value['step_id']) is not None
          and type(value['restart_count']) is int and value['restart_count']>=0,
          'Terminal identity requires numeric job, step and restart identities.')
    _need(value['state'] in ('COMPLETED','CANCELLED','FAILED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'),
          'A running, pending or unknown scheduler step is not terminal.')
    code=value['exit_code']
    _need(isinstance(code,dict) and set(code)=={'status','signal'} and all(type(code[key]) is int and code[key]>=0 for key in code)
          and (value['state']!='COMPLETED' or code=={'status':0,'signal':0}),
          'Retain separate scheduler exit status and signal; completed steps require both zero.')
    _time(value['ended_at'])
    hosts=value['node_names']
    _need(isinstance(hosts,list) and bool(hosts) and all(isinstance(host,str) and re.fullmatch(r'[A-Za-z0-9_.-]+',host) for host in hosts)
          and len(set(hosts))==len(hosts), 'Terminal evidence requires distinct observed hostnames.')
    _need(isinstance(value['observation_sha256'],str) and re.fullmatch(r'sha256:[0-9a-f]{64}',value['observation_sha256']) is not None
          and value['proctrack']=='proctrack/cgroup',
          'Retain raw scheduler observation identity and the qualified process-tracking mechanism.')
    return value


def _multi_node_step(step,allocation,resources,error):
    _need(isinstance(step,dict) and set(step)=={'job_id','step_id','node_list','node_count','nodes','restart_count','observation_sha256'}
          and step['job_id']==allocation['job_id'] and isinstance(step['step_id'],str) and re.fullmatch(r'[0-9]+',step['step_id']) is not None
          and type(step['node_count']) is int and step['node_count']==resources['nodes']
          and type(step['restart_count']) is int and step['restart_count']==allocation.get('restart_count',0)
          and isinstance(step['nodes'],list) and len(step['nodes'])==step['node_count'] and error is None,
          'Multi-node evidence requires every requested worker in one scheduler step.')
    records=step['nodes']
    for index,record in enumerate(records):
        _need(isinstance(record,dict) and set(record)=={'node_id','node_name','cpus','gpu_ids','observation_sha256'}
              and type(record['node_id']) is int and record['node_id']==index and record['node_name'] in allocation['nodes']
              and type(record['cpus']) is int and record['cpus']==resources['cpus']
              and isinstance(record['gpu_ids'],list) and all(isinstance(gpu,str) and re.fullmatch(r'[A-Za-z0-9_.:-]+',gpu) is not None for gpu in record['gpu_ids'])
              and len(set(record['gpu_ids']))==len(record['gpu_ids'])==resources['gpus']
              and isinstance(record['observation_sha256'],str) and re.fullmatch(r'sha256:[0-9a-f]{64}',record['observation_sha256']) is not None,
              'Each node must retain its own distinct identity and requested CPU/GPU assignment.')
    _need(len({record['node_name'] for record in records})==len(records)
          and step['node_list']==','.join(record['node_name'] for record in records)
          and step['observation_sha256']==digest([record['observation_sha256'] for record in records]),
          'Multi-node evidence must bind distinct hosts and every observation digest.')
    return [{'unit':'logical_cpu','quantity':sum(record['cpus'] for record in records),'hardware_model':None},
            {'unit':'accelerator_device','quantity':sum(len(record['gpu_ids']) for record in records),'hardware_model':None}]


def validate_allocation(value,execution):
    fields={'schema_version','basis','simulation','job_id','site_id','status','timestamps','requested','allocated','consumed','retry_of','attempt_ordinal','qualification'}
    _need(isinstance(value,dict) and set(value)==fields and type(value['schema_version']) is int and value['schema_version']==1,
          'Unsupported or incomplete allocation contract.')
    _need(value['basis'] in ('observed_cpu_process','synthetic_scheduler','observed_slurm_step')
          and value['simulation'] is (False if value['basis']=='observed_slurm_step' else execution['simulation'])
          and all(value[key]==execution[key] for key in ('job_id','site_id')) and value['status']==execution['state']
          and isinstance(value['qualification'],str) and bool(value['qualification']),
          'Allocation facts must bind the actual job/site/status and retain their measurement basis.')
    _need(value['retry_of'] is None or isinstance(value['retry_of'],str) and bool(value['retry_of']) and value['retry_of']!=value['job_id'],
          'A retry must identify a distinct previous attempt or remain explicitly unknown.')
    _need(value['attempt_ordinal'] is None or type(value['attempt_ordinal']) is int and value['attempt_ordinal']>=1,
          'Attempt ordinal must be a positive integer or unknown.')
    times=value['timestamps']
    _need(isinstance(times,dict) and set(times)=={'submitted','allocated','started','finished'}
          and times['started'] is not None and times['finished'] is not None
          and all(times[key]==execution[key+'_at'] for key in ('started','finished')),
          'Keep submitted/allocation/start/end instants separate and bind observed process times.')
    known=[_time(times[key]) for key in ('submitted','allocated','started','finished') if times[key] is not None]
    _need(known==sorted(known),'Scheduler allocation timestamps are out of order.')
    for phase in ('requested','allocated','consumed'):
        units=value[phase]
        if units is None and phase=='allocated':
            continue
        _need(isinstance(units,list),'Resource observations must be typed unit lists; only allocation may be unknown.')
        seen=set()
        for unit in units:
            allowed=USAGE_UNITS if phase=='consumed' else CAPACITY_UNITS
            _need(isinstance(unit,dict) and set(unit)=={'unit','quantity','hardware_model'}
                  and isinstance(unit['unit'],str) and unit['unit'] in allowed
                  and type(unit['quantity']) in (int,float) and math.isfinite(unit['quantity']) and unit['quantity']>=0
                  and (unit['hardware_model'] is None or isinstance(unit['hardware_model'],str) and bool(unit['hardware_model'])),
                  'Use finite nonnegative resource quantities with explicit capacity/usage units and hardware identities.')
            identity=unit['unit'],unit['hardware_model']
            _need(identity not in seen,'Duplicate resource units would double count an allocation.')
            seen.add(identity)
    if value['basis']=='observed_cpu_process':
        _need(value==observed_allocation(execution),'Local process observations cannot claim inferred hardware allocations or measured GPU costs.')
    elif value['basis']=='observed_slurm_step':
        _need(value==observed_slurm_allocation(execution),'Slurm reservations must match retained scheduler and worker observations.')
    else:
        _need(value['simulation'] is True,'Synthetic scheduler observations must remain visibly simulated.')
    return {'allocation_digest':digest(value),'basis':value['basis'],'simulation':value['simulation']}
