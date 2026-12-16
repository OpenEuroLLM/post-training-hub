"""Requested, allocated and consumed hardware units never substitute for each other."""
from copy import deepcopy
from datetime import datetime
import math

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
    requested=[{'unit':unit,'quantity':execution['resources'][key],'hardware_model':None}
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


def validate_allocation(value,execution):
    fields={'schema_version','basis','simulation','job_id','site_id','status','timestamps','requested','allocated','consumed','retry_of','attempt_ordinal','qualification'}
    _need(isinstance(value,dict) and set(value)==fields and type(value['schema_version']) is int and value['schema_version']==1,
          'Unsupported or incomplete allocation contract.')
    _need(value['basis'] in ('observed_cpu_process','synthetic_scheduler') and value['simulation'] is execution['simulation']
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
    else:
        _need(value['simulation'] is True,'Synthetic scheduler observations must remain visibly simulated.')
    return {'allocation_digest':digest(value),'basis':value['basis'],'simulation':value['simulation']}
