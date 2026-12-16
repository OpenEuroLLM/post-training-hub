from copy import deepcopy
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec, LocalBackend
from prelude_hub.execution_evidence import observed_allocation, synthetic_allocation, validate_allocation
from prelude_hub.reporting import COLUMNS, _execution_row


def receipt():
    return {'schema_version':2,'simulation':True,'job_id':'job-a','site_id':'site-a','state':'completed',
            'started_at':'2026-12-16T10:00:00+00:00','finished_at':'2026-12-16T10:00:02+00:00',
            'resources':{'cpus':2,'gpus':0,'memory_mb':128},'backend':'local','exit_code':0,
            'resource_enforcement':'request_only'}


def units(unit,quantity,model=None):
    return {'unit':unit,'quantity':quantity,'hardware_model':model}


def synthetic(execution=None, **changes):
    return synthetic_allocation(execution or receipt(),requested=[units('accelerator_device',2,'fake-GPU')],
        allocated=[units('accelerator_device',2,'fake-GPU'),units('compute_die',4,'fake-die')],
        consumed=[units('device_hours',2,'fake-GPU'),units('die_hours',4,'fake-die'),units('billing_unit_hours',2)],**changes)


def test_actual_success_failure_timeout_keep_observed_wall_time_and_unknown_allocation(tmp_path):
    for code,expected in [('pass','completed'),('raise SystemExit(4)','failed'),('import time;time.sleep(5)','timed_out')]:
        value=LocalBackend().run(JobSpec((sys.executable,'-c',code),tmp_path,timeout_seconds=.1))
        assert value['state']==expected and value['schema_version']==2
        allocation=value['allocation']
        assert allocation['allocated'] is None and allocation['attempt_ordinal'] is None
        assert allocation['consumed'][0]['unit']=='process_wall_seconds' and allocation['consumed'][0]['quantity']>=0
        assert validate_allocation(allocation,value)['basis']=='observed_cpu_process'


def test_fake_scheduler_capacity_usage_and_retry_are_separate():
    value=synthetic(retry_of='job-original',attempt_ordinal=2)
    assert validate_allocation(value,receipt())['simulation'] is True
    assert value['retry_of']=='job-original' and value['attempt_ordinal']==2
    assert sum(row['quantity'] for row in value['consumed'] if row['unit']=='device_hours')==2
    assert sum(row['quantity'] for row in value['consumed'] if row['unit']=='die_hours')==4
    assert observed_allocation(receipt())['consumed'][0]['quantity']==2


@pytest.mark.parametrize('change',[
    {'schema_version':True},{'basis':'inferred'},{'simulation':False},{'job_id':'other'},{'site_id':'other'},
    {'status':'failed'},{'qualification':''},{'retry_of':''},{'retry_of':'job-a'},{'retry_of':False},
    {'attempt_ordinal':True},{'attempt_ordinal':0},{'requested':None},{'allocated':{}},{'consumed':None},
    {'requested':[units('cpu_seconds',1)]},{'consumed':[units('device_hours',-1)]},
    {'consumed':[units('cpu_seconds',True)]},{'consumed':[units('cpu_seconds',float('nan'))]},
    {'consumed':[units('cpu_seconds',1,'')]},{'consumed':[units('cpu_seconds',1,False)]},
    {'consumed':[units('cpu_seconds',1),units('cpu_seconds',2)]},{'consumed':[{}]},
    {'timestamps':{}},{'timestamps':{'submitted':None,'allocated':None,'started':None,'finished':None}},
])
def test_malformed_scheduler_evidence_rejected(change):
    with pytest.raises(HubError,match='ALLOCATION_EVIDENCE'):
        validate_allocation(synthetic()|change,receipt())


@pytest.mark.parametrize('instant',['invalid',None,'2026-12-16T10:00:00'])
def test_invalid_process_timestamps(instant):
    with pytest.raises(HubError,match='ALLOCATION_EVIDENCE'):
        observed_allocation(receipt()|{'started_at':instant})


def test_unknown_contract_order_inference_and_nonsimulated_fixture_rejected():
    for value in [None,{},synthetic()|{'extra':1}]:
        with pytest.raises(HubError,match='ALLOCATION_EVIDENCE'):
            validate_allocation(value,receipt())
    with pytest.raises(HubError,match='finish precedes'):
        observed_allocation(receipt()|{'finished_at':'2026-12-16T09:00:00+00:00'})
    value=synthetic()
    value['timestamps']['submitted']='2026-12-16T11:00:00+00:00'
    with pytest.raises(HubError,match='out of order'):
        validate_allocation(value,receipt())
    value=observed_allocation(receipt())
    value['allocated']=[]
    with pytest.raises(HubError,match='cannot claim inferred'):
        validate_allocation(value,receipt())
    value=synthetic()
    value['simulation']=False
    with pytest.raises(HubError,match='visibly simulated'):
        validate_allocation(value,receipt()|{'simulation':False})


def test_report_counts_each_job_once_and_rejects_conflicting_claims():
    tables={key:[] for key in COLUMNS}
    value=receipt()
    value['allocation']=synthetic()
    _execution_row('run-a','checkpoint',value,tables)
    _execution_row('run-alias','checkpoint',value,tables)
    assert len(tables['execution_attempts'])==len(tables['allocation_timeline'])==1
    assert {row['unit'] for row in tables['allocation_units']} >= {'accelerator_device','compute_die','die_hours'}
    changed=deepcopy(value)
    changed['resources']['cpus']=4
    with pytest.raises(HubError,match='REPORT_EXECUTION_CONFLICT'):
        _execution_row('run-conflict','checkpoint',changed,tables)
    changed=deepcopy(value)
    changed['allocation']['consumed'][0]['quantity']=3
    with pytest.raises(HubError,match='REPORT_EXECUTION_CONFLICT'):
        _execution_row('run-conflict','checkpoint',changed,tables)
    tables={key:[] for key in COLUMNS}
    _execution_row('old','checkpoint',receipt(),tables)
    assert tables['availability'][0]['measure']=='scheduler_allocation'
    tables={key:[] for key in COLUMNS}
    _execution_row('local','checkpoint',receipt()|{'allocation':observed_allocation(receipt())},tables)
    assert tables['availability'][0]['measure']=='allocated_resource_units'


def test_optional_synthetic_scheduler_producer_exports_through_real_evaluation(tmp_path):
    from prelude_hub.config import load_config
    from prelude_hub.evaluation import ShimEvaluationAdapter, _seal
    from prelude_hub.reporting import build_report, generate_report, verify_report
    from prelude_hub.service import Hub, initialize
    class SchedulerFixture(ShimEvaluationAdapter):
        def run(self,*args,**kwargs):
            bundle=super().run(*args,**kwargs)
            execution=bundle['execution']
            execution['allocation']=synthetic(execution,attempt_ordinal=2,retry_of='previous-fake-job')
            return _seal(bundle)
    info=initialize(tmp_path/'workspace')
    hub=Hub(info['workspace'],evaluator=SchedulerFixture())
    spec=load_config(info['experiment'])
    result=hub.evaluate(spec['baseline']['base_model'],spec['baseline']['eval_suite'])
    report=build_report(hub,result['evaluation'])
    assert report['tables']['allocation_timeline'][0]['basis']=='synthetic_scheduler'
    assert {row['unit'] for row in report['tables']['allocation_units']} >= {'device_hours','die_hours'}
    output=tmp_path/'report'
    exported=generate_report(hub,result['evaluation'],output)
    assert verify_report(output)['report_id']==exported['report_id']
