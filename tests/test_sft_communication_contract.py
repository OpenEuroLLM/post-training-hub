"""Actual shared receipt schemas cross the reconstructed native collector.

The scheduler commands and rank observations are synthetic CPU fixtures. Raw
adapter scheduler labels are schema data, never real allocation evidence.
"""
from dataclasses import replace
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from prelude_hub.execution import SlurmAllocationBackend
from prelude_hub.execution_evidence import observed_slurm_allocation
from prelude_hub.identity import digest
from prelude_hub.sft_communication_source import reconstruct
from test_execution_gpu_slurm import cluster as cluster, facts, job
from test_sft_communication import communication as communication, native_pin, write


@pytest.mark.parametrize("nodes", [1, 2])
@pytest.mark.parametrize("fault", [None, "source", "identity", "rank"])
def test_original_shared_receipt_and_native_collector_contract(communication, cluster, tmp_path, monkeypatch, nodes, fault):
    c = communication
    if nodes == 1:
        (tmp_path / "scontrol.out").write_text(facts(Restarts="0"))
        backend = SlurmAllocationBackend(replace(cluster.site,
            resources={"nodes": 1, "cpus": 2, "gpus": 2, "memory_mb": 100}), "42",
            controller_environment={"PATH": cluster.controller_environment["PATH"]})
        actual = backend.run(job(backend, "print('synthetic scheduler-port fixture')", simulation=True))
        controls = {"accounting": "42.3|COMPLETED|0:0|2026-12-17T16:00:00|nodeA|1|1\n",
                    "hostnames": "nodeA\n", "configuration": "ProctrackType = proctrack/cgroup\n"}
        def control(argv, **kwargs):
            key = "accounting" if argv[0] == "sacct" else "hostnames" if argv[2] == "hostnames" else "configuration"
            return SimpleNamespace(stdout=controls[key], stderr="", returncode=0)
        monkeypatch.setattr(backend, "_control", control)
        terminal = backend.terminal_from_receipt(actual, tmp_path / "single-terminal")
    else:
        actual, terminal = c.actual, c.terminal
    observed_slurm_allocation(actual)
    prepared = json.loads((c.native / "preparation.json").read_text())
    prepared["launch"].update(nodes=nodes, gpus_per_node=2 // nodes)
    prepared["preparation_id"] = digest({k: v for k, v in prepared.items() if k != "preparation_id"})[7:]
    write(c.native / "preparation.json", prepared)
    output = tmp_path / "contract-source"
    reconstruct(c.handoff, output)
    worker = output / "probe-source/workflows/components/workers/prelude_sft_communication.py"
    diagnostic = tmp_path / "contract-diagnostic"
    process = subprocess.run([sys.executable, "-B", str(worker), "prepare", "--prepared", str(c.native),
                              "--output", str(diagnostic)], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    request = json.loads((diagnostic / "request.json").read_text())
    receipt = {"preparation_id": request["diagnostic_id"], "simulation": True,
        "exit_code": actual["exit_code"], "worker_step": actual["scheduler"]["step"], "scheduler": terminal}
    receipt_path = tmp_path / "native-execution.json"
    write(receipt_path, receipt)
    script = tmp_path / "synthetic-rank-observations.py"
    script.write_text('''from pathlib import Path
from types import SimpleNamespace
import json,sys
diagnostic=Path(sys.argv[1]);sys.path.insert(0,str(diagnostic))
import prelude_sft_communication as native
request=native.verify(diagnostic);receipt=json.loads(Path(sys.argv[2]).read_text())
participants=[]
for index,host in enumerate(receipt['scheduler']['node_names']):
    participant={'preparation_id':request['diagnostic_id'],'slurm_job_id':receipt['worker_step']['job_id'],
        'slurm_step_id':receipt['worker_step']['step_id'],'node_rank':index,'node_name':host,
        'nodes':request['launch']['nodes'],'gpus_per_node':request['launch']['gpus_per_node'],
        'master_port':request['launch']['master_port'],'step_node_list':receipt['worker_step']['node_list'],
        'restart_count':receipt['scheduler']['restart_count']}
    participants.append(participant)
for index,participant in enumerate(participants):
    node=diagnostic/'run/nodes'/str(index);(node/'work').mkdir(parents=True)
    record={'diagnostic_id':request['diagnostic_id'],'placement':participant,'participants':participants,
        'python':request['python'],'cwd':str(node/'work'),'argv':native.command(diagnostic,request,index,participants[0]['node_name']),
        'simulation':True,'runtime_environment':{'fixture':True}}
    native.publish(node/'participant.json',participant);native.publish(node/'launch.json',record)
    native.publish(node/'process.json',{**record,'exit_code':0,'termination_signal':None})
arguments=native.regular_json(Path(request['parent'])/'native-validation.json')['native_arguments']
for rank in range(2):
    index=rank//request['launch']['gpus_per_node'];participant=participants[index];rows=[]
    def emit(kind,**values):rows.append({'kind':kind,'sequence':len(rows),'rank':rank,'utc':'synthetic-port-fixture',**values})
    def observe(phase):emit('runtime-observation',phase=phase,pid=100+rank,libraries=[],unresolved_libraries=[],
        monitor={'scope':'libfabric.system_default','observation':'not_requested','requested':None,'selected':None,'activation':'not_assessed'})
    emit('rank-start',pid=100+rank,hostname=participant['node_name'],scheduler_host=participant['node_name'],
        local_rank=rank%request['launch']['gpus_per_node'],node_rank=index,cwd=str(diagnostic/'run/nodes'/str(index)/'work'),
        argv=[str(diagnostic/'prelude_sft_communication.py'),'rank','--diagnostic',str(diagnostic)],
        diagnostic_id=request['diagnostic_id'],simulation=True,shape=request['shape'],dtype=request['dtype'],claims=native.CLAIMS)
    emit('native-parser-verified',imported_functions={name:{'member':'megatron/source.py',**request['source_files']['megatron/source.py']}
        for name in ('parse_args','validate_args','core_transformer_config_from_args','set_args','_initialize_distributed',
                     'get_embedding_ranks','P2PCommunicator','vocab_size_with_padding')},
        argument_comparison=native.parser_comparison(SimpleNamespace(**arguments),arguments,None))
    emit('before-native-initialize')
    emit('native-groups',groups={'pp':[0,1],'tp':[rank],'cp':[rank],'dp':[rank]},embedding_ranks=[0],
        world_bound_device_id='None',pp_bound_device_id='None')
    observe('before-first-exchange')
    for exchange in range(2):
        for direction in ('forward','backward'):
            boundary=rank==(0 if direction=='forward' else 1)
            emit('before-native-call',exchange=exchange,call='recv_'+direction,peer=1-rank,boundary_noop=boundary)
            emit('after-native-call',exchange=exchange,call='recv_'+direction)
            if not boundary:emit('payload-check',exchange=exchange,direction=direction,exact=True,elements=224,mismatch_elements=0)
            emit('before-native-call',exchange=exchange,call='send_'+direction,peer=1-rank,boundary_noop=not boundary)
            emit('after-native-call',exchange=exchange,call='send_'+direction)
        if exchange==0:observe('after-first-exchange')
    observe('before-teardown');emit('before-teardown');emit('after-teardown',distributed_initialized=False)
    emit('rank-complete',exact_copies=True,exchanges=2,claims=native.CLAIMS)
    root=diagnostic/'run/ranks'/str(rank);root.mkdir()
    (root/'events.jsonl').write_text(''.join(json.dumps(row)+'\\n' for row in rows))
''')
    emitted = subprocess.run([sys.executable, "-B", str(script), str(diagnostic), str(receipt_path)], capture_output=True, text=True)
    assert emitted.returncode == 0, emitted.stderr
    if fault == "identity":
        receipt["worker_step"] = {**receipt["worker_step"], "job_id": "43"}
        write(receipt_path, receipt)
    elif fault == "source":
        path = diagnostic / "run/ranks/0/events.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["imported_functions"]["parse_args"]["sha256"] = "0" * 64
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    elif fault == "rank":
        (diagnostic / "run/ranks/1").rename(diagnostic / "retained-rank-1")
    before = receipt_path.read_bytes()
    collected = tmp_path / "native-collected"
    process = subprocess.run([sys.executable, "-B", str(diagnostic / "prelude_sft_communication.py"), "collect",
        "--diagnostic", str(diagnostic), "--execution-receipt", str(receipt_path), "--output", str(collected)], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    report = json.loads((collected / "report.json").read_text())
    assert report["status"] == ("incomplete" if fault == "identity" else "failed" if fault else "passed"), report
    if fault is None:
        assert receipt["worker_step"] == actual["scheduler"]["step"]
        assert len(report["nodes"]) == nodes and len(report["ranks"]) == 2
        assert sum(row["payload_checks"] for row in report["ranks"]) == 4
        assert sum(edge["cross_host"] for edge in report["edges"]) == nodes - 1
    assert report["execution_receipt"] == native_pin(receipt_path) and receipt_path.read_bytes() == before
    assert report["simulation"] is True and not any(report["claims"].values())
