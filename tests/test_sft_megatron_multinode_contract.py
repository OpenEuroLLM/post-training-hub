"""Join actual shared-adapter CPU observations to the reconstructed native collector."""

import json
import subprocess
import sys
from types import SimpleNamespace

from prelude_hub.execution_evidence import observed_slurm_allocation
from prelude_hub.sft_megatron import PATCH_ROOT
from test_execution_gpu_slurm import cluster as cluster, facts, job, mode
from test_execution_multinode import multi as multi


def test_compressed_slurm_hostlist_crosses_real_shared_and_native_evidence_ports(multi, monkeypatch):
    root = multi.site.work_root
    (root / "scontrol.out").write_text(facts(NumNodes="2", NodeList="node[A-B]", NumCPUs="228",
        AllocTRES="cpu=228,mem=400G,node=2,gres/gpu=16", Restarts="0"))
    mode(multi, node_environments={str(rank): {"SLURM_STEP_NODELIST": "node[A-B]"} for rank in range(2)})
    actual = multi.run(job(multi, "import os;assert os.environ['SLURM_STEP_NODELIST']=='node[A-B]'", simulation=True))
    observed_slurm_allocation(actual)
    assert actual["state"] == "completed"
    assert actual["scheduler"]["step"]["node_list"] == "nodeA,nodeB"
    controls = {"accounting": "42.3|COMPLETED|0:0|2026-12-17T16:00:00|node[A-B]|2|2\n",
                "hostnames": "nodeA\nnodeB\n", "configuration": "ProctrackType = proctrack/cgroup\n"}

    def control(argv, **kwargs):
        key = "accounting" if argv[0] == "sacct" else "hostnames" if argv[2] == "hostnames" else "configuration"
        return SimpleNamespace(stdout=controls[key], stderr="", returncode=0)

    monkeypatch.setattr(multi, "_control", control)
    terminal = multi.terminal_from_receipt(actual, root / "terminal-observation")
    assert terminal["node_names"] == ["nodeA", "nodeB"]
    receipt = {"schema_version": 1, "kind": "prelude_native_sft_process", "preparation_id": "synthetic-cross-repo",
               "simulation": True, "exit_code": actual["exit_code"], "scheduler": terminal,
               "worker_step": actual["scheduler"]["step"]}
    (root / "native-receipt.json").write_text(json.dumps(receipt))
    producer = root / "producer"
    producer.mkdir()
    # Worker additions are self-contained in the pinned reconstruction patch;
    # no local native checkout, network, model or GPU is needed for this join.
    subprocess.run(["git", "apply", "--include=workflows/components/workers/*",
                    str(PATCH_ROOT / "megatron-prelude-handoff.patch")], cwd=producer, check=True, capture_output=True)
    worker = producer / "workflows/components/workers"
    script = root / "cross-repo.py"
    script.write_text('''from pathlib import Path
import json,sys
sys.path.insert(0,sys.argv[1])
import prelude_sft_prepare as p
import prelude_sft_launch as launch
import prelude_sft_collect as collect
from torchrun_command import torchrun_command
root=Path(sys.argv[2]); prepared_root=root/'native'
(prepared_root/'run').mkdir(parents=True); (prepared_root/'megatron').mkdir()
layout={'world_size':2,'tensor_parallel':1,'pipeline_parallel':1,'context_parallel':1,
        'data_parallel':2,'micro_batch_size':1,'global_batch_size':2,'gradient_accumulation_steps':1}
prepared={'preparation_id':'synthetic-cross-repo','simulation':True,'python':sys.executable,
          'effective_layout':layout,'launch':{'nodes':2,'gpus_per_node':1,'master_port':19877}}
p.write(prepared_root/'resolved.json',{'argv':[],'effective_layout':layout})
parts=[]
for rank,host in enumerate(('nodeA','nodeB')):
    env={'SLURM_JOB_ID':'42','SLURM_STEP_ID':'3','SLURM_NODEID':str(rank),'SLURM_PROCID':str(rank),
         'SLURM_LOCALID':'0','SLURM_STEP_NUM_NODES':'2','SLURM_STEP_NUM_TASKS':'2',
         'SLURMD_NODENAME':host,'SLURM_STEP_NODELIST':'node[A-B]','SLURM_RESTART_COUNT':'0'}
    parts.append(launch.placement(prepared,env))
for rank,part in enumerate(parts):
    node=prepared_root/'run/nodes'/str(rank);node.mkdir(parents=True)
    argv=torchrun_command([str(prepared_root/'megatron/pretrain_gpt.py')],nodes=2,node_rank=rank,
                         processes=1,master_addr='nodeA',master_port=19877,bytecode=True)
    record={'preparation_id':prepared['preparation_id'],'python':sys.executable,'simulation':True,
            'placement':part,'participants':parts,'effective_layout':layout,'argv':argv,
            'slurm_job_id':'42','slurm_step_id':'3','cwd':str(node/'work')}
    launch.publish(node/'participant.json',part);launch.publish(node/'launch.json',record)
    launch.publish(node/'process.json',{**record,'exit_code':0,'termination_signal':None})
result=collect.execution(prepared_root,prepared,root/'native-receipt.json')
assert result['completed'] is True and len(result['native_processes'])==2
print(json.dumps({'completed':result['completed'],'simulation':True,'nodes':2}))
''')
    result = subprocess.run([sys.executable, "-B", str(script), str(worker), str(root)], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == {"completed": True, "simulation": True, "nodes": 2}
