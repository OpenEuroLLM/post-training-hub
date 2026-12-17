"""CPU regressions; fake public CLI, real subprocess and foreground SIGINT."""

import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location("interface_" + name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


controller, prepare = load("controller"), load("prepare")


def test_setup_separates_inputs_and_site(tmp_path):
    retained = tmp_path / "retained"
    fixture = retained / "work/native-smoke-final"
    fixture.mkdir(parents=True)
    (fixture / "fixture.json").write_text('{"source_commit":"' + "a" * 40 + '"}')
    site = tmp_path / "site.json"
    site.write_text('{"slurm":{"num_nodes":2,"gpus_per_node":1}}')
    root = tmp_path / "trial"
    prepare.inputs(root, retained, site)
    train = controller.read(root / "sft/train.yaml")
    assert train["training"]["max_steps"] == 200 and train["debug"]["resume_check"] is True
    assert "slurm" not in train and "container" not in train
    assert controller.read(root / "bindings.json")["site_config"] == str(site)
    from prelude_hub.sft_run import check_sft_run
    assert check_sft_run(root / "sft/run.yaml")["status"] == "authored_plan"
    with pytest.raises(ValueError, match="interval"):
        prepare.inputs(tmp_path / "invalid", retained, site, 1)
    site.write_text('{"slurm":{"num_nodes":1,"gpus_per_node":1}}')
    with pytest.raises(ValueError, match="two nodes"):
        prepare.inputs(tmp_path / "invalid", retained, site)


def test_exact_candidate_pins_refuse_change_and_untracked_files(tmp_path):
    hub = tmp_path / "hub"
    hub.mkdir()
    subprocess.run(["git", "init", str(hub)], check=True, capture_output=True)
    (hub / "source.py").write_text("print('frozen')\n")
    subprocess.run(["git", "-C", str(hub), "add", "."], check=True)
    subprocess.run(["git", "-C", str(hub), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                    "commit", "-m", "Synthetic source"], check=True, capture_output=True)
    pins = tmp_path / "pins.json"
    prepare.freeze(hub, pins)
    controller.verify_source(hub, controller.read(pins))
    (hub / "source.py").write_text("changed\n")
    with pytest.raises(RuntimeError, match="bytes"):
        controller.verify_source(hub, controller.read(pins))
    with pytest.raises(ValueError, match="Commit"):
        prepare.freeze(hub, tmp_path / "changed.json")
    (hub / "extra").touch()
    with pytest.raises(RuntimeError, match="membership"):
        controller.verify_source(hub, controller.read(pins))


def test_checkpoint_waits_for_each_complete_rank(tmp_path):
    assert not controller.checkpoint_ready(tmp_path, 100)
    (tmp_path / "trainer_state.json").write_text('{"global_step":100}')
    directory = tmp_path / "resume_check"
    directory.mkdir()
    (directory / "rank0.json").write_text('[{"state":[1]}]')
    (directory / "rank1.json").write_text("partial")
    assert not controller.checkpoint_ready(tmp_path, 100)
    (directory / "rank1.json").write_text('[{"state":[]}]')
    assert not controller.checkpoint_ready(tmp_path, 100)
    (directory / "rank1.json").write_text('[{"state":[2]}]')
    assert controller.checkpoint_ready(tmp_path, 100)


def test_partial_manifest_remains_pending_until_actual_training_submission(tmp_path):
    (tmp_path / "handoff").mkdir()
    manifest = tmp_path / "handoff/manifest.json"
    manifest.write_text("")
    assert controller.training_manifest(tmp_path) is None
    (tmp_path / "training-submission.json").write_text("{}")
    assert controller.training_manifest(tmp_path) is None
    manifest.write_text('{"run_directory":')
    assert controller.training_manifest(tmp_path) is None
    manifest.unlink()
    assert controller.training_manifest(tmp_path) is None
    manifest.write_text('{"run_directory":"ready"}')
    assert controller.training_manifest(tmp_path) == {"run_directory": "ready"}


FAKE = r'''
import hashlib,json,os,signal,sys,time
from pathlib import Path
root=Path(__file__).parent.parent/'trial'
args=sys.argv[1:]
action=args[2]
target=Path(args[3])
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v))
def identity(v):
    return 'sha256:'+hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def checkpoint(n):
    p=root/'outputs/native/checkpoints'/('checkpoint-'+str(n))
    save(p/'trainer_state.json',{'global_step':n})
    for rank in range(2): save(p/'resume_check'/('rank'+str(rank)+'.json'),[{'state':[1]}])
def result(p):
    v=json.loads((p/'result.json').read_text())
    v.update(attempt=str(p),parent=str(root/'outputs/.hub-sft-attempts/first') if p.name=='second' else None,controller_active=False)
    return v
def emit(v,code=0):
    print(json.dumps({'ok':True,'result':v}),flush=True)
    sys.exit(code)
def complete(p,failed):
    step='1' if failed else '2'
    terminal={'job_id':'42','step_id':step,'node_names':['a','b'],'state':'FAILED' if failed else 'COMPLETED'}
    receipt={'resources':{'nodes':2,'gpus':1},'scheduler':{'allocation_id':'42','step':{'step_id':step,'nodes':[{'node_id':0,'node_name':'a'},{'node_id':1,'node_name':'b'}]}},'state':'cancelled' if failed else 'completed','exit_code':130 if failed else 0,'job_id':'fixture-'+step}
    save(p/'terminal.json',terminal);save(p/'training-receipt.json',receipt)
    logs={}
    for f in (p/'training-logs').iterdir():
        raw=f.read_bytes();logs[f.name]={'bytes':len(raw),'sha256':'sha256:'+hashlib.sha256(raw).hexdigest(),'tail':raw.decode()}
    save(p/'observations/1/logs.json',{'finalized':True,'complete':True,'missing':[],'directory':str(p/'training-logs'),'files':logs})
    report={'status':'failed' if failed else 'completed','simulation':True,'release_eligible':False,
      'native_frozen_source_matches':True,'attempt_workers':{'terminal_step_verified':True,'all_nodes_completed':not failed},
      'execution':{'scheduler':terminal,'exit_code':receipt['exit_code']},'retained_files':{},'run_directory':str(root/'outputs/native'),
      'handoff_id':'first' if failed else 'second','parent_handoff_id':None if failed else 'first'}
    report['collection_id']=identity(report)
    collection=p/'collections/1';save(collection/'report.json',report)
    save(p/'result.json',{'collection':str(collection),'collection_id':report['collection_id'],'status':report['status']})
    emit(result(p),1 if failed else 0)
def begin(name):
    p=root/'outputs/.hub-sft-attempts'/name;p.mkdir(parents=True)
    if name=='first' and (root/'partial-manifest-mode').exists():
        (p/'handoff').mkdir()
        (p/'handoff/manifest.json').write_text('{')
        signal.signal(signal.SIGINT,lambda *a:sys.exit(91))
        time.sleep(.2)
        (root/'prepare-complete').write_text('yes')
    save(p/'handoff/manifest.json',{'run_directory':str(root/'outputs/native')})
    (p/'training-logs').mkdir()
    (p/'training-logs/stdout-a-0.log').write_text('live training\n')
    (p/'training-logs/stderr-a-0.log').write_text('')
    (p/'training-logs/stdout-b-1.log').write_text('live training\n')
    (p/'training-logs/stderr-b-1.log').write_text('')
    return p
if action=='run':
    p=begin('first')
    signal.signal(signal.SIGINT,lambda *a:complete(p,True))
    checkpoint(100)
    save(p/'training-submission.json',{'job_id':'fixture-first'})
    while True: time.sleep(.01)
elif action=='status':
    if (target/'result.json').exists():emit(result(target))
    emit({'controller_active':True,'status':'incomplete'})
elif action=='finish':emit(result(target),1 if result(target)['status']=='failed' else 0)
elif action=='resume':
    p=begin('second');checkpoint(200)
    with (p/'training-logs/stdout-a-0.log').open('a') as stream:
        stream.write('resume_check PASSED at step 100: weights and optimizer state match on all 2 ranks.\n')
    complete(p,False)
else:raise ValueError(action)
'''


@pytest.fixture
def public_trial(tmp_path, monkeypatch):
    hub, root = tmp_path / "hub", tmp_path / "trial"
    hub.mkdir()
    root.mkdir()
    executable = hub / "hub"
    executable.write_text("#!" + sys.executable + "\n" + FAKE)
    executable.chmod(0o755)
    controller.save(root / "fixture.json", {"checkpoint_step": 100})
    monkeypatch.setattr(controller, "verify_source", lambda *args: None)
    return controller.Trial(hub, root, "42", {"commit": "a" * 40}, timeout=5)


def test_public_workflow_uses_real_process_sigint_and_new_logs(public_trial):
    prior = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        result = public_trial.run()
    finally:
        signal.signal(signal.SIGINT, prior)
    assert result["status"] == "completed" and result["distinct_physical_hosts"] == ["a", "b"]
    commands = [controller.read(path)[3] for path in sorted(public_trial.evidence.glob("*.command.json"))]
    assert commands == ["run", "status", "finish", "resume", "status"]
    assert controller.read(public_trial.evidence / "interruption.json")["signal"] == "SIGINT"
    child = Path(result["resumed_attempt"])
    (child / "training-logs/stdout-a-0.log").write_text("tampered")
    with pytest.raises(RuntimeError, match="log changed"):
        controller.inspect_logs(child)


def test_partial_manifest_does_not_interrupt_preparation(public_trial):
    (public_trial.root / "partial-manifest-mode").touch()
    assert public_trial.run()["status"] == "completed"
    assert (public_trial.root / "prepare-complete").read_text() == "yes"


def test_a_successful_old_stdout_cannot_replace_new_worker_logs(public_trial):
    result = public_trial.run()
    child = Path(result["resumed_attempt"])
    receipt = controller.read(child / "training-receipt.json")
    marker = result["native_resume_check"]
    receipt["stdout"] = marker
    (child / "training-receipt.json").write_text(json.dumps(receipt))
    metadata = controller.read(child / "observations/1/logs.json")
    path = child / "training-logs/stdout-a-0.log"
    path.write_text("training finished without native restore evidence\n")
    metadata["files"][path.name].update(controller.pin(path))
    (child / "observations/1/logs.json").write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="restoration evidence"):
        controller.inspect_logs(child, marker)


def test_collection_requires_distinct_hosts(public_trial):
    result = public_trial.run()
    child = Path(result["resumed_attempt"])
    terminal = controller.read(child / "terminal.json")
    terminal["node_names"] = ["a", "a"]
    (child / "terminal.json").write_text(json.dumps(terminal))
    with pytest.raises(RuntimeError, match="physical hosts"):
        controller.inspect_collection(child, "completed")


def test_failed_parent_validation_prevents_resume(public_trial):
    executable = public_trial.hub / "hub"
    executable.write_text(executable.read_text().replace("'native_frozen_source_matches':True", "'native_frozen_source_matches':False"))
    with pytest.raises(RuntimeError, match="source or worker"):
        public_trial.run()
    commands = [controller.read(path)[3] for path in sorted(public_trial.evidence.glob("*.command.json"))]
    assert commands == ["run", "status"]
    assert not (public_trial.root / "outputs/.hub-sft-attempts/second").exists()


def test_pending_accounting_retries_finish_only(public_trial, monkeypatch):
    calls = []
    monkeypatch.setattr(controller.time, "sleep", lambda seconds: None)
    def command(action, path):
        calls.append(action)
        return 0, {"ok": True, "result": {"status": "failed"}}
    monkeypatch.setattr(public_trial, "command", command)
    assert public_trial.settle(Path("attempt"), {"ok": False, "error": {"code": "SFT_ACCOUNTING_PENDING"}})["status"] == "failed"
    assert calls == ["finish"]
    with pytest.raises(RuntimeError, match="Public command failed"):
        public_trial.settle(Path("attempt"), {"ok": False, "error": {"code": "PREPARE_FAILED"}})
