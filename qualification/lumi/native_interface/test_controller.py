"""CPU regressions; fake public CLI, real subprocess and foreground SIGINT."""

import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import runpy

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
        prepare.inputs(tmp_path / "invalid", retained, site, 0)
    site.write_text('{"slurm":{"num_nodes":0,"gpus_per_node":1}}')
    with pytest.raises(ValueError, match="positive integer"):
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
    (directory / "rank1.json").write_text('[7]')
    assert not controller.checkpoint_ready(tmp_path, 100)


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
fixture=json.loads((root/'fixture.json').read_text())
nodes=fixture.get('nodes',2);gpus=fixture.get('gpus_per_node',1);world=nodes*gpus
step=fixture['checkpoint_step'];final_step=fixture.get('final_step',2*step)
hosts=[chr(97+i) for i in range(nodes)]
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
    for rank in range(world): save(p/'resume_check'/('rank'+str(rank)+'.json'),[{'state':[1]}])
def result(p):
    v=json.loads((p/'result.json').read_text())
    v.update(attempt=str(p),parent=str(root/'outputs/.hub-sft-attempts/first') if p.name=='second' else None,controller_active=False)
    return v
def emit(v,code=0):
    print(json.dumps({'ok':True,'result':v}),flush=True)
    sys.exit(code)
def complete(p,failed):
    step='1' if failed else '2'
    terminal={'job_id':'42','step_id':step,'node_names':hosts,'state':'FAILED' if failed else 'COMPLETED'}
    receipt={'resources':{'nodes':nodes,'gpus':gpus},'scheduler':{'allocation_id':'42','step':{'step_id':step,'nodes':[{'node_id':i,'node_name':host} for i,host in enumerate(hosts)]}},'state':'cancelled' if failed else 'completed','exit_code':130 if failed else 0,'job_id':'fixture-'+step}
    if nodes==1: receipt['scheduler']['step']={'step_id':step,'node_list':hosts[0]}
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
    for i,host in enumerate(hosts):
        (p/f'training-logs/stdout-{host}-{i}.log').write_text('live training\n')
        (p/f'training-logs/stderr-{host}-{i}.log').write_text('')
    return p
if action=='run':
    p=begin('first')
    signal.signal(signal.SIGINT,lambda *a:complete(p,True))
    checkpoint(step)
    save(p/'training-submission.json',{'job_id':'fixture-first'})
    while True: time.sleep(.01)
elif action=='status':
    if (target/'result.json').exists():emit(result(target))
    emit({'controller_active':True,'status':'incomplete'})
elif action=='finish':emit(result(target),1 if result(target)['status']=='failed' else 0)
elif action=='resume':
    p=begin('second');checkpoint(final_step)
    with (p/'training-logs/stdout-a-0.log').open('a') as stream:
        stream.write(f'resume_check PASSED at step {step}: weights and optimizer state match on all {world} ranks.\n')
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
    assert result["gpu_execution_verified"] is False and "real_gpu_execution" not in result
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


def test_configured_output_alias_preserves_logs_and_resume_parent(public_trial, tmp_path):
    public_trial.evidence.rmdir()
    alias = tmp_path / "scratch-alias"
    alias.symlink_to(public_trial.root, target_is_directory=True)
    fixture = {"output_root": str(alias / "outputs"), "nodes": 2, "gpus_per_node": 8,
               "checkpoint_step": 2, "final_step": 4, "timeout_seconds": 5}
    (public_trial.root / "fixture.json").write_text(json.dumps(fixture))
    trial = controller.Trial(public_trial.hub, public_trial.root, "42", public_trial.source)
    result = trial.run()
    assert result["status"] == "completed" and result["world_size"] == 16
    assert trial.output_root == public_trial.root / "outputs"
    assert Path(result["first_attempt"]).parent == trial.output_root / ".hub-sft-attempts"
    assert Path(result["resumed_attempt"]).parent == trial.output_root / ".hub-sft-attempts"
    assert result["checkpoint_parent_unchanged"] is True
    commands = [controller.read(path)[3] for path in sorted(trial.evidence.glob("*.command.json"))]
    assert commands == ["run", "status", "finish", "resume", "status"]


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


@pytest.mark.parametrize("nodes,gpus", [(1, 8), (2, 8)])
def test_full_node_and_two_node_trial(public_trial, nodes, gpus):
    public_trial.evidence.rmdir()
    fixture = {"nodes": nodes, "gpus_per_node": gpus, "checkpoint_step": 3,
               "final_step": 7, "timeout_seconds": 5, "drain_timeout_seconds": 4}
    (public_trial.root / "fixture.json").write_text(json.dumps(fixture))
    trial = controller.Trial(public_trial.hub, public_trial.root, "42", public_trial.source)
    result = trial.run()
    assert result["world_size"] == nodes * gpus and result["final_step"] == 7
    assert result["drain_timeout_seconds"] == 4
    assert len(result["distinct_physical_hosts"]) == nodes
    checkpoint = public_trial.root / "outputs/native/checkpoints/checkpoint-7"
    (checkpoint / "resume_check" / f"rank{nodes * gpus - 1}.json").unlink()
    assert not controller.checkpoint_ready(checkpoint, 7, nodes * gpus)
    child = Path(result["resumed_attempt"])
    with pytest.raises(RuntimeError, match="topology"):
        controller.inspect_collection(child, "completed", nodes=nodes, gpus_per_node=gpus + 1)
    receipt = controller.read(child / "training-receipt.json")
    if nodes == 1:
        receipt["scheduler"]["step"]["node_list"] = ""
        (child / "training-receipt.json").write_text(json.dumps(receipt))
        with pytest.raises(RuntimeError, match="observed host"):
            controller.inspect_logs(child, nodes=nodes)
        receipt["scheduler"]["step"]["node_list"] = "different-host"
    else:
        receipt["scheduler"]["step"]["nodes"][0]["node_name"] = "different-host"
    (child / "training-receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="different hosts"):
        controller.inspect_logs(child, nodes=nodes)


@pytest.mark.parametrize("key,value", [("nodes", True), ("gpus_per_node", 0),
                                      ("checkpoint_step", -1), ("final_step", 100),
                                      ("timeout_seconds", 0), ("simulation", "false"),
                                      ("output_root", "relative")])
def test_invalid_fixture_fails_before_creating_evidence(public_trial, key, value):
    public_trial.evidence.rmdir()
    fixture = {"checkpoint_step": 100, key: value}
    (public_trial.root / "fixture.json").write_text(json.dumps(fixture))
    with pytest.raises(RuntimeError):
        controller.Trial(public_trial.hub, public_trial.root, "42", public_trial.source)
    assert not public_trial.evidence.exists()


@pytest.mark.parametrize("simulation", [True, None])
def test_existing_scientific_run_stays_unchanged(tmp_path, simulation):
    run, bindings = tmp_path / "run", tmp_path / "bindings.json"
    run.mkdir()
    (run / "run.yaml").write_text("native_config: train.yaml\n")
    (run / "train.yaml").write_text(json.dumps({"training": {"max_steps": 6}, "checkpointing": {"save_steps": 3, "save_total_limit": 2}, "debug": {"resume_check": True}}))
    bindings.write_text(json.dumps({"output_root": "outputs", **({"simulation": simulation} if simulation else {})}))
    before = controller.inventory(run), controller.pin(bindings)
    root = tmp_path / "trial"
    prepare.configured(root, run, bindings, checkpoint_step=3, final_step=6,
                       nodes=2, gpus_per_node=8, timeout_seconds=3600, drain_timeout_seconds=600)
    trial = controller.Trial(tmp_path / "hub", root, "42", {})
    assert trial.output_root == tmp_path / "outputs" and trial.world_size == 16
    assert trial.timeout == 3600 and trial.drain_timeout == 600
    assert trial.simulation is simulation
    assert (controller.inventory(run), controller.pin(bindings)) == before
    attempts = tmp_path / "outputs/.hub-sft-attempts/prior"
    attempts.mkdir(parents=True)
    with pytest.raises(ValueError, match="fresh output"):
        prepare.configured(tmp_path / "another", run, bindings, checkpoint_step=3,
                           final_step=6, nodes=2, gpus_per_node=8)


def test_tiny_fixture_can_exercise_eight_gpus(tmp_path):
    retained = tmp_path / "retained"
    fixture = retained / "work/native-smoke-final"
    fixture.mkdir(parents=True)
    (fixture / "fixture.json").write_text(json.dumps({"source_commit": "a" * 40}))
    site = tmp_path / "site.json"
    site.write_text('{"slurm":{"num_nodes":1,"gpus_per_node":8}}')
    root = tmp_path / "trial"
    prepare.inputs(root, retained, site, 3)
    assert controller.read(root / "sft/train.yaml")["training"]["effective_batch_size"] == 8
    assert controller.read(root / "fixture.json")["final_step"] == 6


def test_setup_cli_preserves_old_and_configured_entrypoints(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(prepare, "freeze", lambda *args: calls.append(("source", args)))
    monkeypatch.setattr(prepare, "inputs", lambda *args: calls.append(("inputs", args)))
    monkeypatch.setattr(prepare, "configured", lambda *args, **kwargs: calls.append(("configured", args, kwargs)))
    variants = [
        ["source", "--hub", str(tmp_path), "--output", str(tmp_path / "pins")],
        ["inputs", "--root", str(tmp_path / "trial"), "--retained", str(tmp_path), "--site", str(tmp_path / "site")],
        ["configured", "--root", str(tmp_path / "trial"), "--run", str(tmp_path / "run"),
         "--bindings", str(tmp_path / "bindings"), "--checkpoint-step", "3", "--final-step", "6",
         "--nodes", "2", "--gpus-per-node", "8", "--timeout-seconds", "3600", "--drain-timeout-seconds", "600"]]
    for argv in variants:
        monkeypatch.setattr(sys, "argv", ["prepare.py", *argv])
        prepare.main()
    assert [call[0] for call in calls] == ["source", "inputs", "configured"]
    assert calls[-1][2]["drain_timeout_seconds"] == 600


def test_controller_cli_budget_overrides(tmp_path, monkeypatch, capsys):
    pins = tmp_path / "pins.json"
    pins.write_text('{"commit":"test"}')
    seen = []
    class Trial:
        def __init__(self, *args, **kwargs):
            seen.append((args, kwargs))
        def run(self):
            return {"status": "completed"}
    monkeypatch.setattr(controller, "Trial", Trial)
    monkeypatch.setattr(sys, "argv", ["controller.py", "--hub", str(tmp_path), "--root", str(tmp_path),
        "--source-pins", str(pins), "--allocation", "42", "--timeout", "3600", "--drain-timeout", "600"])
    controller.main()
    assert seen[0][1] == {"timeout": 3600, "drain_timeout": 600}
    assert json.loads(capsys.readouterr().out)["status"] == "completed"


@pytest.mark.parametrize("name", ["prepare", "controller"])
def test_scripts_are_directly_executable(name, monkeypatch):
    monkeypatch.setattr(sys, "argv", [name + ".py", "--help"])
    with pytest.raises(SystemExit) as exit:
        runpy.run_path(str(Path(__file__).with_name(name + ".py")), run_name="__main__")
    assert exit.value.code == 0


def test_checkpoint_deadline_interrupts_only_owned_cli(public_trial):
    executable = public_trial.hub / "hub"
    executable.write_text(executable.read_text().replace("    checkpoint(step)", "    pass"))
    public_trial.timeout = 1
    with pytest.raises(RuntimeError, match="deadline elapsed"):
        public_trial.run()
    first = public_trial.output_root / ".hub-sft-attempts/first"
    assert controller.read(first / "training-receipt.json")["state"] == "cancelled"
    assert not (public_trial.evidence / "result.json").exists()


def test_early_process_exit_never_becomes_a_success(public_trial):
    executable = public_trial.hub / "hub"
    executable.write_text(executable.read_text().replace("    checkpoint(step)", "    sys.exit(99)"))
    with pytest.raises(RuntimeError, match="Run stopped"):
        public_trial.run()
    assert not (public_trial.evidence / "result.json").exists()


def test_pending_accounting_budget_exhaustion_does_not_relaunch(public_trial, monkeypatch):
    pending = {"ok": False, "error": {"code": "SFT_ACCOUNTING_PENDING"}}
    calls = []
    monkeypatch.setattr(controller.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(public_trial, "command", lambda action, path: (calls.append(action) or 1, pending))
    with pytest.raises(RuntimeError, match="Accounting remains pending"):
        public_trial.settle(Path("attempt"), pending)
    assert calls == ["finish"] * 13


@pytest.mark.parametrize("change", ["final_step", "simulation", "absolute_output"])
def test_configured_input_validation_precedes_writing(tmp_path, change):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.yaml").write_text("native_config: train.yaml\n")
    (run / "train.yaml").write_text(json.dumps({"training": {"max_steps": 6}, "checkpointing": {"save_steps": 3, "save_total_limit": 2}, "debug": {"resume_check": True}}))
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps({"output_root": str(tmp_path / "outputs"),
                                   "simulation": "false" if change == "simulation" else False}))
    root = tmp_path / "trial"
    kwargs = {"checkpoint_step": 3, "final_step": 3 if change == "final_step" else 6,
              "nodes": 1, "gpus_per_node": 8}
    if change != "absolute_output":
        with pytest.raises(ValueError):
            prepare.configured(root, run, bindings, **kwargs)
        assert not root.exists()
    else:
        prepare.configured(root, run, bindings, **kwargs)
        assert controller.read(root / "fixture.json")["output_root"] == str(tmp_path / "outputs")


@pytest.mark.parametrize("change", ["target", "interval", "retention", "debug", "escape", "unlimited"])
def test_configured_schedule_preflight(tmp_path, change):
    run = tmp_path / "run.yaml"
    run.write_text("native_config: train.yaml\n")
    native = {"training": {"max_steps": 6}, "checkpointing": {"save_steps": 3, "save_total_limit": 2},
              "debug": {"resume_check": True}}
    if change == "target":
        native["training"]["max_steps"] = 9
    elif change == "interval":
        native["checkpointing"]["save_steps"] = 2
    elif change == "retention":
        native["checkpointing"]["save_total_limit"] = 1
    elif change == "debug":
        native["debug"]["resume_check"] = False
    elif change == "escape":
        run.write_text("native_config: ../outside.yaml\n")
    else:
        native["checkpointing"]["save_total_limit"] = None
    (tmp_path / "train.yaml").write_text(json.dumps(native))
    if change == "unlimited":
        prepare.validate_schedule(run, 3, 6)
    else:
        with pytest.raises(ValueError):
            prepare.validate_schedule(run, 3, 6)


def test_source_archive_and_checkout_have_explicit_membership(tmp_path):
    hub = tmp_path / "hub"
    hub.mkdir()
    subprocess.run(["git", "init", str(hub)], check=True, capture_output=True)
    (hub / ".gitignore").write_text(".venv/\n")
    (hub / "source.py").write_text("pass\n")
    subprocess.run(["git", "-C", str(hub), "add", "."], check=True)
    subprocess.run(["git", "-C", str(hub), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                    "commit", "-m", "Synthetic source"], check=True, capture_output=True)
    (hub / ".venv").mkdir()
    (hub / ".venv/ignored").write_text("local runtime")
    pins = tmp_path / "pins.json"
    prepare.freeze(hub, pins)
    manifest = controller.read(pins)
    controller.verify_source(hub, manifest)
    with pytest.raises(RuntimeError, match="commit differs"):
        controller.verify_source(hub, {**manifest, "commit": "a" * 40})
    archive = tmp_path / "archive"
    archive.mkdir()
    for name in manifest["files"]:
        (archive / name).write_bytes((hub / name).read_bytes())
    controller.verify_source(archive, manifest)
    (archive / "extra").touch()
    with pytest.raises(RuntimeError, match="membership"):
        controller.verify_source(archive, manifest)


def test_drain_timeout_preserves_observed_exit_without_second_interrupt(public_trial):
    executable = public_trial.hub / "hub"
    executable.write_text(executable.read_text().replace("def complete(p,failed):", "def complete(p,failed):\n    time.sleep(1.2)"))
    public_trial.drain_timeout = 1
    with pytest.raises(subprocess.TimeoutExpired):
        public_trial.run()
    assert controller.read(public_trial.evidence / "00-run.exit.json")["exit_code"] == 1
    assert not (public_trial.evidence / "result.json").exists()
