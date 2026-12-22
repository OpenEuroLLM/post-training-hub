"""Controller lifecycle ports with actual pinned native preparation on CPU.

Rank work and scheduler control are explicit simulations. Native payload and
collector semantics are covered by the separate cross-repository contract.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from prelude_hub import native_cli, sft_communication as service
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from prelude_hub.sft_communication_source import PIN, ROOT
from prelude_hub.sft_execution import _file_pin
from test_execution_gpu_slurm import cluster as cluster, facts, job


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))


def native_pin(path):
    value = _file_pin(path)
    return {**value, "sha256": value["sha256"][7:]}


def refresh_handoff(handoff):
    manifest = json.loads((handoff / "manifest.json").read_text())
    manifest["files"] = {p.relative_to(handoff).as_posix(): _file_pin(p) for p in handoff.rglob("*")
                         if p.is_file() and p != handoff / "manifest.json"}
    manifest["handoff_id"] = digest({k: v for k, v in manifest.items() if k != "handoff_id"})
    write(handoff / "manifest.json", manifest)


def update_native(c, *, arguments=None, simulation=True):
    if arguments is not None:
        value = json.loads((c.native / "native-validation.json").read_text())
        value["native_arguments"].update(arguments)
        write(c.native / "native-validation.json", value)
    prepared = json.loads((c.native / "preparation.json").read_text())
    prepared["simulation"] = prepared["parent"]["simulation"] = simulation
    prepared["files"] = {name: native_pin(c.native / name) for name in prepared["files"]}
    prepared["preparation_id"] = digest({k: v for k, v in prepared.items() if k != "preparation_id"})[7:]
    write(c.native / "preparation.json", prepared)
    write(c.handoff / "native-preparation.json", prepared)
    manifest = json.loads((c.handoff / "manifest.json").read_text())
    manifest.update(native_preparation_id=prepared["preparation_id"], simulation=simulation,
                    model_parent={"native_parent_identity": digest(prepared["parent"])})
    write(c.handoff / "manifest.json", manifest)
    refresh_handoff(c.handoff)


@pytest.fixture
def communication(cluster, tmp_path, monkeypatch):
    cluster.site = replace(cluster.site, resources={"nodes": 2, "cpus": 2, "gpus": 1, "memory_mb": 100})
    (tmp_path / "scontrol.out").write_text(facts(NumNodes="2", NodeList="node[A-B]", NumCPUs="228",
        AllocTRES="cpu=228,mem=400G,node=2,gres/gpu=16", Restarts="0"))
    actual = cluster.run(job(cluster, "print('synthetic shared receipt')", simulation=True))
    controls = {"accounting": "42.3|COMPLETED|0:0|2026-12-17T16:00:00|node[A-B]|2|2\n",
                "hostnames": "nodeA\nnodeB\n", "configuration": "ProctrackType = proctrack/cgroup\n"}
    def control(argv, **kwargs):
        key = "accounting" if argv[0] == "sacct" else "hostnames" if argv[2] == "hostnames" else "configuration"
        return SimpleNamespace(stdout=controls[key], stderr="", returncode=0)
    monkeypatch.setattr(cluster, "_control", control)
    terminal = cluster.terminal_from_receipt(actual, tmp_path / "template-terminal")
    handoff = tmp_path / "handoff"
    producer = handoff / "producer"
    producer.mkdir(parents=True)
    subprocess.run(["git", "apply", "--include=workflows/components/workers/*",
                    str(ROOT / "megatron-prelude-handoff.patch")], cwd=producer, check=True, capture_output=True)
    native = tmp_path / "native"
    native.mkdir()
    (native / "run").mkdir()
    args = dict(world_size=2, tensor_model_parallel_size=1, pipeline_model_parallel_size=2,
        context_parallel_size=1, data_parallel_size=1, micro_batch_size=1, global_batch_size=2,
        seq_length=7, hidden_size=32, bf16=True, params_dtype="torch.bfloat16", sequence_parallel=False,
        variable_seq_lengths=False, overlap_p2p_comm=False, use_ring_exchange_p2p=False,
        virtual_pipeline_model_parallel_size=None, num_layers_per_virtual_pipeline_stage=None,
        num_virtual_stages_per_pipeline_rank=None, mtp_num_layers=None, mtp_standalone=False,
        expert_model_parallel_size=1, expert_tensor_parallel_size=1, inprocess_restart=False,
        fake_process_group=False, cuda_graph_impl="none", enable_cuda_graph=False, external_cuda_graph=False,
        untie_embeddings_and_output_weights=True, distributed_backend="nccl")
    layout = dict(world_size=2, tensor_parallel=1, pipeline_parallel=2, context_parallel=1,
                  data_parallel=1, micro_batch_size=1, global_batch_size=2, gradient_accumulation_steps=2)
    write(native / "resolved.json", {"argv": ["--bf16"], "effective_layout": layout})
    write(native / "native-validation.json", {"native_arguments": args, "actual_native_parser": True, "effective_layout": layout})
    write(native / "runtime-observation.json", {"inputs": {"interpreter": {"path": sys.executable, **native_pin(Path(sys.executable).resolve())}}})
    code = native / "megatron/source.py"
    code.parent.mkdir()
    code.write_text("raise AssertionError('Communication preparation must never run model code')\n")
    prepared = {"prepared": str(native), "python": sys.executable, "simulation": True,
        "parent": {"source_weight_shards": {}, "simulation": True}, "effective_layout": layout,
        "launch": {"nodes": 2, "gpus_per_node": 1, "master_port": 19783, "rendezvous_timeout_seconds": 10},
        "files": {p.relative_to(native).as_posix(): native_pin(p) for p in native.rglob("*") if p.is_file()}}
    prepared["preparation_id"] = digest(prepared)[7:]
    write(native / "preparation.json", prepared)
    write(handoff / "native-preparation.json", prepared)
    env = tmp_path / "site.env"
    env.write_text("export FI_MR_CACHE_MONITOR=userfaultfd\n")
    image = tmp_path / "synthetic.sif"
    image.write_text("synthetic image; CPU test port does not run a container")
    site = {"container": {"image": str(image), "env_file": str(env), "path": "/usr/bin:/bin", "runtime": "apptainer",
                          "gpu_flag": "--rocm", "bind_mounts": []},
            "slurm": {"num_nodes": 2, "gpus_per_node": 1, "cpus_per_task": 2, "mem": "100M", "wall_time": "00:01:00",
                      "account": "project", "partition": "gpu", "qos": "normal"}}
    site_path = tmp_path / "site.json"
    write(site_path, site)
    paths = {"site_config": str(site_path)}
    for name in ("model_path", "tokenizer_path", "megatron_checkpoint"):
        path = tmp_path / name
        path.mkdir()
        paths[name] = str(path)
    (handoff / "train.sh").write_text("synthetic retained training launcher; never executed")
    write(handoff / "command.json", {"argv": ["/bin/bash", str(handoff / "train.sh"), str(env), "/usr/bin:/bin", sys.executable,
        str(producer / "workflows/components/workers/prelude_sft_prepare.py"), str(native)], "cwd": str(native / "run")})
    pins = json.loads(PIN.read_text())
    manifest = {"schema_version": 2, "kind": "native_campaign_handoff", "implementation": "megatron-prelude",
        "training_owner": pins["training_owner"], "native_prepared": str(native), "native_preparation_id": prepared["preparation_id"],
        "native_python": sys.executable, "run_directory": str(native / "run"), "simulation": True, "local_paths": paths,
        "model_parent": {"native_parent_identity": digest(prepared["parent"])},
        "site_pins": {"configuration": _file_pin(site_path), "environment": _file_pin(env), "image": _file_pin(image)}}
    write(handoff / "manifest.json", manifest)
    refresh_handoff(handoff)
    state = {"calls": [], "observed": [], "status": "passed", "terminal_errors": 0, "process_failure": None,
             "interrupt": False, "report_fault": None}

    class Backend:
        def __init__(self, site, allocation):
            self.site, self.allocation = site, allocation

        def submit(self, job):
            self.job = job
            self.action = job.argv[7]
            state["calls"].append((self.action, self.allocation, job))
            job.log_directory.mkdir()
            if self.action == "prepare" and state["process_failure"] != "prepare":
                process = subprocess.run(job.argv, cwd=job.cwd, capture_output=True)
                (job.log_directory / "stdout").write_bytes(process.stdout)
                (job.log_directory / "stderr").write_bytes(process.stderr)
                assert process.returncode == 0, process.stderr
            if self.action == "collect" and state["process_failure"] != "collect":
                diagnostic = Path(job.argv[job.argv.index("--diagnostic") + 1])
                output = Path(job.argv[job.argv.index("--output") + 1])
                request = json.loads((diagnostic / "request.json").read_text())
                report = {"status": state["status"], "diagnostic_id": request["diagnostic_id"], "simulation": request["simulation"],
                    "request": native_pin(diagnostic / "request.json"), "execution_receipt": native_pin(diagnostic.parent / "native-execution.json"), "original_step_terminal": True,
                    "library_identity_status": "incomplete", "reason": "synthetic lifecycle test port",
                    "ranks": [{"payload_checks": 2, "monitor_observations": [{"selected": None, "observation": "unknown"}]}],
                    "edges": [{"cross_host": True}]}
                if state.get("missing_execution_pin"):
                    report.pop("execution_receipt")
                if state["report_fault"]:
                    report[state["report_fault"]] = "invalid"
                write(output / "report.json", report)
            return "fixture-owned-step"

        def submission(self, identifier):
            return {"job_id": identifier, "allocation": self.allocation, "argv": list(self.job.argv)}

        def wait(self, identifier):
            if self.action == "launch" and state["interrupt"]:
                state["interrupt"] = False
                raise KeyboardInterrupt
            receipt = deepcopy(actual)
            receipt.update(argv=list(self.job.argv), cwd=str(self.job.cwd), site_id=self.site.identity(),
                           simulation=self.job.simulation)
            if state["process_failure"] == self.action:
                receipt.update(state="failed", exit_code=1)
            return receipt

        def cancel(self, identifier):
            state["cancelled"] = identifier
            state["process_failure"] = "launch"

        def terminal_from_receipt(self, receipt, output):
            state["observed"].append(self.allocation)
            output.mkdir(parents=True)
            if state["terminal_errors"]:
                state["terminal_errors"] -= 1
                raise HubError(state.get("terminal_code", "execution_terminal_pending"), "Synthetic delayed accounting")
            result = deepcopy(terminal)
            if receipt["exit_code"]:
                result.update(state="FAILED", exit_code={"status": receipt["exit_code"], "signal": 0})
            return result

    monkeypatch.setattr(service, "SlurmAllocationBackend", Backend)
    return SimpleNamespace(handoff=handoff, output=tmp_path / "check", native=native, state=state,
                           manifest=manifest, site=site, args=args, actual=actual, terminal=terminal)


def test_fresh_run_preserves_parent_and_training_slot(communication):
    c = communication
    before = {str(p): p.read_bytes() for root in (c.handoff, c.native) for p in root.rglob("*") if p.is_file()}
    result = service.run_communication(c.handoff, c.output, "42")
    assert result["status"] == "passed" and result["simulation"] is True and result["execution_simulation"] is True
    assert [row[0] for row in c.state["calls"]] == ["prepare", "launch", "collect"]
    assert not result["runtime_qualified"] and not result["model_training_executed"]
    assert result["monitor_observations"][0][0]["selected"] is None
    assert before == {str(p): p.read_bytes() for root in (c.handoff, c.native) for p in root.rglob("*") if p.is_file()}
    assert not list((c.native / "run").iterdir())
    assert service.finish_communication(c.output, "79")["status"] == "passed"
    assert len(c.state["calls"]) == 3
    with pytest.raises(HubError, match="fresh"):
        service.run_communication(c.handoff, c.output, "42")


@pytest.mark.parametrize("status", ["failed", "incomplete"])
def test_zero_exit_native_report_status_is_authoritative_and_finish_never_relaunches(communication, status):
    c = communication
    c.state["status"] = status
    result = service.run_communication(c.handoff, c.output, "42", exchanges=3, observe_monitor=True, expected_monitor="userfaultfd")
    assert result["status"] == status and result["exchanges"] == 3
    old = Path(result["report"]).read_bytes()
    c.state["status"] = "passed"
    completed = service.finish_communication(c.output, "79")
    assert completed["status"] == "passed" and completed["report"] != result["report"]
    assert Path(result["report"]).read_bytes() == old
    (Path(result["report"]).parent.parent / "result.json").touch()
    assert service.status_communication(c.output)["status"] == "passed"
    assert [row[:2] for row in c.state["calls"]] == [("prepare", "42"), ("launch", "42"), ("collect", "42"), ("collect", "79")]


def test_delayed_accounting_observes_original_allocation_on_finish(communication):
    c = communication
    c.state["terminal_errors"] = 1
    result = service.run_communication(c.handoff, c.output, "42")
    assert result["status"] == "incomplete" and "finish" in result["next"]
    assert len(c.state["calls"]) == 2
    assert service.finish_communication(c.output, "79")["status"] == "passed"
    assert c.state["observed"] == ["42", "42"]


@pytest.mark.parametrize("phase", ["prepare", "collect"])
def test_worker_process_failure_retains_evidence_and_collection_retry(communication, phase):
    c = communication
    c.state["process_failure"] = phase
    with pytest.raises(HubError, match="failed"):
        service.run_communication(c.handoff, c.output, "42")
    c.state["process_failure"] = None
    if phase == "collect":
        assert service.finish_communication(c.output, "79")["status"] == "passed"
        assert [row[0] for row in c.state["calls"]].count("launch") == 1
    else:
        assert not (c.output / "launch").exists()
        assert service.status_communication(c.output)["status"] == "incomplete"


def test_interrupt_cancels_only_owned_rank_step(communication):
    c = communication
    c.state.update(interrupt=True, status="failed")
    assert service.run_communication(c.handoff, c.output, "42")["status"] == "failed"
    assert c.state["cancelled"] == "fixture-owned-step"


def test_status_is_read_only_and_does_not_hash_large_inputs(communication, monkeypatch):
    c = communication
    service.run_communication(c.handoff, c.output, "42")
    before = {p: p.stat().st_mtime_ns for p in c.output.rglob("*") if p.is_file()}
    def refuse(*args, **kwargs):
        raise AssertionError("Status must not lock or revalidate large parent payloads")
    monkeypatch.setattr(service, "_lock", refuse)
    monkeypatch.setattr(service, "_parent", refuse)
    assert service.status_communication(c.output)["status"] == "passed"
    assert before == {p: p.stat().st_mtime_ns for p in c.output.rglob("*") if p.is_file()}


@pytest.mark.parametrize("field", ["diagnostic_id", "simulation", "status", "request"])
def test_collection_cannot_borrow_other_identity_or_status(communication, field):
    c = communication
    c.state["report_fault"] = field
    with pytest.raises(HubError, match="report identity"):
        service.run_communication(c.handoff, c.output, "42")


@pytest.mark.parametrize("action", ["run", "status", "finish"])
@pytest.mark.parametrize("machine", [False, True])
def test_lightweight_cli_dispatch(communication, monkeypatch, capsys, action, machine):
    c = communication
    captured = []
    def operation(*args, **kwargs):
        captured.append((args, kwargs))
        return {"kind": "native_communication_check", "status": "passed", "check": str(c.output),
                "native_source": "explicit-native-pin", "logs": str(c.output), "next": "Keep the evidence"}
    monkeypatch.setattr(service, action + "_communication", operation)
    argv = ["sft", "communication", action, "handoff" if action == "run" else "check", "--workspace", str(c.output.parent)]
    if action == "run":
        argv += ["--output", "check", "--exchanges", "3", "--observe-monitor", "--expect-monitor", "userfaultfd"]
    if action != "status":
        argv += ["--allocation", "42"]
    if machine:
        argv += ["--json"]
    assert native_cli.main(argv) == 0
    output = capsys.readouterr().out
    assert json.loads(output)["result"]["status"] == "passed" if machine else "Communication check: passed" in output
    assert captured[0][0][0] == (c.handoff if action == "run" else c.output)


def test_unsupported_native_reason_is_preserved_without_rank_launch(communication):
    c = communication
    update_native(c, arguments={"overlap_p2p_comm": True})
    result = service.run_communication(c.handoff, c.output, "42")
    assert result["status"] == "unsupported-layout"
    assert result["unsupported_reasons"] == ["overlap_p2p_comm must be False; retained True"]
    assert [row[0] for row in c.state["calls"]] == ["prepare"]
    assert service.finish_communication(c.output, "79")["status"] == "unsupported-layout"
    assert len(c.state["calls"]) == 1


@pytest.mark.parametrize("simulation", [None, False])
def test_unknown_or_actual_lineage_remains_separate_from_execution_simulation(communication, simulation):
    c = communication
    update_native(c, simulation=simulation)
    result = service.run_communication(c.handoff, c.output, "42")
    assert result["simulation"] is simulation and result["execution_simulation"] is False
    assert result["runtime_qualified"] is False


@pytest.mark.parametrize("fault", ["worker", "controller", "native-source", "probe", "handoff", "parent", "image", "environment", "site", "request", "report", "moved", "receipt", "terminal", "native-execution", "missing-launch"])
def test_finish_refuses_changed_inputs_without_second_rank_launch(communication, fault):
    c = communication
    c.state["terminal_errors"] = int(fault not in ("report", "terminal", "native-execution"))
    result = service.run_communication(c.handoff, c.output, "42")
    paths = {"worker": c.output / "worker.sh", "controller": c.output / "source/prelude_hub/sft_worker.py",
        "native-source": c.output / "native-source.json", "probe": c.output / "probe-source/workflows/components/workers/prelude_sft_data.py",
        "handoff": c.handoff / "train.sh", "parent": c.native / "preparation.json", "image": Path(c.site["container"]["image"]),
        "environment": Path(c.site["container"]["env_file"]), "site": c.output.parent / "site.json",
        "request": c.output / "diagnostic/request.json"}
    if fault in paths:
        path = paths[fault]
        if fault == "native-source":
            value = json.loads(path.read_text())
            value["revision"] = "wrong-native-source"
            write(path, value)
        else:
            path.write_bytes(path.read_bytes() + b" ")
    elif fault == "report":
        Path(result["report"]).write_bytes(Path(result["report"]).read_bytes() + b" ")
    elif fault == "moved":
        destination = c.output.with_name("moved-check")
        c.output.rename(destination)
        c.output = destination
    elif fault == "missing-launch":
        (c.output / "launch/execution.json").rename(c.output / "retained-execution.json")
    else:
        path = c.output / {"receipt": "launch/execution.json", "terminal": "terminal.json", "native-execution": "native-execution.json"}[fault]
        value = json.loads(path.read_text())
        if fault == "receipt":
            value["argv"][0] = "different-native-command"
        elif fault == "terminal":
            value["step_id"] = "9"
        else:
            value["preparation_id"] = "wrong-diagnostic"
        write(path, value)
        Path(str(path) + ".sha256").write_text(digest(value))
    with pytest.raises((HubError, ValueError)):
        service.finish_communication(c.output, "79")
    assert [row[0] for row in c.state["calls"]].count("launch") == 1


@pytest.mark.parametrize("fault", ["implementation", "owner", "unsafe", "parent-id", "command", "output", "allocation", "exchanges"])
def test_refusals_precede_any_worker_submission(communication, fault):
    c = communication
    if fault in ("implementation", "owner", "unsafe"):
        manifest = json.loads((c.handoff / "manifest.json").read_text())
        if fault == "implementation":
            manifest["implementation"] = "post-training-trl"
        elif fault == "owner":
            manifest["training_owner"]["revision"] = "wrong-owner"
        else:
            manifest["files"]["../outside"] = {"sha256": "sha256:" + "0" * 64, "bytes": 1}
        manifest["handoff_id"] = digest({k: v for k, v in manifest.items() if k != "handoff_id"})
        write(c.handoff / "manifest.json", manifest)
    if fault == "parent-id":
        value = json.loads((c.native / "preparation.json").read_text())
        value["parent"] = {"different": True}
        write(c.native / "preparation.json", value)
    if fault == "command":
        value = json.loads((c.handoff / "command.json").read_text())
        value["argv"][0] = "wrong-command"
        write(c.handoff / "command.json", value)
        refresh_handoff(c.handoff)
    with pytest.raises(HubError):
        service.run_communication(c.handoff, c.native / "forbidden" if fault == "output" else c.output,
                                  None if fault == "allocation" else "42", exchanges=0 if fault == "exchanges" else 2)
    assert not c.state["calls"]


def test_source_reconstruction_failure_keeps_first_attempt(communication, monkeypatch):
    from prelude_hub import sft_communication_source as source
    c = communication
    original = source.subprocess.run
    def run(argv, **kwargs):
        if argv[:2] == ["git", "apply"]:
            raise subprocess.CalledProcessError(1, argv, stderr=b"retained synthetic patch failure")
        return original(argv, **kwargs)
    monkeypatch.setattr(source.subprocess, "run", run)
    with pytest.raises(HubError, match="reconstruct"):
        service.run_communication(c.handoff, c.output, "42")
    assert c.output.is_dir() and not c.state["calls"]


def test_finish_lock_and_missing_allocation_are_explicit(communication):
    c = communication
    service.run_communication(c.handoff, c.output, "42")
    with service._lock(c.output):
        with pytest.raises(HubError, match="BUSY"):
            service.finish_communication(c.output, "42")
    with pytest.raises(HubError, match="allocation"):
        service.finish_communication(c.output, None)


def test_communication_cli_works_without_site_packages(tmp_path):
    root = Path(__file__).parents[1]
    code = "import sys;sys.path.insert(0,sys.argv.pop(1));from prelude_hub.entrypoint import main;raise SystemExit(main())"
    command = [sys.executable, "-S", "-B", "-c", code, str(root / "src")]
    help_result = subprocess.run([*command, "sft", "communication", "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0 and "never relaunch ranks" in " ".join(help_result.stdout.split())
    missing = subprocess.run([*command, "--json", "sft", "communication", "run", str(tmp_path / "missing"),
                              "--output", str(tmp_path / "check"), "--allocation", "42"], capture_output=True, text=True)
    assert missing.returncode == 2 and json.loads(missing.stdout)["error"]["code"] == "CONFIG_READ"


def test_incomplete_native_report_without_execution_pin_is_not_upgraded(communication):
    c=communication
    c.state.update(status="incomplete",missing_execution_pin=True)
    result=service.run_communication(c.handoff,c.output,"42")
    assert result["status"]=="incomplete" and not result["runtime_qualified"]


@pytest.mark.parametrize("action", ["run", "finish"])
def test_communication_cli_requires_allocation(action, capsys):
    args = ["sft", "communication", action, "input", "--json"]
    if action == "run":
        args += ["--output", "check"]
    assert native_cli.main(args) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "USAGE"


@pytest.mark.parametrize("status", ["failed", "incomplete", "unsupported-layout"])
def test_communication_cli_nonpass_and_actionable_errors(monkeypatch, capsys, status):
    monkeypatch.setattr(service, "finish_communication", lambda *args: {"status": status, "next": "inspect logs"})
    assert native_cli.main(["sft", "communication", "finish", "check", "--allocation=42", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["result"]["status"] == status
    def fail(*args):
        raise OSError("retained fixture error")
    monkeypatch.setattr(service, "status_communication", fail)
    assert native_cli.main(["sft", "communication", "status", "check", "--json"]) == 2
    assert "communication status" in json.loads(capsys.readouterr().out)["error"]["hint"]


def test_human_summary_keeps_unknown_monitor_and_qualification_visible(communication):
    c = communication
    result = service.run_communication(c.handoff, c.output, "42", observe_monitor=True)
    summary = native_cli.summary(result)
    for expected in ("Shape [sequence, microbatch, hidden]: [7, 1, 32]", "Exchanges: 2", "Payload checks: 2",
                     "Cross-host edges: 1", '"selected": null', '"observation": "unknown"', "Simulation lineage: true",
                     "Original step terminal: True", "Library identity: incomplete", "qualification remain separate"):
        assert expected in summary


@pytest.mark.parametrize("fault", ["command-and-receipt", "site", "resources", "simulation", "allocation", "restart"])
def test_finish_binds_original_job_metadata_even_with_rehashed_receipts(communication, fault):
    c = communication
    service.run_communication(c.handoff, c.output, "42")
    path = c.output / "launch/execution.json"
    receipt = json.loads(path.read_text())
    if fault == "command-and-receipt":
        command_path = c.output / "launch/command.json"
        command = json.loads(command_path.read_text())
        command["argv"][0] = receipt["argv"][0] = "borrowed-command"
        write(command_path, command)
        Path(str(command_path) + ".sha256").write_text(digest(command))
    elif fault == "site":
        receipt["site_id"] = "borrowed-site"
    elif fault == "resources":
        receipt["resources"]["memory_mb"] += 1
    elif fault == "simulation":
        receipt["simulation"] = False
    elif fault == "allocation":
        receipt["scheduler"]["allocation_id"] = receipt["scheduler"]["allocation"]["job_id"] = receipt["scheduler"]["step"]["job_id"] = "79"
    else:
        terminal = service._record(c.output / "terminal.json")
        terminal["restart_count"] += 1
        write(c.output / "terminal.json", terminal)
        (c.output / "terminal.json.sha256").write_text(digest(terminal))
    write(path, receipt)
    Path(str(path) + ".sha256").write_text(digest(receipt))
    with pytest.raises(HubError):
        service.finish_communication(c.output, "79")
    assert [row[0] for row in c.state["calls"]].count("launch") == 1


def test_status_can_read_native_request_before_controller_seals_it(communication, monkeypatch):
    c = communication
    original = service._save_record
    observed = []
    def save(path, value):
        if path.name == "prepared.json":
            observed.append(service.status_communication(c.output))
        return original(path, value)
    monkeypatch.setattr(service, "_save_record", save)
    service.run_communication(c.handoff, c.output, "42")
    assert observed[0]["status"] == "incomplete" and observed[0]["shape"] == [7, 1, 32]


@pytest.mark.parametrize("fault", ["patch", "helper", "absolute", "escape", "symlink"])
def test_native_source_hashes_and_path_boundaries(communication, monkeypatch, tmp_path, fault):
    from prelude_hub import sft_communication_source as source
    c = communication
    if fault in ("patch", "helper"):
        original = source._file_pin
        def pin(path):
            value = original(path)
            if (fault == "patch" and path.suffix == ".patch") or (fault == "helper" and path.name == "prelude_sft_data.py"):
                value["bytes"] += 1
            return value
        monkeypatch.setattr(source, "_file_pin", pin)
        with pytest.raises(HubError, match="patch changed|helper differs"):
            source.reconstruct(c.handoff, c.output)
    else:
        outside = tmp_path / "outside"
        outside.write_text("source outside trusted tree")
        link = c.handoff / "linked"
        link.symlink_to(outside)
        name = {"absolute": str(outside), "escape": "../outside", "symlink": "linked"}[fault]
        with pytest.raises(HubError, match="Unsafe"):
            source.verify_files(c.handoff, {name: _file_pin(outside)})


def test_single_node_lifecycle_preserves_flat_shared_receipt(communication):
    c = communication
    prepared = json.loads((c.native / "preparation.json").read_text())
    prepared["launch"].update(nodes=1, gpus_per_node=2)
    write(c.native / "preparation.json", prepared)
    c.site["slurm"].update(num_nodes=1, gpus_per_node=2)
    site_path = c.output.parent / "site.json"
    write(site_path, c.site)
    manifest = json.loads((c.handoff / "manifest.json").read_text())
    manifest["site_pins"]["configuration"] = _file_pin(site_path)
    write(c.handoff / "manifest.json", manifest)
    update_native(c)
    old = c.actual["scheduler"]["step"]
    c.actual["scheduler"]["step"] = {key: old[key] for key in ("job_id", "step_id", "observation_sha256")}
    c.actual["scheduler"]["step"].update(node_list="nodeA", cpus=2, gpu_ids=["0", "1"])
    c.actual["resources"].update(nodes=1, gpus=2)
    c.terminal["node_names"] = ["nodeA"]
    c.output = c.output.with_name("check with spaces")
    c.state["terminal_errors"] = 1
    pending = service.run_communication(c.handoff, c.output, "42")
    assert "'" + str(c.output) + "'" in pending["next"]
    result = service.finish_communication(c.output, "79")
    assert result["status"] == "passed"
    receipt = json.loads((c.output / "native-execution.json").read_text())
    assert receipt["worker_step"] == c.actual["scheduler"]["step"]
    assert "nodes" not in receipt["worker_step"] and "restart_count" not in receipt["worker_step"]
    assert [row[0] for row in c.state["calls"]].count("launch") == 1


@pytest.mark.parametrize("fault", [None, "retarget", "escape", "broken", "loop", "outside-native", "unlisted", "replaced", "missing", "mutable-run"])
def test_preparation_inventory_matches_native_confined_symlink_contract(communication, fault):
    c = communication
    links = {"megatron/.agents/skills": "../skills", "megatron/.claude/skills": "../skills",
             "megatron/CLAUDE.md": "AGENTS.md",
             "megatron/examples/post_training/modelopt/conf/nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base.sh": "NVIDIA-Nemotron-Nano-9B-v2.sh"}
    for name, target in links.items():
        path = c.native / name
        path.parent.mkdir(parents=True, exist_ok=True)
        destination = path.parent / target
        if path.name == "skills":
            destination.mkdir(exist_ok=True)
            (destination / "SKILL.md").write_text("synthetic native source skill")
        else:
            destination.write_text("synthetic native source target")
        path.symlink_to(target)
    workers = c.handoff / "producer/workflows/components/workers"
    code = "from pathlib import Path; import json,sys; sys.path.insert(0,sys.argv[1]); import prelude_sft_prepare as n; print(json.dumps(n.inventory(Path(sys.argv[2]), exclude={'preparation.json','run'}, source_links=True)))"
    files = json.loads(subprocess.check_output([sys.executable, "-B", "-c", code, str(workers), str(c.native)], text=True))
    prepared = json.loads((c.native / "preparation.json").read_text())
    prepared["files"] = files
    prepared["preparation_id"] = digest({k: v for k, v in prepared.items() if k != "preparation_id"})[7:]
    write(c.native / "preparation.json", prepared)
    write(c.handoff / "native-preparation.json", prepared)
    manifest = json.loads((c.handoff / "manifest.json").read_text())
    manifest["native_preparation_id"] = prepared["preparation_id"]
    write(c.handoff / "manifest.json", manifest)
    refresh_handoff(c.handoff)
    link = c.native / "megatron/.agents/skills"
    if fault in ("retarget", "escape", "broken", "loop", "replaced"):
        link.unlink()
        if fault == "replaced":
            link.write_text("different regular file")
        else:
            link.symlink_to({"retarget": "../AGENTS.md", "escape": str(c.handoff), "broken": "../missing", "loop": "skills"}[fault])
    elif fault == "outside-native":
        (c.native / "alias").symlink_to("megatron/AGENTS.md")
    elif fault == "unlisted":
        (c.native / "megatron/unlisted.txt").write_text("not prepared")
    elif fault == "missing":
        (c.native / "megatron/source.py").unlink()
    elif fault == "mutable-run":
        (c.native / "run/untrusted-link").symlink_to(c.handoff)
        (c.native / "run/live.log").write_text("mutable output must not be inventoried")
    if fault in (None, "mutable-run"):
        assert service.run_communication(c.handoff, c.output, "42")["status"] == "passed"
    else:
        with pytest.raises((HubError, OSError)):
            service.run_communication(c.handoff, c.output, "42")
        assert not c.state["calls"]


@pytest.mark.parametrize("fault", ["step", "restart", "permanent", "prepare", "rank-process"])
def test_recovery_guidance_distinguishes_unrecoverable_identity_and_failure(communication, fault):
    c = communication
    if fault == "step":
        c.actual["scheduler"].update(step=None, step_error="synthetic missing step")
        c.state["process_failure"] = "launch"
    elif fault == "restart":
        del c.actual["scheduler"]["allocation"]["restart_count"]
    elif fault == "permanent":
        c.state.update(terminal_errors=1, terminal_code="execution_terminal")
    elif fault == "prepare":
        c.state["process_failure"] = "prepare"
    else:
        c.state.update(process_failure="launch", status="failed")
    if fault == "prepare":
        with pytest.raises(HubError):
            service.run_communication(c.handoff, c.output, "42")
        result = service.status_communication(c.output)
    else:
        result = service.run_communication(c.handoff, c.output, "42")
    assert result["status"] != "passed"
    assert "fresh CHECK" in result["next"] or "resolve the reported error" in result["next"]
    if fault in ("step", "restart"):
        assert service.finish_communication(c.output, "79") == result
        assert not c.state["observed"]
    if fault == "permanent":
        assert "execution_terminal" in result["reason"]


@pytest.mark.parametrize("fault", ["copied-path", "borrowed-diagnostic", "missing-counts"])
def test_status_joins_reports_and_does_not_invent_counts(communication, fault):
    c = communication
    service.run_communication(c.handoff, c.output, "42")
    result_path = next((c.output / "collections").glob("*/result.json"))
    record = service._record(result_path)
    report = Path(record["report"])
    data = json.loads(report.read_text())
    if fault == "copied-path":
        copied = c.output / "borrowed.json"
        copied.write_bytes(report.read_bytes())
        record["report"] = str(copied)
    else:
        if fault == "borrowed-diagnostic":
            data["diagnostic_id"] = "borrowed"
        else:
            data.pop("ranks")
            data.pop("edges")
        write(report, data)
        record["report_pin"] = _file_pin(report)
    write(result_path, record)
    Path(str(result_path) + ".sha256").write_text(digest(record))
    if fault == "missing-counts":
        result = service.status_communication(c.output)
        assert result["payload_checks"] is None and result["cross_host_edges"] is None
    else:
        with pytest.raises(HubError):
            service.status_communication(c.output)


@pytest.mark.parametrize("allocation,monitor", [("invalid", None), ("42", "unsupported-monitor")])
def test_invalid_launch_options_do_not_consume_check(communication, allocation, monitor):
    c = communication
    with pytest.raises(HubError):
        service.run_communication(c.handoff, c.output, allocation, expected_monitor=monitor)
    assert not c.output.exists() and not c.state["calls"]


def test_reconstruction_isolates_git_overrides_and_status_requires_report_parent(communication, monkeypatch):
    c = communication
    monkeypatch.setenv("GIT_DIR", str(c.output.parent / "wrong-git-dir"))
    monkeypatch.setenv("GIT_WORK_TREE", str(c.native))
    service.run_communication(c.handoff, c.output, "42")
    (c.output / "diagnostic/request.json").unlink()
    with pytest.raises(HubError, match="request is missing"):
        service.status_communication(c.output)


def test_unlisted_handoff_directory_link_is_refused(communication):
    c = communication
    (c.handoff / "unlisted-directory-link").symlink_to(c.native)
    with pytest.raises(HubError, match="unlisted"):
        service.run_communication(c.handoff, c.output, "42")
    assert not c.state["calls"]
