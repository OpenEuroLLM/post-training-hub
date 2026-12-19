"""Real shared-filesystem locks and shell guards; native GPU work is a fixture."""
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

import pytest
import yaml

from prelude_hub import campaign, native_handoff as nh
from prelude_hub.errors import HubError
from prelude_hub.native_training import _run_lock, collect_training
from test_native_handoff import finish, inputs as inputs, native as native, tokenizer as tokenizer, write_yaml


@pytest.fixture
def multiple(native, tmp_path):
    path, binding, output = native
    site = tmp_path / "site.yaml"
    value = yaml.safe_load(site.read_text())
    value["slurm"]["num_nodes"] = 2
    write_yaml(site, value)
    recipe_path = path.parent / "configs/sft-native.yaml"
    recipe = yaml.safe_load(recipe_path.read_text())
    recipe["training"]["effective_batch_size"] = 16
    write_yaml(recipe_path, recipe)
    result = campaign.prepare_campaign(path, binding, output)
    assert "flock --shared" in (output / "worker-guard.sh").read_text()
    return native, result, nh._verify_handoff(output)


def worker_environment(node, step="3", **changes):
    return {**os.environ, "SLURM_JOB_ID": "42", "SLURM_STEP_ID": step, "SLURM_RESTART_COUNT": "0", "SLURM_NODEID": str(node), "SLURM_STEP_NUM_NODES": "2", "SLURM_STEP_NUM_TASKS": "2", "SLURM_PROCID": str(node), "SLURM_LOCALID": "0", "SLURMD_NODENAME": f"node{node}", **changes}


def launch(result, node, step="3", **changes):
    return subprocess.run(result["argv"], env=worker_environment(node, step, **changes), check=False).returncode


def wait_file(path):
    deadline = time.monotonic() + 10
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert path.exists(), path


def test_workers_share_only_one_step_and_each_rank_is_single_use(multiple, tmp_path):
    _, result, manifest = multiple
    assert launch(result, 0) == 0
    assert launch(result, 1, step="4") == 74
    assert launch(result, 1) == 0
    assert launch(result, 0) == 74
    assert launch(result, 1) == 74
    assert os.readlink(Path(manifest["execution_directory"]) / "claimed-step") == "42.3.r0"


@pytest.mark.parametrize("restart,expected", [(None, "0"), ("", "0"), ("0", "0"), ("2", "2")])
def test_native_child_receives_exact_restart_used_by_worker_claim(multiple, tmp_path, restart, expected):
    _, result, manifest = multiple
    # Replace only native GPU work. Exercise the actual prepared guard and lease.
    boundary = tmp_path / "record-scheduler.sh"
    boundary.write_text(
        'printf "%s\\n" "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$SLURM_RESTART_COUNT" '
        '> "' + str(tmp_path) + '/observed-$SLURM_NODEID"\n'
    )
    argv = [*result["argv"][:-1], str(boundary)]
    for node in range(2):
        environment = worker_environment(node)
        if restart is None:
            environment.pop("SLURM_RESTART_COUNT")
        else:
            environment["SLURM_RESTART_COUNT"] = restart
        assert subprocess.run(argv, env=environment, check=False).returncode == 0
        assert (tmp_path / f"observed-{node}").read_text().splitlines() == ["42", "3", expected]
        claim = Path(manifest["execution_directory"]) / f"claimed-node-{node}" / "start"
        assert claim.read_text().splitlines()[0] == f"42.3.r{expected}"
    assert os.readlink(Path(manifest["execution_directory"]) / "claimed-step") == f"42.3.r{expected}"


@pytest.mark.parametrize("restart", ["00", "01", "+1", "1 ", " 1", "1\n", "${value}"])
def test_noncanonical_restart_cannot_reach_native_child(multiple, tmp_path, restart):
    _, result, manifest = multiple
    boundary = tmp_path / "must-not-run.sh"
    boundary.write_text('touch "' + str(tmp_path / "child-started") + '"\n')
    argv = [*result["argv"][:-1], str(boundary)]
    assert subprocess.run(argv, env=worker_environment(0, SLURM_RESTART_COUNT=restart), check=False).returncode == 76
    assert not (tmp_path / "child-started").exists()
    assert not (Path(manifest["execution_directory"]) / "claimed-step").is_symlink()


def test_workers_cannot_join_an_attempt_with_a_different_restart(multiple):
    _, result, manifest = multiple
    assert launch(result, 0, SLURM_RESTART_COUNT="2") == 0
    assert launch(result, 1, SLURM_RESTART_COUNT="0") == 74
    assert not (Path(manifest["execution_directory"]) / "claimed-node-1").exists()
    assert launch(result, 1, SLURM_RESTART_COUNT="2") == 0
    assert os.readlink(Path(manifest["execution_directory"]) / "claimed-step") == "42.3.r2"


def test_restart_export_failure_stops_before_claim_or_native_child(multiple, tmp_path):
    _, result, manifest = multiple
    startup = tmp_path / "startup.sh"
    startup.write_text("readonly SLURM_RESTART_COUNT=''\n")
    boundary = tmp_path / "must-not-run.sh"
    boundary.write_text('touch "' + str(tmp_path / "child-started") + '"\n')
    argv = [*result["argv"][:-1], str(boundary)]
    outcome = subprocess.run(argv, env=worker_environment(0, BASH_ENV=str(startup)),
                             check=False, capture_output=True, text=True)
    assert outcome.returncode == 76
    assert "readonly variable" in outcome.stderr
    assert not (tmp_path / "child-started").exists()
    execution = Path(manifest["execution_directory"])
    assert not (execution / "claimed-step").is_symlink()
    assert not (execution / "claimed-node-0").exists()


@pytest.mark.parametrize("changes", [
    {"SLURM_JOB_ID": ""}, {"SLURM_STEP_ID": "batch"}, {"SLURM_NODEID": "x"},
    {"SLURM_NODEID": "00", "SLURM_PROCID": "00"},
    {"SLURM_NODEID": "2", "SLURM_PROCID": "2"},
    {"SLURM_STEP_NUM_NODES": "1"}, {"SLURM_PROCID": "1"}, {"SLURM_LOCALID": "1"},
    {"SLURM_STEP_NUM_TASKS": "4"}, {"SLURM_RESTART_COUNT": "-1"}, {"SLURM_HET_SIZE": "2"},
])
def test_worker_rejects_wrong_topology_before_any_claim(multiple, changes):
    _, result, manifest = multiple
    assert launch(result, 0, **changes) == 76
    assert not (Path(manifest["execution_directory"]) / "claimed-step").is_symlink()


def test_live_workers_block_collection_until_the_last_node_exits(multiple, tmp_path):
    (path, binding, output), result, manifest = multiple
    fixture = tmp_path / "native-process.sh"
    fixture.write_text('touch "$1/started-$SLURM_NODEID"; while [ ! -f "$1/stop-$SLURM_NODEID" ]; do sleep 0.02; done\n')
    # Test the exact lease/guard argv while replacing only the native work boundary.
    argv = list(result["argv"])
    wrapper = tmp_path / "native-boundary.sh"
    wrapper.write_text(f'exec bash "{fixture}" "{tmp_path}"\n')
    argv[-1] = str(wrapper)
    workers = [subprocess.Popen(argv, env=worker_environment(node), start_new_session=True) for node in range(2)]
    run = Path(manifest["run_directory"])
    try:
        for node in range(2):
            wait_file(tmp_path / f"started-{node}")
        with pytest.raises(HubError, match="owns this run"):
            collect_training(output, tmp_path / "blocked-collection")
        (tmp_path / "stop-0").touch()
        assert workers[0].wait(timeout=10) == 0
        with pytest.raises(HubError, match="owns this run"):
            with _run_lock(run):
                pass
        (tmp_path / "stop-1").touch()
        assert workers[1].wait(timeout=10) == 0
        with _run_lock(run):
            pass
    finally:
        for worker in workers:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=10)


def test_delayed_worker_cannot_join_after_a_collected_attempt_was_superseded(multiple, tmp_path):
    (path, binding, output), result, manifest = multiple
    assert launch(result, 0) == 0
    # The controller has stopped its incomplete step and retains the failed receipt.
    report = finish(output, tmp_path / "partial-step", exit_code=1)
    assert report["status"] == "failed" and not report["attempt_workers"]["all_nodes_completed"]
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    campaign.prepare_campaign(path, binding, tmp_path / "resumed")
    assert launch(result, 1) == 75
    assert not (Path(manifest["execution_directory"]) / "claimed-node-1").exists()


def test_controller_death_leaves_the_active_worker_lease(multiple, tmp_path):
    (_, _, output), result, manifest = multiple
    boundary = tmp_path / "native-boundary.sh"
    boundary.write_text(f'touch "{tmp_path}/worker-started"; while [ ! -f "{tmp_path}/stop-worker" ]; do sleep 0.02; done\n')
    argv = list(result["argv"])
    argv[-1] = str(boundary)
    command_file = tmp_path / "command.json"
    command_file.write_text(json.dumps(argv))
    pid_file = tmp_path / "worker.pid"
    controller = subprocess.Popen([sys.executable, "-c", 'import json,pathlib,subprocess,sys,time; p=subprocess.Popen(json.loads(pathlib.Path(sys.argv[1]).read_text()),start_new_session=True); pathlib.Path(sys.argv[2]).write_text(str(p.pid)); time.sleep(60)', str(command_file), str(pid_file)], env=worker_environment(0))
    worker_pid = None
    try:
        wait_file(tmp_path / "worker-started")
        wait_file(pid_file)
        worker_pid = int(pid_file.read_text())
        controller.kill()
        controller.wait(timeout=10)
        with pytest.raises(HubError, match="owns this run"):
            with _run_lock(Path(manifest["run_directory"])):
                pass
        (tmp_path / "stop-worker").touch()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                with _run_lock(Path(manifest["run_directory"])):
                    break
            except HubError:
                time.sleep(0.02)
        else:
            pytest.fail("Worker did not release its lease after native exit")
    finally:
        if controller.poll() is None:
            controller.kill()
            controller.wait(timeout=10)
        if worker_pid is not None:
            try:
                os.killpg(worker_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("claims", [[], [0], [0, 1]])
def test_multinode_collection_does_not_complete_without_every_node(multiple, tmp_path, claims):
    from test_native_training import write_run
    (_, _, output), result, manifest = multiple
    run = Path(manifest["run_directory"])
    saved = tmp_path / "frozen"
    run.rename(saved)
    write_run(output, run, receipt=False)
    shutil.copyfile(saved / "config.yaml", run / "config.yaml")
    for directory in ("src", "scripts"):
        shutil.copytree(saved / directory, run / directory)
    for node in claims:
        assert launch(result, node) == 0
    report = finish(output, tmp_path / "collection")
    assert report["status"] == ("completed" if claims == [0, 1] else "partial" if claims else "not_started")
    assert report["attempt_workers"]["all_nodes_completed"] is (claims == [0, 1])
    for node in claims:
        relative = f"execution/workers/claimed-node-{node}/start"
        assert (tmp_path / "collection" / relative).is_file()
        assert report["retained_files"][relative]["sha256"]


def test_exclusive_preparation_blocks_all_worker_nodes(multiple):
    _, result, manifest = multiple
    with _run_lock(Path(manifest["run_directory"])):
        assert launch(result, 0) == launch(result, 1) == 73


@pytest.mark.parametrize("change", ["step", "extra-node", "symlink-node", "regular-node"])
def test_corrupt_worker_markers_cannot_supply_complete_worker_evidence(multiple, tmp_path, change):
    from prelude_hub.native_training import _attempt_workers
    (_, _, output), result, manifest = multiple
    for node in range(2):
        assert launch(result, node) == 0
    execution = Path(manifest["execution_directory"])
    if change == "step":
        (execution / "claimed-step").unlink()
        (execution / "claimed-step").symlink_to("foreign-step")
    elif change == "extra-node":
        (execution / "claimed-node-2").mkdir()
    else:
        node = execution / "claimed-node-1"
        shutil.rmtree(node)
        if change == "symlink-node":
            node.symlink_to(execution / "claimed-node-0", target_is_directory=True)
        else:
            node.write_text("not a directory")
    assert not _attempt_workers(manifest, yaml.safe_load((output / "config.yaml").read_text()), None)["all_nodes_completed"]


@pytest.mark.parametrize("started", [False, True])
def test_guard_refusal_after_another_worker_started_is_partial_failure(multiple, tmp_path, started):
    (_, _, output), result, _ = multiple
    if started:
        assert launch(result, 0) == 0
    report = finish(output, tmp_path / "collection", exit_code=74)
    assert report["status"] == ("failed" if started else "not_started")


@pytest.mark.parametrize("code", [73, 74, 75, 76])
def test_native_exit_codes_are_failures_after_worker_start(multiple, tmp_path, code):
    (_, _, output), result, manifest = multiple
    boundary = tmp_path / "native-exit.sh"
    boundary.write_text(f"exit {code}\n")
    altered = {**result, "argv": [*result["argv"][:-1], str(boundary)]}
    assert launch(altered, 0) == code
    assert (Path(manifest["execution_directory"]) / "claimed-node-0/exit").read_text() == f"{code}\n"
    assert finish(output, tmp_path / "collection", code)["status"] == "failed"


def test_requeued_step_cannot_reuse_an_unclaimed_node(multiple):
    _, result, _ = multiple
    assert launch(result, 0) == 0
    assert launch(result, 1, SLURM_RESTART_COUNT="1") == 74


@pytest.mark.parametrize("linked", [False, True])
def test_step_binding_never_writes_inside_an_existing_directory(multiple, tmp_path, linked):
    _, result, manifest = multiple
    marker = Path(manifest["execution_directory"]) / "claimed-step"
    target = tmp_path / "foreign-directory"
    target.mkdir()
    if linked:
        marker.symlink_to(target, target_is_directory=True)
    else:
        marker.mkdir()
        target = marker
    assert launch(result, 0) == 74
    assert not list(target.iterdir())


@pytest.mark.parametrize("field,value", [("step_id", "9"), ("restart_count", 1)])
def test_terminal_receipt_must_bind_the_guarded_step(multiple, tmp_path, field, value):
    (_, _, output), result, manifest = multiple
    assert launch(result, 0) == 0
    finish(output, tmp_path / "first")
    receipt = Path(manifest["execution_directory"]) / "process-result.json"
    record = json.loads(receipt.read_text())
    record["scheduler"][field] = value
    receipt.write_text(json.dumps(record))
    with pytest.raises(HubError, match="different worker step"):
        collect_training(output, tmp_path / "foreign", execution_receipt=receipt)


def test_process_exit_without_terminal_accounting_never_unlocks_resume(multiple, tmp_path):
    (path, binding, output), result, manifest = multiple
    assert launch(result, 0) == launch(result, 1) == 0
    execution = Path(manifest["execution_directory"])
    receipt = execution / "process-result.json"
    receipt.write_text(json.dumps({"schema_version": 2, "kind": "native_process_result", "handoff_id": manifest["handoff_id"], "run_directory": manifest["run_directory"], "exit_code": 0, "simulation": True}))
    report = collect_training(output, tmp_path / "partial", execution_receipt=receipt)
    assert not report["attempt_workers"]["terminal_step_verified"]
    assert report["status"] == "partial" and not (execution / "collected.json").exists()
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    with pytest.raises(HubError, match="Collect the stopped"):
        campaign.prepare_campaign(path, binding, tmp_path / "blocked")
    finish(output, tmp_path / "terminal")
    campaign.prepare_campaign(path, binding, tmp_path / "resumed")


@pytest.mark.parametrize("corruption", ["missing-exit", "malformed-exit", "malformed-start", "wrong-host", "oversized"])
def test_incomplete_node_records_never_qualify_completion(multiple, corruption):
    from prelude_hub.native_training import _attempt_workers
    (_, _, output), result, manifest = multiple
    assert launch(result, 0) == launch(result, 1) == 0
    node = Path(manifest["execution_directory"]) / "claimed-node-1"
    if corruption == "missing-exit":
        (node / "exit").unlink()
    elif corruption == "malformed-exit":
        (node / "exit").write_text("999\n")
    elif corruption == "malformed-start":
        (node / "start").write_text("short\n")
    elif corruption == "wrong-host":
        value = (node / "start").read_text().splitlines()
        value[3] = "foreign-host"
        (node / "start").write_text("\n".join(value) + "\n")
    else:
        (node / "exit").write_bytes(b"0" * 5000)
    assert not _attempt_workers(manifest, yaml.safe_load((output / "config.yaml").read_text()), None)["all_nodes_completed"]


def test_term_keeps_shared_lease_until_native_child_finishes(multiple, tmp_path):
    _, result, manifest = multiple
    boundary = tmp_path / "signal-boundary.sh"
    boundary.write_text(f'trap \'touch "{tmp_path}/term-seen"\' TERM; touch "{tmp_path}/started"; while [ ! -f "{tmp_path}/release" ]; do sleep 0.02; done\n')
    argv = [*result["argv"][:-1], str(boundary)]
    worker = subprocess.Popen(argv, env=worker_environment(0), start_new_session=True)
    try:
        wait_file(tmp_path / "started")
        worker.terminate()
        wait_file(tmp_path / "term-seen")
        assert worker.poll() is None
        with pytest.raises(HubError, match="owns this run"):
            with _run_lock(Path(manifest["run_directory"])):
                pass
        (tmp_path / "release").touch()
        assert worker.wait(timeout=10) == 0
        assert (Path(manifest["execution_directory"]) / "claimed-node-0/exit").read_text() == "0\n"
    finally:
        if worker.poll() is None:
            os.killpg(worker.pid, signal.SIGKILL)
        worker.wait(timeout=10)


def test_collection_unlock_marker_is_atomic_and_retryable(multiple, tmp_path, monkeypatch):
    from prelude_hub import native_training
    (_, _, output), result, manifest = multiple
    assert launch(result, 0) == launch(result, 1) == 0
    marker = Path(manifest["execution_directory"]) / "collected.json"
    original = native_training.os.rename
    def interrupted(source, destination):
        if Path(destination) == marker:
            raise OSError("injected marker publication interruption")
        return original(source, destination)
    monkeypatch.setattr(native_training.os, "rename", interrupted)
    with pytest.raises(OSError, match="publication interruption"):
        finish(output, tmp_path / "interrupted")
    assert (tmp_path / "interrupted/report.json").is_file() and not marker.exists()
    monkeypatch.setattr(native_training.os, "rename", original)
    finish(output, tmp_path / "recovered")
    assert json.loads(marker.read_text())["report"] == str(tmp_path / "recovered/report.json")


def test_changed_worker_evidence_is_not_published(multiple, tmp_path, monkeypatch):
    from prelude_hub import native_training
    (_, _, output), result, _ = multiple
    assert launch(result, 0) == 0
    original = native_training._file_metadata
    def mutate(source, destination):
        if Path(source).name == "start":
            Path(source).write_text("changed during collection\n")
        return original(source, destination)
    monkeypatch.setattr(native_training, "_file_metadata", mutate)
    with pytest.raises(HubError, match="Worker evidence changed"):
        finish(output, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_unknown_guard_cannot_fall_back_to_legacy_completion(multiple):
    from prelude_hub.native_training import _attempt_workers
    (_, _, output), _, manifest = multiple
    with pytest.raises(HubError, match="Unsupported native worker guard"):
        _attempt_workers({**manifest, "worker_guard": "future@9"}, yaml.safe_load((output / "config.yaml").read_text()), None)


def test_even_partial_worker_hosts_must_match_the_terminal_step(multiple, tmp_path):
    (_, _, output), result, manifest = multiple
    assert launch(result, 0) == 0
    finish(output, tmp_path / "first", exit_code=1)
    receipt = Path(manifest["execution_directory"]) / "process-result.json"
    value = json.loads(receipt.read_text())
    value["scheduler"]["node_names"] = ["foreign"]
    receipt.write_text(json.dumps(value))
    with pytest.raises(HubError, match="Worker host is absent"):
        collect_training(output, tmp_path / "wrong-host", execution_receipt=receipt)
