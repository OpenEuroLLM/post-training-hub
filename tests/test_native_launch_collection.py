"""Generated launcher process evidence, with only GPU/native trainer seams shimmed."""

import json
import os
from pathlib import Path
import subprocess
import time

import pytest

from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from prelude_hub.native_training import collect_training
from test_campaign import inputs as inputs, native_launcher as native_launcher
from test_consumer import tokenizer as tokenizer


def native_script(output, tail="", *, create_run=True, simulation=True):
    manifest = json.loads((output / "manifest.json").read_text())
    if simulation is True:
        manifest["simulation"] = True
        manifest["handoff_id"] = digest(
            {key: value for key, value in manifest.items() if key != "handoff_id"}
        )
        (output / "manifest.json").write_bytes(canonical_json(manifest))
    run = Path(manifest["run_directory"])
    script = f"import json, pathlib, sys\nrun = pathlib.Path({str(run)!r})\n"
    if create_run:
        script += f"""
run.mkdir()
(run / 'config.yaml').write_bytes(pathlib.Path({str(output / "config.yaml")!r}).read_bytes())
checkpoint = run / 'checkpoints/checkpoint-2'
checkpoint.mkdir(parents=True)
for name, value in {{'config.json': {{'model_type': 'fixture'}}, 'trainer_state.json': {{'global_step': 2}},
                    'tokenizer.json': {{'version': '1.0'}}, 'tokenizer_config.json': {{'tokenizer_class': 'fixture'}}}}.items():
    (checkpoint / name).write_text(json.dumps(value))
(checkpoint / 'model.safetensors').write_bytes(b'synthetic native boundary fixture')
(run / 'checkpoints/train_results.json').write_text(json.dumps({{'train_loss': 1.0}}))
"""
    script += tail + "\n"
    (Path(manifest["local_paths"]["post_training_checkout"]) / "scripts/train.py").write_text(
        script
    )
    return run


@pytest.mark.parametrize(
    "tail,code",
    [
        ("", 0),
        ("raise SystemExit()", 0),
        ("raise SystemExit(7)", 7),
        ("raise SystemExit('training stopped')", 1),
        ("raise RuntimeError('trainer broke')", 1),
        ("raise KeyboardInterrupt()", -2),
        ("raise SystemExit(-1)", 255),
    ],
)
def test_native_exit_produces_bound_atomic_receipt_and_collection(native_launcher, tail, code):
    args, env, handoff, _ = native_launcher
    run = native_script(handoff, tail)
    process = subprocess.run(args, env=env, capture_output=True, text=True)
    assert process.returncode == code
    receipt = json.loads((run / "process-result.json").read_text())
    assert receipt["schema_version"] == 2
    assert receipt["exit_code"] == code and receipt["run_directory"] == str(run)
    assert receipt["simulation"] is True
    result = collect_training(handoff, handoff.parent / "collected")
    assert result["status"] == ("completed" if code == 0 else "failed")
    assert result["simulation"] is True and result["release_eligible"] is False
    assert result["runtime"] is None and result["consumption"]["rows"] is None
    assert not list(run.glob(".pending-process-*"))


def test_success_without_simulation_declaration_stays_unknown(native_launcher):
    args, env, handoff, _ = native_launcher
    run = native_script(handoff, simulation=None)
    process = subprocess.run(args, env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert json.loads((run / "process-result.json").read_text())["simulation"] is None
    assert collect_training(handoff, handoff.parent / "collected")["simulation"] is None


def test_failure_before_run_creation_has_discoverable_fallback_and_no_retry(native_launcher):
    args, env, handoff, _ = native_launcher
    run = native_script(handoff, "raise RuntimeError('before setup')", create_run=False)
    first = subprocess.run(args, env=env, capture_output=True, text=True)
    assert first.returncode == 1 and not run.exists()
    fallback = run.parent / ("." + run.name + ".process-result.json")
    before = fallback.read_bytes()
    second = subprocess.run(args, env=env, capture_output=True, text=True)
    assert second.returncode != 0 and "process result already exists" in second.stderr
    assert fallback.read_bytes() == before
    result = collect_training(handoff, handoff.parent / "collected")
    assert result["status"] == "failed" and result["execution"]["exit_code"] == 1
    assert not run.exists() and not list(run.parent.glob(".pending-process-*"))


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_native_created_receipt_never_gets_overwritten(native_launcher, kind):
    args, env, handoff, _ = native_launcher
    outside = handoff.parent / "foreign.txt"
    outside.write_text("foreign evidence")
    tail = (
        "(run / 'process-result.json').write_text('existing receipt')"
        if kind == "file"
        else f"(run / 'process-result.json').symlink_to({str(outside)!r})"
    )
    run = native_script(handoff, tail)
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "FileExistsError" in result.stderr
    assert (run / "process-result.json").read_text() == (
        "existing receipt" if kind == "file" else "foreign evidence"
    )
    assert outside.read_text() == "foreign evidence"
    assert not list(run.glob(".pending-process-*"))


def test_active_native_writer_blocks_second_launcher_and_collector(native_launcher):
    args, env, handoff, _ = native_launcher
    run = native_script(handoff, "(run / 'ready').write_text('ready')\nsys.stdin.readline()")
    process = subprocess.Popen(
        args,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15
        while (
            not (run / "ready").exists() and process.poll() is None and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        assert (run / "ready").exists()
        assert not (run / "process-result.json").exists()
        competing = subprocess.run(args, env=env, capture_output=True, text=True)
        assert competing.returncode != 0 and "already owned" in competing.stderr
        with pytest.raises(HubError, match="owns this run"):
            collect_training(handoff, handoff.parent / "collected")
        stdout, stderr = process.communicate("continue\n", timeout=15)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
    assert collect_training(handoff, handoff.parent / "collected")["status"] == "completed"


def test_abrupt_exit_leaves_execution_unknown(native_launcher):
    args, env, handoff, _ = native_launcher
    run = native_script(handoff, "import os\nos._exit(9)")
    process = subprocess.run(args, env=env, capture_output=True, text=True)
    assert process.returncode == 9 and not (run / "process-result.json").exists()
    result = collect_training(handoff, handoff.parent / "collected")
    assert result["status"] == "partial" and result["execution"] is None


def test_receipt_publication_does_not_follow_replaced_output_parent(native_launcher):
    args, env, handoff, _ = native_launcher
    outside = handoff.parent / "outside"
    outside.mkdir()
    native_script(
        handoff,
        f"run.parent.rename(run.parent.with_name('old-output'))\nrun.parent.symlink_to({str(outside)!r})",
        create_run=False,
    )
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "NotADirectoryError" in result.stderr
    assert list(outside.iterdir()) == []


def test_collection_rejects_two_process_receipt_locations(native_launcher):
    args, env, handoff, _ = native_launcher
    run = native_script(handoff)
    process = subprocess.run(args, env=env, capture_output=True, text=True)
    assert process.returncode == 0
    fallback = run.parent / ("." + run.name + ".process-result.json")
    fallback.write_bytes((run / "process-result.json").read_bytes())
    with pytest.raises(HubError, match="Both run and fallback"):
        collect_training(handoff, handoff.parent / "collected")


@pytest.mark.parametrize("kind", ["symlink", "fifo"])
def test_unsafe_ownership_lock_fails_before_native_invocation(native_launcher, kind):
    args, env, handoff, _ = native_launcher
    run = native_script(handoff)
    lock = run.parent / ("." + run.name + ".handoff.lock")
    if kind == "symlink":
        outside = handoff.parent / "foreign-lock"
        outside.write_text("preserve")
        lock.symlink_to(outside)
    else:
        os.mkfifo(lock)
    process = subprocess.run(args, env=env, capture_output=True, text=True, timeout=10)
    assert process.returncode != 0 and not run.exists()
    if kind == "symlink":
        assert outside.read_text() == "preserve"
    else:
        assert "must be a regular file" in process.stderr
