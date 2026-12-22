"""Opt-in real native CPU checkpoint producer → Hub recovery runtime handoff.

Run with the pinned native repository and its CPU dependencies on PYTHONPATH.
Uses real four-rank Gloo/DTensor/DCP and native stopped-task records. Policy/judge
readiness providers remain CPU fixtures; the composed attempts intentionally fail.
Pinned sitecustomize substitutes native commands with CPU fixture commands for
lifecycle revalidation and filters the installed namespace through a read-only
dependency view. The Hub scheduler is local/simulated. This does not qualify a
successful full completion, GPUs, NCCL, or model fit.
"""

import json
from pathlib import Path
import sys

from tests.unit import test_checkpoint_recovery as native
from tests.unit.test_checkpoint_recovery import documents, native_documents, recipe  # noqa: F401
from tests.unit.test_checkpoint_recovery import recovery_inputs as recovery_inputs

from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.prime_rl_component_completion import preparation
from prelude_hub.prime_rl_resume import _prepare
from prelude_hub.pinned_files import file_entry


def test_real_four_rank_native_state_to_hub_bounded_recovery_stage(
    recovery_inputs,
    tmp_path,
    monkeypatch,
):
    # The native test itself checks distinct capture/restore process groups,
    # per-rank optimizer/scheduler/Progress/RNG continuation and fresh services.
    native.test_real_failed_prepared_supervisors_produce_sealable_lifecycle(
        recovery_inputs, tmp_path, monkeypatch, trainer_ranks=4
    )
    source = Path(native.__file__).resolve().parents[2]
    old = tmp_path / "managed"
    assert json.loads((old / "run-completion.json").read_text())["status"] == "failed"
    python = str(Path(sys.executable).resolve())
    # Build a read-only dependency view without the environment's older installed
    # prime_rl namespace. Never modify the environment or loosen owner checks.
    dependency_view = tmp_path / "runtime-dependencies"
    dependency_view.mkdir()
    site_roots = [Path(value) for value in sys.path if value.endswith("site-packages")]
    for site_root in site_roots:
        for item in site_root.iterdir():
            if item.name != "prime_rl" and not (dependency_view / item.name).exists():
                (dependency_view / item.name).symlink_to(item, target_is_directory=item.is_dir())
    bootstrap = tmp_path / "sitecustomize.py"
    bootstrap.write_text(
        "import sys\n"
        "sys.path[:]=[p for p in sys.path if not p.endswith('site-packages')]\n"
        f"sys.path.insert(0, {str(dependency_view)!r})\n"
        "from prime_rl.utils import run_prepared_components\n"
        "from tests.unit.checkpoint_recovery_services_cpu import cpu_commands\n"
        "run_prepared_components.commands=cpu_commands\n"
    )
    spec = {
        "argv_prefix": [python, "-B"],
        "resources": {"nodes": 1, "gpus": 0, "cpus": 1, "memory_mb": 4096},
        "timeout_seconds": 180,
    }
    profile = {
        "schema_version": 1,
        "site": {
            "schema_version": 1,
            "name": "native-recovery-cpu",
            "scheduler": "local",
            "work_root": str(tmp_path),
            "storage_root": str(tmp_path),
            "environment": {
                "PYTHONPATH": ":".join([str(tmp_path), *sys.path]),
                "OMP_NUM_THREADS": "1",
            },
        },
        "controller_environment": {},
        "pinned_files": {python: file_entry(Path(python)), str(bootstrap): file_entry(bootstrap)},
        "source_roots": {str(source): entry._inventory(source, links=True)},
        "stages": {"recovery": spec, "training": {**spec, "native_timeout_seconds": 120}},
    }
    profile["stages"]["recovery"]["argv_prefix"] = [
        python,
        "-B",
        str(Path(runtime.__file__).resolve()),
        "--stage",
        "recovery",
        "--stage-directory",
        "{stage_directory}",
        "--interpreter",
        python,
        "--interpreter-sha256",
        runtime._sha(python),
        "--",
        python,
        "-B",
    ]
    bindings = tmp_path / "hub-profile.json"
    bindings.write_text(json.dumps(profile))
    output = tmp_path / "hub-restored"
    operation = _prepare(old, 2, output, bindings, None)
    result = json.loads((operation / "result.json").read_text())
    assert (
        result["status"] == "prepared" and result["simulation"] is True and result["runtime_proofs"]
    )
    handoff = json.loads((output / "handoff.json").read_text())
    assert preparation(handoff, output)["recovery"]["resume_step"] == 2
    document = json.loads((output / "recovery.json").read_text())
    assert document == json.loads((operation / "recovery.json").read_text())
    retained = document["restore"]
    assert retained["source"]["directory"] == str(old)
    assert len(retained["trainer"]["rank_receipts"]) == 4
    assert retained["rng"]["kind"] == "directory"
    assert retained["judge_parent"]["kind"] == "directory"
    assert json.loads((output / "parent.json").read_text()) == json.loads(
        (old / "parent.json").read_text()
    )
    assert not (output / "run").exists()
