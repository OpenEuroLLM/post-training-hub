"""CPU qualification of exact runtime/interpreter/source boundaries; never GPU proof."""

import json
from pathlib import Path
import sys

import pytest

from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.errors import HubError
from prelude_hub.pinned_files import file_entry
from test_prime_rl_postrun_entrypoint import (
    assembled as assembled_fixture,
    run,
    repin,
    configure_cluster,
)
from test_prime_rl_postrun import save


@pytest.fixture
def assembled(tmp_path):
    return assembled_fixture.__wrapped__(tmp_path)


@pytest.fixture
def bound_runtime(assembled):
    native = assembled["native"]
    (native / "scripts/parity_diagnostics/checkpoint_audit/inspect_optimizer.py").write_text(
        "# synthetic inspector origin\n"
    )
    module = native / "prime_rl/utils/sampler_readback.py"
    module.parent.mkdir(parents=True)
    module.write_text("# synthetic sampler origin\n")
    wrapper = Path(runtime.__file__).resolve()
    assembled["profile"]["pinned_files"][str(wrapper)] = file_entry(wrapper)
    interpreter = str(Path(sys.executable))
    for role, spec in assembled["profile"]["stages"].items():
        spec["argv_prefix"] = [
            sys.executable,
            str(wrapper),
            "--stage",
            role,
            "--stage-directory",
            "{stage_directory}",
            "--interpreter",
            interpreter,
            "--interpreter-sha256",
            runtime._sha(Path(interpreter).resolve()),
            "--",
            interpreter,
            "-B",
        ]
    repin(assembled)
    return assembled


def test_real_cpu_bootstrap_records_and_requires_interpreter_and_owner_source_proof(bound_runtime):
    result = run(bound_runtime)
    assert result["status"] == "complete" and result["simulation"] is True
    for role in entry._ROLES:
        directory = bound_runtime["output"] / "execution" / role
        report = json.loads((directory / "runtime/runtime.json").read_text())
        assert report["device_identity_verified"] is False
        assert report["interpreter_sha256"] == runtime._sha(Path(sys.executable).resolve())
        assert (
            json.loads((directory / "runtime-verification.json").read_text())[
                "interpreter_source_verified"
            ]
            is True
        )
        assert all((directory / "runtime" / name).is_dir() for name in ("home", "cache", "tmp"))


def test_fake_slurm_gpu_ordinals_are_forwarded_without_comparing_index_spaces(
    bound_runtime, tmp_path, monkeypatch
):
    configure_cluster(bound_runtime, tmp_path, monkeypatch)
    for role in ("readback", "evaluation"):
        bound_runtime["profile"]["stages"][role]["resources"]["gpus"] = 1
    save(bound_runtime["bindings"], bound_runtime["profile"])
    mode = {
        "environment": {
            "ROCR_VISIBLE_DEVICES": "5",
            "HIP_VISIBLE_DEVICES": "0",
            "GPU_DEVICE_ORDINAL": "0",
        }
    }
    save(tmp_path / "mode.json", mode)
    bound_runtime["inference"].write_text(
        '[env_vars]\nHIP_VISIBLE_DEVICES="0"\nGPU_DEVICE_ORDINAL="0"\nROCR_VISIBLE_DEVICES="5"\n'
    )
    result = run(bound_runtime, allocation="42")
    assert result["simulation"] is True
    directory = bound_runtime["output"] / "execution/readback/runtime"
    report = json.loads((directory / "runtime.json").read_text())
    assert report["inherited_selectors"]["ROCR_VISIBLE_DEVICES"] == "5"
    assert report["native_configured_selectors"]["HIP_VISIBLE_DEVICES"] == "0"
    assert report["device_identity_verified"] is False
    audit = json.loads(
        (bound_runtime["output"] / "execution/audit/runtime/runtime.json").read_text()
    )
    assert not any(audit["inherited_selectors"].values())


@pytest.mark.parametrize("fault", ["hash", "missing-origin", "unowned-origin", "physical-selector"])
def test_bootstrap_blocks_wrong_interpreter_or_unretained_owner_before_native_work(
    bound_runtime, fault, monkeypatch
):
    if fault == "hash":
        prefix = bound_runtime["profile"]["stages"]["audit"]["argv_prefix"]
        prefix[prefix.index("--interpreter-sha256") + 1] = "a" * 64
    elif fault == "missing-origin":
        (
            bound_runtime["native"]
            / "scripts/parity_diagnostics/checkpoint_audit/inspect_optimizer.py"
        ).unlink()
    elif fault == "unowned-origin":
        external = bound_runtime["attempt"] / "external-modules"
        (external / "oellm").mkdir(parents=True)
        (external / "oellm/posttrain_retention.py").write_text(
            "raise RuntimeError('must never execute')"
        )
        bound_runtime["profile"]["site"]["environment"]["PYTHONPATH"] = (
            str(external) + ":" + str(bound_runtime["native"])
        )
    else:
        bound_runtime["inference"].write_text('[env_vars]\nROCR_VISIBLE_DEVICES="other"\n')
    repin(bound_runtime)
    with pytest.raises(HubError):
        run(bound_runtime)
    assert not (bound_runtime["output"] / "postrun/result.json").exists()
    role = (
        "evaluation"
        if fault == "unowned-origin"
        else "readback"
        if fault == "physical-selector"
        else "audit"
    )
    assert not (bound_runtime["output"] / "postrun" / role / "report.json").exists()


def test_runtime_prefix_declares_namespace_and_rejects_double_container_owner(bound_runtime):
    prefix = bound_runtime["profile"]["stages"]["audit"]["argv_prefix"]
    assert runtime.deferred_interpreter(prefix, "audit") == sys.executable
    bad = list(prefix)
    bad[bad.index("--stage-directory") + 1] = "/shared/fixed-cache"
    with pytest.raises(ValueError, match="fresh"):
        runtime.deferred_interpreter(bad, "audit")
    bound_runtime["profile"]["site"].update(scheduler="slurm", container="/image.sif")
    save(bound_runtime["bindings"], bound_runtime["profile"])
    with pytest.raises(HubError, match="ownership"):
        run(bound_runtime, allocation="42")
    assert not bound_runtime["output"].exists()
