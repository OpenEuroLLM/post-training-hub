"""Real reconstructed native/Hub config interfaces; synthetic CPU assets only."""

import copy
import importlib.util
import json
import os
import sys
import subprocess
import tomllib
from pathlib import Path
import pytest
import tomli_w
from prime_rl.utils.prepare_rl import prepare
from prime_rl.utils.prepare_components import prepare as components
from prime_rl.utils.attention_observer import ENVIRONMENT_KEYS, SOURCE_FILES
from prime_rl.utils.rl_observation import digest
from prelude_hub.prime_rl_component_completion import preparation
from prelude_hub.prime_rl_postrun_runtime import _cache_environment, _SELECTORS

HUB = Path(__file__).resolve().parents[2]
RECIPE = HUB / "models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval"


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, HUB / "integrations/prime-rl" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bindings_tool = load("native_bf16_bindings")
capture_tool = load("capture_native_bf16")


@pytest.fixture
def input_paths(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "config.json").write_text("{}")
    (parent / "model.safetensors").write_bytes(b"inert synthetic CPU fixture")
    (parent / "tokenizer.json").write_text("{}")
    assets = json.loads((RECIPE / "paths.example.json").read_text())
    assets["POLICY_MODEL"] = str(parent)
    runtime = {
        "packages": {},
        "sources": {name: "b" * 64 for names in SOURCE_FILES.values() for name in names},
        "torch": "synthetic",
        "hip": "synthetic",
        "environment": {name: None for name in ENVIRONMENT_KEYS},
        "device_name": "synthetic",
        "capability": [9, 0],
        "gcn_arch": "gfx90a",
        "deterministic_algorithms": False,
        "float32_matmul_precision": "highest",
    }
    provider = {
        "provider_module": "flash_attn_2_cuda",
        "compiled_provider": {"sha256": "a" * 64, "path": "/provider.so", "bytes": 123},
        "interface": {"sha256": "b" * 64, "path": "/interface.py", "bytes": 45},
        "use_triton_rocm": False,
    }
    trainer = {"runtime": runtime, "provider": provider}
    sampler = copy.deepcopy(trainer)
    sampler["runtime"]["environment"]["VLLM_ROCM_USE_SKINNY_GEMM"] = "0"
    for name, value in [("assets", assets), ("trainer", trainer), ("sampler", sampler)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bindings",
            "--assets",
            str(tmp_path / "assets.json"),
            "--trainer-receipt",
            str(tmp_path / "trainer.json"),
            "--sampler-receipt",
            str(tmp_path / "sampler.json"),
            "--output",
            str(tmp_path / "paths.json"),
        ],
    )
    bindings_tool.main()
    result = json.loads((tmp_path / "paths.json").read_text())
    assert result["NATIVE_TRAINER_RUNTIME_SHA256"] == digest(runtime)
    assert result["NATIVE_SAMPLER_RUNTIME_SHA256"] == digest(sampler["runtime"])
    assert result["NATIVE_TRAINER_RUNTIME_SHA256"] != result["NATIVE_SAMPLER_RUNTIME_SHA256"]
    return tmp_path / "paths.json"


def check(science):
    assert science["trainer"]["max_steps"] == science["orchestrator"]["max_steps"] == 7
    train = science["trainer"]
    infer = science["inference"]
    orch = science["orchestrator"]
    assert (
        train["model"]["compute_dtype"] == "bfloat16"
        and train["model"]["optimization_dtype"] == train["model"]["reduce_dtype"] == "float32"
    )
    assert train["model"]["seq_len"] == orch["seq_len"] == 2048
    assert (
        train["optim"]["lr"] == 4e-7
        and train["ckpt"]["interval"] == 7
        and train["ckpt"]["weights_only"] is False
    )
    assert (
        orch["batch_size"] == 32
        and orch["group_size"] == 8
        and orch["train"]["env"][0]["args"]["num_train_examples"] == 4
    )
    assert (
        infer["parallel"]["tp"] == infer["parallel"]["dp"] == 1
        and infer["preserve_hf_qwen3_ops"] is True
    )
    assert (
        infer["enable_prefix_caching"] is False
        and infer["vllm_extra"]["enable_chunked_prefill"] is False
    )
    assert infer["enable_fp32_lm_head"] is True and train["model"]["enable_fp32_lm_head"] is True
    assert (
        infer["weight_update_consistency"] == "request_drain"
        and train["native_bf16"] == infer["native_bf16"]
    )


def test_combined_public_recipe_real_native_prepare(input_paths, tmp_path):
    output = tmp_path / "combined"
    result = prepare(
        RECIPE / "rl.template.toml",
        input_paths,
        RECIPE / "site.single-node.toml",
        output,
        pin_parent=True,
    )
    assert result["schema_version"] == 1 and "parent.json" in result["files"]
    check(tomllib.loads((output / "rl.effective.toml").read_text()))
    assert not (output / "run").exists()


def test_documented_native_module_command(input_paths, tmp_path):
    output = tmp_path / "cli-prepared"
    result = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--offline",
            "--python",
            sys.executable,
            "python",
            "-B",
            "-m",
            "prime_rl.utils.prepare_rl",
            "--config",
            str(RECIPE / "rl.template.toml"),
            "--site",
            str(RECIPE / "site.single-node.toml"),
            "--bindings",
            str(input_paths),
            "--pin-parent",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["schema_version"] == 1
    check(tomllib.loads((output / "rl.effective.toml").read_text()))
    assert not (output / "run").exists()


def test_component_public_recipe_real_native_and_hub_handoff(input_paths, tmp_path):
    output = tmp_path / "components"
    result = components(
        RECIPE / "trainer.template.toml",
        RECIPE / "orchestrator.template.toml",
        input_paths,
        output,
        inference=RECIPE / "inference.template.toml",
        deployment=RECIPE / "deployment.three-node.toml",
        pin_parent=True,
    )
    assert result["schema_version"] == 2 and result["execution_supported"] is True
    plan = preparation(result, output)
    assert plan["trainer_world_size"] == 8 and plan["nodes"] == 3 and plan["max_steps"] == 7
    check(
        {
            role: tomllib.loads((output / f"{role}.effective.toml").read_text())
            for role in ["trainer", "inference", "orchestrator"]
        }
    )
    assert not (output / "run").exists()


@pytest.mark.parametrize("failure", ["prefix", "tp4", "missing_hash"])
def test_prior_or_unbound_settings_fail_native_preparation(input_paths, tmp_path, failure):
    science = tomllib.loads((RECIPE / "rl.template.toml").read_text())
    site = tomllib.loads((RECIPE / "site.single-node.toml").read_text())
    if failure == "prefix":
        science["inference"]["enable_prefix_caching"] = True
    elif failure == "tp4":
        site["inference"]["parallel"]["tp"] = 4
    else:
        values = json.loads(input_paths.read_text())
        values["NATIVE_TRAINER_RUNTIME_SHA256"] = "REPLACE_FROM_NATIVE_BF16_FRAGMENT"
        input_paths.write_text(json.dumps(values))
    config = tmp_path / "recipe.toml"
    config.write_text(tomli_w.dumps(science))
    site_path = tmp_path / "site.toml"
    site_path.write_text(tomli_w.dumps(site))
    with pytest.raises(ValueError):
        prepare(config, input_paths, site_path, tmp_path / "refused", pin_parent=True)
    assert not (tmp_path / "refused").exists()


def test_native_binding_rejects_copied_trainer_receipt(input_paths, tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bindings",
            "--assets",
            str(tmp_path / "assets.json"),
            "--trainer-receipt",
            str(tmp_path / "trainer.json"),
            "--sampler-receipt",
            str(tmp_path / "trainer.json"),
            "--output",
            str(tmp_path / "refused.json"),
        ],
    )
    with pytest.raises(ValueError, match="skinny disable"):
        bindings_tool.main()
    assert not (tmp_path / "refused.json").exists()


def test_capture_delegates_native_apis_after_role_setup(monkeypatch):
    import prime_rl.utils.attention_observer as observer
    import prime_rl.inference.shared_fa2 as provider

    monkeypatch.delenv("VLLM_ROCM_USE_SKINNY_GEMM", raising=False)
    monkeypatch.setattr(
        observer,
        "runtime_pin",
        lambda: {"observed_skinny": os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM")},
    )
    monkeypatch.setattr(
        provider, "compiled_provider_receipt", lambda a, b: {"provider": a, "interface": b}
    )
    assert capture_tool.capture("trainer", "a", "b")["runtime"] == {"observed_skinny": None}
    assert capture_tool.capture("sampler", "a", "b") == {
        "runtime": {"observed_skinny": "0"},
        "provider": {"provider": "a", "interface": "b"},
    }
    monkeypatch.setenv("PRIME_RL_PARITY_PLAN", "stale")
    with pytest.raises(ValueError, match="fresh ordinary"):
        capture_tool.capture("trainer", "a", "b")


def test_capture_profile_and_actual_role_environment_keys_agree():
    profile = json.loads((HUB / "integrations/prime-rl/runtime.profile.example.json").read_text())
    prefix = profile["stages"]["training"]["argv_prefix"]
    values = dict(value.split("=", 1) for value in prefix if "=" in value)
    # Runtime cache/task/visibility injections are not part of the native role hash.
    injected = set(_cache_environment(Path("/synthetic/task"))) | set(_SELECTORS)
    injected |= {
        "VLLM_RPC_BASE_PATH",
        "PYTHONNOUSERSITE",
        "PYTHONDONTWRITEBYTECODE",
        "HUB_POSTRUN_INPUTS_SHA256",
        "PRIME_RL_TRAINER_RDZV_PORT",
    }
    assert not set(ENVIRONMENT_KEYS) & injected
    site = tomllib.loads((RECIPE / "site.single-node.toml").read_text())
    for role in ("trainer", "inference"):
        standalone = tomllib.loads((RECIPE / (role + ".template.toml")).read_text())
        for environment in (
            site.get("env_vars", {}),
            site[role].get("env_vars", {}),
            standalone.get("env_vars", {}),
        ):
            for key in set(ENVIRONMENT_KEYS) & set(environment):
                assert environment[key] == values.get(key)
    from prime_rl.utils.native_bf16 import sampler_environment

    # This is the sole role-specific captured-key change, also applied before
    # imports by capture_native_bf16.py and checked in its capture test above.
    changed = {
        key for key in ENVIRONMENT_KEYS if sampler_environment(values).get(key) != values.get(key)
    }
    assert changed == {"VLLM_ROCM_USE_SKINNY_GEMM"}
    assert sampler_environment(values)["VLLM_ROCM_USE_SKINNY_GEMM"] == "0"
