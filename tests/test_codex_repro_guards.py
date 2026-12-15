"""Focused regression tests for Codex reproducibility audit R1-R12 & prelude-v0.1 materialization."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

HUB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HUB / "scripts/stage2"))
sys.path.insert(0, str(HUB / "scripts/release"))
sys.path.insert(0, str(HUB / "scripts/clean"))

import build_stage2_remainder_and_mixes as rem  # noqa: E402
import materialize_prelude_v01_datasets as mat  # noqa: E402


def _make_table(rows: list[dict]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=rem.UNIFIED_SCHEMA)


def test_r1_manifest_finepdfs_args_valid_and_connected_to_pools() -> None:
    manifest = yaml.safe_load((HUB / "configs/sft-v3/full-scale-prep-manifest.yaml").read_text())
    pools = yaml.safe_load((HUB / "configs/sft-v3/tw_pools_full_scale.yaml").read_text())["pools"]

    # R12: model_vocab_size vs sentencepiece_vocab_size explicitly separated
    bm = manifest["model_lineage"]["base_model"]
    assert bm["sentencepiece_vocab_size"] == 262144
    assert bm["model_vocab_size"] == 262145
    assert bm["special_tokens"]["pad_token_id"] == 262144 < bm["model_vocab_size"]

    # R1: FinePDFs argv parses cleanly, excludes 'en', and points to exact pool output
    fp = manifest["full_scale_cleaning_invocations"]["finepdfs-eu35-replay"]
    argv = fp["argv"]
    assert all("(" not in a and ")" not in a for a in argv)
    langs_idx = argv.index("--langs")
    langs = argv[langs_idx + 1].split(",")
    assert len(langs) == 34
    assert "en" not in langs
    out_dir = Path(argv[argv.index("--output-dir") + 1])
    out_name = argv[argv.index("--output-name") + 1]
    assert str(out_dir / out_name) == pools["finepdfs-eu35-replay"]

    # Every cleaner entry declaring pool_output matches tw_pools_full_scale.yaml
    pool_values = set(pools.values())
    for entry in manifest["full_scale_cleaning_invocations"].values():
        assert entry["pool_output"] in pool_values

    # T3: Validate EVERY cleaner argv array against its actual AST-extracted argparse declarations
    import argparse
    import ast

    for name, entry in manifest["full_scale_cleaning_invocations"].items():
        script_path = HUB / entry["script"]
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
        parser = argparse.ArgumentParser(prog=name, exit_on_error=False)
        found_add_arg = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                flags = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if not flags:
                    continue
                found_add_arg = True
                kw = {}
                for k in node.keywords:
                    if k.arg == "action" and isinstance(k.value, ast.Constant):
                        kw["action"] = k.value.value
                    elif k.arg == "nargs" and isinstance(k.value, ast.Constant):
                        kw["nargs"] = k.value.value
                parser.add_argument(*flags, **kw)
        assert found_add_arg, f"No add_argument calls found in {script_path}"
        parsed = parser.parse_args(entry["argv"])
        assert parsed is not None


def test_t4_merge_sbatch_resolves_helper_from_slurm_spool(tmp_path: Path) -> None:
    import os
    import shutil
    import stat
    import subprocess

    spool_dir = tmp_path / "slurm_spool"
    spool_dir.mkdir()
    spooled_script = spool_dir / "slurm_script"
    shutil.copy2(HUB / "scripts/stage2/merge_s2_trio_safe_bf16.sbatch", spooled_script)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "apptainer"
    recorded = tmp_path / "apptainer_args.txt"
    stub.write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"{recorded}\"\n", encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)

    out_dir = tmp_path / "out_model"
    out_dir.mkdir()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "SLURM_SUBMIT_DIR": str(HUB),
        "OUT_DIR": str(out_dir),
        "UPLOAD_HF": "0",
    }
    res = subprocess.run(["bash", str(spooled_script)], cwd=str(spool_dir), env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"spooled merge script failed: {res.stderr}"
    args_lines = recorded.read_text(encoding="utf-8").splitlines()
    expected_helper = str((HUB / "scripts/stage2/merge_bf16_linear.py").resolve())
    assert expected_helper in args_lines, f"Expected {expected_helper} in {args_lines}"


def test_r3_tokenize_wrapper_resolves_config_before_cd() -> None:
    txt = (HUB / "scripts/stage2/tokenize_sft_py310.sbatch").read_text()
    idx_realpath = txt.index('CONFIG_PATH="$(realpath "${RAW_CONFIG_PATH}")"')
    idx_cd = txt.index('cd \\"${POST_TRAINING_REPO}\\"')
    assert idx_realpath < idx_cd
    assert 'ENV_FILE="${ENV_FILE:-${SCRIPT_DIR}/tw_v261.env}"' in txt


def test_r4_lc_id_collision_disambiguated_by_content(tmp_path: Path) -> None:
    s1_dir = tmp_path / "s1"
    s1_dir.mkdir()
    rem_dir = tmp_path / "rem"
    rem_dir.mkdir()

    msg_a = [
        {"role": "user", "content": "Prompt A doc", "function_calls": None, "functions": None},
        {"role": "assistant", "content": "Ans A", "function_calls": None, "functions": None},
    ]
    msg_b = [
        {"role": "user", "content": "Prompt B totally different", "function_calls": None, "functions": None},
        {"role": "assistant", "content": "Ans B", "function_calls": None, "functions": None},
    ]
    s1_tbl = _make_table([
        {"id": "mrcr-028249", "source": "synth-long-context-sft::synth_lc:mrcr", "lang": "en", "n_tokens": 100, "tools": None, "messages": msg_a},
    ])
    pq.write_table(s1_tbl, s1_dir / "shard0.parquet")

    pool_p = tmp_path / "lc_pool.parquet"
    pool_tbl = _make_table([
        {"id": "mrcr-028249", "source": "synth_lc:mrcr", "lang": "en", "n_tokens": 100, "tools": None, "messages": msg_a},
        {"id": "mrcr-028249", "source": "synth_lc:mrcr", "lang": "en", "n_tokens": 120, "tools": None, "messages": msg_b},
    ])
    pq.write_table(pool_tbl, pool_p)

    counts = rem.scan_stage1_counts(s1_dir=s1_dir)
    _, info = rem.extract_remainder("synth-long-context-sft", pool_p, counts["synth-long-context-sft"], rem_dir=rem_dir)
    assert info["seen_once_rows"] == 1
    assert info["unused_rows"] == 1


def test_r5_shared_exposure_budget_blocks_original_and_stripped_double_spend(tmp_path: Path) -> None:
    user_msg = {"role": "user", "content": "Bonjour comment ca va?", "function_calls": None, "functions": None}
    orig_msgs = [user_msg, {"role": "assistant", "content": "<think>ok</think>Ca va bien!", "function_calls": None, "functions": None}]
    strip_msgs = [user_msg, {"role": "assistant", "content": "Ca va bien!", "function_calls": None, "functions": None}]

    s1_key = rem.canonical_row_key("silo-sft-v1-eu-bridge", "bridge1", orig_msgs)
    strip_key = rem.canonical_row_key("silo-eu-bridge-stripped", "bridge1::stripped_nothink", strip_msgs)
    assert s1_key == strip_key

    stage1_counts = {"silo-sft-v1-eu-bridge": collections.Counter({s1_key: 1})}
    p_strip = tmp_path / "strip.parquet"
    p_orig = tmp_path / "orig.parquet"
    pq.write_table(
        _make_table([{"id": "bridge1::stripped_nothink", "source": "silo-eu-bridge-stripped::silo-sft-v1-eu-bridge::x", "lang": "fr", "n_tokens": 50, "tools": None, "messages": strip_msgs}]),
        p_strip,
    )
    pq.write_table(
        _make_table([{"id": "bridge1", "source": "silo-sft-v1-eu-bridge::x", "lang": "fr", "n_tokens": 50, "tools": None, "messages": orig_msgs}]),
        p_orig,
    )

    # Requesting 50 tok from stripped AND 50 tok from original must fail closed (cannot spend bridge1 a 3rd time)
    with pytest.raises(ValueError, match="Capacity shortfall"):
        rem.build_mix(
            "test_double_spend",
            [
                ("silo-eu-bridge-stripped-nothink", [p_strip], 50, 1.0),
                ("silo-sft-v1-eu-bridge", [p_orig], 50, 1.0),
            ],
            seed=42,
            stage1_counts=stage1_counts,
            max_total_uses=2,
            s2_dir=tmp_path,
        )


def test_r6_empty_rerun_overwrites_stale_remainder_parquet(tmp_path: Path) -> None:
    rem_dir = tmp_path / "rem"
    rem_dir.mkdir()
    pool_p = tmp_path / "pool.parquet"
    msg = [
        {"role": "user", "content": "Hi", "function_calls": None, "functions": None},
        {"role": "assistant", "content": "Hello", "function_calls": None, "functions": None},
    ]
    pq.write_table(
        _make_table([{"id": "row1", "source": "x", "lang": "en", "n_tokens": 50, "tools": None, "messages": msg}]),
        pool_p,
    )

    # First run: unused=1
    rem.extract_remainder("demo", pool_p, collections.Counter(), rem_dir=rem_dir)
    assert len(pq.read_table(rem_dir / "demo_unused.parquet")) == 1

    # Second run: seen twice -> unused=0, seen_once=0; stale file must be replaced with 0-row table
    ckey = rem.canonical_row_key("demo", "row1", msg)
    rem.extract_remainder("demo", pool_p, collections.Counter({ckey: 2}), rem_dir=rem_dir)
    assert len(pq.read_table(rem_dir / "demo_unused.parquet")) == 0
    assert len(pq.read_table(rem_dir / "demo_seen_once.parquet")) == 0


def test_r7_sample_tokens_fails_closed_on_shortfall(tmp_path: Path) -> None:
    p = tmp_path / "tiny.parquet"
    msg = [{"role": "user", "content": "q", "function_calls": None, "functions": None}]
    pq.write_table(_make_table([{"id": "r1", "source": "demo::x", "lang": "en", "n_tokens": 100, "tools": None, "messages": msg}]), p)
    with pytest.raises(ValueError, match="Capacity shortfall"):
        rem.sample_tokens([p], target_tokens=640_000, seed=42, max_epochs=1.0)


def test_r8_r9_merge_atomic_rollback_and_compat_guards(tmp_path: Path) -> None:
    try:
        import merge_bf16_linear as m  # noqa: E402
    except ImportError:
        pytest.skip("torch/safetensors not installed in local test venv")

    # R8: injected failure on second rename restores previous valid checkpoint intact
    old_dir = tmp_path / "final_clean"
    old_dir.mkdir()
    (old_dir / "model.safetensors").write_bytes(b"VALID_OLD_WEIGHTS")

    new_dir = tmp_path / ".final_clean.build.1"
    new_dir.mkdir()
    (new_dir / "model.safetensors").write_bytes(b"NEW_WEIGHTS")

    calls = {"n": 0}
    real_rename = Path.rename

    def failing_rename(src: Path, dst: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated rename failure")
        real_rename(Path(src), Path(dst))

    with pytest.raises(OSError, match="simulated rename failure"):
        m.publish_directory_atomic(new_dir, old_dir, replace_existing=True, _rename_fn=failing_rename)
    assert (old_dir / "model.safetensors").read_bytes() == b"VALID_OLD_WEIGHTS"

    # R9: semantic config / tokenizer mismatch rejected before accumulation
    p1 = tmp_path / "p1"
    p2 = tmp_path / "p2"
    p1.mkdir()
    p2.mkdir()
    cfg = {"architectures": ["Qwen3ForCausalLM"], "vocab_size": 262145, "rope_theta": 20000000}
    (p1 / "config.json").write_text(json.dumps(cfg))
    (p2 / "config.json").write_text(json.dumps({**cfg, "rope_theta": 1000000}))
    with pytest.raises(ValueError, match="Semantic config mismatch"):
        m.validate_parent_compatibility([p1, p2])


def test_materialize_per_row_provenance_mapping() -> None:
    samples = [
        ("silo-sft-v1-en::nvidia/OpenCodeInstruct", "LumiOpen/Silo-SFT-v1", "CC-BY-SA-4.0"),
        ("silo-eu-bridge-stripped::silo-sft-v1-eu-bridge::silo_sft_v1_eu_bridge:allenai/WildChat-4.8M", "LumiOpen/Silo-SFT-v1", "CC-BY-SA-4.0"),
        ("dolci-think-sft-en::Dolci Think Python Algorithms", "allenai/Dolci-Think-SFT", "ODC-BY-1.0"),
        ("dolci-instruct-sft-en::dolci:CoCoNot", "allenai/Dolci-Instruct-SFT", "ODC-BY-1.0 (constituent: allenai/coconot; see upstream card)"),
        ("euromultisynth-instruct-v0.1::synthetic", "openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1", "Apache-2.0"),
        ("smoltalk2-multiturn-if::smoltalk2_mt_if:turn2", "HuggingFaceTB/smoltalk2", "Apache-2.0"),
        ("synth-long-context-sft::synth_lc:mrcr", "LumiOpen/synth-long-context-SFT", "Apache-2.0"),
        ("openeurollm-model-identity::openeurollm-model-identity", "openeurollm/openeurollm-model-identity", "CC-BY-4.0"),
    ]
    for src, exp_ds, exp_lic in samples:
        ds, sub, rev, lic = mat.map_source_provenance(src)
        assert ds == exp_ds
        assert lic == exp_lic
        assert sub and rev
    with pytest.raises(ValueError):
        mat.map_source_provenance("unknown-pool::foo")


def test_f1_joint_stripped_and_original_bridge_budget(tmp_path: Path) -> None:
    """Verify joint capacity accounting when stripped rows have smaller n_tokens than their source rows."""
    # Two once-used rows: row A has 100 orig tok (50 stripped tok); row B has 100 orig tok (not stripped).
    # Total orig pool = 200 tok. Selecting 50 stripped tok consumes row A (100 orig tok),
    # leaving only 100 orig tok (row B) — so 50 stripped + 150 orig must fail, while 50 + 100 succeeds.
    u_a = {"role": "user", "content": "Prompt A", "function_calls": None, "functions": None}
    u_b = {"role": "user", "content": "Prompt B", "function_calls": None, "functions": None}
    orig_a = [u_a, {"role": "assistant", "content": "<think>long</think>Ans A", "function_calls": None, "functions": None}]
    strip_a = [u_a, {"role": "assistant", "content": "Ans A", "function_calls": None, "functions": None}]
    orig_b = [u_b, {"role": "assistant", "content": "<think>long</think>Ans B", "function_calls": None, "functions": None}]

    k_a = rem.canonical_row_key("silo-sft-v1-eu-bridge", "rowA", orig_a)
    k_b = rem.canonical_row_key("silo-sft-v1-eu-bridge", "rowB", orig_b)
    s1_counts = {"silo-sft-v1-eu-bridge": collections.Counter({k_a: 1, k_b: 1})}

    p_strip = tmp_path / "strip.parquet"
    p_orig = tmp_path / "orig.parquet"
    pq.write_table(
        _make_table([
            {"id": "rowA::stripped_nothink", "source": "silo-eu-bridge-stripped::silo-sft-v1-eu-bridge::x", "lang": "fr", "n_tokens": 50, "tools": None, "messages": strip_a},
        ]),
        p_strip,
    )
    pq.write_table(
        _make_table([
            {"id": "rowA", "source": "silo-sft-v1-eu-bridge::x", "lang": "fr", "n_tokens": 100, "tools": None, "messages": orig_a},
            {"id": "rowB", "source": "silo-sft-v1-eu-bridge::x", "lang": "fr", "n_tokens": 100, "tools": None, "messages": orig_b},
        ]),
        p_orig,
    )

    with pytest.raises(ValueError, match="Capacity shortfall"):
        rem.build_mix(
            "joint_fail",
            [
                ("silo-eu-bridge-stripped-nothink", [p_strip], 50, 1.0),
                ("silo-sft-v1-eu-bridge", [p_orig], 150, 1.0),
            ],
            seed=203,
            stage1_counts=s1_counts,
            max_total_uses=2,
            s2_dir=tmp_path,
        )

    res = rem.build_mix(
        "joint_ok",
        [
            ("silo-eu-bridge-stripped-nothink", [p_strip], 50, 1.0),
            ("silo-sft-v1-eu-bridge", [p_orig], 100, 1.0),
        ],
        seed=203,
        stage1_counts=s1_counts,
        max_total_uses=2,
        s2_dir=tmp_path,
    )
    assert res["rows"] == 2
    assert res["tokens"] == 150

    # Also verify both builder scripts keep the jointly feasible 8M stripped + 87M orig budget
    for rel in ("scripts/stage2/build_stage2_remainder_and_mixes.py", "scripts/stage2/finish_stage2_mixes_step4.py"):
        src = (HUB / rel).read_text(encoding="utf-8")
        assert "('silo-eu-bridge-stripped-nothink', p_eustrip, 8_000_000, 1.0)" in src
        assert "('silo-sft-v1-eu-bridge', p_eub, 87_000_000, 1.0)" in src

