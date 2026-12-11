"""Unit & end-to-end tests for declarative SFT mix specs, materializer, and validator."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
MIXES_DIR = REPO_ROOT / "configs" / "mixes"
REGISTRY_PATH = REPO_ROOT / "datasets" / "registry.yaml"
MATERIALIZE = REPO_ROOT / "scripts" / "mixes" / "materialize_mix.py"
VALIDATE = REPO_ROOT / "scripts" / "mixes" / "validate_mix.py"

sys.path.insert(0, str(REPO_ROOT / "scripts" / "mixes"))
from materialize_mix import (  # noqa: E402
    UNIFIED_SCHEMA,
    compute_component_budgets,
    load_registry,
    load_yaml,
    validate_spec_governance,
)
from validate_mix import validate_materialized_mix  # noqa: E402


MIX_SPECS = sorted(p for p in MIXES_DIR.glob("*.yaml") if p.name != "pools.example.yaml")


def _make_pool(path: Path, dataset_tag: str, n_rows: int, tok_per_row: int, lang: str = "en", think: bool = False) -> None:
    rows = []
    for i in range(n_rows):
        asst = f"<think>\nStep {i}.\n</think>\n\nAnswer {i}." if think else f"Answer {i}."
        rows.append(
            {
                "id": f"{dataset_tag}:{i}",
                "source": f"{dataset_tag}_src",
                "lang": lang,
                "n_tokens": tok_per_row,
                "tools": None,
                "messages": [
                    {"role": "user", "content": f"Prompt {i}", "function_calls": None, "functions": None},
                    {"role": "assistant", "content": asst, "function_calls": None, "functions": None},
                ],
            }
        )
    tbl = pa.Table.from_pylist(rows, schema=UNIFIED_SCHEMA)
    pq.write_table(tbl, path, compression="zstd")


def _write_synthetic_setup(tmp_path: Path) -> tuple[Path, Path]:
    """Create tiny synthetic clean pools for all 9 vetted datasets + a local pools YAML."""
    pools_dir = tmp_path / "pools"
    pools_dir.mkdir()
    _make_pool(pools_dir / "silo_en.parquet", "silo", 60, 1000, lang="en", think=True)
    _make_pool(pools_dir / "dolci_think.parquet", "dolci_thk", 40, 1000, lang="en", think=True)
    _make_pool(pools_dir / "dolci_inst.parquet", "dolci_en", 30, 1000, lang="en", think=False)
    _make_pool(pools_dir / "silo_eu.parquet", "silo_eu", 20, 1000, lang="fr", think=True)
    _make_pool(pools_dir / "euroms.parquet", "euroms", 20, 1000, lang="de", think=False)
    _make_pool(pools_dir / "smoltalk2.parquet", "smoltalk2", 15, 1000, lang="en", think=True)
    _make_pool(pools_dir / "synth_lc.parquet", "synth_lc", 15, 1000, lang="en", think=False)
    _make_pool(pools_dir / "finepdfs.parquet", "finepdfs", 20, 1000, lang="fi", think=False)
    _make_pool(pools_dir / "identity.parquet", "identity", 5, 200, lang="en", think=False)

    pools_cfg = {
        "pools": {
            "silo-sft-v1-en": str(pools_dir / "silo_en.parquet"),
            "dolci-think-sft-en": str(pools_dir / "dolci_think.parquet"),
            "dolci-instruct-sft-en": str(pools_dir / "dolci_inst.parquet"),
            "silo-sft-v1-eu-bridge": str(pools_dir / "silo_eu.parquet"),
            "euromultisynth-instruct-v0.1": str(pools_dir / "euroms.parquet"),
            "smoltalk2-multiturn-if": str(pools_dir / "smoltalk2.parquet"),
            "synth-long-context-sft": str(pools_dir / "synth_lc.parquet"),
            "finepdfs-eu35-replay": str(pools_dir / "finepdfs.parquet"),
            "openeurollm-model-identity": str(pools_dir / "identity.parquet"),
        }
    }
    pools_yaml = tmp_path / "pools.yaml"
    pools_yaml.write_text(yaml.safe_dump(pools_cfg), encoding="utf-8")

    # Tiny mix spec using exact registered dataset IDs (total 100k tokens, max 2.0x)
    spec = {
        "schema_version": 1,
        "name": "test-synthetic-mix",
        "full_scale_tokens": 100000,
        "max_epochs": 2.0,
        "max_seq_length": 65536,
        "default_seed": 42,
        "components": [
            {"dataset_id": "silo-sft-v1-en", "share": 0.40, "unique_pool_tokens": 60000, "mode": "think_en"},
            {"dataset_id": "dolci-think-sft-en", "share": 0.25, "unique_pool_tokens": 40000, "mode": "think_en"},
            {"dataset_id": "silo-sft-v1-eu-bridge", "share": 0.15, "unique_pool_tokens": 20000, "mode": "think_en_to_eu"},
            {"dataset_id": "euromultisynth-instruct-v0.1", "share": 0.10, "unique_pool_tokens": 20000, "mode": "no_think_eu", "exclude_langs": ["en", "ka", "ga"]},
            {"dataset_id": "smoltalk2-multiturn-if", "share": 0.10, "unique_pool_tokens": 15000, "mode": "think_en_mt_if"},
            {"dataset_id": "openeurollm-model-identity", "share": 0.0, "fixed_tokens": 1000, "fixed_pilot_tokens": 1000, "unique_pool_tokens": 1000, "mode": "identity_36l"},
        ],
    }
    spec_yaml = tmp_path / "test_spec.yaml"
    spec_yaml.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return spec_yaml, pools_yaml


@pytest.mark.parametrize("spec_path", MIX_SPECS, ids=[p.name for p in MIX_SPECS])
def test_all_checked_in_mix_specs_pass_governance_and_epoch_cap(spec_path: Path) -> None:
    registry = load_registry(REGISTRY_PATH)
    spec = load_yaml(spec_path)
    errors = validate_spec_governance(spec, registry, allow_candidate=True)
    assert errors == [], f"{spec_path.name} failed governance: {errors}"
    assert spec["max_epochs"] <= 2.0
    assert spec["max_seq_length"] == 65536

    # Verify proportional subsampling at full, 2B, and 500M
    for scale_tok in (int(spec["full_scale_tokens"]), 2_000_000_000, 500_000_000):
        budgets = compute_component_budgets(spec, scale_tok)
        tot = sum(b["_target_tokens"] for b in budgets)
        assert abs(tot - scale_tok) <= 10, f"Budget sum drift at {scale_tok}: {tot}"


def test_materialize_and_validate_single_and_deterministic(tmp_path: Path) -> None:
    spec_yaml, pools_yaml = _write_synthetic_setup(tmp_path)
    out1 = tmp_path / "mix1.parquet"
    out2 = tmp_path / "mix2.parquet"

    for out in (out1, out2):
        res = subprocess.run(
            [
                sys.executable, str(MATERIALIZE),
                "--spec", str(spec_yaml),
                "--pools-config", str(pools_yaml),
                "--scale", "full",
                "--output", str(out),
            ],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr

    m1 = json.loads(out1.with_suffix(".manifest.json").read_text())
    m2 = json.loads(out2.with_suffix(".manifest.json").read_text())
    assert m1["outputs"][0]["sha256"] == m2["outputs"][0]["sha256"], "Materialization must be deterministic"

    # Run validator CLI
    vres = subprocess.run(
        [sys.executable, str(VALIDATE), "--spec", str(spec_yaml), "--mix-path", str(out1)],
        capture_output=True, text=True, check=False,
    )
    assert vres.returncode == 0, vres.stderr + vres.stdout


def test_materialize_multi_epoch_sharded_and_hard_cap_rejection(tmp_path: Path) -> None:
    spec_yaml, pools_yaml = _write_synthetic_setup(tmp_path)
    spec = load_yaml(spec_yaml)
    # Force silo-sft-v1-eu-bridge to 1.80x epochs (36,000 / 20,000) -> allowed!
    spec["full_scale_tokens"] = 120000
    spec["components"][0]["share"] = 0.30  # 36k / 60k = 0.60x
    spec["components"][1]["share"] = 0.25  # 30k / 40k = 0.75x
    spec["components"][2]["share"] = 0.30  # 36k / 20k = 1.80x (multi-epoch!)
    spec["components"][3]["share"] = 0.08  # 9.6k / 20k = 0.48x
    spec["components"][4]["share"] = 0.07  # 8.4k / 15k = 0.56x
    spec_ok = tmp_path / "spec_1p8x.yaml"
    spec_ok.write_text(yaml.safe_dump(spec), encoding="utf-8")

    shard_dir = tmp_path / "sharded_mix"
    res = subprocess.run(
        [
            sys.executable, str(MATERIALIZE),
            "--spec", str(spec_ok),
            "--pools-config", str(pools_yaml),
            "--scale", "full",
            "--shard-tokens", "45000",
            "--output", str(shard_dir),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    shards = sorted(shard_dir.glob("*.parquet"))
    assert len(shards) >= 2

    registry = load_registry(REGISTRY_PATH)
    ok, report = validate_materialized_mix(spec, shard_dir, registry)
    assert ok, f"Sharded multi-epoch validation failed: {report['errors']}"
    assert report["components"]["silo-sft-v1-eu-bridge"]["effective_epochs_vs_unique_pool"] > 1.5

    # Now push smoltalk2 over 2.0x -> MUST FAIL HARD!
    spec["components"][4]["share"] = 0.35  # 42k / 15k = 2.8x > 2.0x
    spec["components"][0]["share"] = 0.02
    spec_bad = tmp_path / "spec_over2x.yaml"
    spec_bad.write_text(yaml.safe_dump(spec), encoding="utf-8")
    res_bad = subprocess.run(
        [
            sys.executable, str(MATERIALIZE),
            "--spec", str(spec_bad),
            "--pools-config", str(pools_yaml),
            "--scale", "full",
            "--plan-only",
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_bad.returncode != 0, "Expected hard rejection for >2.0x effective epochs"


def test_validator_catches_hygiene_defects(tmp_path: Path) -> None:
    spec_yaml, pools_yaml = _write_synthetic_setup(tmp_path)
    out = tmp_path / "clean.parquet"
    subprocess.run(
        [sys.executable, str(MATERIALIZE), "--spec", str(spec_yaml), "--pools-config", str(pools_yaml), "--scale", "full", "--output", str(out)],
        check=True, capture_output=True,
    )
    # Inject a defective row (<unused12> + empty assistant + exceeds max_seq_length)
    tbl = pq.read_table(out)
    bad = pa.Table.from_pylist(
        [
            {
                "id": "bad:0",
                "source": "silo-sft-v1-en::SYNTHETIC-2",
                "lang": "en",
                "n_tokens": 99999,
                "tools": None,
                "messages": [
                    {"role": "user", "content": "hi <unused12>", "function_calls": None, "functions": None},
                    {"role": "assistant", "content": "   ", "function_calls": None, "functions": None},
                ],
            }
        ],
        schema=UNIFIED_SCHEMA,
    )
    bad_path = tmp_path / "bad.parquet"
    pq.write_table(pa.concat_tables([tbl, bad]), bad_path)

    ok, report = validate_materialized_mix(load_yaml(spec_yaml), bad_path, load_registry(REGISTRY_PATH))
    assert not ok
    assert report["defects"]["unused_special_token"] == 1
    assert report["defects"]["empty_assistant_target"] == 1
    assert report["defects"]["synthetic2_leak"] == 1
    assert report["defects"]["exceeds_max_seq_length"] == 1
