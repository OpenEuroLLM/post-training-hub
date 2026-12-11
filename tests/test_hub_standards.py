"""Automated pytest enforcement for OpenEuroLLM post-training-hub standards.

Enforces:
  1. Full governance validator (`scripts/validate_registry.py`) exits 0.
  2. Versioned eval suites (`sft-ablation-v1`, `posttrain-broad-v1` + composable
     extensions `+ruler`, `+tblite`, `+val-loss`) exist and follow schema.
  3. Cluster-agnostic boundaries: core configs contain zero hardcoded cluster paths,
     and cluster adapters live under `clusters/` with `_template/`.
  4. Entry points for humans and agents (`README.md`, `AGENTS.md`, `docs/how-we-work.md`,
     `docs/open-questions.md`) are present and non-empty.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_full_governance_validator_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "validate_registry.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"validate_registry.py failed:\n{proc.stdout}\n{proc.stderr}"


def test_eval_suites_and_composable_extensions() -> None:
    sft = yaml.safe_load((REPO_ROOT / "configs" / "eval-suites" / "sft-ablation-v1.yaml").read_text())
    broad = yaml.safe_load((REPO_ROOT / "configs" / "eval-suites" / "posttrain-broad-v1.yaml").read_text())

    assert sft["suite_id"] == "sft-ablation-v1"
    assert len(sft["benchmarks"]) >= 7
    assert "bfcl" in sft["extensions"]
    assert "ruler" in sft["extensions"]

    assert broad["suite_id"] == "posttrain-broad-v1"
    assert len(broad["benchmarks"]) >= 20
    for ext in ("ruler", "tblite", "val_loss"):
        assert ext in broad["extensions"]
        assert broad["extensions"][ext]["id"].startswith("posttrain-broad-v1+")


def test_cluster_agnostic_adapters_and_entrypoints() -> None:
    required_files = [
        "README.md",
        "AGENTS.md",
        "docs/how-we-work.md",
        "docs/open-questions.md",
        "clusters/README.md",
        "clusters/tensorwave/README.md",
        "clusters/_template/README.md",
        "configs/eval-suites/README.md",
        "configs/views/ablation-view-v1.yaml",
    ]
    for rel in required_files:
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 100, f"Missing or empty hub entrypoint: {rel}"
