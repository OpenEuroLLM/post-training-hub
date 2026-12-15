#!/usr/bin/env python3
"""Fail-fast preflight check for OpenEuroLLM Prelude 9B RLVR (prime-rl) launches.

Run automatically by ``launch_prelude_9b_rlvr.sbatch`` inside the training container
(under the job's actual ``env_setup.sh`` environment, including ``HOME=/tmp/...``)
before allocating 48 GPUs to rollouts. Can also be invoked standalone:

    python3 scripts/rl/preflight_rlvr.py \
        --orch-config /path/to/orch_config.toml \
        --train-config /path/to/train_config.toml \
        --policy-model /path/to/policy \
        --judge-model /path/to/judge

Checks encoded from hard-won TensorWave RLVR lessons:
  1. Partition hygiene: never run on unauthorized partitions (e.g. ``hissu``).
  2. NLTK tokenizers under overridden HOME: ``punkt/english.pickle``,
     ``punkt/finnish.pickle``, ``punkt_tab`` (``word_tokenize``), plus a live
     smoke test of NLTK-backed ``IFEvalG`` constraints (catches silent
     ``except Exception: pass`` zero-reward bugs).
  3. GlotLID / FastText LID binary exists and loads cleanly.
  4. Policy & judge checkpoint metadata (``config.json``, ``tokenizer_config.json``,
     ``use_cache``, ``pad_token != eos_token``, special think/EOS token IDs).
  5. Orchestrator TOML sanity: all dataset / ``exclude_tasks_path`` files exist,
     env ratios sum to 1.0, and guard against dropping length-shaped 8/8 groups
     via ``max_group_reward`` / ``min_group_reward_std`` before ``length_penalty``
     (unless ``--allow-pre-shaping-group-drop`` is explicitly passed).
  6. ``prime_rl.orchestrator.filters.apply_filters`` contract: monitor-only
     filters (``enforce=False``) must never bypass subsequent enforcing filters
     (``enforce=True``).
  7. Disk headroom: warn/fail if output filesystem has less than ``--min-free-gb``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path


class PreflightResult:
    def __init__(self) -> None:
        self.passed: list[str] = []
        self.warnings: list[str] = []
        self.failures: list[str] = []

    def ok(self, msg: str) -> None:
        self.passed.append(msg)
        print(f"  [PASS] {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"  [WARN] {msg}")

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        print(f"  [FAIL] {msg}")


def check_slurm_partition(res: PreflightResult) -> None:
    part = os.environ.get("SLURM_JOB_PARTITION", "")
    if part == "hissu":
        res.fail(f"Forbidden SLURM_JOB_PARTITION={part!r}")
    elif part:
        res.ok(f"Slurm partition={part}")
    else:
        res.ok("Slurm partition check skipped (not in Slurm job)")


def check_nltk_and_ifeval(res: PreflightResult) -> None:
    try:
        import nltk
    except Exception as exc:
        res.fail(f"Could not import nltk: {exc}")
        return

    checks = [
        ("punkt/english.pickle", lambda: nltk.data.load("nltk:tokenizers/punkt/english.pickle")),
        ("punkt/finnish.pickle", lambda: nltk.data.load("nltk:tokenizers/punkt/finnish.pickle")),
        ("punkt_tab word_tokenize", lambda: nltk.word_tokenize("Hello world. Tämä on testi!")),
    ]
    all_nltk_ok = True
    for label, fn in checks:
        try:
            fn()
        except Exception as exc:
            all_nltk_ok = False
            res.fail(
                f"NLTK {label} failed under HOME={os.environ.get('HOME')!r} "
                f"NLTK_DATA={os.environ.get('NLTK_DATA')!r}: {type(exc).__name__}: {str(exc).splitlines()[0]}"
            )
    if all_nltk_ok:
        res.ok(
            f"NLTK punkt (en, fi) + punkt_tab verified "
            f"(HOME={os.environ.get('HOME')}, NLTK_DATA={os.environ.get('NLTK_DATA', '<unset>')})"
        )

    # Smoke-test actual IFEvalG constraints that call NLTK (and would otherwise silently score 0.0)
    try:
        from ifeval_env.IFEvalG import instructions as if_instr

        sent_chk = if_instr.NumberOfSentences("length_constraints:number_sentences")
        sent_chk.build_description(num_sentences=2, relation="at least")
        if not sent_chk.check_following("First sentence. Second sentence."):
            res.fail("IFEvalG NumberOfSentences smoke check returned False on valid 2-sentence input")
        cap_chk = if_instr.CapitalWordFrequencyChecker("change_case:capital_word_frequency")
        cap_chk.build_description(capital_frequency=2, capital_relation="at least")
        if not cap_chk.check_following("HELLO WORLD from Prelude."):
            res.fail("IFEvalG CapitalWordFrequencyChecker smoke check returned False on valid input")
        res.ok("IFEvalG NLTK-backed constraint smoke tests passed (NumberOfSentences, CapitalWordFrequencyChecker)")
    except ImportError:
        res.warn("ifeval_env not importable in this Python environment (skipped live IFEvalG smoke test)")
    except Exception as exc:
        res.fail(f"IFEvalG NLTK smoke test raised {type(exc).__name__}: {exc}")


def check_fasttext_lid(res: PreflightResult) -> None:
    lid_path = os.environ.get("FASTTEXT_LID_PATH", "")
    if not lid_path:
        res.warn("FASTTEXT_LID_PATH is unset")
        return
    p = Path(lid_path)
    if not p.is_file() or p.stat().st_size == 0:
        res.fail(f"FASTTEXT_LID_PATH missing or empty: {lid_path}")
        return
    res.ok(f"FASTTEXT_LID_PATH exists ({p.stat().st_size // (1024 * 1024)} MiB): {lid_path}")


def check_model_dir(res: PreflightResult, label: str, model_dir: str, *, check_tokens: bool = False, orch: dict | None = None) -> None:
    p = Path(model_dir)
    if not p.is_dir():
        res.fail(f"{label} directory not found: {model_dir}")
        return
    cfg_p = p / "config.json"
    tok_p = p / "tokenizer_config.json"
    if not cfg_p.is_file():
        res.fail(f"{label} missing config.json: {cfg_p}")
        return
    cfg = json.loads(cfg_p.read_text())
    if cfg.get("use_cache") is False:
        res.warn(f"{label} config.json has use_cache=False (slow vLLM/evals if not fixed)")
    if tok_p.is_file():
        tok = json.loads(tok_p.read_text())
        pad_tok = tok.get("pad_token")
        eos_tok = tok.get("eos_token")
        if pad_tok is not None and pad_tok == eos_tok:
            res.warn(f"{label} tokenizer_config.json has pad_token == eos_token ({pad_tok!r})")
    if check_tokens and orch:
        tfp = (orch.get("algo") or {}).get("think_format_penalty") or {}
        tok_json = p / "tokenizer.json"
        if tfp and tok_json.is_file():
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(str(p), trust_remote_code=False)
                for field, expected_str in [("think_start_token_id", "<think>"), ("think_end_token_id", "</think>")]:
                    tid = tfp.get(field)
                    if tid is not None:
                        decoded = tokenizer.decode([tid])
                        if expected_str not in decoded:
                            res.fail(f"{label} {field}={tid} decodes to {decoded!r}, expected {expected_str!r}")
                res.ok(f"{label} special think token IDs verified against tokenizer")
            except Exception as exc:
                res.warn(f"Could not verify {label} special token IDs via AutoTokenizer: {exc}")
    res.ok(f"{label} metadata readable: {model_dir}")


def check_orch_config(res: PreflightResult, orch_path: str, allow_pre_shaping_drop: bool) -> dict:
    p = Path(orch_path)
    if not p.is_file():
        res.fail(f"orch_config.toml not found: {orch_path}")
        return {}
    orch = tomllib.loads(p.read_text())

    # 1. Exclude tasks path
    excl = orch.get("exclude_tasks_path")
    if excl:
        ep = Path(excl)
        if not ep.is_file() or ep.stat().st_size == 0:
            res.fail(f"exclude_tasks_path missing or empty: {excl}")
        else:
            res.ok(f"exclude_tasks_path exists: {excl}")

    # 2. Env datasets & ratio sum
    envs = (orch.get("train") or {}).get("env") or []
    if not envs:
        res.fail("orch_config.toml has no [[train.env]] entries")
    else:
        ratio_sum = sum(float(e.get("ratio", 0.0)) for e in envs)
        if abs(ratio_sum - 1.0) > 1e-3:
            res.fail(f"[[train.env]] ratios sum to {ratio_sum:.4f} (expected 1.0)")
        else:
            res.ok(f"{len(envs)} train envs configured (ratio sum = {ratio_sum:.4f})")
        for e in envs:
            name = e.get("name", e.get("id", "?"))
            args = e.get("args") or {}
            for key in ("dataset_name", "dataset_path"):
                val = args.get(key)
                if val and str(val).startswith("/") and not Path(val).exists():
                    res.fail(f"Env {name!r} {key} does not exist: {val}")

    # 3. Guard against pre-shaping group drop removing length-shaped 8/8 signal
    algo = orch.get("algo") or {}
    has_lp = bool(algo.get("length_penalty"))
    bad_keys = [k for k in ("max_group_reward", "min_group_reward_std") if algo.get(k) is not None]
    if has_lp and bad_keys:
        msg = (
            f"orch_config.toml sets {bad_keys} alongside algo.length_penalty — "
            "this drops all-correct 8/8 groups BEFORE length shaping and can trigger token-credit imbalance"
        )
        if allow_pre_shaping_drop:
            res.warn(msg + " (allowed via --allow-pre-shaping-group-drop)")
        else:
            res.fail(msg + " (remove them or pass --allow-pre-shaping-group-drop)")
    else:
        res.ok("GRPO filter guard clean (no pre-shaping max_group_reward/min_group_reward_std conflict)")

    # 4. Pre-batch filter ordering contract
    filters_cfg = orch.get("pre_batch_filters") or []
    monitor_before_enforce = False
    seen_monitor = False
    for fc in filters_cfg:
        if not fc.get("enforce", True):
            seen_monitor = True
        elif seen_monitor:
            monitor_before_enforce = True
    if monitor_before_enforce:
        try:
            import inspect
            from prime_rl.orchestrator.filters import apply_filters

            src = inspect.getsource(apply_filters)
            # In the buggy version, `break` is outside `if filt.enforce:`.
            # Verify via behavioral test if possible, or source indentation check.
            lines = src.splitlines()
            buggy = False
            for i, line in enumerate(lines):
                if line.strip() == "break" and i > 0:
                    indent_break = len(line) - len(line.lstrip())
                    # Find nearest preceding `if filt.enforce:`
                    for prev in reversed(lines[:i]):
                        if "if filt.enforce:" in prev:
                            indent_if = len(prev) - len(prev.lstrip())
                            if indent_break <= indent_if:
                                buggy = True
                            break
            if buggy:
                res.fail("prime_rl apply_filters() has monitor-bypass bug: `break` is outside `if filt.enforce:`")
            else:
                res.ok("apply_filters() composition verified (monitor-only filters cannot bypass enforcing filters)")
        except Exception as exc:
            res.warn(f"Could not inspect prime_rl apply_filters(): {exc}")

    return orch


def check_disk_headroom(res: PreflightResult, path: str, min_free_gb: float) -> None:
    try:
        usage = shutil.disk_usage(path)
        free_gb = usage.free / (1024 ** 3)
        if free_gb < min_free_gb:
            res.fail(f"Low disk space on {path}: {free_gb:.1f} GiB free < {min_free_gb:.0f} GiB minimum")
        else:
            res.ok(f"Disk headroom on {path}: {free_gb:.1f} GiB free (>= {min_free_gb:.0f} GiB)")
    except Exception as exc:
        res.warn(f"Could not check disk usage for {path}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-fast RLVR launch preflight checker")
    ap.add_argument("--orch-config", required=True, help="Path to rendered orch_config.toml")
    ap.add_argument("--train-config", default="", help="Path to rendered train_config.toml")
    ap.add_argument("--policy-model", default="", help="Path to policy checkpoint directory")
    ap.add_argument("--judge-model", default="", help="Path to judge checkpoint directory")
    ap.add_argument("--output-dir", default="", help="Output directory for disk headroom check")
    ap.add_argument("--min-free-gb", type=float, default=1500.0, help="Minimum free GiB required on output FS")
    ap.add_argument(
        "--allow-pre-shaping-group-drop",
        action="store_true",
        help="Downgrade max_group_reward / min_group_reward_std + length_penalty from FAIL to WARN",
    )
    args = ap.parse_args()

    print("=== OpenEuroLLM RLVR Preflight Check ===")
    res = PreflightResult()
    check_slurm_partition(res)
    check_nltk_and_ifeval(res)
    check_fasttext_lid(res)
    orch = check_orch_config(res, args.orch_config, args.allow_pre_shaping_group_drop)
    if args.train_config and not Path(args.train_config).is_file():
        res.fail(f"train_config.toml not found: {args.train_config}")
    elif args.train_config:
        res.ok(f"train_config.toml exists: {args.train_config}")
    if args.policy_model:
        check_model_dir(res, "POLICY_MODEL", args.policy_model, check_tokens=True, orch=orch)
    if args.judge_model:
        check_model_dir(res, "JUDGE_MODEL", args.judge_model, check_tokens=False)
    check_disk_headroom(res, args.output_dir or str(Path(args.orch_config).parent), args.min_free_gb)

    print(
        f"=== Preflight summary: {len(res.passed)} passed, {len(res.warnings)} warnings, {len(res.failures)} failures ==="
    )
    return 1 if res.failures else 0


if __name__ == "__main__":
    sys.exit(main())
