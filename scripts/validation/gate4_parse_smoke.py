#!/usr/bin/env python3
"""Parse Gate 4 Phase A (steps 1-15) and Phase B (resume 10->15) logs and verify parity."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


def _parse_train_log(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    txt = path.read_text(errors="replace")
    # Match dicts even when preceded by tqdm \r progress bar text on the same line
    for step_num, match in enumerate(re.findall(r"\{'loss':[^}\r\n]+\}", txt), 1):
        try:
            d = ast.literal_eval(match)
        except Exception:
            continue
        if isinstance(d, dict) and "loss" in d and "grad_norm" in d:
            steps.append(
                {
                    "idx": step_num,
                    "loss": float(d["loss"]),
                    "grad_norm": float(d["grad_norm"]),
                    "learning_rate": float(d.get("learning_rate", 0.0)),
                    "epoch": float(d.get("epoch", 0.0)),
                    "num_input_tokens_seen": int(d.get("num_input_tokens_seen", 0)),
                    "train_runtime": float(d.get("train_runtime", 0.0)),
                    "tps_total": float(d.get("throughput/tokens_per_sec", 0.0)),
                    "tps_per_gpu": float(d.get("throughput/tokens_per_gpu_per_sec", 0.0)),
                }
            )
    for match in re.findall(r"\{'train_runtime':[^}\r\n]+\}", txt):
        try:
            d = ast.literal_eval(match)
        except Exception:
            continue
        if isinstance(d, dict) and "train_loss" in d:
            summary = {
                k: (float(v) if isinstance(v, (int, float, str)) and re.match(r"^-?\d+(\.\d+)?(e[+-]?\d+)?$", str(v)) else v)
                for k, v in d.items()
            }
    return steps, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 4: Parse Phase A & Phase B FSDP2 smoke/resume logs")
    parser.add_argument("--phase-a-log", required=True)
    parser.add_argument("--phase-b-log", required=True)
    parser.add_argument("--resume-step", type=int, default=10)
    parser.add_argument("--total-steps", type=int, default=15)
    parser.add_argument("--loss-tol", type=float, default=2e-2)
    parser.add_argument("--lr-tol", type=float, default=1e-10)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    a_steps, a_sum = _parse_train_log(Path(args.phase_a_log))
    b_steps, b_sum = _parse_train_log(Path(args.phase_b_log))

    failures: list[str] = []
    if len(a_steps) != args.total_steps:
        failures.append(f"Phase A logged {len(a_steps)} steps, expected {args.total_steps}")
    expected_b = args.total_steps - args.resume_step
    if len(b_steps) != expected_b:
        failures.append(f"Phase B (resume) logged {len(b_steps)} steps, expected {expected_b}")

    # Check finite losses & grad norms
    for tag, st_list in [("Phase A", a_steps), ("Phase B", b_steps)]:
        for st in st_list:
            if not math.isfinite(st["loss"]) or not math.isfinite(st["grad_norm"]):
                failures.append(f"{tag} step {st['idx']} has non-finite loss/grad_norm: {st}")

    # Compare overlapping steps (resume_step+1 .. total_steps)
    resume_diffs = []
    if len(a_steps) == args.total_steps and len(b_steps) == expected_b:
        for i in range(expected_b):
            sa = a_steps[args.resume_step + i]
            sb = b_steps[i]
            step_id = args.resume_step + i + 1
            dl = abs(sa["loss"] - sb["loss"])
            dlr = abs(sa["learning_rate"] - sb["learning_rate"])
            dgn = abs(sa["grad_norm"] - sb["grad_norm"])
            resume_diffs.append(
                {
                    "step": step_id,
                    "loss_A": sa["loss"],
                    "loss_B": sb["loss"],
                    "abs_loss_diff": dl,
                    "lr_A": sa["learning_rate"],
                    "lr_B": sb["learning_rate"],
                    "abs_lr_diff": dlr,
                    "grad_norm_A": sa["grad_norm"],
                    "grad_norm_B": sb["grad_norm"],
                    "abs_gn_diff": dgn,
                }
            )
            if dlr > args.lr_tol:
                failures.append(f"Resume LR mismatch at step {step_id}: A={sa['learning_rate']} vs B={sb['learning_rate']}")
            if dl > args.loss_tol:
                failures.append(f"Resume loss mismatch at step {step_id}: A={sa['loss']:.6f} vs B={sb['loss']:.6f} (diff={dl:.4e})")

    # Steady-state throughput (steps 3..15 excluding step 1 JIT/warmup and checkpoint save step 10)
    steady = [s for s in a_steps if s["idx"] >= 3 and s["idx"] != args.resume_step and s["tps_total"] > 0]
    avg_tps_node = sum(s["tps_total"] for s in steady) / max(len(steady), 1)
    avg_tps_gpu = sum(s["tps_per_gpu"] for s in steady) / max(len(steady), 1)

    # Also compute wall sec/step from train_runtime deltas on steady steps (excluding save step 10)
    step_dts = []
    for i in range(2, len(a_steps)):
        if a_steps[i]["idx"] == args.resume_step:
            continue
        dt = a_steps[i]["train_runtime"] - a_steps[i - 1]["train_runtime"]
        if dt > 0:
            step_dts.append(dt)
    avg_sec_per_step = sum(step_dts) / max(len(step_dts), 1)

    # Project 500M-token pilot (~477 steps at 1,048,576 tok/step) wall hours on 1, 2, 4 nodes
    # Assume 95% scaling efficiency on 2 nodes, 90% on 4 nodes for conservative planning
    pilot_tokens = 500_000_000
    est_1n_hr = pilot_tokens / max(avg_tps_node, 1.0) / 3600.0
    est_2n_hr = pilot_tokens / max(avg_tps_node * 2 * 0.95, 1.0) / 3600.0
    est_4n_hr = pilot_tokens / max(avg_tps_node * 4 * 0.90, 1.0) / 3600.0

    passed = len(failures) == 0
    report = {
        "gate": "Gate 4 (Phases A+B): 1-Node x 8 MI325X FSDP2 Smoke + Resume Parity",
        "passed": passed,
        "phase_a_steps": a_steps,
        "phase_b_steps": b_steps,
        "phase_a_summary": a_sum,
        "phase_b_summary": b_sum,
        "resume_comparison": resume_diffs,
        "throughput": {
            "steady_state_tokens_per_sec_1node_8gpu": round(avg_tps_node, 1),
            "steady_state_tokens_per_sec_per_gpu": round(avg_tps_gpu, 1),
            "avg_sec_per_step_1node": round(avg_sec_per_step, 2),
            "projected_500m_pilot_hours_1node": round(est_1n_hr, 2),
            "projected_500m_pilot_hours_2node_95pct_eff": round(est_2n_hr, 2),
            "projected_500m_pilot_hours_4node_90pct_eff": round(est_4n_hr, 2),
        },
        "failures": failures,
    }

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(report, indent=2))

    print("=" * 72)
    print("GATE 4 (Phases A+B) SUMMARY")
    print("=" * 72)
    print(f"Phase A steps: {len(a_steps)} | first_loss={a_steps[0]['loss']:.4f} -> final_loss={a_steps[-1]['loss']:.4f}" if a_steps else "No Phase A steps!")
    print(f"Steady-state throughput (1 node x 8 MI325X): {avg_tps_node:,.0f} tok/s ({avg_tps_gpu:,.0f} tok/s/GPU), {avg_sec_per_step:.2f} s/step")
    print(f"Projected 500M-token pilot wall time: 1-node={est_1n_hr:.2f}h | 2-node={est_2n_hr:.2f}h | 4-node={est_4n_hr:.2f}h")
    print("\nResume Parity (Phase A vs Phase B resumed from checkpoint-10):")
    for rd in resume_diffs:
        print(
            f"  step {rd['step']:2d}: loss A={rd['loss_A']:.5f} B={rd['loss_B']:.5f} (dL={rd['abs_loss_diff']:.2e}) | "
            f"lr A={rd['lr_A']:.3e} B={rd['lr_B']:.3e} | gn A={rd['grad_norm_A']:.4f} B={rd['grad_norm_B']:.4f}"
        )
    if passed:
        print("\nGATE 4 (Phases A+B) RESULT: PASS")
    else:
        print("\nGATE 4 (Phases A+B) RESULT: FAIL")
        for fm in failures:
            print(f"  FAIL: {fm}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
