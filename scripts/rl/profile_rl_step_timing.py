#!/usr/bin/env python3
"""Summarize step-level wall-clock timing & bottlenecks from a prime-rl output directory."""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path


def parse_logs(run_dir: Path) -> None:
    orch_log = run_dir / "orchestrator.log"
    train_log = run_dir / "trainer.log"

    step_re = re.compile(r"Step\s+(\d+).*?(?:time[=:\s]+([0-9.]+)s|([0-9.]+)s/step)", re.IGNORECASE)
    metric_re = re.compile(
        r"\b(time/[\w_]+|perf/[\w_]+|filter/[\w_]+|reward/[\w_]+|num_think_tokens[\w/]*|throughput[\w/]*)\s*[=:]\s*([0-9.eE+-]+)"
    )

    metrics: dict[str, list[float]] = {}
    for label, p in (("orch", orch_log), ("train", train_log)):
        if not p.exists():
            continue
        txt = p.read_text(errors="replace")
        for m in metric_re.finditer(txt):
            k = f"{label}:{m.group(1)}"
            try:
                metrics.setdefault(k, []).append(float(m.group(2)))
            except ValueError:
                pass
        step_times = [float(m.group(2) or m.group(3)) for m in step_re.finditer(txt) if (m.group(2) or m.group(3))]
        if step_times:
            metrics[f"{label}:step_time_s"] = step_times

    for ws in sorted(run_dir.rglob("wandb-summary.json")):
        try:
            d = json.loads(ws.read_text())
            for k, v in d.items():
                if isinstance(v, (int, float)) and any(
                    tok in k.lower()
                    for tok in ("time", "wait", "train", "rollout", "judge", "filter", "zero_adv", "think", "tok")
                ):
                    metrics.setdefault(f"wandb:{k}", []).append(float(v))
        except Exception:
            pass

    print(f"=== RL Timing & Bottleneck Profile: {run_dir.name} ===")
    if not metrics:
        print("No parsed timing metrics yet; inspect orchestrator.log and trainer.log directly.")
        return

    for k in sorted(metrics.keys()):
        vals = metrics[k]
        steady = vals[1:] if len(vals) >= 3 else vals
        med = statistics.median(steady)
        mean = statistics.mean(steady)
        p90 = sorted(steady)[int(0.9 * (len(steady) - 1))]
        print(f"  {k:44s} | n={len(vals):3d} | med={med:8.2f} | mean={mean:8.2f} | p90={p90:8.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: profile_rl_step_timing.py <prime_rl_output_dir>")
        sys.exit(1)
    parse_logs(Path(sys.argv[1]))
