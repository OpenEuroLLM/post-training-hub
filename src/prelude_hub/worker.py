"""A deliberately small CPU subprocess implementing the runtime receipt contract."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any

from .identity import canonical_json, digest
from .training import training_schedule


def train(request: dict[str, Any], native_style: str = "flat", *, native_path: Path | None = None,
          native_fault: str | None = None) -> dict[str, Any]:
    configuration = {}
    if "training_config" in request["lock"]:
        from .shim_settings import capture_configuration
        configuration = {"configuration_receipt": capture_configuration(
            request["lock"]["training_config"], native_style, path=native_path, fault=native_fault)}
    examples, delivered, offset, prior_steps = training_schedule(request)
    count = max(0, len(examples) - 1) if request["fault"] == "uncommitted" else len(examples)
    committed = delivered[:count]
    consumption = {"granularity": request["granularity"], "delivered_occurrences": delivered,
                   "committed_occurrences": committed if request["granularity"] == "row" else None,
                   "committed_record_ids": sorted({row["record_id"] for row in committed}) if request["granularity"] == "row" else None,
                   "committed_steps": count, "input_tokens": sum(len(row["input_ids"]) for row in examples[:count]),
                   "supervised_tokens": sum(sum(label != -100 for label in row["labels"]) for row in examples[:count])}
    checkpoint = {"lock_id": request["lock_id"], "simulation": True,
                  "parents": [] if request["parent"] is None else [request["parent"]["checkpoint_id"]],
                  "compatibility": request["compatibility"], "preparation_id": request["preparation_id"],
                  "consumption": consumption, "continuation": request["continuation"],
                  "full_state": {"optimizer": {"steps": prior_steps + count},
                                 "scheduler": {"steps": prior_steps + count},
                                 "sampler": {"position": offset + count, "preparation_id": request["preparation_id"]}}}
    checkpoint["checkpoint_id"] = digest(checkpoint)
    series = []
    input_tokens, supervised_tokens = 0, 0
    for index, example in enumerate(examples[:count], start=1):
        step = prior_steps + index
        input_tokens += len(example["input_ids"])
        step_supervised = sum(label != -100 for label in example["labels"])
        supervised_tokens += step_supervised
        series.append({"optimizer_step": step, "attempt_input_tokens": input_tokens,
                       "attempt_supervised_tokens": supervised_tokens,
                       "loss_numerator": (2.0 / (step + 1)) * step_supervised,
                       "loss_denominator": step_supervised,
                       "observed_at": (datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=step)).isoformat(),
                       "loss": 2.0 / (step + 1), "learning_rate": configuration.get("configuration_receipt", {}).get("effective", {}).get("learning_rate", 0.0001) / (step + 1)})
    telemetry = {"schema_version": 2, "simulation": True, "optimizer": "reference-no-op@1",
                 "smoothing": {"method": "none"}, "observation_clock": "synthetic_optimizer_step",
                 "loss_definition": "synthetic-reference-curve@2" if "training_config" in request["lock"] else "synthetic-reference-curve@1",
                 "units": {"loss": "nats", "learning_rate": "unitless"}, "series": series}
    effective_lock = dict(request["lock"])
    if request["fault"] == "ignored":
        effective_lock["ignored_override"] = True
    return {"schema_version": 2 if configuration else 1, **configuration, "kind": "training_result", "attempt_id": request["attempt_id"],
            "lock_id": request["lock_id"], "preparation_id": request["preparation_id"], "simulation": True,
            "effective": {"lock": effective_lock, "granularity": request["granularity"],
                          "continuation": request["continuation"], "unknown_overrides": []},
            "checkpoint": checkpoint, "consumption": consumption, "mask_receipt": request["prepared"]["receipt"], "telemetry": telemetry}


def reward(raw: str, *, truncated: bool = False, resource: bool = True, requested_language: str = "en") -> tuple[int | None, bool, str]:
    if not resource:
        return None, False, "missing_resource"
    if truncated:
        return None, False, "truncated"
    if not raw:
        return None, False, "empty"
    try:
        value = json.loads(raw)
    except ValueError:
        return None, False, "malformed"
    if isinstance(value, dict) and set(value) == {"reasoning", "final"} and value["final"] == "":
        return None, False, "empty_final"
    if not isinstance(value, dict) or set(value) - {"answer", "language"} or type(value.get("answer")) is not int:
        return None, False, "malformed"
    if value.get("language", "en") != requested_language:
        return None, False, "wrong_language"
    return int(value["answer"] == 2), True, "accepted"


def rl(request: dict[str, Any]) -> dict[str, Any]:
    inputs = [("positive", '{"answer":2}', False, True), ("negative", '{"answer":3}', False, True),
              ("empty", "", False, True), ("truncated", '{"answer":2}', True, True),
              ("malformed", "not json", False, True), ("missing_resource", '{"answer":2}', False, False),
              ("reasoning_only_empty_final", '{"reasoning":"2", "final":""}', False, True),
              ("wrong_language", '{"answer":2,"language":"fi"}', False, True)]
    cases = []
    for name, raw, truncated, resource in inputs:
        score, accepted, reason = reward(raw, truncated=truncated, resource=resource)
        if request.get("fault") == "unsafe_reward" and name == "missing_resource":
            score = 1
        cases.append({"case": name, "raw": raw, "reward": score, "accepted": accepted, "reason": reason,
                      "status": "scored" if accepted else reason,
                      "length": len(raw), "language": "fi" if name == "wrong_language" else "en", "task": "arithmetic_control"})
    return {"schema_version": 1, "kind": "rl_preflight", "simulation": True, "cases": cases}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU reference worker; not a real trainer or evaluator.")
    parser.add_argument("operation", choices=["train", "rl"])
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-style", choices=["flat", "nested"], default="flat")
    parser.add_argument("--native-fault", choices=["clamp"])
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())
    fault = request.get("fault")
    if fault == "exit":
        print("Injected worker failure.")
        return 7
    if fault == "timeout":
        time.sleep(60)
    if fault == "missing":
        return 0
    if fault in {"corrupt", "partial"}:
        args.output.write_text('{"incomplete":')
        return 0
    result = train(request, args.native_style, native_path=args.output.parent / "native-training.json",
                   native_fault=args.native_fault) if args.operation == "train" else rl(request)
    args.output.write_bytes(canonical_json(result))
    print("CPU simulation complete; runtime receipt written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
