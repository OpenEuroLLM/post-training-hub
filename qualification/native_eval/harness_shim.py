"""Substitute only the external ``python -m lm_eval`` process in CPU qualification."""

import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model_args", required=True)
parser.add_argument("--tasks", required=True)
parser.add_argument("--num_fewshot", type=int, required=True)
parser.add_argument("--output_path", required=True)
args, _ = parser.parse_known_args()
fault = os.environ["NATIVE_EVAL_SHIM_FAULT"]
if fault == "crash":
    raise SystemExit(17)
if fault == "missing":
    raise SystemExit(0)
model = dict(piece.split("=", 1) for piece in args.model_args.split(","))["pretrained"]
tasks = args.tasks.split(",")
output = Path(args.output_path)
output.parent.mkdir(parents=True, exist_ok=True)
stamp = "20261217T000000"
result = {
    "model_name": model,
    "config": {"model_args": args.model_args},
    "results": {task: {"acc,none": 0.5, "acc_stderr,none": 0.0} for task in tasks},
    "n-shot": {task: args.num_fewshot for task in tasks},
    "n-samples": {task: {"original": 2, "effective": 2} for task in tasks},
}
output.with_name(output.stem + "_" + stamp + ".json").write_text(json.dumps(result))
for task in tasks:
    output.with_name(f"samples_{task}_{stamp}.jsonl").write_text(
        "".join(
            json.dumps(
                {"doc_id": index, "doc": {"fixture": index}, "resps": ["synthetic"], "acc": index}
            )
            + "\n"
            for index in range(2)
        )
    )
