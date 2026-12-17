"""Bounded native lm-eval on the explicitly selected final synthetic checkpoint.

Run only after training collection has excluded live writers. This intentionally
pins the whole tiny checkpoint, including trainer sidecars; it is not a converter.
"""

import argparse
import importlib.metadata
import json
import os
import socket
from pathlib import Path

import yaml
from oellm import posttrain_model as models
from oellm import posttrain_routes as routes


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)


def qualify(handoff, output, device, round_id):
    import torch

    root = output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((handoff / "manifest.json").read_text())
    require(manifest["simulation"] is True, "This qualifier only accepts synthetic training")
    cfg = yaml.safe_load((handoff / "config.yaml").read_text())
    step = cfg["training"]["max_steps"]
    require(type(step) is int and step > 0, "Need an explicit final checkpoint step")
    checkpoint = Path(manifest["run_directory"]) / "checkpoints" / f"checkpoint-{step}"
    trainer = json.loads((checkpoint / "trainer_state.json").read_text())
    require(trainer["global_step"] == step, "Final trainer checkpoint step mismatch")
    if device == "cuda":
        require(
            torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Need exactly one allocated visible GPU for evaluation",
        )
    pin = models.inventory(checkpoint)
    save(root / "selected-model.json", pin)
    inputs = root / "inputs"
    inputs.mkdir()
    data = inputs / "data.jsonl"
    data.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in [{"question": "one", "answer": 0}, {"question": "two", "answer": 1}]
        )
    )
    (inputs / "scorer.py").write_text(
        "def process_results(doc, results):\n"
        "    prediction = max(range(len(results)), key=lambda index: results[index][0])\n"
        "    return {'acc': float(prediction == int(doc['answer']))}\n"
    )
    task = inputs / "task.yaml"
    task.write_text(
        yaml.safe_dump(
            {
                "task": "bounded_trained_checkpoint",
                "dataset_path": "json",
                "dataset_kwargs": {"data_files": {"test": str(data)}},
                "test_split": "test",
                "output_type": "multiple_choice",
                "doc_to_text": "{{question}}",
                "doc_to_target": "{{answer}}",
                "doc_to_choice": ["A", "B"],
                "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
            }
        )
        + "process_results: !function scorer.process_results\n"
    )
    case = {
        "schema_version": 1,
        "candidate": "trained-tiny",
        "round_id": round_id,
        "protocol_id": "native-training-roundtrip-v3",
        "simulation": True,
        "model": str(checkpoint),
        "model_format": "hf",
        "model_identity": pin["identity"],
        "model_args": {"dtype": "float32", "max_length": 64},
        "device": device,
        "subset_items": 2,
        "jobs": [
            {
                "benchmark": "local-fixture",
                "role": "sanity",
                "language": "en",
                "mode": "base",
                "task_file": str(task),
                "metric": "acc",
                "metric_unit": "fraction",
                "num_fewshot": 0,
            }
        ],
    }
    save(root / "case.json", case)
    request = routes.prepare(case)
    save(root / "request.json", request)
    attempt = routes.run(request, root / "attempt")
    report = routes.normalize(attempt)
    save(root / "report.json", report)
    benchmark = report["benchmarks"]["local-fixture"]
    require(
        report["process_succeeded"] and benchmark["infra_loss_rate"] == 0,
        "Native evaluation failed or omitted items; retain this failed attempt",
    )
    require(report["model_identity"] == pin["identity"], "Normalizer lost selected model identity")
    require(report["model_evidence"]["kind"] == "local_files", "Missing local byte evidence")
    require(
        models.validate(report["model_evidence"], simulation=True) == pin["identity"],
        "Exported model evidence differs",
    )
    scores = list(benchmark["per_problem"]["full"].values())
    require(len(scores) == 2 and not set(scores) - {0.0, 1.0}, "Wrong item-score population")
    results = [json.loads(path.read_text()) for path in attempt.rglob("results_*.json")]
    require(
        len(results) == 1
        and results[0]["results"]["bounded_trained_checkpoint"]["acc,none"] == sum(scores) / 2,
        "Native aggregate differs from per-item scores",
    )
    require(models.inventory(checkpoint) == pin, "Checkpoint changed during qualification")
    receipt = {
        "schema_version": 1,
        "status": "passed",
        "simulation": True,
        "real_gpu_execution": device == "cuda",
        "device": device,
        "training_handoff_id": manifest["handoff_id"],
        "checkpoint": str(checkpoint),
        "global_step": step,
        "model_identity": pin["identity"],
        "model_evidence_kind": report["model_evidence"]["kind"],
        "items": len(scores),
        "scores": scores,
        "request_id": routes.identity(request),
        "report_id": routes.identity(report),
        "source": {
            "routes": routes.file_identity(routes.__file__),
            "model_identity": routes.file_identity(models.__file__),
            "qualifier": routes.file_identity(__file__),
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("lm_eval", "torch", "transformers", "tokenizers", "datasets")
        },
        "hostname": socket.gethostname(),
        "hip_version": torch.version.hip,
        "scheduler": {
            key: os.environ[key]
            for key in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_STEP_GPUS", "ROCR_VISIBLE_DEVICES")
            if key in os.environ
        },
        "scope": "Actual native loglikelihood on a retained synthetic trained checkpoint, artifact identity, per-item metrics and aggregate reconciliation",
        "runtime_model_authenticated": False,
        "cross_environment_parity": False,
        "release_eligible": False,
        "model_quality_claim": False,
    }
    if device == "cuda":
        receipt["device_name"] = torch.cuda.get_device_name(0)
    save(root / "qualification.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--round-id", default="lumi-two-node-20261217")
    args = parser.parse_args()
    print(json.dumps(qualify(args.handoff, args.output, args.device, args.round_id), indent=2))
