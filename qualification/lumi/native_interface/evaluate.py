"""Run a native BF16 diagnostic on a verified checkpoint's inference export.

The two local multiple-choice items test checkpoint loading and score evidence.
They do not measure model quality, qualify restoration, or compare environments.
Site/container/allocation selection belongs to the caller.
"""

import argparse
import errno
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket

from controller import identity, inventory, pin, positive, read, require, save
from postflight import pinned


def link_or_copy(source, destination):
    """Avoid another weight copy on shared storage; support different filesystems."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, destination)
        return "copy"


def prepare_export(postflight, collection, output):
    """Bind an isolated HF export to completed training and actual GPU readback."""
    proof, report = read(postflight), read(collection)
    require(type(proof.get("schema_version")) is int and proof["schema_version"] == 1
            and proof.get("scope") == "native_checkpoint_short_forward_roundtrip",
            "Use a public native checkpoint postflight receipt.")
    require(all(proof.get(key) is True for key in (
        "real_gpu_execution", "checkpoint_forward_finite", "checkpoint_roundtrip_logits_exact")),
        "Need a successful real GPU checkpoint roundtrip.")
    require(proof.get("probe_dtype") == "bfloat16", "The checkpoint probe must use BF16.")
    require(proof["collection_id"] == report["collection_id"] == identity(
        {key: value for key, value in report.items() if key != "collection_id"}),
        "Parent collection identity changed.")
    require(report["status"] == "completed"
            and report["native_frozen_source_matches"] is True
            and report["attempt_workers"]["terminal_step_verified"] is True
            and report["attempt_workers"]["all_nodes_completed"] is True,
            "Parent training needs complete native source and terminal-worker evidence.")
    require(proof["handoff_id"] == report["handoff_id"], "Postflight names a different handoff.")
    require("simulation" in report and (proof["simulation"] is None or type(proof["simulation"]) is bool)
            and (report["simulation"] is None or type(report["simulation"]) is bool)
            and proof["simulation"] is report["simulation"],
            "Training source classification differs.")
    step = positive(proof["global_step"], "global_step")
    run = Path(report["run_directory"]).resolve()
    checkpoint = run / "checkpoints" / f"checkpoint-{step}"
    require(Path(proof["checkpoint"]).resolve() == checkpoint,
            "Postflight names a different final checkpoint.")
    prefix = str(checkpoint.relative_to(run)) + "/"
    checkpoint_files = {name.removeprefix(prefix): value for name, value in report["files"].items()
                        if name.startswith(prefix)}
    require(checkpoint_files and proof["checkpoint_files"] == checkpoint_files,
            "Postflight checkpoint inventory differs from its collection.")
    original_export = postflight.parent / "roundtrip"
    expected = proof["roundtrip_files"]
    paths = list(original_export.rglob("*"))
    require(original_export.is_dir() and not original_export.is_symlink()
            and expected and not any(path.is_symlink() for path in paths)
            and {str(path.relative_to(original_export)) for path in paths if path.is_file()} == set(expected),
            "Roundtrip export membership changed or contains symlinks.")
    require(not output.exists(), "Choose a new evaluation output directory.")
    require(not output.is_relative_to(run) and not output.is_relative_to(postflight.parent)
            and not output.is_relative_to(collection.parent),
            "Keep evaluation outputs outside training, postflight and collection evidence.")

    sources = {name: pinned(original_export, name, value) for name, value in expected.items()}
    tokenizer_files = {}
    for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        require(name not in sources and name in checkpoint_files,
                "Need a separately collected native tokenizer: " + name)
        sources[name] = pinned(checkpoint, name, checkpoint_files[name])
        tokenizer_files[name] = checkpoint_files[name]
    output.mkdir(parents=True, exist_ok=False)
    model = output / "inference-export"
    model.mkdir()
    methods = {name: link_or_copy(source, model / name) for name, source in sources.items()}
    combined = {**expected, **tokenizer_files}
    require(inventory(model) == combined, "Inference export differs from its selected sources.")
    save(output / "export-provenance.json", {
        "collection_id": report["collection_id"], "handoff_id": report["handoff_id"],
        "postflight_pin": pin(postflight), "collection_pin": pin(collection),
        "model_files": expected, "tokenizer_files": tokenizer_files, "methods": methods,
        "training_simulation": proof["simulation"],
        "resume_claim": "No restoration check is performed by this evaluator.",
    })
    return model, proof


def author_case(output, model, model_identity, round_id):
    """Author explicit local inputs; the native evaluator owns execution/scoring."""
    import yaml
    require(isinstance(round_id, str) and bool(round_id.strip()), "Name the evaluation round.")
    inputs = output / "inputs"
    inputs.mkdir()
    data = inputs / "data.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in (
        {"question": "one", "answer": 0}, {"question": "two", "answer": 1})))
    (inputs / "scorer.py").write_text(
        "def process_results(doc, results):\n"
        "    prediction = max(range(len(results)), key=lambda index: results[index][0])\n"
        "    return {'acc': float(prediction == int(doc['answer']))}\n")
    task = inputs / "task.yaml"
    task.write_text(yaml.safe_dump({
        "task": "bounded_checkpoint", "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": str(data)}}, "test_split": "test",
        "output_type": "multiple_choice", "doc_to_text": "{{question}}",
        "doc_to_target": "{{answer}}", "doc_to_choice": ["A", "B"],
        "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
    }) + "process_results: !function scorer.process_results\n")
    return {
        "schema_version": 1, "candidate": "verified-checkpoint", "round_id": round_id,
        "protocol_id": "native-checkpoint-diagnostic-v1", "simulation": True,
        "model": str(model), "model_format": "hf", "model_identity": model_identity,
        "model_args": {"dtype": "bfloat16", "max_length": 64}, "device": "cuda", "subset_items": 2,
        "jobs": [{"benchmark": "local-fixture", "role": "sanity", "language": "en", "mode": "base",
                  "task_file": str(task), "metric": "acc", "metric_unit": "fraction", "num_fewshot": 0}],
    }


def verify_scores(report, attempt, selected, models):
    benchmark = report["benchmarks"]["local-fixture"]
    require(report["process_succeeded"] and benchmark["infra_loss_rate"] == 0,
            "Native evaluation failed or omitted items; retain the failed attempt.")
    require(report["model_identity"] == selected["identity"]
            and report["model_evidence"]["kind"] == "local_files"
            and models.validate(report["model_evidence"], simulation=True) == selected["identity"],
            "Native report lost the selected model identity.")
    scores = list(benchmark["per_problem"]["full"].values())
    require(len(scores) == 2 and all(type(value) in (int, float) and value in (0.0, 1.0) for value in scores),
            "Incorrect diagnostic score population.")
    results = [read(path) for path in attempt.rglob("results_*.json")]
    require(len(results) == 1 and results[0]["results"]["bounded_checkpoint"]["acc,none"] == sum(scores) / 2,
            "Native aggregate differs from the per-item scores.")
    return scores


def qualify(postflight, collection, output, round_id, *, torch, models, routes):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Need exactly one allocated GPU for native evaluation.")
    evidence_pins = {"postflight": pin(postflight), "collection": pin(collection)}
    worker_paths = {name: Path(__file__).with_name(name + ".py")
                    for name in ("evaluate", "postflight", "controller")}
    worker_pins = {name: pin(path) for name, path in worker_paths.items()}
    native_source = {"routes": routes.file_identity(routes.__file__),
                     "model": routes.file_identity(models.__file__)}
    model, proof = prepare_export(postflight, collection, output)
    require(evidence_pins == {"postflight": pin(postflight), "collection": pin(collection)},
            "Source receipts changed while preparing evaluation.")
    selected = models.inventory(model)
    save(output / "selected-model.json", selected)
    case = author_case(output, model, selected["identity"], round_id)
    save(output / "case.json", case)
    request = routes.prepare(case)
    save(output / "request.json", request)
    attempt = routes.run(request, output / "attempt")
    report = routes.normalize(attempt)
    save(output / "report.json", report)
    scores = verify_scores(report, attempt, selected, models)
    require(models.inventory(model) == selected, "Inference model changed during evaluation.")
    require(evidence_pins == {"postflight": pin(postflight), "collection": pin(collection)},
            "Source receipts changed during evaluation.")
    require(worker_pins == {name: pin(path) for name, path in worker_paths.items()}
            and native_source == {"routes": routes.file_identity(routes.__file__),
                                  "model": routes.file_identity(models.__file__)},
            "Evaluation source changed during execution.")
    result = {
        "schema_version": 1, "status": "passed", "simulation": True,
        "training_simulation": proof["simulation"], "real_gpu_execution": True,
        "model_quality_claim": False, "release_eligible": False,
        "scope": "Native BF16 checkpoint diagnostic; no restoration or cross-environment parity claim",
        "collection_id": proof["collection_id"], "postflight_pin": evidence_pins["postflight"],
        "collection_pin": evidence_pins["collection"],
        "checkpoint": proof["checkpoint"], "global_step": proof["global_step"], "round_id": round_id,
        "model_identity": selected["identity"], "items": len(scores), "scores": scores,
        "report_id": routes.identity(report), "request_id": routes.identity(request),
        "device": torch.cuda.get_device_name(0), "hostname": socket.gethostname(),
        "packages": {name: importlib.metadata.version(name) for name in (
            "lm_eval", "torch", "transformers", "tokenizers", "datasets", "fsspec")},
        "worker_pin": worker_pins["evaluate"], "helper_pins": worker_pins,
        "native_source": native_source,
        "scheduler": {key: os.environ[key] for key in (
            "SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_STEP_GPUS", "ROCR_VISIBLE_DEVICES") if key in os.environ},
    }
    save(output / "qualification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("postflight", "collection", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--round-id", required=True)
    args = parser.parse_args()
    import torch
    from oellm import posttrain_model, posttrain_routes
    result = qualify(args.postflight.resolve(), args.collection.resolve(), args.output.resolve(), args.round_id,
                     torch=torch, models=posttrain_model, routes=posttrain_routes)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
