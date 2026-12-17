"""Exercise pinned upstream scheduling, generated Bash and collection without inference."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from prelude_hub.identity import digest
from prelude_hub.native_evaluation import OWNER, collect_evaluation
from prelude_hub.pinned_files import file_entry


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream, output = args.upstream.resolve(), args.output.resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    assert head == OWNER["revision"]
    assert not subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=upstream
    ).strip()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(upstream))
    from oellm.main import schedule_evals, collect_results

    # The only substituted domain boundary is the generated harness subprocess.
    shim_root = output / "shim"
    (shim_root / "lm_eval").mkdir(parents=True)
    (shim_root / "lm_eval/__init__.py").write_text("")
    shim = Path(__file__).with_name("harness_shim.py")
    (shim_root / "lm_eval/__main__.py").write_bytes(shim.read_bytes())
    venv = output / "harness-venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/activate").write_text(
        "export PATH=" + shlex.quote(str(venv / "bin")) + ':"$PATH"\n'
    )
    python = venv / "bin/python"
    python.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + ' "$@"\n')
    python.chmod(0o755)
    os.environ["PYTHONPATH"] = str(shim_root) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        GPUS_PER_NODE="1",
        CUDA_VISIBLE_DEVICES="-1",
        HF_HOME=str(output / "cache"),
    )
    checkpoint = "checkpoints/checkpoint-2"
    native_run = output / "native"
    model = native_run / checkpoint
    model.mkdir(parents=True)
    (model / "model.safetensors").write_bytes(b"SIMULATED MODEL FILE; NOT LOADABLE")
    training = output / "training"
    save(training / "fixture.json", {"simulation": True})
    native = {
        "schema_version": 1,
        "kind": "native_training_collection",
        "simulation": True,
        "run_directory": str(native_run),
        "retained_files": {"fixture.json": file_entry(training / "fixture.json")},
        "checkpoints": [{"path": checkpoint, "required_files_observed": True}],
    }
    native["collection_id"] = digest(native)
    save(training / "report.json", native)
    results = []
    for fault in ["none", "crash", "missing"]:
        parent = output / "attempts" / fault
        parent.mkdir(parents=True)
        os.environ.update(
            EVAL_BASE_DIR=str(parent), EVAL_OUTPUT_DIR=str(parent), NATIVE_EVAL_SHIM_FAULT=fault
        )
        request = {
            "schema_version": 1,
            "kind": "native_evaluation_request",
            "owner": OWNER,
            "training_collection_id": native["collection_id"],
            "checkpoint": checkpoint,
            "declared_simulation": True,
            "jobs": [
                {
                    "model_path": str(model),
                    "task_path": "hellaswag",
                    "n_shot": 0,
                    "eval_suite": "lm-eval-harness",
                }
            ],
        }
        request_path = output / (fault + "-request.json")
        save(request_path, request)
        returned = schedule_evals(
            models=str(model),
            tasks="hellaswag",
            n_shot=0,
            log_samples=True,
            skip_checks=True,
            local=True,
            venv_path=str(venv),
            tasks_per_job=1,
        )
        assert returned is None  # Failure is logged/swallowed upstream too.
        attempts = list(parent.glob("*/jobs.csv"))
        assert len(attempts) == 1
        attempt = attempts[0].parent
        collect_results(
            str(attempt), str(attempt / "report.csv"), check=True, fetch_all_metrics=True
        )
        report = collect_evaluation(
            training, checkpoint, attempt, output / ("retained-" + fault), request=request_path
        )
        assert report["status"] == ("reports_complete" if fault == "none" else "partial")
        assert report["simulation"] is True and report["runtime_effective"] is None
        if fault == "none":
            assert report["derived_values_verified"] is True
            with (attempt / "report.csv").open() as stream:
                assert len(list(csv.DictReader(stream))) == 2
        results.append(
            {
                "case": fault,
                "status": report["status"],
                "gaps": report["gaps"],
                "collection_id": report["collection_id"],
                "schedule_returned_without_exception": True,
            }
        )
    save(
        output / "qualification.json",
        {
            "owner": OWNER,
            "simulation": True,
            "cases": results,
            "boundary": "Only generated python -m lm_eval subprocess is replaced; real schedule, Bash and collect run.",
            "model_or_scientific_qualification": False,
            "shim_sha256": hashlib.sha256(shim.read_bytes()).hexdigest(),
        },
    )
    print(json.dumps({"ok": True, "cases": len(results), "output": str(output)}))


if __name__ == "__main__":
    main()
