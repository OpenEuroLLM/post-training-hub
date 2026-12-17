"""Retain lm-eval reports from pinned oellm-eval without running inference.

Report completeness is an observation, not runtime or selection qualification.
"""

import csv
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

from .errors import HubError
from .identity import canonical_json, digest
from .native_training import (
    _finite_float, _invalid_constant, _inventory, _json, _json_stream, _path, _unique_pairs,
)
from .pinned_files import file_entry
from .review import _publication_lock
from .store import _file_metadata, _sync, _write

OWNER = {
    "repository": "OpenEuroLLM/oellm-eval",
    "revision": "70a81d6a023750974c416aab27895b1ff89012ce",
}
JOB_FIELDS = {"model_path", "task_path", "n_shot", "eval_suite"}


def _need(condition, message, location="native evaluation"):
    if not condition:
        raise HubError("NATIVE_EVALUATION", message, str(location))


def _csv(path, columns):
    with _json_stream(path) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        _need(
            reader.fieldnames is not None and columns <= set(reader.fieldnames),
            "CSV is missing required columns.",
            path,
        )
        for row in reader:
            _need(
                None not in row and all(value is not None for value in row.values()),
                "CSV rows must match the header.",
                path,
            )
            yield row


def _sample_ids(path, count):
    """Check exact ID coverage without retaining prompts or generated responses."""
    ids, rows = set(), 0
    try:
        with _json_stream(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_pairs,
                                 parse_float=_finite_float, parse_constant=_invalid_constant)
                _need(
                    isinstance(row, dict) and type(row.get("doc_id")) is int and row["doc_id"] >= 0,
                    "Every saved sample needs a nonnegative integer doc_id.",
                    path,
                )
                rows += 1
                if row["doc_id"] < count:
                    ids.add(row["doc_id"])
    except (ValueError, UnicodeDecodeError) as exc:
        raise HubError("NATIVE_EVALUATION", "Sample JSONL is incomplete or invalid.", str(path)) from exc
    return rows == count and len(ids) == count


def _job(row, model):
    _need(
        isinstance(row, dict) and set(row) == JOB_FIELDS,
        "Declare model_path, task_path, n_shot and eval_suite for each job.",
    )
    _need(
        row["model_path"] == model
        and row["eval_suite"] in {"lm_eval", "lm-eval", "lm-eval-harness"}
        and isinstance(row["task_path"], str)
        and re.fullmatch(r"[A-Za-z0-9_.-]+", row["task_path"])
        and type(row["n_shot"]) is int
        and row["n_shot"] >= 0,
        "This importer supports explicit lm_eval leaf tasks on the selected local checkpoint.",
    )
    return row["model_path"], row["task_path"], row["n_shot"]


def _shot(value):
    _need(
        isinstance(value, str) and value.isascii() and value.isdigit(),
        "CSV n_shot must be a nonnegative integer.",
    )
    return int(value)


def _observations(root, expected):
    observed, metric_values, gaps = {}, {}, []
    for path in sorted((root / "results").rglob("*.json")):
        result = _json(path)
        _need(
            isinstance(result.get("results"), dict) and bool(result["results"]),
            "Expected lm-eval result JSON; other harness formats need their own importer.",
            path,
        )
        for task in result["results"]:
            metrics = result["results"][task]
            _need(
                isinstance(metrics, dict)
                and any(type(value) in (int, float) for value in metrics.values())
                and type(result.get("n-shot", {}).get(task)) is int,
                "Result task needs numeric metrics and an integer few-shot count.",
                path,
            )
            key = result.get("model_name"), task, result.get("n-shot", {}).get(task)
            _need(
                key in expected and key not in observed,
                "Unexpected or duplicate result job; retain one unambiguous attempt.",
                path,
            )
            observed[key] = path.relative_to(root).as_posix()
            metric_values[key] = {}
            for raw_name, value in metrics.items():
                if type(value) in (int, float) and raw_name != "sample_len":
                    metric_values[key].setdefault(raw_name.split(",")[0], float(value))
            counts = result.get("n-samples", {}).get(task, {})
            count = counts.get("effective")
            valid_count = type(count) is int and count > 0 and count == counts.get("original")
            sample_path = path.with_name(f"samples_{task}_{path.stem.rsplit('_', 1)[-1]}.jsonl")
            if not valid_count or not sample_path.is_file():
                gaps.append({"job": list(key), "reason": "missing_samples_or_incomplete_counts"})
                continue
            if not _sample_ids(sample_path, count):
                gaps.append({"job": list(key), "reason": "sample_count_or_identity_mismatch"})
    for key in sorted(expected - observed.keys()):
        gaps.append({"job": list(key), "reason": "missing_result"})
    csv_path = root / "report.csv"
    reported, csv_metrics = set(), set()
    if csv_path.is_file():
        for row in _csv(csv_path, {"model_name", "task", "n_shot", "metric_name", "performance"}):
            try:
                value = float(row["performance"])
            except ValueError as exc:
                raise HubError(
                    "NATIVE_EVALUATION", "CSV performance must be numeric.", str(csv_path)
                ) from exc
            _need(
                bool(row["metric_name"]) and math.isfinite(value),
                "CSV metric/performance must be finite and named.",
                csv_path,
            )
            key = row["model_name"], row["task"], _shot(row["n_shot"])
            _need(key in expected, "Derived CSV names an unexpected job.", csv_path)
            metric_key = (*key, row["metric_name"])
            _need(metric_key not in csv_metrics, "Derived CSV repeats a job/metric.", csv_path)
            csv_metrics.add(metric_key)
            if metric_values.get(key, {}).get(row["metric_name"]) != value:
                gaps.append(
                    {
                        "job": list(key),
                        "reason": "derived_metric_mismatch",
                        "metric": row["metric_name"],
                    }
                )
            reported.add(key)
    for key in sorted(expected - reported):
        gaps.append({"job": list(key), "reason": "missing_derived_report"})
    return {
        "result_files": sorted(set(observed.values())),
        "observed_jobs": len(observed),
        "gaps": gaps,
        "derived_values_verified": reported == expected
        and not any(gap["reason"] == "derived_metric_mismatch" for gap in gaps),
    }


def collect_evaluation(
    training_collection: Path,
    checkpoint: str,
    attempt_dir: Path,
    output_dir: Path,
    *,
    request: Path,
) -> dict:
    """Collect one existing attempt; require a separate explicit expected-job request.

    The attempt contains jobs.csv, results/* and report.csv from upstream collect.
    Local lm_eval leaf-task reports are supported by this importer.
    """
    training, attempt, output, request_path = map(
        _path, (training_collection, attempt_dir, output_dir, request)
    )
    _need(
        not output.exists(),
        "Choose a new collection directory; evidence is never overwritten.",
        output,
    )
    _need(
        not any(
            output.is_relative_to(source) or source.is_relative_to(output)
            for source in (training, attempt, request_path)
        ),
        "Keep output separate from its input evidence.",
        output,
    )
    native = _json(training / "report.json")
    _need(
        native.get("kind") == "native_training_collection"
        and type(native.get("schema_version")) is int
        and native["schema_version"] in {1, 2}
        and native.get("collection_id")
        == digest({k: v for k, v in native.items() if k != "collection_id"}),
        "Native training collection identity is invalid.",
        training,
    )
    training_files = {
        **native["retained_files"],
        "report.json": file_entry(training / "report.json"),
    }
    _need(_inventory(training) == training_files, "Training evidence differs from its retained content pins.", training)
    selected = [item for item in native["checkpoints"] if item["path"] == checkpoint]
    _need(
        len(selected) == 1 and selected[0]["required_files_observed"] is True,
        "Select one collected checkpoint with its required files observed.",
        checkpoint,
    )
    _need(
        re.fullmatch(
            r"(?:checkpoints/checkpoint-|inference_checkpoints/step-)[1-9][0-9]*", checkpoint
        ),
        "Use a native checkpoint path relative to its run.",
        checkpoint,
    )
    model = str(Path(native["run_directory"]) / checkpoint)
    submitted = _json(request_path)
    _need(
        set(submitted)
        == {
            "schema_version",
            "kind",
            "owner",
            "training_collection_id",
            "checkpoint",
            "jobs",
            "declared_simulation",
        }
        and type(submitted["schema_version"]) is int
        and submitted["schema_version"] == 1
        and submitted["kind"] == "native_evaluation_request"
        and submitted["owner"] == OWNER
        and submitted["training_collection_id"] == native["collection_id"]
        and submitted["checkpoint"] == checkpoint
        and (
            submitted["declared_simulation"] is None
            or type(submitted["declared_simulation"]) is bool
        )
        and isinstance(submitted["jobs"], list)
        and bool(submitted["jobs"]),
        "Request must pin this collection/checkpoint, expected jobs, owner and declared simulation.",
        request_path,
    )
    expected = {_job(row, model) for row in submitted["jobs"]}
    _need(len(expected) == len(submitted["jobs"]), "Requested jobs must be unique.", request_path)
    files = _inventory(attempt)
    _need(
        "jobs.csv" in files, "Supply one upstream attempt directory containing jobs.csv.", attempt
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".pending-native-eval-", dir=output.parent))
    try:
        retained = {}
        for prefix, source, inventory in (
            ("attempt", attempt, files),
            ("training", training, training_files),
            ("request", request_path.parent, {request_path.name: file_entry(request_path)}),
        ):
            for name, pin in inventory.items():
                destination = f"{prefix}/{name}"
                copied = _file_metadata(source / name, stage / destination)
                _need(
                    copied == {"sha256": pin["sha256"], "size": pin["bytes"]},
                    "Evidence changed during copying.",
                    name,
                )
                retained[destination] = pin
        _need(
            _json(stage / "training/report.json") == native
            and _json(stage / "request" / request_path.name) == submitted,
            "Training collection or request changed during copying.",
        )
        scheduled = []
        for row in _csv(stage / "attempt/jobs.csv", JOB_FIELDS):
            scheduled.append(_job({**row, "n_shot": _shot(row["n_shot"])}, model))
        _need(
            len(scheduled) == len(expected) and set(scheduled) == expected,
            "Scheduled jobs differ from the separate expected-job request.",
        )
        observations = _observations(stage / "attempt", expected)
        report = {
            "schema_version": 1,
            "kind": "native_evaluation_collection",
            "training_collection_id": native["collection_id"],
            "checkpoint": selected[0],
            "requested_owner": OWNER,
            "submitted_request": submitted,
            "declared_simulation": submitted["declared_simulation"],
            "simulation": True
            if submitted["declared_simulation"] is True or native.get("simulation") is True
            else None,
            "verified_runtime": None,
            "runtime_effective": None,
            "population_identity_verified": False,
            "runtime_qualified": False,
            "canonical_policy_qualified": False,
            "release_eligible": False,
            "status": "partial" if observations["gaps"] else "reports_complete",
            "expected_jobs": len(expected),
            **observations,
            "retained_files": retained,
            "claim": "Retained upstream reports and job/sample completeness only; runtime, checkpoint use and scientific policy remain unverified.",
        }
        _need(_inventory(attempt) == files, "Attempt changed during collection.", attempt)
        _need(_inventory(training) == training_files, "Training evidence changed during collection.", training)
        _need(
            file_entry(request_path) == retained["request/" + request_path.name],
            "Request changed during collection.",
            request_path,
        )
        _need(_inventory(stage) == retained, "Retained evidence changed before publication.", stage)
        report["collection_id"] = digest(report)
        _write(stage / "report.json", canonical_json(report))
        _sync(stage)
        with _publication_lock(output.parent / ("." + output.name + ".native-evaluation.lock")):
            _need(
                not output.exists() and not output.is_symlink(),
                "Another publisher created this collection.",
                output,
            )
            os.rename(stage, output)
            _sync(output.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {**report, "output": str(output)}
