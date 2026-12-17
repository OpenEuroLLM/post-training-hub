"""Native report retention rejects ambiguous jobs and preserves unknown runtime facts."""

import csv
import json
import tracemalloc
from contextlib import contextmanager

import pytest

from prelude_hub import native_evaluation as ne
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.pinned_files import file_entry


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def evidence(tmp_path):
    training, attempt = tmp_path / "training", tmp_path / "attempt"
    training.mkdir()
    (attempt / "results").mkdir(parents=True)
    write_json(training / "control.json", {"retained": True})
    checkpoint = "checkpoints/checkpoint-2"
    native = {
        "schema_version": 1,
        "kind": "native_training_collection",
        "run_directory": str(tmp_path / "native"),
        "simulation": None,
        "retained_files": {"control.json": file_entry(training / "control.json")},
        "checkpoints": [{"path": checkpoint, "required_files_observed": True}],
    }
    native["collection_id"] = digest(native)
    write_json(training / "report.json", native)
    model = str(tmp_path / "native" / checkpoint)
    job = {"model_path": model, "task_path": "tiny", "n_shot": 0, "eval_suite": "lm_eval"}
    request = {
        "schema_version": 1,
        "kind": "native_evaluation_request",
        "owner": ne.OWNER,
        "training_collection_id": native["collection_id"],
        "checkpoint": checkpoint,
        "jobs": [job],
        "declared_simulation": True,
    }
    write_json(tmp_path / "request.json", request)
    write_csv(attempt / "jobs.csv", [job])
    result = {
        "model_name": model,
        "results": {"tiny": {"acc,none": 0.5}},
        "n-shot": {"tiny": 0},
        "n-samples": {"tiny": {"original": 2, "effective": 2}},
    }
    write_json(attempt / "results/run_20261217.json", result)
    samples = attempt / "results/samples_tiny_20261217.jsonl"
    samples.write_text(
        json.dumps({"doc_id": 0, "resps": ["a"]})
        + "\n"
        + json.dumps({"doc_id": 1, "resps": ["b"]})
        + "\n"
    )
    metric = {
        "model_name": model,
        "task": "tiny",
        "n_shot": 0,
        "metric_name": "acc",
        "performance": 0.5,
    }
    write_csv(attempt / "report.csv", [metric])
    return {
        "root": tmp_path,
        "training": training,
        "attempt": attempt,
        "checkpoint": checkpoint,
        "output": tmp_path / "retained",
        "request": request,
        "native": native,
        "job": job,
        "result": result,
        "samples": samples,
        "metric": metric,
    }


def collect(e):
    return ne.collect_evaluation(
        e["training"],
        e["checkpoint"],
        e["attempt"],
        e["output"],
        request=e["root"] / "request.json",
    )


def update_request(e):
    write_json(e["root"] / "request.json", e["request"])


def update_native(e):
    e["native"].pop("collection_id", None)
    e["native"]["collection_id"] = digest(e["native"])
    e["request"]["training_collection_id"] = e["native"]["collection_id"]
    write_json(e["training"] / "report.json", e["native"])
    update_request(e)


def test_complete_report_is_retained_without_runtime_claim(evidence):
    e = evidence
    result = collect(e)
    assert result["status"] == "reports_complete" and result["simulation"] is True
    assert result["runtime_effective"] is None and result["verified_runtime"] is None
    assert result["runtime_qualified"] is result["canonical_policy_qualified"] is False
    assert (e["output"] / "attempt/results/samples_tiny_20261217.jsonl").read_bytes() == e[
        "samples"
    ].read_bytes()
    stored = json.loads((e["output"] / "report.json").read_text())
    identity = stored.pop("collection_id")
    assert digest(stored) == identity
    assert not list(e["root"].glob(".pending-native-eval-*"))


@pytest.mark.parametrize(
    "declared,inherited,expected",
    [(False, None, None), (None, None, None), (False, True, True), (None, False, None)],
)
def test_declared_real_never_verifies_runtime(evidence, declared, inherited, expected):
    e = evidence
    e["request"]["declared_simulation"] = declared
    e["native"]["simulation"] = inherited
    update_native(e)
    result = collect(e)
    assert result["declared_simulation"] is declared and result["simulation"] is expected


@pytest.mark.parametrize(
    "problem,reason",
    [
        ("missing_result", "missing_result"),
        ("missing_samples", "missing_samples_or_incomplete_counts"),
        ("counts", "missing_samples_or_incomplete_counts"),
        ("duplicates", "sample_count_or_identity_mismatch"),
        ("few_samples", "sample_count_or_identity_mismatch"),
        ("missing_csv", "missing_derived_report"),
        ("empty_csv", "missing_derived_report"),
    ],
)
def test_incomplete_upstream_output_stays_partial(evidence, problem, reason):
    e = evidence
    if problem == "missing_result":
        (e["attempt"] / "results/run_20261217.json").unlink()
    elif problem == "missing_samples":
        e["samples"].unlink()
    elif problem == "counts":
        e["result"]["n-samples"]["tiny"]["effective"] = 1
        write_json(e["attempt"] / "results/run_20261217.json", e["result"])
    elif problem == "duplicates":
        e["samples"].write_text('{"doc_id":0}\n{"doc_id":0}\n')
    elif problem == "few_samples":
        e["samples"].write_text('{"doc_id":0}\n')
    elif problem == "missing_csv":
        (e["attempt"] / "report.csv").unlink()
    else:
        write_csv(e["attempt"] / "report.csv", [], list(e["metric"]))
    result = collect(e)
    assert result["status"] == "partial" and reason in {g["reason"] for g in result["gaps"]}


@pytest.mark.parametrize(
    "problem",
    [
        "output_exists",
        "overlap",
        "identity",
        "checkpoint_missing",
        "checkpoint_incomplete",
        "checkpoint_path",
        "owner",
        "declared_type",
        "job_fields",
        "job_model",
        "job_suite",
        "job_task",
        "job_shots",
        "duplicate_request",
        "missing_jobs",
        "different_jobs",
        "duplicate_scheduled",
        "csv_header",
        "csv_extra",
        "csv_short",
        "csv_shots",
        "unknown_result",
        "duplicate_result",
        "result_format",
        "no_metrics",
        "result_shot",
        "invalid_samples",
        "invalid_doc_id",
        "unexpected_csv",
        "csv_number",
        "csv_nan",
        "csv_metric",
    ],
)
def test_invalid_or_ambiguous_inputs_fail_without_publication(evidence, problem):
    e = evidence
    if problem == "output_exists":
        e["output"].mkdir()
    elif problem == "overlap":
        e["output"] = e["attempt"] / "nested"
    elif problem == "identity":
        e["native"]["collection_id"] = "wrong"
        write_json(e["training"] / "report.json", e["native"])
    elif problem == "checkpoint_missing":
        e["native"]["checkpoints"] = []
        update_native(e)
    elif problem == "checkpoint_incomplete":
        e["native"]["checkpoints"][0]["required_files_observed"] = False
        update_native(e)
    elif problem == "checkpoint_path":
        e["checkpoint"] = "../unsafe"
        e["native"]["checkpoints"][0]["path"] = "../unsafe"
        update_native(e)
    elif problem == "owner":
        e["request"]["owner"] = {}
        update_request(e)
    elif problem == "declared_type":
        e["request"]["declared_simulation"] = "false"
        update_request(e)
    elif problem.startswith("job_"):
        field = {
            "job_fields": "extra",
            "job_model": "model_path",
            "job_suite": "eval_suite",
            "job_task": "task_path",
            "job_shots": "n_shot",
        }[problem]
        e["request"]["jobs"][0][field] = "wrong"
        update_request(e)
    elif problem == "duplicate_request":
        e["request"]["jobs"] *= 2
        update_request(e)
    elif problem == "missing_jobs":
        (e["attempt"] / "jobs.csv").unlink()
    elif problem == "different_jobs":
        write_csv(e["attempt"] / "jobs.csv", [{**e["job"], "task_path": "other"}])
    elif problem == "duplicate_scheduled":
        write_csv(e["attempt"] / "jobs.csv", [e["job"], e["job"]])
    elif problem == "csv_header":
        (e["attempt"] / "jobs.csv").write_text("wrong\nx\n")
    elif problem == "csv_extra":
        with (e["attempt"] / "jobs.csv").open("a") as f:
            f.write("x,y,0,lm_eval,extra\n")
    elif problem == "csv_short":
        with (e["attempt"] / "jobs.csv").open("a") as f:
            f.write("x,y\n")
    elif problem == "csv_shots":
        write_csv(e["attempt"] / "jobs.csv", [{**e["job"], "n_shot": "1.2"}])
    elif problem == "unknown_result":
        e["result"]["model_name"] = "other"
        write_json(e["attempt"] / "results/run_20261217.json", e["result"])
    elif problem == "duplicate_result":
        write_json(e["attempt"] / "results/another_20261217.json", e["result"])
    elif problem == "result_format":
        write_json(e["attempt"] / "results/run_20261217.json", {"not_results": True})
    elif problem == "no_metrics":
        e["result"]["results"]["tiny"] = {"alias": "tiny"}
        write_json(e["attempt"] / "results/run_20261217.json", e["result"])
    elif problem == "result_shot":
        e["result"]["n-shot"]["tiny"] = False
        write_json(e["attempt"] / "results/run_20261217.json", e["result"])
    elif problem == "invalid_samples":
        e["samples"].write_text("{\n")
    elif problem == "invalid_doc_id":
        e["samples"].write_text('{"doc_id":"0"}\n')
    else:
        field, value = {
            "unexpected_csv": ("task", "other"),
            "csv_number": ("performance", "wrong"),
            "csv_nan": ("performance", "nan"),
            "csv_metric": ("metric_name", ""),
        }[problem]
        write_csv(e["attempt"] / "report.csv", [{**e["metric"], field: value}])
    with pytest.raises(HubError):
        collect(e)
    if problem != "output_exists":
        assert not e["output"].exists()
    assert not list(e["root"].glob(".pending-native-eval-*"))


def test_large_evidence_is_retained(evidence):
    target = evidence["attempt"] / "native.log"
    with target.open("wb") as stream:
        for _ in range(17):
            stream.write(b"x" * 1024 * 1024)
    result = collect(evidence)
    assert result["status"] == "reports_complete"
    assert file_entry(evidence["output"] / "attempt/native.log") == file_entry(target)


@pytest.mark.parametrize("schema", [1, 2])
def test_training_collection_versions_are_readable(evidence, schema):
    evidence["native"]["schema_version"] = schema
    update_native(evidence)
    assert collect(evidence)["status"] == "reports_complete"


@pytest.mark.parametrize("schema", [None, True, 3])
def test_unknown_training_collection_schema_is_rejected(evidence, schema):
    evidence["native"]["schema_version"] = schema
    update_native(evidence)
    with pytest.raises(HubError, match="identity is invalid"):
        collect(evidence)


def test_large_sample_responses_are_streamed_and_retained(evidence):
    count = 2048
    with evidence["samples"].open("w") as stream:
        for doc_id in range(count):
            stream.write(json.dumps({"doc_id": doc_id, "resps": ["x" * 8192]}) + "\n")
    evidence["result"]["n-samples"]["tiny"] = {"original": count, "effective": count}
    write_json(evidence["attempt"] / "results/run_20261217.json", evidence["result"])
    assert evidence["samples"].stat().st_size > 16 * 1024 * 1024
    tracemalloc.start()
    try:
        assert ne._sample_ids(evidence["samples"], count)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2 * 1024 * 1024
    assert collect(evidence)["status"] == "reports_complete"
    assert file_entry(evidence["output"] / "attempt/results" / evidence["samples"].name) == file_entry(evidence["samples"])


@pytest.mark.parametrize("raw", [
    '{"doc_id":0,"doc_id":1}\n', '{"doc_id":0,"score":NaN}\n',
    '{"doc_id":0,"score":1e999}\n',
])
def test_sample_duplicate_keys_and_nonfinite_values_are_rejected(evidence, raw):
    evidence["samples"].write_text(raw)
    with pytest.raises(HubError):
        collect(evidence)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-32"])
def test_samples_require_utf8(evidence, encoding):
    evidence["samples"].write_bytes('{"doc_id":0}'.encode(encoding))
    with pytest.raises(HubError, match="invalid"):
        collect(evidence)


def test_blank_lines_and_shuffled_sample_ids_are_complete(evidence):
    evidence["samples"].write_text('\n {"doc_id":1} \n\n{"doc_id":0}\n')
    assert collect(evidence)["status"] == "reports_complete"


def test_staged_samples_mutation_cannot_be_published(evidence, monkeypatch):
    original = ne._sample_ids

    def changed(path, count):
        result = original(path, count)
        path.write_text('{"doc_id":0,"resps":["altered"]}\n')
        return result

    monkeypatch.setattr(ne, "_sample_ids", changed)
    with pytest.raises(HubError):
        collect(evidence)
    assert not evidence["output"].exists()


def test_empty_native_log_is_retained(evidence):
    (evidence["attempt"] / "stderr.log").write_bytes(b"")
    result = collect(evidence)
    assert result["status"] == "reports_complete"
    assert result["retained_files"]["attempt/stderr.log"]["bytes"] == 0
    assert (evidence["output"] / "attempt/stderr.log").read_bytes() == b""


def test_source_change_during_copy(evidence, monkeypatch):
    real = ne._file_metadata

    def changed(source, dest):
        value = real(source, dest)
        return {**value, "size": value["size"] + 1}

    monkeypatch.setattr(ne, "_file_metadata", changed)
    with pytest.raises(HubError, match="changed during copying"):
        collect(evidence)


def test_control_change_during_copy(evidence, monkeypatch):
    real = ne._json

    def changed(path):
        value = real(path)
        return (
            {**value, "changed": True}
            if ".pending-native-eval-" in str(path) and path.name == "report.json"
            else value
        )

    monkeypatch.setattr(ne, "_json", changed)
    with pytest.raises(HubError, match="changed during copying"):
        collect(evidence)


@pytest.mark.parametrize("which", ["attempt", "request"])
def test_source_change_before_publication(evidence, monkeypatch, which):
    real = ne._observations

    def changed(root, expected):
        value = real(root, expected)
        target = (
            evidence["attempt"] / "new.txt"
            if which == "attempt"
            else evidence["root"] / "request.json"
        )
        target.write_text("changed")
        return value

    monkeypatch.setattr(ne, "_observations", changed)
    with pytest.raises(HubError, match="changed during collection"):
        collect(evidence)


def test_publisher_collision_preserves_other_output(evidence, monkeypatch):
    @contextmanager
    def collision(path):
        evidence["output"].mkdir()
        (evidence["output"] / "other").write_text("preserved")
        yield

    monkeypatch.setattr(ne, "_publication_lock", collision)
    with pytest.raises(HubError, match="Another publisher"):
        collect(evidence)
    assert (evidence["output"] / "other").read_text() == "preserved"


@pytest.mark.parametrize("suite", ["lm-eval", "lm-eval-harness"])
def test_upstream_suite_aliases(evidence, suite):
    e = evidence
    e["job"]["eval_suite"] = suite
    update_request(e)
    write_csv(e["attempt"] / "jobs.csv", [e["job"]])
    assert collect(e)["status"] == "reports_complete"


def test_csv_cannot_contradict_retained_metrics(evidence):
    e = evidence
    write_csv(e["attempt"] / "report.csv", [{**e["metric"], "performance": 0.9}])
    result = collect(e)
    assert result["status"] == "partial" and result["derived_values_verified"] is False
    assert "derived_metric_mismatch" in {g["reason"] for g in result["gaps"]}


def test_metric_filter_suffix_matches_upstream_first_value_rule(evidence):
    e = evidence
    e["result"]["results"]["tiny"] = {
        "alias": "Tiny",
        "acc,strict": 0.5,
        "acc,flexible": 0.7,
        "sample_len": 2,
    }
    write_json(e["attempt"] / "results/run_20261217.json", e["result"])
    assert collect(e)["derived_values_verified"] is True


def test_out_of_range_doc_id_is_not_full_coverage(evidence):
    e = evidence
    e["samples"].write_text('{"doc_id":0}\n{"doc_id":9}\n')
    result = collect(e)
    assert result["status"] == "partial" and result["population_identity_verified"] is False


def test_duplicate_derived_metric_is_ambiguous(evidence):
    e = evidence
    write_csv(e["attempt"] / "report.csv", [e["metric"], e["metric"]])
    with pytest.raises(HubError, match="repeats"):
        collect(e)
