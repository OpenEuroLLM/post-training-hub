"""Authored source semantics survive preparation, resume and portable collection."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import yaml

from prelude_hub import native_data, native_training, sft_execution, sft_run
from prelude_hub.data import iter_canonicalize
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from prelude_hub.pinned_files import file_entry
from test_campaign import inputs as inputs, tokenizer as tokenizer, write_yaml
from test_data import dolci_row
from test_native_data import preparation as preparation, conversation, assert_clean
from test_native_handoff import native as native, finish
from test_sft_execution import execution as execution
from test_sft_run import standalone as standalone


def source_policy():
    return {"schema_version": 1, "kind": "conversation_source", "adapter": "dolci",
            "mapping": {"rename": {"lang": "language"}, "retain": {
                "source": "source", "n_tokens": "n_tokens", "license": "license",
                "upstream_dataset": "upstream_dataset", "upstream_subset": "upstream_subset",
                "upstream_revision": "upstream_revision"}},
            "identity_fields": ["upstream_dataset", "upstream_revision"]}


def source_row(component="alpha"):
    return {**conversation("original-id"), "source": "aggregate", "lang": "fi",
            "n_tokens": 42, "license": "Apache-2.0", "upstream_dataset": component,
            "upstream_subset": "train", "upstream_revision": "a" * 40}


def write_source(path, rows):
    path.write_bytes(b"".join(canonical_json(row) + b"\n" for row in rows))


def add_source(path, binding):
    run = yaml.safe_load(path.read_text())
    run.update(schema_version=2, source="source.yaml")
    write_yaml(path, run)
    write_yaml(path.parent / "source.yaml", source_policy())
    values = yaml.safe_load(binding.read_text())
    write_source(binding.parent / values["train_data"], [source_row()])


@pytest.fixture
def sourced(standalone):
    path, binding, output = standalone
    add_source(path, binding)
    return path, binding, output


@pytest.mark.parametrize("key,value", [
    ("schema_version", True), ("schema_version", 2), ("kind", "other"),
    ("adapter", []), ("adapter", "unknown"), ("mapping", []),
    ("mapping", {"omit": {"license": "ignore"}}),
    ("mapping", {"rename": {"lang": ""}}), ("unknown", True),
    ("identity_fields", None), ("identity_fields", "upstream_dataset"),
    ("identity_fields", [1]), ("identity_fields", [""]),
    ("identity_fields", ["upstream_dataset", "upstream_dataset"]),
    ("identity_fields", ["unretained"]),
])
def test_source_policy_rejects_invalid_semantics(key, value):
    policy = source_policy()
    policy[key] = value
    with pytest.raises(HubError):
        native_data.validate_source_policy(policy)


def test_source_policy_default_namespace_is_explicit_and_detached():
    policy = source_policy()
    policy.pop("identity_fields")
    normalized = native_data.validate_source_policy(policy)
    assert normalized["identity_fields"] == []
    normalized["mapping"]["retain"].clear()
    assert policy["mapping"]["retain"]


def test_namespace_distinguishes_components_without_rewriting_original_id():
    policy = source_policy()
    rows = [source_row(), source_row("beta")]
    records = list(iter_canonicalize(rows, policy["adapter"], mapping=policy["mapping"],
                                    identity_fields=policy["identity_fields"]))
    assert records[0]["record_id"] != records[1]["record_id"]
    for record, row in zip(records, rows, strict=True):
        namespace = {key: row[key] for key in policy["identity_fields"]}
        assert record["identity_namespace"] == namespace
        assert record["source_locator"]["key"] == row["id"]
        assert record["record_id"] == digest({"source_id": "local", "source_key": row["id"], "namespace": namespace})
    for duplicated in (rows, [rows[0], rows[0]]):
        fields = [] if duplicated is rows else policy["identity_fields"]
        with pytest.raises(HubError, match="data.duplicate_id"):
            list(iter_canonicalize(duplicated, "dolci", mapping=policy["mapping"], identity_fields=fields))


@pytest.mark.parametrize("value", [None, "", " ", 3])
def test_namespace_requires_present_nonempty_text(value):
    row, policy = source_row(), source_policy()
    if value is None:
        row.pop("upstream_revision")
    else:
        row["upstream_revision"] = value
    with pytest.raises(HubError, match="nonempty text"):
        list(iter_canonicalize([row], "dolci", mapping=policy["mapping"], identity_fields=policy["identity_fields"]))


def test_native_source_bridge_retains_facts_and_exact_example_ranges(preparation):
    paths, config, template_hash = preparation
    rows = [source_row(), {**source_row("beta"), **dolci_row()}]
    write_source(paths["train_data"], rows)
    with native_data.prepare_data(paths, config, template_hash, source_policy=source_policy()) as data:
        root = data.directory
        provenance = json.loads((root / "source-provenance.json").read_bytes())
        records = [json.loads(line) for line in (root / "source-records.jsonl").read_bytes().splitlines()]
        examples = [json.loads(line) for line in (root / "preparation-examples.jsonl").read_bytes().splitlines()]
        assert data.source_rows == 2 and data.examples == 3
        assert provenance["admission"] == "not_assessed" and provenance["record_count"] == 2
        for name, key in (("source-policy.json", "policy_pin"), ("source-records.jsonl", "records_pin"), ("source.jsonl", "raw_source_pin")):
            assert provenance[key] == file_entry(root / name)
        assert set(data.reference) == {"schema_version", "kind", "examples_file", "examples_pin", "example_count", "receipt"}
        assert records[0]["example_range"] == {"start": 0, "stop": 1}
        assert records[1]["example_range"] == {"start": 1, "stop": 3}
        for row, record in zip(rows, records, strict=True):
            assert record["source_row_digest"] == digest(row)
            assert record["source_locator"]["key"] == row["id"]
            assert record["declared_language"] == "fi"
            assert record["metadata"]["license"] == "Apache-2.0"
            assert record["metadata"]["n_tokens"] == 42
            assert not {"messages", "tools", "mapping"} & set(record)
            selected = examples[record["example_range"]["start"]:record["example_range"]["stop"]]
            assert all(example["record_id"] == record["record_id"] for example in selected)
    assert_clean(paths)


@pytest.mark.parametrize("problem", ["unmapped", "ambiguous"])
def test_invalid_source_rows_abort_without_dropping_or_repair(preparation, problem):
    paths, config, template_hash = preparation
    row = source_row("beta")
    if problem == "unmapped":
        row["surprise_metadata"] = "keep me"
    else:
        row.update(dolci_row("weather(city='Helsinki'); weather(city='London')"))
    write_source(paths["train_data"], [source_row(), row])
    original = file_entry(paths["train_data"])
    with pytest.raises(HubError, match="data.unknown_field|data.tool_association"):
        with native_data.prepare_data(paths, config, template_hash, source_policy=source_policy()):
            pytest.fail("Source semantics were silently lost")
    assert file_entry(paths["train_data"]) == original
    assert_clean(paths)


@pytest.mark.parametrize("reference", ["../source.yaml", "/tmp/source.yaml", "run.yaml", "model.yaml", "train.yaml"])
def test_authored_source_reference_is_confined_and_distinct(sourced, reference):
    path, _, _ = sourced
    run = yaml.safe_load(path.read_text())
    run["source"] = reference
    write_yaml(path, run)
    with pytest.raises(HubError, match="relative file|inside this run|separate files"):
        sft_run.check_sft_run(path)


def test_source_provenance_survives_deletion_of_handoff(sourced, tmp_path):
    path, binding, handoff = sourced
    assert "source.yaml" in sft_run.check_sft_run(path)["files"]
    sft_run.prepare_sft_run(path, binding, handoff)
    expected = {name: (handoff / name).read_bytes() for name in (
        "source-policy.json", "source-records.jsonl", "source-provenance.json")}
    output = tmp_path / "collected"
    report = finish(handoff, output)
    shutil.rmtree(handoff)
    for name, raw in expected.items():
        assert (output / "handoff" / name).read_bytes() == raw
        assert report["retained_files"]["handoff/" + name] == file_entry(output / "handoff" / name)
    provenance = json.loads(expected["source-provenance.json"])
    record = json.loads(expected["source-records.jsonl"])
    assert provenance["admission"] == "not_assessed"
    assert record["source_locator"]["key"] == "original-id"
    assert record["identity_namespace"]["upstream_dataset"] == "alpha"


@pytest.mark.parametrize("changed", [False, "adapter", "mapping", "identity_fields", "formatting"])
def test_resume_preserves_authored_source_policy(sourced, tmp_path, changed):
    path, binding, handoff = sourced
    sft_run.prepare_sft_run(path, binding, handoff)
    finish(handoff, tmp_path / "first-collection")
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(handoff))
    write_yaml(binding, values)
    source = path.parent / "source.yaml"
    if changed:
        policy = yaml.safe_load(source.read_text())
        if changed == "adapter":
            policy["adapter"] = "openai"
        elif changed == "mapping":
            policy["mapping"]["retain"]["n_tokens"] = "declared_token_count"
        elif changed == "identity_fields":
            policy["identity_fields"] = ["upstream_dataset"]
        else:
            source.write_text(source.read_text() + "\n# Changed exact authored bytes\n")
        if changed != "formatting":
            write_yaml(source, policy)
    resumed = tmp_path / "resumed"
    if changed:
        with pytest.raises(HubError, match="Resume inputs"):
            sft_run.prepare_sft_run(path, binding, resumed)
        assert not resumed.exists()
    else:
        sft_run.prepare_sft_run(path, binding, resumed)
        assert (resumed / "source-provenance.json").read_bytes() == (handoff / "source-provenance.json").read_bytes()


def reseal(handoff, name, value):
    (handoff / name).write_bytes(canonical_json(value))
    manifest = json.loads((handoff / "manifest.json").read_bytes())
    manifest["files"][name] = file_entry(handoff / name)
    manifest["handoff_id"] = digest({key: value for key, value in manifest.items() if key != "handoff_id"})
    (handoff / "manifest.json").write_bytes(canonical_json(manifest))


@pytest.mark.parametrize("key,value", [
    ("unknown", True), ("schema_version", True), ("schema_version", 2),
    ("kind", "other"), ("policy_file", "../policy.json"),
    ("records_file", "other.jsonl"), ("record_count", True), ("record_count", 0),
    ("raw_source_pin", {}), ("admission", "accepted"),
    ("policy_pin", None), ("records_pin", {}),
])
def test_collection_rejects_resealed_inconsistent_source_provenance(sourced, tmp_path, key, value):
    path, binding, handoff = sourced
    sft_run.prepare_sft_run(path, binding, handoff)
    provenance = json.loads((handoff / "source-provenance.json").read_bytes())
    provenance[key] = value
    reseal(handoff, "source-provenance.json", provenance)
    output = tmp_path / "collection"
    with pytest.raises(HubError, match="Source provenance"):
        native_training.collect_training(handoff, output)
    assert not output.exists()


@pytest.mark.parametrize("missing", ["source-provenance.json", "source-policy.json", "source-records.jsonl"])
def test_collection_never_ignores_an_incomplete_source_evidence_set(sourced, tmp_path, missing):
    path, binding, handoff = sourced
    sft_run.prepare_sft_run(path, binding, handoff)
    (handoff / missing).unlink()
    manifest = json.loads((handoff / "manifest.json").read_bytes())
    del manifest["files"][missing]
    manifest["handoff_id"] = digest({key: value for key, value in manifest.items() if key != "handoff_id"})
    (handoff / "manifest.json").write_bytes(canonical_json(manifest))
    output = tmp_path / "collection"
    with pytest.raises(HubError, match="policy, records and control file together"):
        native_training.collect_training(handoff, output)
    assert not output.exists()


@pytest.mark.parametrize("name", ["source-policy.json", "source-records.jsonl", "source-provenance.json"])
@pytest.mark.parametrize("mutation", ["missing", "changed", "copy-time"])
def test_collection_rejects_lost_or_mutating_source_provenance(sourced, tmp_path, monkeypatch, name, mutation):
    path, binding, handoff = sourced
    sft_run.prepare_sft_run(path, binding, handoff)
    sidecar = handoff / name
    before = sidecar.read_bytes()
    if mutation == "missing":
        sidecar.unlink()
    elif mutation == "changed":
        sidecar.write_bytes(before + b"\n")
    else:
        original = native_training._file_metadata

        def changed_copy(path, destination=None):
            if path == sidecar:
                path.write_bytes(before + b"\n")
                try:
                    return original(path, destination)
                finally:
                    path.write_bytes(before)
            return original(path, destination)

        monkeypatch.setattr(native_training, "_file_metadata", changed_copy)
    output = tmp_path / "collection"
    with pytest.raises(HubError):
        native_training.collect_training(handoff, output)
    assert not output.exists()
    assert not list(output.parent.glob(".pending-native-*"))


def test_one_command_source_snapshot_survives_author_edits_and_resume(execution):
    path, binding, state = execution
    add_source(path, binding)
    run = yaml.safe_load(path.read_text())
    run["source"] = "policies/../source.yaml"
    (path.parent / "policies").mkdir()
    write_yaml(path, run)
    expected = deepcopy(sft_run.check_sft_run(path)["files"])
    state["train_exit"] = 75
    first = sft_execution.run_sft(path, binding, "42")
    attempt = Path(first["attempt"])
    assert json.loads((attempt / "authored.json").read_bytes())["files"] == expected
    assert (attempt / "authored/source.yaml").read_bytes() == (path.parent / "source.yaml").read_bytes()
    (path.parent / "source.yaml").write_text("broken after snapshot\n")
    state["train_exit"] = 0
    resumed = sft_execution.resume_sft(attempt, "42")
    assert resumed["status"] == "completed" and resumed["simulation"] is True
    assert (Path(resumed["attempt"]) / "handoff/source-provenance.json").read_bytes() == (attempt / "handoff/source-provenance.json").read_bytes()
