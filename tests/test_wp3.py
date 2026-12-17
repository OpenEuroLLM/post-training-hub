"""Offline contract tests; their fake producer never qualifies upstream behavior."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import zstandard

from prelude_hub.data import annotate, canonicalize
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json
from prelude_hub.store import ArtifactStore
from prelude_hub.wp3 import UPSTREAM_REVISION, Wp3PackerAdapter


@pytest.fixture
def inputs(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    records = canonicalize([
        {"id": "one", "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hello 👋"}]},
        {"id": "two", "messages": [{"role": "user", "content": "Drop"}, {"role": "assistant", "content": "Low score"}]},
        {"id": "three", "messages": [{"role": "user", "content": "Preserve"}, {"role": "assistant", "content": "answer", "reasoning_content": "reason"}]},
    ], "openai", source_id="synthetic-source")
    build = store.put("canonical", {"records": records, "simulation": False})
    sidecar = annotate(records, build_id=build, kind="judge-a")
    for row, score in zip(sidecar["rows"], [5, 1, 5], strict=True):
        row["score"] = score
    annotation = store.put("annotation", {"inputs": [build], "sidecar": sidecar, "simulation": True})
    return store, records, dict(build_id=build, sidecars=[sidecar], policy={"min_score": 2},
                               attempt_root=tmp_path / "attempts", annotation_ids=(annotation,), shard_size=1)


def producer(monkeypatch, fault=None):
    """Generate contract fixtures and targeted corruption, without importing WP3."""
    calls = []

    def run(argv, **kwargs):
        mode = argv[argv.index("--mode") + 1]
        calls.append((mode, kwargs))
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["ROCR_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["HIP_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert not any(key.startswith("SLURM_") for key in kwargs["env"])
        assert "--token-count" not in argv
        if fault == "process":
            return SimpleNamespace(returncode=9)
        if fault == "timeout":
            raise subprocess.TimeoutExpired(argv, 1)
        if fault == "missing_executable":
            raise FileNotFoundError("absent executable")
        collection = Path(argv[argv.index("--collection-dir") + 1])
        metadata = json.loads((collection / "metadata.yaml").read_text())
        config = metadata["release"]["default"]
        envelopes = [json.loads(line) for line in (collection / "source/rows/records.jsonl").read_text().splitlines()]
        selected = [row for row in envelopes if row["id"] not in config["block"]]
        raw = collection / "release-raw/rows/records.jsonl.zst"
        metrics_file = raw.with_name("." + raw.name + ".metrics.json")

        def compressed(rows):
            return zstandard.ZstdCompressor().compress(b"".join(canonical_json(row) + b"\n" for row in rows))

        if mode == "release":
            raw.parent.mkdir(parents=True)
            raw.write_bytes(compressed(selected))
            metrics = {
                "input": {"document_read": len(envelopes)},
                "block_list": {"document_removed": len(envelopes) - len(selected), "blocklist_length": len(config["block"])},
                "counts": {"documents": len(selected), "segments": sum(row["text"].count("\n") + 1 for row in selected),
                           "characters": sum(len(row["text"]) for row in selected), "unique_keys": list(selected[0]) if selected else []},
                "output": {"document_written": len(selected), "size_bytes": raw.stat().st_size},
            }
            metrics_file.write_bytes(canonical_json(metrics))
        if mode == "merge":
            destination = collection / "release/rows"
            destination.mkdir(parents=True)
            size = int(config["shard"][:-1])
            for index, offset in enumerate(range(0, len(selected), size)):
                (destination / f"shard_{index:04d}.jsonl.zst").write_bytes(compressed(selected[offset:offset + size]))
            metrics = json.loads(metrics_file.read_text())
            metrics["counts"]["unique_keys"].reverse()
            for path in (destination / "metrics.json", destination.parent / "metrics.json"):
                path.write_bytes(canonical_json(metrics))
            if fault == "mutation":
                selected[0]["canonical"]["messages"][0]["content"] = "corrupt"
                raw.write_bytes(compressed(selected))
            if fault == "identity":
                selected[0]["id"] = "wrong-id"
                (destination / "shard_0000.jsonl.zst").write_bytes(compressed(selected[:size]))
            if fault == "json_type":
                # Python considers 1 == True; canonical JSON identity must not.
                selected[0]["canonical"]["metadata"]["flag"] = 1
                raw.write_bytes(compressed(selected))
            if fault == "missing":
                (destination / "shard_0000.jsonl.zst").unlink()
            if fault == "extra":
                (destination / "unexpected.json").write_text("{}")
            if fault == "sampler":
                metrics["DynamicSampler"] = {"sampler_ratio_exceptions": 1}
                metrics_file.write_bytes(canonical_json(metrics))
            if fault == "metrics":
                metrics["counts"]["documents"] = 77
                metrics_file.write_bytes(canonical_json(metrics))
            if fault == "aggregate":
                metrics["output"]["document_written"] = 77
                (destination / "metrics.json").write_bytes(canonical_json(metrics))
            if fault == "bad_metrics":
                metrics_file.write_text("{}")
            if fault == "nonobject_metrics":
                metrics_file.write_text('{"input": 17}')
            if fault == "zstd":
                raw.write_bytes(b"bad-zstd")
            if fault == "duplicate_json":
                raw.write_bytes(zstandard.ZstdCompressor().compress(b'{"id":"one","id":"two"}\n'))
            if fault == "expanded":
                raw.write_bytes(zstandard.ZstdCompressor().compress(b" " * 100_000))
            if fault == "input":
                (collection / "metadata.yaml").write_text("{}")
            if fault == "link":
                (destination / "link").symlink_to(raw)
            if callable(fault):
                fault()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("prelude_hub.wp3.subprocess.run", run)
    return calls


def adapter(**kwargs):
    return Wp3PackerAdapter(("fake-wp3-producer",), runtime_identity="fixture-runtime@1", simulation=True, **kwargs)


def test_explicit_selection_preserves_records_and_reproduces_package(inputs, monkeypatch):
    store, records, arguments = inputs
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "9")
    calls = producer(monkeypatch)
    original = deepcopy(records)
    first = adapter().package(store, records, **arguments)
    arguments["sidecars"][0]["rows"].reverse()
    # Reordering observations changes retained request identity, but never joins/membership.
    arguments["annotation_ids"] = ()
    second = adapter().package(store, records, **arguments)
    third = adapter().package(store, records, **arguments)
    assert records == original
    assert first["records"] == second["records"] == [records[0], records[2]]
    assert second["package"] == third["package"]
    assert second["receipt"] != third["receipt"]
    assert [mode for mode, _ in calls] == ["lint", "release", "merge"] * 3
    package = store.get(third["package"])
    assert package["payload"]["simulation"]
    assert package["payload"]["shard_document_counts"] == [1, 1]
    assert set(package["files"]) == {"rows/shard_0000.jsonl.zst", "rows/shard_0001.jsonl.zst"}
    receipt = store.get(third["receipt"])
    assert receipt["payload"]["status"] == "succeeded"
    assert receipt["payload"]["execution_simulation"]
    assert not receipt["payload"]["producer_authenticated"]
    assert "collection/release-raw/rows/.records.jsonl.zst.metrics.json" in receipt["files"]
    assert store.verify(third["receipt"])


@pytest.mark.parametrize("policy,expected", [({}, 3), ({"min_score": 99}, 0)])
def test_keep_all_or_drop_all_are_explicit(inputs, monkeypatch, policy, expected):
    store, records, arguments = inputs
    producer(monkeypatch)
    arguments["policy"] = policy
    result = adapter().package(store, records, **arguments)
    assert len(result["records"]) == expected
    assert len(store.get(result["package"])["files"]) == expected


@pytest.mark.parametrize("fault,code", [
    ("process", "WP3_PROCESS"), ("timeout", "WP3_EXECUTION"), ("missing_executable", "WP3_EXECUTION"),
    ("mutation", "WP3_OUTPUT_MUTATION"), ("identity", "WP3_OUTPUT_MUTATION"),
    ("missing", "WP3_OUTPUT_FILES"), ("extra", "WP3_OUTPUT_FILES"),
    ("sampler", "WP3_SAMPLER_FAILURE"), ("nonobject_metrics", "WP3_SAMPLER_FAILURE"),
    ("metrics", "WP3_METRICS"), ("aggregate", "WP3_METRICS"), ("bad_metrics", "WP3_EXECUTION"),
    ("zstd", "WP3_EXECUTION"), ("duplicate_json", "data.invalid_json"),
    ("expanded", "WP3_OUTPUT_LIMIT"), ("input", "WP3_INPUT_MUTATION"), ("link", "WP3_UNSAFE_OUTPUT"),
])
def test_failures_retain_evidence_without_publishing_package(inputs, monkeypatch, fault, code):
    store, records, arguments = inputs
    producer(monkeypatch, fault)
    with pytest.raises(HubError, match=code) as error:
        adapter().package(store, records, **arguments)
    attempts = store.list("wp3_attempt")
    assert len(attempts) == 1
    receipt = store.get(attempts[0]["id"])
    assert receipt["payload"]["status"] == "failed"
    assert receipt["payload"]["error"]["code"] == code
    assert attempts[0]["id"] in error.value.hint
    assert "request.json" in receipt["files"]
    assert store.list("wp3_package") == []


@pytest.mark.parametrize("change,code", [
    (lambda a: a.update(sidecars=[]), "WP3_ANNOTATIONS"),
    (lambda a: a.update(sidecars=[], annotation_ids=()), "selection.coverage"),
    (lambda a: a["sidecars"][0].update(build_id="stale"), "annotation.identity"),
    (lambda a: a["sidecars"][0]["rows"][0].update(input_view_hash="stale"), "annotation.view"),
    (lambda a: a["sidecars"][0]["rows"].append(a["sidecars"][0]["rows"][0]), "annotation.cardinality"),
    (lambda a: a["sidecars"].append(a["sidecars"][0]), "selection.sidecar"),
    (lambda a: a["sidecars"][0]["rows"].pop(), "annotation.coverage"),
    (lambda a: a["sidecars"][0]["rows"][0].update(status="error"), "selection.unknown"),
    (lambda a: a.update(policy={"pii": "mask"}), "INVALID_FIELDS"),
    (lambda a: a.update(policy={"sample": "random"}), "INVALID_FIELDS"),
    (lambda a: a.update(shard_size=0), "WP3_POLICY"),
    (lambda a: a.update(policy={"deduplicate": "false"}), "WP3_POLICY"),
    (lambda a: a.update(policy={"languages": "en"}), "WP3_POLICY"),
    (lambda a: a.update(policy={"languages": ["en"]}), "WP3_POLICY"),
    (lambda a: a["sidecars"][0].update(simulation="false"), "WP3_ANNOTATIONS"),
])
def test_invalid_policy_or_annotations_block_execution(inputs, monkeypatch, change, code):
    store, records, arguments = inputs
    calls = producer(monkeypatch)
    arguments["annotation_ids"] = ()
    change(arguments)
    if code == "WP3_ANNOTATIONS" and arguments["sidecars"] == []:
        arguments["annotation_ids"] = ("missing",)
    with pytest.raises(HubError, match=code):
        adapter().package(store, records, **arguments)
    assert not calls
    assert not store.list("wp3_attempt")


@pytest.mark.parametrize("argv,kwargs", [
    ((), {}), ((None,), {}), (("wp3",), {"runtime_identity": ""}),
    (("wp3",), {"upstream_revision": "not-qualified"}),
    (("wp3",), {"simulation": "false"}), (("wp3",), {"timeout_seconds": -1}),
    (("wp3",), {"timeout_seconds": float("nan")}),
])
def test_invalid_runtime(argv, kwargs):
    with pytest.raises(HubError, match="WP3_RUNTIME"):
        Wp3PackerAdapter(argv, **{"runtime_identity": "test@1", **kwargs})


def test_runtime_descriptor_tracks_command_bytes_without_paths(tmp_path, inputs, monkeypatch):
    one, two = tmp_path / "one.py", tmp_path / "two.py"
    one.write_text("print('same')")
    two.write_bytes(one.read_bytes())
    first = Wp3PackerAdapter((str(one),), runtime_identity="runtime@1", simulation=True)
    second = Wp3PackerAdapter((str(two),), runtime_identity="runtime@1", simulation=True)
    assert first.descriptor() == second.descriptor()
    assert str(tmp_path) not in json.dumps(first.descriptor())
    assert first.descriptor()["configuration"]["revision"] == UPSTREAM_REVISION
    producer(monkeypatch, lambda: one.write_text("print('changed')"))
    store, records, arguments = inputs
    with pytest.raises(HubError, match="WP3_RUNTIME_DRIFT"):
        first.package(store, records, **arguments)


def test_record_binding_annotation_binding_limits_and_paths(inputs, monkeypatch, tmp_path):
    store, records, arguments = inputs
    producer(monkeypatch)
    with pytest.raises(HubError, match="WP3_RECORDS"):
        adapter().package(store, [], **arguments)
    with pytest.raises(HubError, match="WP3_RECORDS"):
        adapter().package(store, records + records[:1], **arguments)
    altered = deepcopy(records)
    altered[0]["metadata"]["new"] = "changed"
    with pytest.raises(HubError, match="WP3_INPUT_BINDING"):
        adapter().package(store, altered, **arguments)
    arguments["sidecars"][0]["rows"][0]["score"] = 4
    with pytest.raises(HubError, match="WP3_ANNOTATIONS"):
        adapter().package(store, records, **arguments)
    arguments["annotation_ids"] = ()
    monkeypatch.setattr("prelude_hub.wp3.MAX_INPUT_BYTES", 1)
    with pytest.raises(HubError, match="WP3_INPUT_LIMIT"):
        adapter().package(store, records, **arguments)
    monkeypatch.setattr("prelude_hub.wp3.MAX_INPUT_BYTES", 64_000_000)
    (tmp_path / "link").symlink_to(tmp_path / "store", target_is_directory=True)
    arguments["attempt_root"] = tmp_path / "link/attempts"
    with pytest.raises(HubError, match="WP3_ATTEMPT_PATH"):
        adapter().package(store, records, **arguments)


def test_json_type_changes_cannot_hide_behind_python_equality(inputs, monkeypatch):
    store, records, arguments = inputs
    records[0]["metadata"]["flag"] = True
    arguments.update(build_id=store.put("canonical", {"records": records, "simulation": False}),
                     sidecars=[], annotation_ids=(), policy={})
    producer(monkeypatch, "json_type")
    with pytest.raises(HubError, match="WP3_OUTPUT_MUTATION"):
        adapter().package(store, records, **arguments)


def test_real_execution_keeps_source_or_annotation_simulation(inputs, monkeypatch):
    store, records, arguments = inputs
    producer(monkeypatch)
    arguments["sidecars"][0]["simulation"] = False
    arguments["annotation_ids"] = (store.put("annotation", {
        "inputs": [arguments["build_id"]], "sidecar": arguments["sidecars"][0], "simulation": True,
    }),)
    # Command bytes remain a contract fake; this tests only flag propagation.
    actual_flag = Wp3PackerAdapter(("fake-wp3-producer",), runtime_identity="fixture-flag-test@1")
    result = actual_flag.package(store, records, **arguments)
    assert store.get(result["package"])["payload"]["simulation"]
    assert not store.get(result["receipt"])["payload"]["execution_simulation"]
    arguments.update(sidecars=[], annotation_ids=(), policy={})
    result = actual_flag.package(store, records, **arguments)
    assert not store.get(result["package"])["payload"]["simulation"]
    arguments["input_simulation"] = True
    result = actual_flag.package(store, records, **arguments)
    assert store.get(result["package"])["payload"]["simulation"]


def test_language_selection_requires_complete_observations(inputs, monkeypatch):
    store, records, arguments = inputs
    producer(monkeypatch)
    lid = annotate(records, build_id=arguments["build_id"], kind="lid")
    for row in lid["rows"]:
        row.update(status="ok", detected_language="en", confidence=1.0)
    arguments.update(sidecars=[lid], annotation_ids=(), policy={"require_lid": True, "languages": ["en"]})
    result = adapter().package(store, records, **arguments)
    assert result["records"] == records
    receipt = store.get(result["receipt"])["payload"]
    assert receipt["execution"]["guards"]["HF_HUB_OFFLINE"] == "1"
    assert receipt["execution"]["slurm_environment_removed"]
