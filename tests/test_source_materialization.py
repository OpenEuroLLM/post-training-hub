"""Handoff identity around synthetic native source-materialization receipts.

The owning native suite tests the actual Parquet decoder; these ports exercise
canonicalization, ordered manifest identity, freezing, resume and collection.
"""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from prelude_hub import native_data as data, native_handoff as nh, sft_run
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, bytes_digest
from prelude_hub.pinned_files import file_entry
from test_campaign import inputs as inputs, write_yaml
from test_consumer import tokenizer as tokenizer
from test_native_data import preparation as preparation, conversation, assert_clean
from test_native_handoff import native as native, finish
from test_sft_run import standalone as standalone
from test_frozen_conditioning import fixture_freezer, CONDITIONED_TEMPLATE


POLICY = {
    "schema_version": 1,
    "kind": "conversation_source",
    "adapter": "openai",
    "mapping": {"retain": {"id": "original_id"}},
}


def write_rows(path, rows):
    path.write_bytes(
        b"".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False).encode() + b"\n" for row in rows
        )
    )


def source_manifest(path, members):
    value = {
        "schema_version": 1,
        "kind": "native_sft_source_members",
        "members": [
            {
                "path": member.name,
                "format": "parquet" if member.suffix == ".parquet" else "jsonl",
                "pin": file_entry(member),
            }
            for member in members
        ],
    }
    path.write_bytes(canonical_json(value) + b"\n")
    return value


def materializer(source, output):
    """Synthetic producer port; no native sampling/classification is simulated."""
    output.mkdir()
    raw = (
        source.read_bytes()
        if source.name.endswith(".sources.json")
        else canonical_json(
            {
                "schema_version": 1,
                "kind": "native_sft_source_members",
                "members": [{"path": source.name, "format": "parquet", "pin": file_entry(source)}],
            }
        )
    )
    declared = json.loads(raw)
    rows, observed = [], []
    for ordinal, member in enumerate(declared["members"], 1):
        path = source.parent / member["path"]
        loaded = (
            pq.read_table(path).to_pylist()
            if member["format"] == "parquet"
            else [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        )
        start = len(rows) + 1
        rows.extend(loaded)
        observed.append(
            {
                **member,
                "ordinal": ordinal,
                "row_count": len(loaded),
                "source_rows": {"start": start, "stop": len(rows) + 1},
            }
        )
    write_rows(output / "source.jsonl", rows)
    (output / "source-input-manifest.json").write_bytes(raw)
    (output / "source-ingestion.json").write_bytes(
        canonical_json(
            {
                "schema_version": 1,
                "kind": "native_source_materialization",
                "input_manifest": {
                    "file": "source-input-manifest.json",
                    "pin": file_entry(output / "source-input-manifest.json"),
                },
                "source": {"file": "source.jsonl", "pin": file_entry(output / "source.jsonl")},
                "source_rows": len(rows),
                "members": observed,
                "source_files": {},
                "claim": "Synthetic port.",
            }
        )
    )


def materialized(preparation, *, parquet=False):
    paths, config, template_hash = preparation
    root = paths["train_data"].parent
    original = [conversation("same"), conversation("same")]
    pq.write_table(pa.Table.from_pylist(original), root / "first.parquet", row_group_size=1)
    if parquet:
        paths["train_data"] = root / "first.parquet"
    else:
        write_rows(root / "second.jsonl", original[:1])
        paths["train_data"] = root / "train.sources.json"
        source_manifest(
            paths["train_data"],
            [root / "first.parquet", root / "second.jsonl", root / "first.parquet"],
        )
    return paths, config, template_hash


@pytest.mark.parametrize("parquet", [False, True])
def test_materialized_source_preserves_all_ordered_occurrences(preparation, parquet):
    paths, config, template_hash = materialized(preparation, parquet=parquet)
    with data.prepare_data(
        paths, config, template_hash, source_policy=POLICY, source_materializer=materializer
    ) as prepared:
        root = prepared.directory
        count = 2 if parquet else 5
        records = [
            json.loads(line) for line in (root / "source-records.jsonl").read_bytes().splitlines()
        ]
        assert prepared.source_rows == prepared.examples == count
        assert len({row["record_id"] for row in records}) == count
        assert [row["metadata"]["original_id"] for row in records] == ["same"] * count
        assert [row["source_locator"]["row"] for row in records] == list(range(1, count + 1))
        assert prepared.reference["receipt"]["source_ingestion"]["pin"] == file_entry(
            root / "source-ingestion.json"
        )
    assert_clean(paths)


def test_order_change_affects_identity_even_when_decoded_bytes_are_equal(preparation):
    paths, config, template_hash = preparation
    root = paths["train_data"].parent
    first, second = root / "a.jsonl", root / "b.jsonl"
    for path in (first, second):
        write_rows(path, [conversation("same")])
    paths["train_data"] = root / "train.sources.json"
    observed = []
    for members in ([first, second], [second, first]):
        source_manifest(paths["train_data"], members)
        with data.prepare_data(
            paths, config, template_hash, source_policy=POLICY, source_materializer=materializer
        ) as prepared:
            observed.append(
                ((prepared.directory / "source.jsonl").read_bytes(), prepared.reference)
            )
    assert observed[0][0] == observed[1][0]
    assert observed[0][1] != observed[1][1]
    assert observed[0][1]["receipt"]["input_digest"] != observed[1][1]["receipt"]["input_digest"]


def test_materialized_population_flows_to_freezer_before_prefixes(preparation):
    paths, config, template_hash = materialized(preparation)
    config["thinking_conditioning"] = {"enable": True, "default_mode_omission_probability": 0.5}
    paths["chat_template"].write_text(CONDITIONED_TEMPLATE)
    template_hash = bytes_digest(CONDITIONED_TEMPLATE.encode())[7:]
    calls = []

    def freezer(source, identities, output, **kwargs):
        calls.append([json.loads(row) for row in source.read_bytes().splitlines()])
        fixture_freezer(source, identities, output, **kwargs)

    with data.prepare_data(
        paths,
        config,
        template_hash,
        source_policy=POLICY,
        source_materializer=materializer,
        conditioning_freezer=freezer,
    ) as prepared:
        assert len(calls) == 1 and len(calls[0]) == 5
        assert prepared.source_rows == 5
        assert {"conditioning", "source_ingestion"} <= prepared.reference["receipt"].keys()


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("source_rows", 9),
        ("source", {}),
        ("input_manifest", {}),
        ("members", []),
    ],
)
def test_materializer_cannot_change_source_or_manifest_contract(preparation, field, value):
    paths, config, template_hash = materialized(preparation)

    def corrupt(source, output):
        materializer(source, output)
        path = output / "source-ingestion.json"
        observed = json.loads(path.read_bytes())
        observed[field] = value
        path.write_bytes(canonical_json(observed))

    with pytest.raises(HubError, match="SFT_SOURCE_INPUT"):
        with data.prepare_data(
            paths, config, template_hash, source_policy=POLICY, source_materializer=corrupt
        ):
            pass
    assert_clean(paths)


@pytest.mark.parametrize(
    "change", ["order", "repeat", "interval", "total", "manifest", "single-pin", "missing-owner"]
)
def test_order_repetition_intervals_and_bound_manifest_fail_closed(preparation, change):
    paths, config, template_hash = materialized(preparation, parquet=change == "single-pin")

    def corrupt(source, output):
        materializer(source, output)
        path = output / "source-ingestion.json"
        value = json.loads(path.read_bytes())
        if change == "order":
            value["members"].reverse()
        if change == "repeat":
            value["members"].pop()
        if change == "interval":
            value["members"][1]["source_rows"]["start"] = 1
        if change == "total":
            value["source_rows"] += 1
        if change in {"manifest", "single-pin"}:
            original = output / "source-input-manifest.json"
            original.write_bytes(original.read_bytes() + b"\n")
            value["input_manifest"]["pin"] = file_entry(original)
            if change == "single-pin":
                changed = json.loads(original.read_bytes())
                changed["members"][0]["pin"]["sha256"] = "sha256:" + "0" * 64
                original.write_bytes(canonical_json(changed))
                value["input_manifest"]["pin"] = file_entry(original)
                value["members"][0]["pin"] = changed["members"][0]["pin"]
        path.write_bytes(canonical_json(value))

    with pytest.raises(HubError, match="SFT_SOURCE_INPUT"):
        with data.prepare_data(
            paths,
            config,
            template_hash,
            source_policy=POLICY,
            source_materializer=None if change == "missing-owner" else corrupt,
        ):
            pass
    assert_clean(paths)


def test_jsonl_bytes_do_not_enter_materializer(preparation):
    paths, config, template_hash = preparation
    original = paths["train_data"].read_bytes()
    with data.prepare_data(
        paths,
        config,
        template_hash,
        source_materializer=lambda *args: pytest.fail("JSONL must keep its original byte contract"),
    ) as prepared:
        assert (prepared.directory / "source.jsonl").read_bytes() == original
        assert "source_ingestion" not in prepared.reference["receipt"]


@pytest.fixture
def prepared_materialized(standalone, tmp_path, monkeypatch):
    path, bindings, output = standalone
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([conversation("first")]), source)
    manifest = tmp_path / "train.sources.json"
    source_manifest(manifest, [source, source])
    values = yaml.safe_load(bindings.read_text())
    values["train_data"] = manifest.name
    write_yaml(bindings, values)
    # Retain duplicate IDs as source metadata, as the materialized v3 policy does.
    source_policy = path.parent / "source.yaml"
    write_yaml(source_policy, POLICY)
    campaign_doc = yaml.safe_load(path.read_text())
    campaign_doc.update(schema_version=2, source="source.yaml")
    write_yaml(path, campaign_doc)
    monkeypatch.setattr(
        nh, "_materialize_source", lambda checkout, python, patch, *args: materializer(*args)
    )
    sft_run.prepare_sft_run(path, bindings, output)
    return path, bindings, output, manifest


def test_materialized_handoff_resume_and_collection_pin_current_manifest(
    prepared_materialized, tmp_path
):
    path, bindings, output, manifest = prepared_materialized
    values = yaml.safe_load(bindings.read_text())
    report = finish(output, tmp_path / "collection")
    for name in ("source-ingestion.json", "source-input-manifest.json"):
        assert report["retained_files"]["handoff/" + name] == file_entry(output / name)
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(bindings, values)
    resumed = tmp_path / "resumed"
    sft_run.prepare_sft_run(path, bindings, resumed)
    assert (resumed / "source-input-manifest.json").read_bytes() == manifest.read_bytes()
    finish(resumed, tmp_path / "resumed-collection")
    values["resume_handoff"] = str(resumed)
    write_yaml(bindings, values)
    # Same decoded bytes, different current descriptor bytes still forbid resume.
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(HubError, match="Resume preparation differs"):
        sft_run.prepare_sft_run(path, bindings, tmp_path / "changed-resume")


@pytest.mark.parametrize("change", ["missing", "receipt", "order", "pin", "during-copy"])
def test_collection_rejects_changed_or_incomplete_source_evidence(
    prepared_materialized, tmp_path, monkeypatch, change
):
    from prelude_hub import native_training
    from prelude_hub.identity import digest
    from test_sft_sources import reseal

    _, _, output, _ = prepared_materialized
    if change == "missing":
        (output / "source-input-manifest.json").unlink()
        manifest = json.loads((output / "manifest.json").read_bytes())
        del manifest["files"]["source-input-manifest.json"]
        manifest["handoff_id"] = digest({k: v for k, v in manifest.items() if k != "handoff_id"})
        (output / "manifest.json").write_bytes(canonical_json(manifest))
    elif change == "receipt":
        value = json.loads((output / "preparation.json").read_bytes())
        value["receipt"]["source_ingestion"]["pin"]["bytes"] += 1
        reseal(output, "preparation.json", value)
    elif change in {"order", "pin"}:
        value = json.loads((output / "source-ingestion.json").read_bytes())
        if change == "order":
            value["members"][0]["ordinal"] = 2
        else:
            value["members"][0]["pin"]["sha256"] = "sha256:" + "0" * 64
        reseal(output, "source-ingestion.json", value)
        reference = json.loads((output / "preparation.json").read_bytes())
        reference["receipt"]["source_ingestion"]["pin"] = file_entry(
            output / "source-ingestion.json"
        )
        reseal(output, "preparation.json", reference)
    else:
        original = native_training._file_metadata

        def moving(path, destination=None):
            if path == output / "source-input-manifest.json":
                before = path.read_bytes()
                path.write_bytes(before + b"\n")
                try:
                    return original(path, destination)
                finally:
                    path.write_bytes(before)
            return original(path, destination)

        monkeypatch.setattr(native_training, "_file_metadata", moving)
    with pytest.raises(HubError):
        native_training.collect_training(output, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_producer_cannot_misreport_decoded_row_count(preparation):
    paths, config, template_hash = materialized(preparation)

    def corrupt(source, output):
        materializer(source, output)
        path = output / "source-ingestion.json"
        value = json.loads(path.read_bytes())
        value["source_rows"] += 1
        value["members"][-1]["row_count"] += 1
        value["members"][-1]["source_rows"]["stop"] += 1
        path.write_bytes(canonical_json(value))

    with pytest.raises(HubError, match="Canonical records must retain every"):
        with data.prepare_data(
            paths, config, template_hash, source_policy=POLICY, source_materializer=corrupt
        ):
            pass


@pytest.mark.parametrize("owner", ["post-training-trl", "megatron-prelude"])
def test_execution_format_gate_is_owner_specific(native, tmp_path, owner):
    from prelude_hub.sft_execution import _configuration

    _, bindings, _ = native
    path = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([conversation("first")]), path)
    value = yaml.safe_load(bindings.read_text())
    value["train_data"] = path.name
    if owner == "megatron-prelude":
        value["megatron_checkout"] = value.pop("post_training_checkout")
        for key in (
            "megatron_source_archive",
            "megatron_checkpoint",
            "megatron_checkpoint_receipt",
            "bridge_checkout",
        ):
            value[key] = "native"
    write_yaml(bindings, value)
    if owner == "megatron-prelude":
        with pytest.raises(HubError, match="JSONL"):
            _configuration(bindings, None, implementation=owner)
    else:
        observed, _ = _configuration(bindings, None, implementation=owner)
        assert observed["train_data"] == str(path)


@pytest.mark.parametrize("failure", [None, "json", "utf8", "stdout", "source"])
def test_native_materialization_process_result_binds_exported_source(
    tmp_path, monkeypatch, failure
):
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([conversation("first")]), source)
    output = tmp_path / "output"

    def exported(checkout, root, patch):
        assert patch.read_bytes() == b"selected patch"
        producer = root / "producer"
        directory = producer / "src/post_training/data"
        directory.mkdir(parents=True)
        for name in ("source_materialization.py", "frozen_conditioning.py", "preparation_check.py"):
            (directory / name).write_bytes(b"# synthetic source marker\n")
        return producer

    def run(argv, cwd):
        materializer(source, output)
        path = output / "source-ingestion.json"
        value = json.loads(path.read_bytes())
        value["source_files"] = {
            name: file_entry(cwd / "src/post_training/data" / name)
            for name in (
                "source_materialization.py",
                "frozen_conditioning.py",
                "preparation_check.py",
            )
        }
        if failure == "source":
            value["source_files"] = {}
        path.write_bytes(canonical_json(value))
        if failure == "json":
            return b"SOURCE_MATERIALIZATION_RESULT {\n"
        if failure == "utf8":
            return b"\xff"
        if failure == "stdout":
            return b"SOURCE_MATERIALIZATION_RESULT {}\n"
        return b"SOURCE_MATERIALIZATION_RESULT " + canonical_json(value) + b"\n"

    monkeypatch.setattr(nh, "_source", exported)
    monkeypatch.setattr(nh, "_run", run)
    if failure:
        with pytest.raises(HubError):
            nh._materialize_source(tmp_path, "python", b"selected patch", source, output)
    else:
        nh._materialize_source(tmp_path, "python", b"selected patch", source, output)


@pytest.mark.parametrize("conditioned", [False, True])
def test_direct_and_manifest_render_identical_ordered_tool_json(preparation, conditioned):
    paths, config, _ = preparation
    template = CONDITIONED_TEMPLATE.replace(
        "'\\n\\n# Tools'", "'\\n\\n# Tools\\n' + (tools | tojson)"
    ).replace("'# Tools'", "'# Tools\\n' + (tools | tojson)")
    calls = """{% if message.tool_calls %}{% for call in message.tool_calls %}{{ call.function.name }}{{ call.function.arguments if call.function.arguments is string else call.function.arguments | tojson }}{% endfor %}{% endif %}"""
    template = template.replace("{{ message.content }}", "{{ message.content }}" + calls)
    paths["chat_template"].write_text(template)
    template_hash = bytes_digest(template.encode())[7:]
    config["thinking_conditioning"] = {"enable": conditioned}
    raw = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"zeta": {"type": "string"}, "alpha": {"type": "string"}},
                    },
                },
            }
        ],
        "messages": [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": {"zeta": "Z", "alpha": "A"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "result"},
            {"role": "assistant", "content": "answer"},
        ],
    }
    original = paths["train_data"]
    original.write_text(json.dumps(raw, ensure_ascii=False, sort_keys=False) + "\n")
    manifest = original.parent / "ordered.sources.json"
    source_manifest(manifest, [original])
    observed = []
    for selected in (original, manifest):
        paths["train_data"] = selected
        with data.prepare_data(
            paths,
            config,
            template_hash,
            source_materializer=materializer,
            conditioning_freezer=fixture_freezer,
        ) as prepared:
            examples = [
                json.loads(row)
                for row in (prepared.directory / "preparation-examples.jsonl")
                .read_bytes()
                .splitlines()
            ]
            for example in examples:
                assert example["rendered"].index('"zeta"') < example["rendered"].index('"alpha"')
            observed.append(
                [
                    {
                        key: example[key]
                        for key in ("input_ids", "assistant_masks", "labels", "rendered")
                    }
                    for example in examples
                ]
            )
    assert observed[0] == observed[1]
