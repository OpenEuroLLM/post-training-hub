"""Real CPU preparation retains identities while scaling beyond sample fixtures."""

from copy import deepcopy
import gc
import json
import sqlite3
import tracemalloc

import pytest
import yaml

from prelude_hub import campaign, native_data as native
from prelude_hub.data import canonicalize
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, canonical_json, digest
from prelude_hub.pinned_files import file_entry
from test_campaign import inputs as inputs
from test_consumer import tokenizer as tokenizer


@pytest.fixture
def preparation(inputs):
    campaign_path, bindings, _ = inputs
    values = yaml.safe_load(bindings.read_text())
    paths = {key: bindings.parent / value for key, value in values.items() if key != "schema_version"}
    config = yaml.safe_load((campaign_path.parent / "configs/sft.yaml").read_text())["config"]
    template_hash = bytes_digest(paths["chat_template"].read_bytes())[7:]
    return paths, config, template_hash


def conversation(identifier):
    return {"id": identifier, "messages": [
        {"role": "user", "content": "Hello ä"},
        {"role": "assistant", "content": "Answer 🌈"},
    ]}


def write_rows(path, count, *, long_ids=False):
    with path.open("wb") as stream:
        for index in range(count):
            identifier = str(index) + ("x" * 4096 if long_ids else "")
            stream.write(canonical_json(conversation(identifier)) + b"\n")


def assert_clean(paths):
    assert not list(paths["output_root"].glob(".sft-data-*"))


def test_streamed_reference_matches_materialized_native_contract(preparation):
    paths, config, template_hash = preparation
    # The established fixture includes reasoning, multiple targets, tools and Unicode.
    legacy = campaign._prepared(paths, config, template_hash)
    raw, upstream, effective, bundle, exported = legacy
    records = canonicalize([json.loads(raw)], source_id=bytes_digest(raw), file=str(paths["train_data"]))
    with native.prepare_data(paths, config, template_hash) as prepared:
        directory = prepared.directory
        reference = json.loads((directory / "preparation.json").read_bytes())
        examples = [json.loads(line) for line in (directory / reference["examples_file"]).read_bytes().splitlines()]
        assert prepared.source_rows == 1 and prepared.examples == 3
        assert examples == bundle["examples"]
        assert {example["record_id"] for example in examples} == {record["record_id"] for record in records}
        assert reference["receipt"] == bundle["receipt"]
        assert reference["schema_version"] == 2
        assert reference["example_count"] == len(examples)
        assert reference["examples_pin"] == file_entry(directory / reference["examples_file"])
        assert (directory / "prepared.jsonl").read_bytes() == b"".join(canonical_json(row) + b"\n" for row in exported)
        assert (directory / "source.jsonl").read_bytes() == raw
        assert (directory / "upstream-template.jinja").read_bytes() == upstream
        assert (directory / "effective-template.jinja").read_bytes() == effective
        assert prepared.files() == {name: file_entry(directory / name) for name in (
            "source.jsonl", "prepared.jsonl", "preparation.json", "preparation-examples.jsonl",
            "upstream-template.jinja", "effective-template.jinja",
        )}
    assert not directory.exists()
    assert_clean(paths)


def test_large_preparation_uses_a_stable_snapshot_without_accumulating_rows(preparation, monkeypatch):
    paths, config, template_hash = preparation
    # Warm the actual tokenizer/template stack before measuring application growth.
    with native.prepare_data(paths, config, template_hash):
        pass
    original_read = native._read_regular

    def only_small_controls(path):
        assert path == paths["chat_template"], "Source data must not use the whole-file reader"
        return original_read(path)

    monkeypatch.setattr(native, "_read_regular", only_small_controls)
    peaks = []
    for count in (50, 1000):
        write_rows(paths["train_data"], count, long_ids=True)
        if count == 1000:
            assert paths["train_data"].stat().st_size > 2_000_000
        gc.collect()
        tracemalloc.start()
        try:
            with native.prepare_data(paths, config, template_hash) as prepared:
                assert prepared.source_rows == prepared.examples == count
                assert prepared.reference["receipt"]["example_count"] == count
                assert prepared.reference["examples_pin"] == file_entry(prepared.directory / "preparation-examples.jsonl")
            _, peak = tracemalloc.get_traced_memory()
            peaks.append(peak)
        finally:
            tracemalloc.stop()
        assert_clean(paths)
    # Twenty times as many records must not retain twenty times their payload.
    # Allow the constant 1 MiB copy/hash buffers and allocator variation.
    assert peaks[1] < peaks[0] + 4 * 1024 * 1024, peaks
    assert peaks[1] < 8 * 1024 * 1024, peaks


def test_duplicate_record_id_far_apart_in_stream_is_not_reset(preparation):
    paths, config, template_hash = preparation
    write_rows(paths["train_data"], 257)
    with paths["train_data"].open("ab") as stream:
        stream.write(canonical_json(conversation("0")) + b"\n")
    with pytest.raises(HubError, match="data.duplicate_id") as failure:
        with native.prepare_data(paths, config, template_hash):
            pytest.fail("Duplicate source ID was accepted")
    assert f'{paths["train_data"]}:258.id' in failure.value.location
    assert_clean(paths)


@pytest.mark.parametrize("tail", [
    b'{"messages":\xff}\n', b'{"messages":[],"messages":[]}\n', b'{broken\n',
    b'[]\n', b'{"messages":[]}\n',
    b'{"messages":[{"role":"assistant","content":""}]}\n',
    b'{"id":NaN,"messages":[{"role":"assistant","content":"answer"}]}\n',
    b'{"messages":[{"role":"assistant","content":"answer"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"number","default":1e999}}}]}\n',
    json.dumps(conversation("utf16")).encode("utf-16"),
    json.dumps(conversation("utf32")).encode("utf-32"),
])
def test_invalid_late_record_aborts_without_partial_preparation(preparation, tail):
    paths, config, template_hash = preparation
    write_rows(paths["train_data"], 101)
    with paths["train_data"].open("ab") as stream:
        stream.write(tail)
    before = file_entry(paths["train_data"])
    with pytest.raises(HubError):
        with native.prepare_data(paths, config, template_hash):
            pytest.fail("Invalid late record was accepted")
    assert file_entry(paths["train_data"]) == before
    assert_clean(paths)


@pytest.mark.parametrize("raw", [b"", b"\n \t\n"])
def test_empty_input_is_actionable_and_leaves_no_workspace(preparation, raw):
    paths, config, template_hash = preparation
    paths["train_data"].write_bytes(raw)
    with pytest.raises(HubError, match="at least one source conversation"):
        with native.prepare_data(paths, config, template_hash):
            pytest.fail("Empty source was accepted")
    assert_clean(paths)


def test_blank_lines_do_not_change_logical_record_ids(preparation):
    paths, config, template_hash = preparation
    paths["train_data"].write_bytes(b"\n" + canonical_json(conversation("first")) + b"\n \n" + canonical_json(conversation("second")) + b"\n")
    legacy = campaign._prepared(paths, config, template_hash)
    with native.prepare_data(paths, config, template_hash) as prepared:
        assert prepared.source_rows == 2
        assert prepared.reference["receipt"] == legacy[3]["receipt"]


def test_template_mismatch_rejects_before_tokenizer_loading(preparation, monkeypatch):
    import transformers

    paths, config, _ = preparation
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: pytest.fail("Loaded tokenizer before checking template"))
    with pytest.raises(HubError, match="declared SHA256"):
        with native.prepare_data(paths, config, "0" * 64):
            pytest.fail("Wrong template was accepted")
    assert_clean(paths)


def test_mid_copy_source_change_is_rejected(preparation, monkeypatch):
    from prelude_hub import store

    paths, config, template_hash = preparation
    original = store.os.read
    changed = False

    def mutate(descriptor, size):
        nonlocal changed
        raw = original(descriptor, size)
        if raw and not changed:
            changed = True
            with paths["train_data"].open("ab") as stream:
                stream.write(b"\n")
        return raw

    monkeypatch.setattr(store.os, "read", mutate)
    with pytest.raises(HubError, match="File changed"):
        with native.prepare_data(paths, config, template_hash):
            pytest.fail("A moving source was copied")
    assert changed
    assert_clean(paths)


def test_retained_source_change_during_preparation_is_rejected(preparation, monkeypatch):
    paths, config, template_hash = preparation
    original = native.iter_prelude_examples

    def mutate(*args, **kwargs):
        yield from original(*args, **kwargs)
        retained = next(paths["output_root"].glob(".sft-data-*/source.jsonl"))
        with retained.open("ab") as stream:
            stream.write(b"\n")

    monkeypatch.setattr(native, "iter_prelude_examples", mutate)
    with pytest.raises(HubError, match="Retained source changed"):
        with native.prepare_data(paths, config, template_hash):
            pytest.fail("A modified retained source was accepted")
    assert_clean(paths)


def test_original_edit_after_snapshot_cannot_change_retained_inputs(preparation, monkeypatch):
    paths, config, template_hash = preparation
    original = native.iter_prelude_examples
    before = paths["train_data"].read_bytes()

    def mutate(*args, **kwargs):
        paths["train_data"].write_bytes(canonical_json(conversation("a later edit")) + b"\n")
        yield from original(*args, **kwargs)

    monkeypatch.setattr(native, "iter_prelude_examples", mutate)
    with native.prepare_data(paths, config, template_hash) as prepared:
        assert prepared.source_rows == 1 and prepared.examples == 3
        assert (prepared.directory / "source.jsonl").read_bytes() == before
        assert file_entry(paths["train_data"]) != file_entry(prepared.directory / "source.jsonl")
    assert_clean(paths)


def test_connection_and_temporary_files_close_after_consumer_error(preparation, monkeypatch):
    paths, config, template_hash = preparation
    original = native.sqlite3.connect
    connections = []

    def tracked(*args, **kwargs):
        connection = original(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(native.sqlite3, "connect", tracked)
    config = deepcopy(config)
    config["sft"]["max_seq_length"] = 1
    with pytest.raises(HubError, match="consumer_length"):
        with native.prepare_data(paths, config, template_hash):
            pytest.fail("Overlength conversation was accepted")
    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].execute("SELECT 1")
    assert_clean(paths)


def test_caller_failure_cleans_prepared_workspace(preparation):
    paths, config, template_hash = preparation
    with pytest.raises(RuntimeError, match="publication cancelled"):
        with native.prepare_data(paths, config, template_hash) as prepared:
            assert prepared.directory.exists()
            raise RuntimeError("publication cancelled")
    assert_clean(paths)


def test_array_identity_can_be_observed_between_streamed_records():
    array = native.ArrayDigest()
    assert array.identity() == digest([])
    array.add({"first": "ä", "nested": [1, None]})
    first = array.identity()
    array.add({"second": True})
    assert first == digest([{"first": "ä", "nested": [1, None]}])
    assert array.identity() == digest([{"first": "ä", "nested": [1, None]}, {"second": True}])
    assert array.count == 2


def test_missing_local_tokenizer_dependency_explains_preparation_boundary(preparation, monkeypatch):
    import builtins

    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == 'transformers':
            raise ModuleNotFoundError('No transformers', name='transformers')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', importing)
    paths, config, template_hash = preparation
    with pytest.raises(HubError, match='SFT_PREPARATION_DEPENDENCY') as error:
        with native.prepare_data(paths, config, template_hash):
            pytest.fail('Missing tokenizer dependency was accepted')
    assert 'native_python selects later native subprocesses' in error.value.hint
    assert_clean(paths)
