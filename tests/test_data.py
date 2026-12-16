import copy
import json

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest
from hypothesis import given, strategies as st

from prelude_hub.data import (
    annotate,
    canonicalize,
    clean,
    content_text,
    join_annotations,
    load_rows,
    select,
)
from prelude_hub.errors import HubError


def conversation(answer="Hello", **extra):
    return {
        "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": answer}],
        **extra,
    }


def tool_row():
    return {
        "id": "tool",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "Weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":"Helsinki"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "Cold"},
            {"role": "assistant", "content": "Cold today"},
        ],
    }


@pytest.mark.parametrize(
    "suffix",
    ["json", "jsonl", "ndjson", "csv", "tsv", "parquet", "arrow", "feather", "stream.arrow"],
)
def test_bounded_formats(tmp_path, suffix):
    rows = [{"prompt": "Moi", "response": "Hei"}, {"prompt": "Bonjour", "response": "Salut"}]
    path = tmp_path / ("sample." + suffix)
    if suffix == "json":
        path.write_text(json.dumps(rows))
    elif suffix in {"jsonl", "ndjson"}:
        path.write_text("\n" + "\n".join(json.dumps(row) for row in rows))
    elif suffix in {"csv", "tsv"}:
        sep = "\t" if suffix == "tsv" else ","
        path.write_text(sep.join(rows[0]) + "\n" + "\n".join(sep.join(r.values()) for r in rows))
    elif suffix == "parquet":
        pq.write_table(pa.Table.from_pylist(rows), path)
    else:
        table = pa.Table.from_pylist(rows)
        factory = ipc.new_stream if suffix.startswith("stream") else ipc.new_file
        with pa.OSFile(str(path), "wb") as sink, factory(sink, table.schema) as writer:
            writer.write_table(table)
    assert load_rows(path, max_rows=1) == rows[:1]
    assert load_rows(path, max_rows=10) == rows
    assert canonicalize(load_rows(path), "prompt-response")[0]["messages"][1]["content"] == "Hei"


@pytest.mark.parametrize(
    "filename,text,code",
    [
        ("x.json", "{}", "data.type"),
        ("x.json", "[1]", "data.type"),
        ("x.jsonl", "{bad", "data.invalid_json"),
        ("x.json", "[NaN]", "data.invalid_json"),
        ("x.csv", "a,a\n1,2", "data.columns"),
        ("x.csv", "a,b\n1", "data.columns"),
        ("x.csv", "a\n1,2", "data.columns"),
        ("x.foo", "[]", "data.format"),
    ],
)
def test_reader_failures(tmp_path, filename, text, code):
    path = tmp_path / filename
    path.write_text(text)
    with pytest.raises(HubError, match=code):
        load_rows(path)


def test_reader_limits_and_io(tmp_path, monkeypatch):
    path = tmp_path / "x.json"
    path.write_text("[]")
    for kwargs in ({"max_rows": 0}, {"max_rows": True}, {"max_bytes": -1}, {"max_bytes": 1}):
        with pytest.raises(HubError, match="data.limit"):
            load_rows(path, **kwargs)
    with pytest.raises(HubError, match="data.file"):
        load_rows(tmp_path / "absent")
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(HubError, match="data.file"):
        load_rows(link)
    path.write_bytes(b"\xff")
    with pytest.raises(HubError, match="data.read"):
        load_rows(path)
    pq.write_table(
        pa.table({"text": ["x" * 10000]}), tmp_path / "compressed.parquet", compression="gzip"
    )
    size = (tmp_path / "compressed.parquet").stat().st_size
    with pytest.raises(HubError, match="Decoded batch"):
        load_rows(tmp_path / "compressed.parquet", max_bytes=size)


@pytest.mark.parametrize(
    "adapter,row,prompt,answer",
    [
        ("openai", conversation(), "Hi", "Hello"),
        (
            "sharegpt",
            {
                "conversations": [
                    {"from": "human", "value": "Hi"},
                    {"from": "gpt", "value": "Hello"},
                ]
            },
            "Hi",
            "Hello",
        ),
        ("alpaca", {"instruction": "Sum", "input": "1+2", "output": "3"}, "Sum\n\n1+2", "3"),
        ("alpaca", {"instruction": "Sum", "output": "3"}, "Sum", "3"),
        ("prompt-response", {"prompt": "Hi", "response": "Hello"}, "Hi", "Hello"),
    ],
)
def test_named_adapters(adapter, row, prompt, answer):
    result = canonicalize([row], adapter)[0]
    assert result["messages"][0]["content"] == prompt
    assert result["messages"][1]["content"] == answer
    assert row == copy.deepcopy(row)


def test_mappings_provenance_and_stable_ids():
    row = {
        "uid": 17,
        "dialog": json.dumps(conversation()["messages"]),
        "source": {"name": "test"},
        "unused": 4,
        "language": "fi",
        "requested_language": "sv",
    }
    mapping = {
        "rename": {"uid": "id", "dialog": "messages"},
        "retain": {"source": "source"},
        "omit": {"unused": "Unused legacy score"},
    }
    one = canonicalize([row], mapping=mapping, source_id="revision-1", file="first")[0]
    two = canonicalize([row], mapping=mapping, source_id="revision-1", file="second")[0]
    assert one["record_id"] == two["record_id"]
    assert one["declared_language"] == "fi" and one["requested_language"] == "sv"
    assert one["metadata"] == {"source": {"name": "test"}}
    assert one["mapping"] == mapping
    assert "source" in row
    assert (
        canonicalize([{"text": "pretraining"}], "text")[0]["messages"][0]["content"]
        == "pretraining"
    )
    assert canonicalize(
        [conversation()], mapping={"rename": {"absent": "messages"}, "retain": {"missing": "meta"}}
    )


def test_duplicate_json_and_tool_field_types(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    path.write_text('{"prompt":"a","prompt":"b"}')
    with pytest.raises(HubError, match="Duplicate JSON"):
        load_rows(path)
    row = tool_row()
    row["tools"][0]["function"]["strict"] = True
    assert canonicalize([row])
    row["tools"][0]["function"]["strict"] = "yes"
    with pytest.raises(HubError, match="strict must be a boolean"):
        canonicalize([row])
    with pytest.raises(HubError, match="data.type"):
        canonicalize([conversation(tools=0)])


@pytest.mark.parametrize(
    "row,kwargs,code",
    [
        (conversation(), {"adapter": "magic"}, "data.adapter"),
        (conversation(), {"mapping": {"guess": {}}}, "unknown_field"),
        (conversation(), {"mapping": {"omit": {"x": ""}}}, "data.type"),
        (
            conversation(),
            {"mapping": {"omit": {"x": "reason"}, "retain": {"x": "x"}}},
            "data.mapping",
        ),
        (conversation(x=1), {"mapping": {"rename": {"x": "messages"}}}, "data.mapping"),
        (
            conversation(a=1, b=2),
            {"mapping": {"retain": {"a": "same", "b": "same"}}},
            "data.mapping",
        ),
        (conversation(late_field=1), {}, "unknown_field"),
        ({}, {}, "missing_field"),
        ({"messages": {}}, {}, "data.type"),
        ({"messages": [{"role": "invented", "content": "x"}]}, {}, "data.role"),
        ({"messages": [{"role": "assistant", "content": ""}]}, {}, "empty_content"),
        ({"messages": [{"role": "user", "content": "x"}]}, {}, "no_target"),
        ({"messages": []}, {}, "no_target"),
        (conversation(id=[]), {}, "data.id"),
        (conversation(id=True), {}, "data.id"),
        (conversation(language=4), {}, "data.type"),
        (
            {"conversations": [{"from": "alien", "value": "x"}]},
            {"adapter": "sharegpt"},
            "data.role",
        ),
        (
            {"messages": [{"role": "assistant", "content": [{"type": "image", "text": "x"}]}]},
            {},
            "content_type",
        ),
        (
            {
                "messages": [
                    {"role": "assistant", "content": [{"type": "text", "text": "x", "extra": 1}]}
                ]
            },
            {},
            "unknown_field",
        ),
        (
            {"messages": [{"role": "user", "content": "x", "reasoning_content": "secret"}]},
            {},
            "data.reasoning",
        ),
    ],
)
def test_strict_adapter_failures(row, kwargs, code):
    with pytest.raises(HubError, match=code):
        canonicalize([row], file="late-shard.jsonl", **kwargs)


def test_late_shard_precise_error():
    rows = [conversation(id="a"), conversation(id="b")]
    rows[1]["messages"][1]["oops"] = 1
    with pytest.raises(HubError, match=r"late.jsonl:2.messages\[1\].oops"):
        canonicalize(rows, file="late.jsonl")
    with pytest.raises(HubError, match="duplicate_id"):
        canonicalize([conversation(id="same"), conversation(id="same")])


def test_tools_parallel_structured_reasoning():
    row = tool_row()
    row["messages"][1]["tool_calls"].append(
        {
            "id": "b",
            "type": "function",
            "function": {
                "name": "weather",
                "arguments": {"city": "Paris", "dynamic": {"arbitrary": 1}},
            },
        }
    )
    row["messages"].insert(3, {"role": "tool", "tool_call_id": "b", "content": "Warm"})
    row["messages"][-1].update(
        content=[{"type": "text", "text": "Cold"}, {"type": "text", "text": " and warm"}],
        reasoning_content="Compare",
        name="assistant-1",
    )
    row["tools"] = json.dumps(row["tools"])
    result = canonicalize([row])[0]
    assert content_text(result["messages"][-1]["content"]) == "Cold and warm"
    assert result["messages"][1]["content"] is None
    assert result["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"city": "Helsinki"}
    assert content_text(None) == ""


def test_nullable_optional_tool_fields_from_real_intellect_schema():
    row = conversation()
    for message in row["messages"]:
        message.update(name=None, reasoning_content=None, tool_calls=None)
    result = canonicalize([row])[0]
    assert result["messages"][1]["tool_calls"] == []
    assert "name" not in result["messages"][0]


@pytest.mark.parametrize(
    "change,code",
    [
        (lambda r: r["tools"][0].update(type="unknown"), "tool_type"),
        (lambda r: r["tools"].append(copy.deepcopy(r["tools"][0])), "tool_name"),
        (lambda r: r["messages"][1]["tool_calls"][0].update(type="unknown"), "tool_type"),
        (
            lambda r: r["messages"][1]["tool_calls"][0]["function"].update(name="absent"),
            "tool_name",
        ),
        (
            lambda r: r["messages"][1]["tool_calls"][0]["function"].update(arguments="broken"),
            "invalid_json",
        ),
        (
            lambda r: r["messages"][1]["tool_calls"].append(
                copy.deepcopy(r["messages"][1]["tool_calls"][0])
            ),
            "tool_association",
        ),
        (lambda r: r["messages"][2].update(tool_call_id="missing"), "tool_association"),
        (lambda r: r["messages"][0].update(tool_call_id="a"), "tool_association"),
        (
            lambda r: r["messages"][0].update(tool_calls=r["messages"][1]["tool_calls"]),
            "tool_association",
        ),
        (lambda r: r["messages"].pop(2), "tool_association"),
        (lambda r: r["messages"].__delitem__(slice(2, None)), "tool_association"),
    ],
)
def test_tool_errors(change, code):
    row = tool_row()
    change(row)
    with pytest.raises(HubError, match=code):
        canonicalize([row])


def test_nested_tool_schemas():
    row = tool_row()
    row["tools"][0]["function"].pop("description")
    row["tools"][0]["function"]["parameters"] = {
        "properties": {
            "items": {
                "type": "array",
                "items": {"anyOf": [{"type": "string"}, {"oneOf": [{"type": "number"}]}]},
            }
        },
        "additionalProperties": {"type": "string"},
    }
    assert canonicalize([row])
    row["tools"][0]["function"]["parameters"]["additionalProperties"] = False
    assert canonicalize([row])


def dolci_row(call="weather(city='Helsinki')"):
    tools = tool_row()["tools"]
    return {
        "messages": [
            {"role": "system", "content": "Use tools", "functions": json.dumps(tools)},
            {"role": "user", "content": "Weather"},
            {"role": "assistant", "content": None, "function_calls": call},
            {"role": "environment", "content": "Cold"},
            {"role": "assistant", "content": "Cold", "function_calls": "null"},
        ]
    }


def test_dolci_preserves_tool_targets():
    result = canonicalize([dolci_row()], "dolci")[0]
    assert result["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"city": "Helsinki"}
    assert result["messages"][3]["tool_call_id"] == "dolci-2-0"
    assert canonicalize([conversation()], "dolci")
    row = dolci_row()
    row["tools"] = tool_row()["tools"]
    assert canonicalize([row], "dolci")
    row["tools"][0]["function"]["description"] = "conflict"
    with pytest.raises(HubError, match="dolci_tools"):
        canonicalize([row], "dolci")


@pytest.mark.parametrize(
    "call",
    [
        "x = 2",
        "weather('city')",
        "weather(**data)",
        "weather(city=other())",
        "weather(city=(1,2))",
        "weather(city='a', city='b')",
        "broken(",
        "weather(city='a'); weather(city='b')",
    ],
)
def test_dolci_unsupported_never_drops(call):
    with pytest.raises(HubError, match="data.dolci_calls|data.tool_association"):
        canonicalize([dolci_row(call)], "dolci")


def test_dolci_invalid_envelopes():
    row = dolci_row()
    row["messages"][1]["functions"] = row["messages"][0]["functions"]
    with pytest.raises(HubError, match="dolci_tools"):
        canonicalize([row], "dolci")
    row = dolci_row()
    row["messages"][2]["role"] = "user"
    with pytest.raises(HubError, match="dolci_calls"):
        canonicalize([row], "dolci")


def annotated_records():
    return canonicalize(
        [conversation("A", id="a"), conversation("A", id="b"), conversation("B", id="c")]
    )


def test_annotations_reorder_and_reselection():
    records = annotated_records()
    judge = annotate(records, build_id="build", kind="judge-a")
    assert judge["simulation"]
    reversed_sidecar = copy.deepcopy(judge)
    reversed_sidecar["rows"].reverse()
    assert join_annotations(records, judge, build_id="build") == join_annotations(
        records, reversed_sidecar, build_id="build"
    )
    assert len(select(records, [judge], build_id="build", policy={"min_score": 0})["records"]) == 3
    assert len(select(records, [judge], build_id="build", policy={"min_score": 6})["records"]) == 0
    assert annotate(records, build_id="build", kind="judge-b")["rows"] != judge["rows"]
    assert len(select(records, [judge], build_id="build", policy={})["records"]) == 3


@pytest.mark.parametrize(
    "change,code",
    [
        (lambda s: s.update(schema_version=2), "identity"),
        (lambda s: s.update(build_id="other"), "identity"),
        (lambda s: s.update(cardinality="1:N"), "identity"),
        (lambda s: s["coverage"].update(unsupported=["short"]), "coverage"),
        (lambda s: s["coverage"]["record_ids"].pop(), "coverage"),
        (lambda s: s["rows"].append(copy.deepcopy(s["rows"][0])), "cardinality"),
        (lambda s: s["rows"][0].update(record_id="other"), "cardinality"),
        (lambda s: s["rows"][0].update(segment_id="wrong"), "cardinality"),
        (lambda s: s["rows"][0].update(input_view_hash="wrong"), "view"),
        (lambda s: s["rows"][0].update(status="maybe"), "status"),
        (lambda s: s["rows"].pop(), "coverage"),
    ],
)
def test_join_failures(change, code):
    records = annotated_records()
    sidecar = annotate(records, build_id="build", kind="judge-a")
    change(sidecar)
    with pytest.raises(HubError, match="annotation." + code):
        join_annotations(records, sidecar, build_id="build")


def test_duplicate_population_and_missing_scans():
    records = annotated_records()
    with pytest.raises(HubError, match="duplicate"):
        join_annotations(
            records + records[:1], annotate(records, build_id="b", kind="dedup"), build_id="b"
        )
    with pytest.raises(HubError, match="annotation.kind"):
        annotate(records, build_id="b", kind="magic")
    with pytest.raises(HubError, match="coverage"):
        annotate(records, build_id="b", kind="decontam")
    for policy in (
        {"min_score": 2},
        {"deduplicate": True},
        {"decontaminate": True},
        {"require_lid": True},
    ):
        with pytest.raises(HubError, match="selection.coverage"):
            select(records, [], build_id="b", policy=policy)


def test_dedup_decontam_and_unknown_language():
    records = annotated_records()
    dedup = annotate(records, build_id="b", kind="dedup")
    assert dedup["recipe_id"] == "dedup@2"
    decontam = annotate(records, build_id="b", kind="decontam", benchmarks={"fixture@1": ["Hi\nB"]})
    selected = select(
        records,
        [dedup, decontam],
        build_id="b",
        policy={"deduplicate": True, "decontaminate": True},
    )
    assert [r["source_locator"]["key"] for r in selected["records"]] == ["a"]
    assert selected["report"]["rejected_count"] == 2
    lid = annotate(records, build_id="b", kind="lid")
    with pytest.raises(HubError, match="selection.unknown"):
        select(records, [lid], build_id="b", policy={"require_lid": True})
    for item in lid["rows"]:
        item.update(status="ok", detected_language="fi", confidence=0.9)
    assert (
        len(
            select(records, [lid], build_id="b", policy={"require_lid": True, "languages": ["fi"]})[
                "records"
            ]
        )
        == 3
    )
    assert not select(
        records, [lid], build_id="b", policy={"require_lid": True, "languages": ["sv"]}
    )["records"]
    assert select(records, [lid], build_id="b", policy={"require_lid": True})["records"]


@pytest.mark.parametrize(
    "field", ["role", "reasoning", "arguments", "result", "definition", "code", "association"]
)
def test_structural_dedup_never_discards_distinct_supervision(field):
    first = tool_row()
    second = copy.deepcopy(first)
    second["id"] = "another-source-row"
    if field == "role":
        second["messages"][0]["role"] = "system"
    elif field == "reasoning":
        second["messages"][1]["reasoning_content"] = "A distinct tool-selection rationale."
    elif field == "arguments":
        second["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"city":"helsinki"}'
    elif field == "result":
        second["messages"][2]["content"] = "cold"
    elif field == "definition":
        second["tools"][0]["function"]["description"] = "Different tool semantics."
    elif field == "code":
        first["messages"][-1]["content"] = "if ready:\n    run()"
        second["messages"][-1]["content"] = "if ready:\nrun()"
    else:
        second["messages"][1]["tool_calls"][0]["id"] = "different-call"
        second["messages"][2]["tool_call_id"] = "different-call"
    records = canonicalize([first, second])
    sidecar = annotate(records, build_id="structural", kind="dedup")
    assert sidecar["rows"][0]["family_id"] != sidecar["rows"][1]["family_id"]
    assert (
        len(
            select(records, [sidecar], build_id="structural", policy={"deduplicate": True})[
                "records"
            ]
        )
        == 2
    )


def test_structural_dedup_ignores_source_identity_but_never_mislabels_the_recipe():
    left = canonicalize(
        [conversation("Identical", id="a", language="en")], source_id="one", file="one.json"
    )[0]
    right = canonicalize(
        [conversation("Identical", id="b", language="fi")], source_id="two", file="two.json"
    )[0]
    right["metadata"] = {"provenance_note": "Unrelated source metadata."}
    sidecar = annotate([left, right], build_id="identical", kind="dedup", recipe_id="dedup@2")
    assert sidecar["rows"][0]["family_id"] == sidecar["rows"][1]["family_id"]
    with pytest.raises(HubError, match="annotation.recipe"):
        annotate([left], build_id="old", kind="dedup", recipe_id="dedup@1")


@pytest.mark.parametrize("threshold", [True, "2", float("nan"), float("inf")])
def test_bad_threshold(threshold):
    with pytest.raises(HubError, match="selection.policy"):
        select([], [], build_id="b", policy={"min_score": threshold})


@pytest.mark.parametrize(
    "kind,field,policy",
    [
        ("judge-a", "score", {"min_score": 2}),
        ("dedup", "family_id", {"deduplicate": True}),
        ("decontam", "matches", {"decontaminate": True}),
        ("lid", "detected_language", {"require_lid": True}),
    ],
)
def test_missing_observation(kind, field, policy):
    records = annotated_records()
    sidecar = annotate(records, build_id="b", kind=kind, benchmarks={"b@1": ["none"]})
    sidecar["rows"][0].pop(field)
    sidecar["rows"][0]["status"] = "ok"
    with pytest.raises(HubError, match="selection.score|selection.observation"):
        select(records, [sidecar], build_id="b", policy=policy)


def test_duplicate_sidecars_and_error_judgment():
    records = annotated_records()
    sidecar = annotate(records, build_id="b", kind="judge-a")
    with pytest.raises(HubError, match="selection.sidecar"):
        select(records, [sidecar, sidecar], build_id="b", policy={})
    sidecar["rows"][0]["status"] = "error"
    with pytest.raises(HubError, match="selection.unknown"):
        select(records, [sidecar], build_id="b", policy={"min_score": 1})


@given(st.permutations([0, 1, 2]))
def test_join_order_property(order):
    records = annotated_records()
    sidecar = annotate(records, build_id="b", kind="judge-a")
    sidecar["rows"] = [sidecar["rows"][i] for i in order]
    assert set(join_annotations(records, sidecar, build_id="b")) == {
        r["record_id"] for r in records
    }


def test_cleaning_preserves_repeated_answers_and_accounts_rows():
    rows = [
        conversation("<think>one two one two one two</think>answer", id="repeat"),
        conversation("<think>short</think>one two one two one two", id="keep"),
        conversation("<think>汉字</think>English", id="script"),
        conversation("<think>oops", id="malformed"),
        conversation("<unused30> SYNTHETIC-2", id="marker", language="ga"),
    ]
    records = canonicalize(rows)
    result = clean(
        records,
        {
            "reject_languages": ["ga"],
            "reject_unused_tokens": True,
            "reject_synthetic_markers": True,
            "reasoning_repeat_ngram": 2,
            "reasoning_repeat_count": 3,
            "reasoning_forbidden_pattern": "[\u4e00-\u9fff]",
            "reasoning_max_chars": 20,
        },
    )
    assert [r["source_locator"]["key"] for r in result["records"]] == ["keep"]
    assert len(result["rejected"]) == 4
    assert all("record" in r for r in result["rejected"])
    assert (
        result["report"]["input_count"]
        == result["report"]["selected_count"] + result["report"]["rejected_count"]
    )


def test_cleaning_explicit_reasoning_and_answer_patterns():
    row = conversation("answer")
    row["messages"][1]["reasoning_content"] = "secret"
    result = clean(
        canonicalize([row]), {"answer_forbidden_pattern": "answer", "reasoning_max_chars": 1}
    )
    assert result["rejected"][0]["reasons"] == ["answer_forbidden_pattern", "reasoning_length"]
    assert clean(canonicalize([conversation("<think>bad")]), {"validate_reasoning": False})[
        "records"
    ]
    assert clean(
        canonicalize([conversation("<think>ok</think>fine")]), {"reasoning_repeat_ngram": 24}
    )["records"]
    assert clean(canonicalize([conversation()]), {})["records"]


@pytest.mark.parametrize(
    "policy",
    [
        {"reasoning_max_chars": 0},
        {"reasoning_repeat_count": True},
        {"answer_forbidden_pattern": "["},
    ],
)
def test_bad_cleaning_policy(policy):
    with pytest.raises(HubError, match="cleaning.policy"):
        clean([], policy)
