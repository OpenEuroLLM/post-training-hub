from copy import deepcopy

import pytest

from prelude_hub.data import canonicalize
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.preparation import END_TURN, _token_spans, build_tokenizer, prepare, validate_token_spans
from prelude_hub.training import validate_prepared


def dialogue():
    return {"tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"key": {"type": "string"}}}}}],
            "messages": [{"role": "system", "content": "Système"}, {"role": "user", "content": "Quoted <think>用户</think>"},
                         {"role": "assistant", "content": "Первый", "reasoning_content": "Мысль 🌈", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": '{"key":"ä"}'}}]},
                         {"role": "tool", "content": "工具 résultat", "tool_call_id": "call-1"},
                         {"role": "assistant", "content": "<think>Réflexion</think>\nFinal 中文 🌈"}]}


def channel_text(example, channel, message=None):
    tokenizer = build_tokenizer()
    tokens = [token for span in example["token_spans"] if span["channel"] == channel and (message is None or span["message_index"] == message)
              for token in example["input_ids"][span["token_start"]:span["token_end"]]]
    return tokenizer.decode(tokens, skip_special_tokens=False)


def test_actual_channels_and_label_counts_cover_multilingual_tool_exchange():
    example = prepare(canonicalize([dialogue()]))["examples"][0]
    validate_token_spans(example)
    assert channel_text(example, "system") == "Système"
    assert channel_text(example, "user") == "Quoted <think>用户</think>"
    assert channel_text(example, "tool") == "工具 résultat"
    assert channel_text(example, "assistant_reasoning", 2) == "<think>Мысль 🌈</think>\n"
    assert channel_text(example, "assistant_reasoning", 4) == "<think>Réflexion</think>\n"
    assert channel_text(example, "assistant_answer", 2) == "Первый"
    assert channel_text(example, "assistant_answer", 4) == "Final 中文 🌈"
    assert channel_text(example, "assistant_tool_call") == '<tool_call>{"arguments":{"key":"ä"},"name":"lookup"}</tool_call>'
    spans = example["token_spans"]
    assert any(span["message_index"] is None and span["channel"] == "format" for span in spans)
    assert sum(span["input_tokens"] for span in spans) == len(example["input_ids"])
    assert sum(span["supervised_tokens"] for span in spans) == sum(label != -100 for label in example["labels"])
    assert sum(span["supervised_tokens"] for span in spans if span["channel"] == "format") == 2
    assert all(span["supervised_tokens"] == 0 for span in spans if span["channel"] in {"system", "user", "tool"})
    assert len(example["token_offsets"]) > len({tuple(pair) for pair in example["token_offsets"]})


@pytest.mark.parametrize("supervision", ["prefix", "final_assistant"])
def test_prefix_and_final_masks_keep_history_channels_but_supervise_only_target(supervision):
    examples = prepare(canonicalize([dialogue()]), {"supervision": supervision})["examples"]
    for example in examples:
        validate_token_spans(example)
    last = examples[-1]
    assert last["supervised_text"] == "<think>Réflexion</think>\nFinal 中文 🌈" + END_TURN
    if supervision == "prefix":
        assert len(examples) == 2
        assert channel_text(examples[0], "assistant_reasoning", 2) == "<think>Мысль 🌈</think>\n"
        assert channel_text(last, "assistant_reasoning", 2) == ""
        assert "Мысль" not in last["rendered"]
    else:
        assert channel_text(last, "assistant_reasoning", 2) == "<think>Мысль 🌈</think>\n"
    assert channel_text(last, "assistant_answer", 2) == "Первый"
    assert all(span["supervised_tokens"] == 0 for span in last["token_spans"] if span["message_index"] == 2)
    assert any(span["channel"] == "assistant_tool_call" for span in last["token_spans"])


def test_stripped_reasoning_preserves_quoted_user_tags():
    example = prepare(canonicalize([dialogue()]), {"reasoning": "strip"})["examples"][0]
    validate_token_spans(example)
    assert not channel_text(example, "assistant_reasoning")
    assert channel_text(example, "user") == "Quoted <think>用户</think>"
    assert "lookup" in channel_text(example, "assistant_tool_call")


@pytest.fixture
def prepared():
    return prepare(canonicalize([dialogue()]))


@pytest.mark.parametrize("path,value", [
    (("span_context",), None), (("span_context", "extra"), True),
    (("span_context", "messages"), []), (("span_context", "tools"), None),
    (("span_context", "tool_suffixes"), None), (("span_context", "tool_suffixes"), []),
    (("span_context", "messages", 1), None), (("span_context", "messages", 1, "role"), []),
    (("span_context", "messages", 1, "body"), None), (("span_context", "messages", 1, "supervise"), True),
    (("span_context", "messages", 1, "supervise"), 1), (("span_context", "tool_suffixes", 1), None),
    (("span_context", "tool_suffixes", 1), "absent"), (("span_context", "tool_suffixes", 1), "</think>"),
    (("token_spans",), None), (("token_spans",), []), (("token_spans", 0), None),
    (("token_spans", 0, "channel"), []), (("token_spans", 0, "channel"), "invented"),
    (("token_spans", 0, "message_index"), False), (("token_spans", 0, "input_tokens"), True),
    (("token_offsets", 0, 1), 99), (("token_offsets", 0, 0), False), (("token_offsets", 0), 0),
    (("token_offsets",), None), (("labels", 0), 44), (("assistant_mask", 0), 1),
    (("attention_mask", 0), 0), (("input_tokens",), 1), (("supervised_tokens",), 1),
    (("rendered",), "changed"), (("input_ids", 0), 999), (("supervised_text",), "wrong"),
    (("token_spans", 0, "channel"), "assistant_answer"), (("token_spans", 0, "token_end"), 1),
])
def test_v2_validator_rejects_generated_evidence_edits(prepared, path, value):
    example = prepared["examples"][0]
    target = example
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    prepared["receipt"]["examples_digest"] = digest(prepared["examples"])
    with pytest.raises(HubError, match="preparation.spans"):
        validate_token_spans(example)


def test_training_enforces_semantic_spans_and_preserves_v1_reader(prepared):
    validate_prepared(prepared)
    legacy = deepcopy(prepared)
    legacy["receipt"]["schema_version"] = 1
    for name in ("token_spans", "token_offsets", "span_context"):
        del legacy["examples"][0][name]
    legacy["receipt"]["examples_digest"] = digest(legacy["examples"])
    validate_prepared(legacy)
    prepared["examples"][0]["token_spans"][0]["channel"] = "assistant_answer"
    prepared["receipt"]["examples_digest"] = digest(prepared["examples"])
    with pytest.raises(HubError, match="preparation.spans"):
        validate_prepared(prepared)


def test_semantic_boundary_cannot_split_bytes_of_multibyte_character(prepared):
    example = prepared["examples"][0]
    index = next(index for index, span in enumerate(example["token_spans"]) if span["channel"] == "assistant_answer")
    original = example["token_spans"][index]
    cut = original["token_start"] + 1
    assert example["token_offsets"][cut] == example["token_offsets"][cut - 1]
    left = {**original, "token_end": cut, "input_tokens": 1, "supervised_tokens": 1}
    right = {**original, "channel": "assistant_reasoning", "token_start": cut,
             "input_tokens": original["input_tokens"] - 1, "supervised_tokens": original["supervised_tokens"] - 1}
    example["token_spans"][index:index + 1] = [left, right]
    with pytest.raises(HubError, match="preparation.spans"):
        validate_token_spans(example)


def test_foreign_template_or_cross_boundary_tokenizer_requires_new_qualification():
    messages = [{"role": "assistant", "body": "<think>R</think>A", "supervise": True}]
    rendered = "<assistant>\n<think>R</think>A" + END_TURN
    with pytest.raises(HubError, match="preparation.spans"):
        _token_spans("changed-template", messages, [""], [], [])
    with pytest.raises(HubError, match="preparation.spans"):
        _token_spans(rendered, messages, [""], [(rendered.index("R"), rendered.index("A") + 1)], [1])
