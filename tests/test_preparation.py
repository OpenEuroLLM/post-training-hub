import copy

import pytest

from prelude_hub.data import canonicalize
from prelude_hub.errors import HubError
from prelude_hub.preparation import END_TURN, build_tokenizer, collate, prepare
from test_data import conversation, dolci_row, tool_row


def test_exact_multiturn_supervision_and_prefix():
    row = {
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Uno"},
            {"role": "user", "content": "Second"},
            {"role": "assistant", "content": "Dos 🌈"},
        ]
    }
    records = canonicalize([row])
    all_turns = prepare(records)
    assert all_turns["examples"][0]["supervised_text"] == "Uno" + END_TURN + "Dos 🌈" + END_TURN
    final = prepare(records, {"supervision": "final_assistant"})
    assert final["examples"][0]["supervised_text"] == "Dos 🌈" + END_TURN
    prefixes = prepare(records, {"supervision": "prefix"})
    assert [e["supervised_text"] for e in prefixes["examples"]] == [
        "Uno" + END_TURN,
        "Dos 🌈" + END_TURN,
    ]
    assert len({e["variant_id"] for e in prefixes["examples"]}) == 2
    assert len({e["source_record_id"] for e in prefixes["examples"]}) == 1
    tokenizer = build_tokenizer()
    first = all_turns["examples"][0]
    masked = tokenizer.decode(
        [t for t, label in zip(first["input_ids"], first["labels"]) if label == -100]
    )
    assert "First" in masked and "Second" in masked
    assert "Uno" not in masked and "Dos" not in masked


@pytest.mark.parametrize(
    "answer",
    ["Moi ä", "Bonjour é", "Καλημέρα", "Здравей", "שלום", "مرحبا", "中文", "🌈", "a\n\nb", " "],
)
def test_multibyte_terminal_character_exact_mask(answer):
    if answer.isspace():
        with pytest.raises(HubError):
            canonicalize([conversation(answer)])
        return
    result = prepare(canonicalize([conversation(answer)]))
    assert result["examples"][0]["supervised_text"] == answer + END_TURN


@pytest.mark.parametrize("adapter,raw", [("openai", tool_row()), ("dolci", dolci_row())])
def test_tool_payload_and_answer_are_supervised(adapter, raw):
    result = prepare(canonicalize([raw], adapter))
    supervised = result["examples"][0]["supervised_text"]
    assert "<tool_call>" in supervised and "Helsinki" in supervised
    assert "Cold" in supervised
    assert "Weather?" not in supervised
    assert result["receipt"]["supervised_tokens"] > 7


def test_reasoning_policies_and_empty_wrapper_regression():
    row = conversation("Final")
    row["messages"][1]["reasoning_content"] = "Reason"
    records = canonicalize([row])
    assert (
        prepare(records)["examples"][0]["supervised_text"]
        == "<think>Reason</think>\nFinal" + END_TURN
    )
    assert (
        prepare(records, {"reasoning": "strip"})["examples"][0]["supervised_text"]
        == "Final" + END_TURN
    )
    records = canonicalize([conversation("<think>Reason</think>\nFinal")])
    assert (
        prepare(records, {"reasoning": "strip"})["examples"][0]["supervised_text"]
        == "Final" + END_TURN
    )
    with pytest.raises(HubError, match="empty_target"):
        prepare(canonicalize([conversation("<think>\n\n</think>\n")]))
    with pytest.raises(HubError, match="empty_target"):
        prepare(canonicalize([conversation("<think>Reason</think>")]), {"reasoning": "strip"})
    with pytest.raises(HubError, match="preparation.reasoning"):
        prepare(canonicalize([conversation("<think>unclosed")]), {"reasoning": "strip"})


@pytest.mark.parametrize(
    "text",
    [
        "</think>before<think>",
        "<think>a</think><think>b</think>answer",
        "<think><think>a</think></think>answer",
        "Answer <think>late</think>",
    ],
)
def test_ambiguous_reasoning_rejected_even_when_preserved(text):
    with pytest.raises(HubError, match="preparation.reasoning"):
        prepare(canonicalize([conversation(text)]))


def test_reasoning_source_exclusivity_and_user_literal_preservation():
    row = conversation("<think>a</think>answer")
    row["messages"][1]["reasoning_content"] = "b"
    with pytest.raises(HubError, match="preparation.reasoning"):
        prepare(canonicalize([row]))
    row = conversation("answer")
    row["messages"][0]["content"] = "Explain the token <think>"
    assert (
        "Explain the token <think>"
        in prepare(canonicalize([row]), {"reasoning": "strip"})["examples"][0]["rendered"]
    )


def test_prefix_reasoning_history_and_end_turn_exact_labels():
    row = conversation("<think>private1</think>one")
    row["messages"] += [
        {"role": "user", "content": "Again"},
        {"role": "assistant", "content": "<think>private2</think>two"},
    ]
    result = prepare(canonicalize([row]), {"supervision": "prefix"})
    assert "private1" in result["examples"][0]["supervised_text"]
    assert "private1" not in result["examples"][1]["rendered"]
    assert "private2" in result["examples"][1]["supervised_text"]
    eos = result["receipt"]["end_turn"]["token_id"]
    assert sum(label == eos for label in result["examples"][1]["labels"]) == 1
    assert result["receipt"]["packing"] == "none"


@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("token", ["<|im_end|>", "[PAD]", "[UNK]"])
def test_raw_control_token_cannot_inject_supervision_boundary(role, token):
    row = conversation("Answer")
    row["messages"][0 if role == "user" else 1]["content"] = "Literal " + token
    tokenizer = build_tokenizer()
    assert tokenizer.convert_tokens_to_ids(token) in tokenizer.encode("Literal " + token)
    with pytest.raises(HubError, match="preparation.reserved_token"):
        prepare(canonicalize([row]))


def test_history_receipt_records_actual_policy():
    records = canonicalize([conversation()])
    assert prepare(records)["receipt"]["prefix_history_reasoning"] == "preserve"
    assert (
        prepare(records, {"reasoning": "strip"})["receipt"]["prefix_history_reasoning"] == "strip"
    )


@pytest.mark.parametrize(
    "policy",
    [
        {"typo": 1},
        {"supervision": "guess"},
        {"reasoning": "guess"},
        {"truncation": "drop"},
        {"max_tokens": 0},
        {"max_tokens": True},
    ],
)
def test_invalid_policy(policy):
    with pytest.raises(HubError, match="preparation.policy"):
        prepare([], policy)


def test_length_and_no_target():
    with pytest.raises(HubError, match="preparation.length"):
        prepare(canonicalize([conversation()]), {"max_tokens": 1})
    with pytest.raises(HubError, match="preparation.target"):
        prepare([{"record_id": "row", "messages": []}])
    assert prepare([])["receipt"]["example_count"] == 0


def test_collator_padding_and_validation():
    examples = [{"input_ids": [1, 2], "labels": [-100, 2]}, {"input_ids": [3], "labels": [3]}]
    assert collate(examples) == {
        "input_ids": [[1, 2], [3, 0]],
        "labels": [[-100, 2], [3, -100]],
        "attention_mask": [[1, 1], [1, 0]],
    }
    assert collate([]) == {"input_ids": [], "labels": [], "attention_mask": []}
    for example in (
        {"input_ids": [], "labels": []},
        {"input_ids": [1], "labels": []},
        {"input_ids": [1], "labels": [2]},
    ):
        with pytest.raises(HubError, match="preparation.collator"):
            collate([example])


def test_corrupt_tokenizer_mask_fails_closed(monkeypatch):
    import prelude_hub.preparation as module

    tokenizer = build_tokenizer()
    monkeypatch.setattr(tokenizer, "decode", lambda *args, **kwargs: "corrupt")
    monkeypatch.setattr(module, "build_tokenizer", lambda: tokenizer)
    with pytest.raises(HubError, match="preparation.mask"):
        prepare(canonicalize([conversation()]))


def test_preparation_is_deterministic_and_does_not_mutate():
    records = canonicalize([tool_row()])
    before = copy.deepcopy(records)
    policy = {"supervision": "prefix"}
    first, second = prepare(records, policy), prepare(records, policy)
    assert first == second and records == before
    assert policy == {"supervision": "prefix"}
