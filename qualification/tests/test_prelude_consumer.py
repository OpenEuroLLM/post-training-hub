"""Actual CPU-only consumer contracts, with no model loading or conditional skips."""
from copy import deepcopy
from importlib.metadata import version

import pytest
import torch
from transformers import PreTrainedTokenizerFast
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from prelude_hub.consumer import bind_prelude, prepare_prelude
from prelude_hub.data import canonicalize
from prelude_hub.errors import HubError


def test_exact_cpu_stack_and_prelude_special_tokens(tokenizer):
    assert {package: version(package) for package in ("torch", "trl", "transformers", "tokenizers", "datasets", "accelerate")} == {
        "torch": "2.10.0+cpu", "trl": "0.29.0", "transformers": "5.2.0", "tokenizers": "0.22.2", "datasets": "5.0.0", "accelerate": "1.12.0"}
    assert torch.version.cuda is None and torch.version.hip is None
    assert tokenizer.convert_tokens_to_ids(["<bos>", "<eos>", "<|im_start|>", "<|im_end|>", "</think>", "<think>", "<pad>"]) == [1, 2, 3, 4, 17, 18, 262144]


def test_published_base_tokenizer_cannot_silently_replace_training_tokenizer(inputs, template):
    base = PreTrainedTokenizerFast(tokenizer_file=str(inputs["base/tokenizer.json"]),
        bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
    assert base.convert_tokens_to_ids("<|im_end|>") != 4
    with pytest.raises(HubError, match="consumer_tokenizer"):
        bind_prelude(base, template)


def multimessages():
    return [
        {"role": "system", "content": "Reply accurately."},
        {"role": "user", "content": "Laske yksi plus yksi."},
        {"role": "assistant", "reasoning_content": "Laske huolellisesti.", "content": "Kaksi."},
        {"role": "user", "content": "Now greet me in Norwegian."},
        {"role": "assistant", "content": "Hei 🌈"},
        {"role": "user", "content": "Write a French greeting."},
        {"role": "assistant", "content": "<think>Choisir un mot.</think>Bonjour !"},
    ]


def assert_real_collator_preserves_exact_labels(bundle, tokenizer):
    # Omit precomputed labels: this tests TRL's own assistant_masks handling.
    rows = [{"input_ids": row["input_ids"], "assistant_masks": row["assistant_masks"]} for row in bundle["examples"]]
    batch = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, completion_only_loss=False)(rows)
    width = max(len(row["input_ids"]) for row in rows)
    for index, example in enumerate(bundle["examples"]):
        count = len(example["input_ids"])
        assert batch["input_ids"][index].tolist() == example["input_ids"] + [tokenizer.pad_token_id] * (width - count)
        assert batch["labels"][index].tolist() == example["labels"] + [-100] * (width - count)
        assert batch["attention_mask"][index].tolist() == [1] * count + [0] * (width - count)
        assert batch["labels"].device.type == "cpu"
        learned = batch["labels"][index][batch["labels"][index] != -100].tolist()
        assert tokenizer.decode(learned, skip_special_tokens=False) == example["supervised_text"]
        assert learned[-1] == 4
    # Negative control proves the consumer actually needs the assistant mask.
    unmasked = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, completion_only_loss=False)([{"input_ids": row["input_ids"]} for row in rows])
    assert not torch.equal(unmasked["labels"], batch["labels"])


def test_original_final_exchange_mask_and_corrected_prefix_coverage(tokenizer, template):
    messages = multimessages()
    tokenizer.chat_template = template
    original = tokenizer.apply_chat_template(messages, return_dict=True, return_assistant_tokens_mask=True)
    original_text = tokenizer.decode([token for token, mask in zip(original["input_ids"], original["assistant_masks"]) if mask], skip_special_tokens=False)
    assert original_text == "<think>\nChoisir un mot.\n</think>\n\nBonjour !<|im_end|>"
    assert "Kaksi" not in original_text and "Hei" not in original_text
    records = canonicalize([{"language": "fi", "messages": messages}])
    untouched = deepcopy(records)
    bundle = prepare_prelude(records, tokenizer, template)
    assert bundle == prepare_prelude(records, tokenizer, template)
    assert records == untouched
    assert [row["target_turn"] for row in bundle["examples"]] == [2, 4, 6]
    assert [row["supervised_text"] for row in bundle["examples"]] == [
        "<think>\nLaske huolellisesti.\n</think>\n\nKaksi.<|im_end|>",
        "<think>\n\n</think>\n\nHei 🌈<|im_end|>",
        "<think>\nChoisir un mot.\n</think>\n\nBonjour !<|im_end|>",
    ]
    assert "Laske huolellisesti." not in bundle["examples"][-1]["rendered"]
    assert "Kaksi." in bundle["examples"][-1]["rendered"]
    assert bundle["receipt"]["binding"]["base_eos_token_id"] == 2
    assert bundle["receipt"]["binding"]["sft_eos_token_id"] == 4
    assert_real_collator_preserves_exact_labels(bundle, tokenizer)


def toolrecords():
    tools = [{"type": "function", "function": {"name": name, "description": "A fixture lookup.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}} for name in ("weather", "population")]
    calls = [{"id": ident, "type": "function", "function": {"name": name, "arguments": {"city": "Helsinki"}}} for ident, name in [("c1", "weather"), ("c2", "population")]]
    return canonicalize([{"tools": tools, "messages": [
        {"role": "user", "content": "Find the weather and population in Helsinki."},
        {"role": "assistant", "content": None, "reasoning_content": "Consult both tools.", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "c1", "content": "WEATHER_RESULT: 12 C"},
        {"role": "tool", "tool_call_id": "c2", "content": "POPULATION_RESULT: 690000"},
        {"role": "assistant", "content": "It is 12 C; the population is 690000."},
    ]}])


def test_parallel_tool_calls_results_and_final_each_have_correct_loss(tokenizer, template):
    bundle = prepare_prelude(toolrecords(), tokenizer, template)
    assert [row["target_turn"] for row in bundle["examples"]] == [1, 4]
    call, final = bundle["examples"]
    assert call["supervised_text"] == '<think>\nConsult both tools.\n</think>\n\n<tool_call>\n{"name": "weather", "arguments": {"city": "Helsinki"}}\n</tool_call>\n<tool_call>\n{"name": "population", "arguments": {"city": "Helsinki"}}\n</tool_call><|im_end|>'
    assert final["supervised_text"] == "<think>\n\n</think>\n\nIt is 12 C; the population is 690000.<|im_end|>"
    assert "WEATHER_RESULT" in final["rendered"] and "POPULATION_RESULT" in final["rendered"]
    assert "WEATHER_RESULT" not in final["supervised_text"] and "POPULATION_RESULT" not in final["supervised_text"]
    assert "Consult both tools." not in final["rendered"]
    assert "<tool_call>" not in final["supervised_text"]  # no repeated loss on earlier calls
    assert_real_collator_preserves_exact_labels(bundle, tokenizer)


def test_empty_tool_transform_and_truncated_supervision_fail_closed(tokenizer, template):
    damaged = toolrecords()
    damaged[0]["messages"][1]["tool_calls"] = []
    damaged[0]["messages"][1]["reasoning_content"] = ""
    damaged[0]["messages"] = damaged[0]["messages"][:2]
    with pytest.raises(HubError, match="consumer_empty_target"):
        prepare_prelude(damaged, tokenizer, template)
    with pytest.raises(HubError, match="consumer_length"):
        prepare_prelude(toolrecords(), tokenizer, template, max_tokens=8)


def test_qwen_template_rejects_parallel_results_that_would_lose_association(tokenizer, template):
    records = toolrecords()
    messages = records[0]["messages"]
    messages[2], messages[3] = messages[3], messages[2]
    with pytest.raises(HubError, match="consumer_tool_order"):
        prepare_prelude(records, tokenizer, template)
