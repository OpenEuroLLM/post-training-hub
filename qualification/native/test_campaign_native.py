"""Actual pinned post-training loader/filter + TRL collator, without model loading.

Run explicitly with PRELUDE_NATIVE_CHECKOUT pointing at the pinned clean checkout.
The fixture's model path is deliberately empty: this qualifies preparation and
native data consumption, never native training or a model revision.
"""
from collections import Counter
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys

import pytest
import yaml

from prelude_hub.campaign import prepare_campaign
from prelude_hub.consumer import acquire_files


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def upstream():
    supplied = os.environ.get("PRELUDE_NATIVE_CHECKOUT")
    assert supplied, "Set PRELUDE_NATIVE_CHECKOUT to clean post-training commit dc94ffcd."
    path = Path(supplied).resolve()
    assert (path / "src/post_training/config.py").is_file()
    sys.path.insert(0, str(path / "src"))
    yield path
    sys.path.remove(str(path / "src"))


@pytest.fixture(scope="module")
def inputs():
    return acquire_files(
        json.loads((ROOT / "qualification/inputs.json").read_text()),
        Path(os.environ.get("PRELUDE_CONSUMER_CACHE", ROOT / ".hub/consumer-inputs")),
    )


def source_rows():
    return [
        {"messages": [
            {"role": "user", "content": "Laske yksi plus yksi."},
            {"role": "assistant", "content": "Kaksi.", "reasoning_content": "Laske huolellisesti."},
            {"role": "user", "content": "Now greet me in Norwegian."},
            {"role": "assistant", "content": "Hei 🌈"},
            {"role": "user", "content": "Now French."},
            {"role": "assistant", "content": "<think>Choisir un mot.</think>Bonjour !"},
        ]},
        {"tools": [{"type": "function", "function": {
            "name": "weather", "description": "Weather lookup.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }}], "messages": [
            {"role": "user", "content": "Check Helsinki's weather."},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "weather-1", "type": "function", "function": {
                    "name": "weather", "arguments": {"units": "<C>\n°C", "city": "Helsinki"},
                }},
            ]},
            {"role": "tool", "tool_call_id": "weather-1", "content": "12 C"},
            {"role": "assistant", "content": "It is 12 C."},
        ]},
    ]


@pytest.fixture
def handoff(tmp_path, upstream, inputs):
    home = tmp_path / "campaign"
    shutil.copytree(ROOT / "models/prelude/next", home)
    training_path = home / "configs/sft.yaml"
    training = yaml.safe_load((ROOT / "tests/fixtures/sft-handoff-v1.yaml").read_text())
    training["config"]["sft"]["max_seq_length"] = 2048
    training_path.write_text(yaml.safe_dump(training, sort_keys=False))
    source = tmp_path / "reviewed-subset.jsonl"
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in source_rows()))
    model = tmp_path / "model-binding-not-loaded"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"olmo"}\n')
    (tmp_path / "training-output").mkdir()
    bindings = tmp_path / "bindings.yaml"
    bindings.write_text(yaml.safe_dump({
        "schema_version": 1,
        "post_training_checkout": str(upstream),
        "model_path": str(model),
        "tokenizer_path": str(inputs["qwen/tokenizer.json"].parent),
        "train_data": str(source),
        "chat_template": str(inputs["qwen3.jinja"]),
        "output_root": str(tmp_path / "training-output"),
    }))
    output = tmp_path / "handoff"
    result = prepare_campaign(home / "campaign.yaml", bindings, output)
    assert result
    return output


def test_native_config_loader_and_collator_preserve_all_targets(handoff, upstream):
    from post_training.chat_templates.registry import register_chat_template
    from post_training.config import PostTrainingConfig
    from post_training.data.loader import load_and_mix_datasets
    from post_training.methods.common import build_tokenizer
    from post_training.methods.sft import MESSAGES_FEATURES, _filter_sft_rows
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    config = PostTrainingConfig.load(handoff / "config.yaml")
    assert config.offline and not config.prefetch_assets
    assert config.training.max_steps == 2
    assert config.model.name_or_path.endswith("model-binding-not-loaded")
    assert config.training.effective_batch_size == 1
    register_chat_template(config.data.chat_template, str(handoff / "effective-template.jinja"))
    tokenizer = build_tokenizer(config)
    assert tokenizer.eos_token_id == 4
    assert tokenizer.pad_token_id == 262144
    dataset = load_and_mix_datasets(
        config.data,
        dataset_filter_fn=partial(
            _filter_sft_rows,
            tokenizer=tokenizer,
            max_length=config.sft.max_seq_length,
            truncated_span_action=config.sft.truncated_span_action,
        ),
        columns_to_keep=["messages", "tools"],
        features=MESSAGES_FEATURES,
    )
    expected = json.loads((handoff / "preparation.json").read_text())["examples"]
    assert len(dataset) == len(expected) == 5
    actual = []
    for row in dataset:
        tools = row.get("tools")
        rendered = tokenizer.apply_chat_template(
            row["messages"], tools=json.loads(tools) if isinstance(tools, str) else tools,
            return_dict=True, return_assistant_tokens_mask=True,
        )
        actual.append({"input_ids": rendered["input_ids"], "assistant_masks": rendered["assistant_masks"]})
    def signature(row):
        return tuple(row["input_ids"]), tuple(row["assistant_masks"])
    assert Counter(map(signature, actual)) == Counter(map(signature, expected))
    batch = DataCollatorForLanguageModeling(
        pad_token_id=tokenizer.pad_token_id, completion_only_loss=False,
    )(actual)
    assert batch["input_ids"].device.type == "cpu"
    targets = []
    for i, row in enumerate(actual):
        size = len(row["input_ids"])
        labels = [token if mask else -100 for token, mask in zip(row["input_ids"], row["assistant_masks"])]
        assert batch["labels"][i][:size].tolist() == labels
        assert all(token == -100 for token in batch["labels"][i][size:].tolist())
        targets.append(tokenizer.decode([token for token in labels if token != -100]))
    assert Counter(targets) == Counter(row["supervised_text"] for row in expected)
    assert any("Kaksi." in text for text in targets)
    assert any("Hei 🌈" in text for text in targets)
    assert any('"name": "weather"' in text and "Helsinki" in text for text in targets)
    assert all(text.endswith("<|im_end|>") for text in targets)

    # Exercise TRL's own conversational preprocessing, not just a manual render.
    # The tiny random model supplies the Trainer interface; no forward/train step
    # runs and this is not evidence about the bound Prelude weights.
    from transformers import GPT2Config, GPT2LMHeadModel
    from trl import SFTConfig, SFTTrainer
    tiny = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tokenizer), n_positions=2048, n_embd=8, n_layer=1, n_head=2,
        bos_token_id=1, eos_token_id=4,
    ))
    trainer = SFTTrainer(
        model=tiny, processing_class=tokenizer, train_dataset=dataset,
        args=SFTConfig(
            output_dir=str(handoff / "cpu-consumer-check"), use_cpu=True,
            bf16=False, fp16=False, report_to=[], max_length=2048, packing=False,
            assistant_only_loss=True, dataset_num_proc=1,
        ),
    )
    assert Counter(map(signature, trainer.train_dataset)) == Counter(map(signature, expected))
    real_batch = trainer.data_collator(list(trainer.train_dataset))
    for i, row in enumerate(trainer.train_dataset):
        labels = [token if mask else -100 for token, mask in zip(row["input_ids"], row["assistant_masks"])]
        assert real_batch["labels"][i][:len(labels)].tolist() == labels
