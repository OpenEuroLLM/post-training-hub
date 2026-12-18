"""CPU execution of retained native SFT tokenizer/packer/dataset and TRL collator.

No training/GPU/performance claim. Megatron dataset's class is compiled from
unchanged source with only import/base dependencies isolated; __getitem__ is
unchanged. Tokenizer and packer modules are imported from complete native files.
"""

from pathlib import Path
import ast
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import os
import shutil
import sys
import types
import subprocess
import tempfile
from typing import Any, Dict, Optional

import numpy as np
import torch
from transformers import AutoTokenizer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--megatron", type=Path, required=True)
parser.add_argument("--packer", type=Path, required=True)
parser.add_argument("--patched-tokenizer", type=Path, required=True)
parser.add_argument("--patch", type=Path, default=Path(__file__).with_name("generation-mask.patch"))
parser.add_argument("--released-tokenizer", type=Path, required=True)
parser.add_argument("--continuation-tokenizer", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
ROOT = args.output.resolve()
ROOT.mkdir(parents=True, exist_ok=False)
SOURCE = args.megatron.resolve()
RELEASED = args.released_tokenizer.resolve()
CONTINUATION = args.continuation_tokenizer.resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def isolated_classes(path, names, namespace):
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names
    ]
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


sft_path = SOURCE / "megatron/core/tokenizers/text/libraries/sft_tokenizer.py"
packed_path = SOURCE / "megatron/training/datasets/packed_sft_dataset.py"
packer_path = args.packer.resolve()
expected_native_sources = {
    sft_path: "cecdf2e8b2383f39bae82243ac47e01e4f5d31cf66c68ac4864b41578329db77",
    packed_path: "7142a92effb9aca1c3308e73c5ceb89d7f53f9e0ac635c3fa9c338b533494028",
    packer_path: "fe5bb60426fbb1bd6a88f654a146e0ea41825b4a3fae52531da0e3d8f5c2bf47",
}
for source_path, expected_hash in expected_native_sources.items():
    assert digest(source_path) == expected_hash, source_path
with tempfile.TemporaryDirectory(prefix="megatron-mask-patch-") as scratch:
    target = Path(scratch) / "megatron/core/tokenizers/text/libraries/sft_tokenizer.py"
    target.parent.mkdir(parents=True)
    shutil.copyfile(sft_path, target)
    subprocess.run(["git", "apply", "--check", str(args.patch.resolve())], cwd=scratch, check=True)
    subprocess.run(["git", "apply", str(args.patch.resolve())], cwd=scratch, check=True)
    assert target.read_bytes() == args.patched_tokenizer.read_bytes()
sft = load("native_sft_tokenizer", sft_path)
patched = load("patched_native_sft_tokenizer", args.patched_tokenizer.resolve())
os.environ["MEGATRON_PATH"] = str(SOURCE)
packer = load("native_streaming_packer", packer_path)
ns = isolated_classes(
    packed_path,
    {"PackedSFTDataset"},
    dict(
        np=np,
        torch=torch,
        Any=Any,
        Dict=Dict,
        Optional=Optional,
        MegatronDataset=object,
        GPTDatasetConfig=object,
        LowLevelDataset=object,
        Split=object,
    ),
)
Packed = ns["PackedSFTDataset"]


def prepared_row(row, eod):
    instance = Packed.__new__(Packed)
    instance.dataset = [row]
    instance.indices = np.array([0])
    instance.config = types.SimpleNamespace(tokenizer=types.SimpleNamespace(eod=eod))
    return instance[0]


def msg(role, content, **kw):
    return {
        "role": role,
        "content": content,
        **({"supervise": True} if role == "assistant" else {}),
        **kw,
    }


tools = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Return weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
cases = [
    {"id": "single", "messages": [msg("user", "What is 2 + 2?"), msg("assistant", "4.")]},
    {
        "id": "system_unicode",
        "messages": [
            msg("system", "Vastaa lyhyesti."),
            msg("user", "Mitä kuuluu? Привет!"),
            msg("assistant", "Hyvää, kiitos! Здравствуйте."),
        ],
    },
    {
        "id": "multiturn",
        "messages": [
            msg("user", "Name a number."),
            msg("assistant", "Seven."),
            msg("user", "Double it."),
            msg("assistant", "Fourteen."),
        ],
    },
    {
        "id": "reasoning",
        "messages": [
            msg("user", "What is 3 times 4?"),
            msg("assistant", "12.", reasoning_content="Three groups of four make twelve."),
        ],
    },
    {
        "id": "tool_roundtrip",
        "tools": tools,
        "messages": [
            msg("user", "Weather in Helsinki?"),
            msg(
                "assistant",
                "",
                tool_calls=[
                    {
                        "type": "function",
                        "function": {"name": "weather", "arguments": {"city": "Helsinki"}},
                    }
                ],
            ),
            msg("tool", '{"temperature_c": -2}'),
            msg("assistant", "It is -2 degrees Celsius."),
        ],
    },
    {
        "id": "selective_supervision",
        "messages": [
            msg("user", "Name a number."),
            msg("assistant", "Seven.", supervise=False),
            msg("user", "Double it."),
            msg("assistant", "Fourteen."),
        ],
    },
]
(ROOT / "mask-cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n")


def supervised_spans(tokenizer, tokens, mask):
    spans = []
    start = None
    for index, active in enumerate([*mask, 0]):
        if active and start is None:
            start = index
        elif not active and start is not None:
            spans.append(tokenizer.decode(tokens[start:index], skip_special_tokens=False))
            start = None
    return spans


# Authored independently of template/tokenizer code: these strings define the
# intended supervised content, including stops and excluding role/trailing newline.
empty_thinking = "<think>\n\n</think>\n\n"
authored_spans = {
    "single": [empty_thinking + "4.<|im_end|>"],
    "system_unicode": [empty_thinking + "Hyvää, kiitos! Здравствуйте.<|im_end|>"],
    "multiturn": [empty_thinking + "Fourteen.<|im_end|>"],
    "reasoning": ["<think>\nThree groups of four make twelve.\n</think>\n\n12.<|im_end|>"],
    "tool_roundtrip": [
        '<tool_call>\n{"name": "weather", "arguments": {"city": "Helsinki"}}\n</tool_call><|im_end|>',
        empty_thinking + "It is -2 degrees Celsius.<|im_end|>",
    ],
    "selective_supervision": [empty_thinking + "Fourteen.<|im_end|>"],
}
reports = []
for template_variant, original_dir in [("released", RELEASED), ("continuation", CONTINUATION)]:
    token_dir = ROOT / f"tokenizer-{template_variant}"
    token_dir.mkdir(exist_ok=True)
    for name in ["tokenizer_config.json", "chat_template.jinja"]:
        shutil.copyfile(original_dir / name, token_dir / name)
    shutil.copyfile(original_dir / "tokenizer.json", token_dir / "tokenizer.json")
    config = json.loads((token_dir / "tokenizer_config.json").read_text())
    # Transformers 5 cannot load the historical generic class name; same existing
    # continuation compatibility override, with exact tokenizer JSON/template retained.
    original_class = config.get("tokenizer_class")
    config["tokenizer_class"] = "PreTrainedTokenizerFast"
    (token_dir / "tokenizer_config.json").write_text(json.dumps(config))
    tok = AutoTokenizer.from_pretrained(token_dir, local_files_only=True)
    assert tok.eos_token_id == 4 and tok.pad_token_id == 262144
    assert tok.eos_token == config["eos_token"] and tok.pad_token == config["pad_token"]
    native = sft.SFTTokenizer(str(token_dir), "default")
    generic = patched.SFTTokenizer(str(token_dir), "generation-mask")
    qwen = sft.SFTTokenizer(str(token_dir), "qwen3p5-tools")
    rows = []
    examples = []
    for case in cases:
        kwargs = dict(
            tools=case.get("tools"),
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            add_generation_prompt=False,
        )
        expected = tok.apply_chat_template(case["messages"], **kwargs)
        ids = expected["input_ids"]
        mask = expected["assistant_masks"]
        tokens, targets = native._tokenize_conversation_with_generation_mask(
            case["messages"], True, False, case.get("tools")
        )
        default_ids, default_targets = native.tokenize_conversation(
            case["messages"], True, False, case.get("tools")
        )
        qwen_ids, qwen_targets = qwen.tokenize_conversation(
            case["messages"], True, False, case.get("tools")
        )
        generic_ids, generic_targets = generic.tokenize_conversation(
            case["messages"], True, False, case.get("tools")
        )
        assert generic_ids.tolist() == ids
        assert (generic_targets != -100).astype(int).tolist() == mask
        assert tokens.tolist() == ids
        assert (targets != -100).astype(int).tolist() == mask
        gold = list(authored_spans[case["id"]])
        if case["id"] == "multiturn" and template_variant == "continuation":
            # This expectation follows the declared continuation policy: every
            # assistant explicitly marked supervise=True, including earlier turns.
            gold.insert(0, "Seven.<|im_end|>")
        observed_spans = supervised_spans(tok, ids, mask)
        assert observed_spans == gold, (template_variant, case["id"], observed_spans, gold)
        observed_token_spans = []
        start = None
        for token_index, active in enumerate([*mask, 0]):
            if active and start is None:
                start = token_index
            elif not active and start is not None:
                observed_token_spans.append(ids[start:token_index])
                start = None
        expected_token_spans = [tok.encode(span, add_special_tokens=False) for span in gold]
        assert observed_token_spans == expected_token_spans
        assert len(ids) <= 512 and sum(mask) > 0 and mask[0] == 0
        qwen_spans = supervised_spans(
            tok, qwen_ids.tolist(), (qwen_targets != -100).astype(int).tolist()
        )
        if case["id"] == "single":
            assert qwen_spans == [gold[0] + "\n"]
        examples.append({"input_ids": ids, "assistant_masks": mask})
        rows.append(
            dict(
                id=case["id"],
                input_ids=ids,
                assistant_masks=mask,
                native_generation_mask_exact=True,
                proposed_generic_public_method_exact=True,
                authored_supervised_spans=gold,
                expected_supervised_token_spans=expected_token_spans,
                observed_supervised_spans=observed_spans,
                qwen3p5_supervised_spans=qwen_spans,
                default_ids_equal=default_ids.tolist() == ids,
                default_supervised=int((default_targets != -100).sum()),
                expected_supervised=sum(mask),
                qwen3p5_ids_equal=qwen_ids.tolist() == ids,
                qwen3p5_mask_equal=(qwen_targets != -100).astype(int).tolist() == mask,
                qwen3p5_supervised=int((qwen_targets != -100).sum()),
            )
        )
    collator = DataCollatorForLanguageModeling(pad_token_id=tok.pad_token_id)
    batch = collator(examples)
    for index, example in enumerate(examples):
        expected = [
            token if mask else -100
            for token, mask in zip(example["input_ids"], example["assistant_masks"], strict=True)
        ]
        assert batch["labels"][index, : len(expected)].tolist() == expected
        assert batch["labels"][index, len(expected) :].eq(-100).all()
        rows[index]["trl_collator_labels_exact"] = True
    # The actual explicit-boundary dataset branch on frozen one-conversation
    # rows. TRL gets exactly S tokens; native Megatron stores S+1 with a masked
    # PAD shift slot. No template runs during the proposed training control.
    common_rows = []
    for index in range(16):
        case_index = index % len(examples)
        example = examples[case_index]
        count = len(example["input_ids"])
        row = {
            "tokens": example["input_ids"] + [tok.pad_token_id] * (513 - count),
            "loss_mask": example["assistant_masks"] + [0] * (513 - count),
            "cu_seqlens": [0, 512],
            "cu_seqlens_padded": [0, 512],
        }
        assert row["loss_mask"][0] == row["loss_mask"][-1] == 0
        got = prepared_row(row, tok.eos_token_id)
        trl = collator(
            [{"input_ids": row["tokens"][:-1], "assistant_masks": row["loss_mask"][:-1]}]
        )
        shifted = torch.nn.functional.pad(trl["labels"][0], (0, 1), value=-100)[1:]
        assert torch.equal(got["tokens"], trl["input_ids"][0])
        assert torch.equal(torch.where(got["loss_mask"].bool(), got["labels"], -100), shifted)
        assert got["cu_seqlens"].tolist() == got["cu_seqlens_padded"].tolist() == [0, 512]
        assert got["position_ids"].tolist() == list(range(512))
        assert int(got["max_seqlen"]) == 512
        common_rows.append(
            {
                **row,
                "id": f"{template_variant}-{index:02d}-{cases[case_index]['id']}",
                "source_case": cases[case_index]["id"],
                "real_tokens": count,
            }
        )
    frozen_path = ROOT / f"common-rows-{template_variant}.jsonl"
    frozen_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in common_rows
        )
    )
    frozen = {
        "file": frozen_path.name,
        "sha256": digest(frozen_path),
        "rows": 16,
        "input_tokens_per_row": 512,
        "stored_tokens_per_row": 513,
        "explicit_boundaries_tested": True,
        "boundary_coverage": "single explicit span [0,512]; no multi-conversation or CP qualification",
        "no_truncation": True,
        "no_empty_objective": True,
        "ordered_global_batches": [[r["id"] for r in common_rows[i : i + 8]] for i in (0, 8)],
        "supervised_tokens_per_global_batch": [
            sum(sum(r["loss_mask"]) for r in common_rows[i : i + 8]) for i in (0, 8)
        ],
    }
    # Actual StreamingPacker defaults cannot distinguish EOS4 turn ends from
    # conversation boundaries. Capture both recommended separator2 and default4.
    packing = {}
    for separator in [tok.eos_token_id, 2]:
        engine = packer.StreamingPacker(512, separator, tok.pad_token_id)
        for example in examples[:2]:
            assert engine.add(example["input_ids"], example["assistant_masks"]) is None
        packed = engine.finalize()
        variants = {}
        for training_eod in [tok.eos_token_id, separator]:
            got = prepared_row(packed, training_eod)
            assert packed["loss_mask"][-1] == 0
            trl = collator(
                [{"input_ids": packed["tokens"][:-1], "assistant_masks": packed["loss_mask"][:-1]}]
            )
            assert torch.equal(trl["input_ids"][0], got["tokens"])
            trl_labels = torch.nn.functional.pad(trl["labels"][0], (0, 1), value=-100)[1:]
            expected_labels = torch.where(got["loss_mask"].bool(), got["labels"], -100)
            assert torch.equal(trl_labels, expected_labels)
            variants[str(training_eod)] = {
                "cu_seqlens": got["cu_seqlens"].tolist(),
                "shifted_labels_exact": True,
                "input_tokens_exact": True,
                "supervised": int(got["loss_mask"].sum()),
                "position_ids": got["position_ids"].tolist(),
            }
        packing[str(separator)] = {
            "scope": "observational legacy-boundary behavior; not packing qualification",
            "expected_conversation_starts": [0, len(examples[0]["input_ids"]) + 1],
            "training_eod_variants": variants,
        }
    # Truncation into a long prompt silently produces zero supervised tokens.
    long = tok.apply_chat_template(
        [msg("user", "Long prompt. " * 200), msg("assistant", "Answer.")],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    shortpacker = packer.StreamingPacker(32, 2, tok.pad_token_id)
    assert shortpacker.add(long["input_ids"], long["assistant_masks"]) is None
    shortened = shortpacker.finalize()
    # Worker failure behavior retained as observed rather than treated as success.
    packer._worker_tokenizer = native
    worker_empty = packer._tokenize_one(([], None))
    reports.append(
        dict(
            template_variant=template_variant,
            tokenizer_json_sha256=digest(token_dir / "tokenizer.json"),
            template_sha256=digest(token_dir / "chat_template.jinja"),
            original_tokenizer_class=original_class,
            load_class_override="PreTrainedTokenizerFast",
            eos=tok.eos_token_id,
            pad=tok.pad_token_id,
            rows=rows,
            frozen_control=frozen,
            packing=packing,
            overlength={
                "original_tokens": len(long["input_ids"]),
                "packed_tokens": len(shortened["tokens"]),
                "supervised_remaining": sum(shortened["loss_mask"]),
                "native_raised": False,
            },
            worker_empty_conversation_returned_none=worker_empty is None,
        )
    )
result = dict(
    scope="CPU native tokenization/packing/dataset/collator conformance; no model forward, GPU, attention-kernel or training-parity qualification",
    megatron_base="6c910959b27df154d7adbba80f041bd73ed24260",
    vendor_repo_commit="74d1dcff4bd53ba33b0f2747f9c12c0e809eaf60",
    dependency_isolation={
        "PackedSFTDataset": "unchanged native class compiled with import/base dependencies replaced; only __getitem__ executed",
        "SFTTokenizer": "full native module imported unchanged; direct existing generation-mask method called because stock default format uses all-token supervision",
        "StreamingPacker": "full native module imported unchanged",
        "TRL": "normal import of native DataCollatorForLanguageModeling",
    },
    packages={
        p: importlib.metadata.version(p)
        for p in ["torch", "transformers", "tokenizers", "trl", "accelerate", "huggingface-hub"]
    },
    source_sha256={
        key: digest(path)
        for key, path in {
            "native_tokenizer": sft_path,
            "native_dataset": packed_path,
            "native_packer": packer_path,
            "proposed_tokenizer": args.patched_tokenizer.resolve(),
            "generation_mask_patch": args.patch,
            "probe": Path(__file__),
        }.items()
    },
    pinned_native_sources_verified=True,
    base_plus_patch_matches_proposed_bytes=True,
    status="cpu_contract_probe_complete_gpu_comparison_not_run",
    proposed_patch_status="CPU-tested draft; not installed in a cluster runtime",
    full_native_trl_preparation_executed=False,
    results=reports,
)
(ROOT / "cpu-mask-conformance-20261218.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n"
)
print(
    json.dumps(
        {
            "status": "completed",
            "cases": len(cases) * len(reports),
            "report": str(ROOT / "cpu-mask-conformance-20261218.json"),
            "summary": [
                {
                    "template": r["template_variant"],
                    "expected_supervised": [row["expected_supervised"] for row in r["rows"]],
                    "native_qwen3p5_tokens_equal": [row["qwen3p5_ids_equal"] for row in r["rows"]],
                    "overlength": r["overlength"],
                }
                for r in reports
            ],
        },
        indent=2,
    )
)
