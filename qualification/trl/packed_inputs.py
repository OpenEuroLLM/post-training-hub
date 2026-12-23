"""Audit real TRL packed inputs against previously authored mask expectations.

The CPU CLI executes actual SFTTrainer preparation and its default BFD collator.
It does not execute model attention, loss, backward, or a distributed trainer.
The reusable audit accepts the same prepared rows and batches from a real trainer.

Moved from OpenEuroLLM/post-training@d08af36a46243c7a295947a11084893fa0ba509f.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from collections import Counter
from copy import deepcopy
from itertools import accumulate
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    path = Path(path)
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def signature(row):
    return tuple(row["input_ids"]), tuple(row["assistant_masks"])


def audit_batch(packed, batch, expected):
    """Check exact documents, masks, reset positions, and next-token boundaries.

    Identical source token/mask rows form an explicit equivalence class: a packer
    that drops source IDs cannot establish which identical source row came first.
    """
    require(
        set(batch) == {"input_ids", "labels", "position_ids"}, "Require padding-free input keys."
    )
    value = {key: tensor.tolist() for key, tensor in batch.items()}
    require(all(len(v) == 1 for v in value.values()), "Require one flattened packed row.")
    value = {key: v[0] for key, v in value.items()}
    lengths = packed.get("seq_lengths")
    require(
        isinstance(lengths, list) and lengths and all(type(n) is int and n > 0 for n in lengths),
        "Require positive native document lengths.",
    )
    tokens, masks = packed["input_ids"], packed["assistant_masks"]
    require(
        sum(lengths) == len(tokens) == len(masks), "Native packed lengths do not cover every token."
    )
    require(all(type(x) is int and x in (0, 1) for x in masks), "Require binary assistant masks.")
    require(value["input_ids"] == tokens, "Collator changed native packed token IDs.")
    bounds = [0, *accumulate(lengths)]
    expected_positions = [position for length in lengths for position in range(length)]
    require(value["position_ids"] == expected_positions, "Document-local position resets differ.")
    expected_labels = [
        token if mask and position else -100
        for token, mask, position in zip(tokens, masks, expected_positions, strict=True)
    ]
    require(
        value["labels"] == expected_labels, "Actual collator assistant/boundary targets differ."
    )
    population = Counter(signature(row) for row in expected)
    documents = []
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        key = tuple(tokens[start:end]), tuple(masks[start:end])
        require(
            population[key] > 0, "Packed document differs from independently retained expectation."
        )
        population[key] -= 1
        matches = [row["id"] for row in expected if signature(row) == key]
        documents.append(
            {
                "matching_source_ids": matches,
                "start": start,
                "end": end,
                "assistant_targets": sum(label != -100 for label in expected_labels[start:end]),
            }
        )
    require(not any(population.values()), "Packed output dropped expected documents.")
    shifted = value["labels"][1:] + [-100]
    require(
        all(shifted[start - 1] == -100 for start in bounds[1:-1]),
        "Cross-document prediction has a supervised target.",
    )
    return {
        "documents": documents,
        "boundaries": bounds,
        "tokens": tokens,
        "assistant_masks": masks,
        "position_ids": expected_positions,
        "labels": expected_labels,
        "shifted_labels": shifted,
        "supervised_targets": sum(label != -100 for label in shifted),
        "physical_padding_tokens": 0,
    }


def perturbation_inputs(
    batch, audit, *, document_a, document_b, replacement, protected_ids, vocab_size
):
    """Prepare fixed-shape A intervention and B-assistant-only labels.

    Replacement A is a separately rendered conversation. Require its exact
    original geometry and preserve added/control tokens, including added tokens
    whose tokenizer metadata does not mark them special. No arbitrary vocabulary
    IDs are introduced. This function does not change attention isolation.
    """
    documents = audit["documents"]
    require(0 <= document_a < document_b < len(documents), "Require an earlier A and later B.")
    require(type(vocab_size) is int and vocab_size > 1, "Require the actual vocabulary size.")
    protected_ids = set(protected_ids)
    baseline = {key: tensor.clone() for key, tensor in batch.items()}
    a, b = documents[document_a], documents[document_b]
    replacement_tokens = replacement["input_ids"]
    require(len(replacement_tokens) == a["end"] - a["start"], "Replacement A changed length.")
    require(
        replacement["assistant_masks"] == audit["assistant_masks"][a["start"] : a["end"]],
        "Replacement A changed assistant masks.",
    )
    baseline["labels"][:, : b["start"]] = -100
    baseline["labels"][:, b["end"] :] = -100
    require(
        bool((baseline["labels"][:, 1:] != -100).any()), "B has no supervised next-token targets."
    )
    changed = {key: tensor.clone() for key, tensor in baseline.items()}
    changes = []
    for index in range(a["start"], a["end"]):
        original = int(changed["input_ids"][0, index])
        require(0 <= original < vocab_size, "Input token lies outside actual vocabulary.")
        token = replacement_tokens[index - a["start"]]
        require(
            type(token) is int and 0 <= token < vocab_size, "Replacement token outside vocabulary."
        )
        require(
            not ({original, token} & protected_ids) or original == token,
            "Replacement A changed an added/control token.",
        )
        if token != original:
            changed["input_ids"][0, index] = token
            changes.append({"position": index, "original": original, "replacement": token})
    require(changes, "A has no perturbable ordinary tokens.")
    return (
        baseline,
        changed,
        {
            "document_a": a,
            "document_b": b,
            "changes": changes,
            "supervision": "B assistant targets only",
            "attention_unchanged": True,
        },
    )


def conversation_rows(cases):
    """Retain optional conversation fields; serialize tools as native TRL accepts."""
    rows = deepcopy(cases)
    for row in rows:
        row["tools"] = json.dumps(row["tools"], ensure_ascii=False) if row.get("tools") else None
        for message in row["messages"]:
            for call in message.get("tool_calls") or []:
                arguments = call["function"]["arguments"]
                if not isinstance(arguments, str):
                    call["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)
    return rows


def prepare_cpu(cases, expected, tokenizer, output, max_length):
    """Execute actual TRL preparation with a tiny unused model on CPU."""
    from datasets import Dataset
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from trl import SFTConfig, SFTTrainer

    require(
        sum(len(row["input_ids"]) for row in expected) <= max_length,
        "Explicit fixture max_length must fit all selected documents without truncation.",
    )
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=max_length,
            attn_implementation="eager",
        )
    )
    args = SFTConfig(
        output_dir=str(output),
        use_cpu=True,
        bf16=False,
        report_to="none",
        packing=True,
        assistant_only_loss=True,
        max_length=max_length,
        dataset_num_proc=1,
        per_device_train_batch_size=1,
        dataloader_num_workers=0,
        use_liger_kernel=False,
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=args,
        train_dataset=Dataset.from_list(conversation_rows(cases)),
    )
    require(
        args.packing_strategy == "bfd" and trainer.padding_free is True,
        "Installed TRL did not resolve native default BFD padding-free packing.",
    )
    require(len(trainer.train_dataset) == 1, "Fixture must yield one actual packed row.")
    packed = trainer.train_dataset[0]
    batch = trainer.data_collator([packed])
    return trainer, batch, audit_batch(packed, batch, expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--expectations", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=("released", "continuation"))
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--max-length", required=True, type=int)
    parser.add_argument("--document-a", required=True)
    parser.add_argument("--document-b", required=True)
    parser.add_argument("--intervention-case", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    input_paths = [
        args.cases,
        args.expectations,
        args.intervention_case,
        Path(__file__),
        *(path for path in args.tokenizer.rglob("*") if path.is_file()),
    ]
    input_pins = {str(path): pin(path) for path in input_paths}

    import torch
    import transformers
    import trl
    from transformers import AutoTokenizer
    from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids
    from trl.data_utils import pack_dataset
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    cases = json.loads(args.cases.read_text())
    evidence = json.loads(args.expectations.read_text())
    variant = next(
        value for value in evidence["results"] if value["template_variant"] == args.variant
    )
    require(
        pin(args.tokenizer / "tokenizer.json")["sha256"] == variant["tokenizer_json_sha256"],
        "Tokenizer bytes differ from existing authored expectations.",
    )
    require(
        hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == variant["template_sha256"],
        "Chat template differs from existing authored expectations.",
    )
    expected = variant["rows"]
    require(
        {row["id"] for row in cases} == {row["id"] for row in expected}, "Case population differs."
    )
    trainer, _, all_audit = prepare_cpu(
        cases, expected, tokenizer, args.output / "all", args.max_length
    )
    selected = {args.document_a, args.document_b}
    require(
        len(selected) == 2 and selected <= {row["id"] for row in cases},
        "Select two distinct known cases.",
    )
    _, batch, pair = prepare_cpu(
        [row for row in cases if row["id"] in selected],
        [row for row in expected if row["id"] in selected],
        tokenizer,
        args.output / "pair",
        args.max_length,
    )
    a = next(
        i
        for i, doc in enumerate(pair["documents"])
        if doc["matching_source_ids"] == [args.document_a]
    )
    b = next(
        i
        for i, doc in enumerate(pair["documents"])
        if doc["matching_source_ids"] == [args.document_b]
    )
    replacement_case = json.loads(args.intervention_case.read_text())
    require(replacement_case["id"] == args.document_a, "Intervention must name selected A.")
    rendered = tokenizer.apply_chat_template(
        replacement_case["messages"],
        tools=replacement_case.get("tools"),
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    replacement = {
        "id": args.document_a,
        "input_ids": rendered["input_ids"],
        "assistant_masks": rendered["assistant_masks"],
    }
    baseline, changed, intervention = perturbation_inputs(
        batch,
        pair,
        document_a=a,
        document_b=b,
        replacement=replacement,
        protected_ids=set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values()),
        vocab_size=len(tokenizer),
    )
    for change in intervention["changes"]:
        change["original_text"] = tokenizer.decode([change["original"]])
        change["replacement_text"] = tokenizer.decode([change["replacement"]])
    changed_cases = [
        replacement_case if row["id"] == args.document_a else row
        for row in cases
        if row["id"] in selected
    ]
    changed_expected = [
        replacement if row["id"] == args.document_a else row
        for row in expected
        if row["id"] in selected
    ]
    _, changed_batch, changed_pair = prepare_cpu(
        changed_cases, changed_expected, tokenizer, args.output / "changed", args.max_length
    )
    require(
        torch.equal(changed_batch["input_ids"], changed["input_ids"]),
        "Actual TRL intervention packing differs from fixed-shape intervention.",
    )
    require(
        changed_pair["assistant_masks"] == pair["assistant_masks"]
        and torch.equal(changed_batch["position_ids"], changed["position_ids"]),
        "Actual TRL intervention changed packing geometry.",
    )
    bounds, maxima = prepare_fa_kwargs_from_position_ids(batch["position_ids"])
    require(
        all(bound.tolist() == pair["boundaries"] for bound in bounds),
        "Actual Transformers boundary derivation differs from native packed geometry.",
    )
    modules = {
        "trainer": type(trainer),
        "collator": DataCollatorForLanguageModeling,
        "packer": pack_dataset,
        "fa_boundary_derivation": prepare_fa_kwargs_from_position_ids,
    }
    require(
        all(pin(path) == input_pins[str(path)] for path in input_paths),
        "An input/source file changed during CPU preparation; discard this attempt.",
    )
    report = {
        "schema_version": 1,
        "input_pins": input_pins,
        "status": "cpu_packed_input_contract_passed",
        "variant": args.variant,
        "packages": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
        },
        "sources": {key: pin(inspect.getfile(value)) for key, value in modules.items()},
        "cases": pin(args.cases),
        "expectations": pin(args.expectations),
        "probe": pin(__file__),
        "intervention_case": pin(args.intervention_case),
        "tokenizer": pin(args.tokenizer / "tokenizer.json"),
        "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "resolved": {
            "packing": trainer.args.packing,
            "packing_strategy": trainer.args.packing_strategy,
            "padding_free": trainer.padding_free,
            "assistant_only_loss": trainer.args.assistant_only_loss,
        },
        "all_cases": all_audit,
        "pair": pair,
        "intervention": intervention,
        "changed_pair": changed_pair,
        "fa_boundary_derivation": {
            "cu_seqlens": [bound.tolist() for bound in bounds],
            "max_lengths": [int(value) for value in maxima],
        },
        "baseline": {key: value.tolist() for key, value in baseline.items()},
        "changed": {key: value.tolist() for key, value in changed.items()},
        "scope": "Actual SFTTrainer conversation rendering, BFD packing, collator and CPU boundary derivation. Tiny eager model initialized but never executed; Liger and distributed training not executed. Native data loading/filtering/conditioning is outside this component.",
        "model_forward_executed": False,
        "gpu_executed": False,
        "attention_isolation_qualified": False,
        "production_training_qualified": False,
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "boundaries": pair["boundaries"],
                "b_assistant_targets": intervention["document_b"]["assistant_targets"],
            }
        )
    )


if __name__ == "__main__":
    main()
