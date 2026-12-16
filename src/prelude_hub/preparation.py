"""Real CPU tokenization, chat rendering and loss masking, without model weights.

The offline reference tokenizer intentionally has byte-level vocabulary and no
learned merges. It qualifies these contracts, not an upstream model tokenizer.
"""

from __future__ import annotations

import copy
import os
import re

# The reference uses tokenizers only; importing Transformers must not warn users
# that an intentionally absent model framework is a broken installation.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from .data import content_text
from .errors import HubError
from .identity import canonical_json, digest

END_TURN = "<|im_end|>"
CHAT_TEMPLATE = """{% if tools %}<tools>{{ tools | tojson }}</tools>\n{% endif %}{% for message in messages %}<{{ message.role }}>\n{% if message.supervise %}{% generation %}{{ message.body }}<|im_end|>{% endgeneration %}{% else %}{{ message.body }}<|im_end|>{% endif %}\n{% endfor %}"""


def build_tokenizer():
    # This path intentionally needs no model framework. Respect an explicitly
    # requested log level while keeping the expected tokenizer-only setup quiet.
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocabulary = {
        "[PAD]": 0,
        "[UNK]": 1,
        **{char: index + 2 for index, char in enumerate(alphabet)},
    }
    backend = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token=END_TURN,
        chat_template=CHAT_TEMPLATE,
        model_max_length=1_000_000,
    )


def _body(message: dict, reasoning: str) -> str:
    text = content_text(message["content"])
    if message["role"] == "assistant":
        # Exactly one leading inline reasoning block, or an explicit separate
        # field. Quoted tags in user/tool messages must remain untouched.
        has_tags = "<think>" in text or "</think>" in text
        if has_tags and (
            text.count("<think>") != 1
            or text.count("</think>") != 1
            or not re.match(r"^\s*<think>.*?</think>", text, flags=re.S)
            or message.get("reasoning_content")
        ):
            raise HubError(
                "preparation.reasoning",
                "Ambiguous or malformed reasoning boundaries.",
                location="messages.content",
                hint="Use one leading think block or reasoning_content, not both; repair source boundaries explicitly.",
            )
        if reasoning == "strip":
            text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
        elif message.get("reasoning_content"):
            text = "<think>" + message["reasoning_content"] + "</think>\n" + text
    return text + _tool_suffix(message)


def _tool_suffix(message: dict) -> str:
    return "".join("<tool_call>" + canonical_json(call["function"]).decode() + "</tool_call>"
                   for call in message.get("tool_calls", []))


def collate(examples: list[dict], pad_token_id: int = 0) -> dict:
    """Right-pad a batch and preserve every independently computed loss mask."""
    width = max((len(e["input_ids"]) for e in examples), default=0)
    result = {"input_ids": [], "labels": [], "attention_mask": []}
    for example in examples:
        count = len(example["input_ids"])
        if count != len(example["labels"]) or not count:
            raise HubError(
                "preparation.collator",
                "Token and label lengths must match and be nonempty.",
                location="examples",
                hint="Prepare examples before batching.",
            )
        if any(
            label != -100 and label != token
            for label, token in zip(example["labels"], example["input_ids"])
        ):
            raise HubError(
                "preparation.collator",
                "A supervised label differs from its input token.",
                location="examples.labels",
                hint="Use the preparation mask unchanged.",
            )
        result["input_ids"].append(example["input_ids"] + [pad_token_id] * (width - count))
        result["labels"].append(example["labels"] + [-100] * (width - count))
        result["attention_mask"].append([1] * count + [0] * (width - count))
    return result


def _token_spans(rendered: str, messages: list[dict], tool_suffixes: list[str], offsets: list, mask: list) -> list[dict]:
    """Partition actual token offsets; never retokenize substrings for accounting."""
    chunks = [f"<{m['role']}>\n{m['body']}{END_TURN}" for m in messages]
    joined = "".join(chunks)
    if not rendered.endswith(joined):
        raise HubError("preparation.spans", "Rendered message boundaries differ from the qualified template.")
    cursor = len(rendered) - len(joined)
    regions = [(0, cursor, None, "format")]
    for index, (message, calls, chunk) in enumerate(zip(messages, tool_suffixes, chunks)):
        header = len(f"<{message['role']}>\n")
        body = message["body"]
        start, end = cursor + header, cursor + header + len(body)
        regions.append((cursor, start, index, "format"))
        if message["role"] != "assistant":
            regions.append((start, end, index, message["role"]))
        else:
            answer_end = end - len(calls)
            reasoning = re.match(r"^\s*<think>.*?</think>\s*", body[:len(body) - len(calls)] if calls else body, flags=re.S)
            answer_start = start + (reasoning.end() if reasoning else 0)
            regions.extend([(start, answer_start, index, "assistant_reasoning"),
                            (answer_start, answer_end, index, "assistant_answer"),
                            (answer_end, end, index, "assistant_tool_call")])
        regions.append((end, cursor + len(chunk), index, "format"))
        cursor += len(chunk)
    result = []
    for token, (left, right) in enumerate(offsets):
        owners = [(index, channel) for start, end, index, channel in regions if start <= left < right <= end]
        if len(owners) != 1:
            raise HubError("preparation.spans", "A token crosses a semantic boundary; this tokenizer needs a qualified span policy.")
        index, channel = owners[0]
        if result and (result[-1]["message_index"], result[-1]["channel"]) == (index, channel):
            result[-1]["token_end"] = token + 1
            result[-1]["input_tokens"] += 1
            result[-1]["supervised_tokens"] += mask[token]
        else:
            result.append({"message_index": index, "channel": channel, "token_start": token, "token_end": token + 1,
                           "input_tokens": 1, "supervised_tokens": mask[token]})
    return result


def validate_token_spans(example: dict) -> None:
    """Reproduce v2 spans from private render context, actual offsets and labels.

    This verifies the retained preparation contract, not producer authenticity.
    v1 evidence remains readable without pretending it captured these fields.
    """
    from transformers.utils.chat_template_utils import render_jinja_template

    context = example.get("span_context")
    if (not isinstance(context, dict) or set(context) != {"messages", "tools", "tool_suffixes"}
            or not isinstance(context["messages"], list) or not context["messages"]
            or not isinstance(context["tools"], list) or not isinstance(context["tool_suffixes"], list)
            or len(context["messages"]) != len(context["tool_suffixes"])):
        raise HubError("preparation.spans", "V2 preparation requires complete private render context.")
    for message, suffix in zip(context["messages"], context["tool_suffixes"]):
        if (not isinstance(message, dict) or set(message) != {"role", "body", "supervise"}
                or not isinstance(message["role"], str) or message["role"] not in {"system", "user", "tool", "assistant"}
                or not isinstance(message["body"], str) or type(message["supervise"]) is not bool
                or (message["supervise"] and message["role"] != "assistant")
                or not isinstance(suffix, str) or not message["body"].endswith(suffix)
                or (suffix and message["role"] != "assistant")):
            raise HubError("preparation.spans", "Invalid retained message or tool suffix in span context.")
    spans = example.get("token_spans")
    keys = {"message_index", "channel", "token_start", "token_end", "input_tokens", "supervised_tokens"}
    if not isinstance(spans, list) or not spans:
        raise HubError("preparation.spans", "V2 preparation requires nonempty token spans.")
    for span in spans:
        if (not isinstance(span, dict) or set(span) != keys
                or not isinstance(span["channel"], str) or span["channel"] not in {"format", "system", "user", "tool", "assistant_reasoning", "assistant_answer", "assistant_tool_call"}
                or (span["message_index"] is not None and type(span["message_index"]) is not int)
                or any(type(span[key]) is not int for key in ("token_start", "token_end", "input_tokens", "supervised_tokens"))):
            raise HubError("preparation.spans", "Token spans require the exact typed channel and interval schema.")
    rendered_batch, supervision = render_jinja_template([context["messages"]], tools=context["tools"],
        chat_template=CHAT_TEMPLATE, return_assistant_tokens_mask=True)
    rendered = rendered_batch[0]
    tokenizer = build_tokenizer()
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [list(pair) for pair in encoded["offset_mapping"]]
    mask = [int(any(start <= left < right <= end for start, end in supervision[0])) for left, right in offsets]
    labels = [token if supervised else -100 for token, supervised in zip(encoded["input_ids"], mask)]
    supplied_offsets = example.get("token_offsets")
    if (not isinstance(supplied_offsets, list)
            or any(not isinstance(pair, list) or len(pair) != 2 or any(type(value) is not int for value in pair) for pair in supplied_offsets)
            or supplied_offsets != offsets or example.get("rendered") != rendered
            or example.get("input_ids") != encoded["input_ids"] or example.get("labels") != labels
            or example.get("assistant_mask") != mask or example.get("attention_mask") != [1] * len(labels)
            or example.get("input_tokens") != len(labels) or example.get("supervised_tokens") != sum(mask)
            or example.get("supervised_text") != tokenizer.decode([token for token, supervised in zip(encoded["input_ids"], mask) if supervised], skip_special_tokens=False)):
        raise HubError("preparation.spans", "Retained tokens, offsets or supervision differ from the rendered v2 contract.")
    expected = _token_spans(rendered, context["messages"], context["tool_suffixes"], offsets, mask)
    if spans != expected:
        raise HubError("preparation.spans", "Token spans do not match actual role/channel boundaries and label-mask counts.")


def prepare(records: list[dict], policy: dict | None = None) -> dict:
    from transformers.utils.chat_template_utils import render_jinja_template

    policy = copy.deepcopy(policy or {})
    defaults = {
        "supervision": "all_assistant",
        "reasoning": "preserve",
        "max_tokens": 8192,
        "truncation": "reject",
    }
    unknown = set(policy) - set(defaults)
    if unknown:
        raise HubError(
            "preparation.policy",
            "Unknown preparation setting.",
            location="policy." + sorted(unknown)[0],
            hint="Use supervision, reasoning, max_tokens or truncation.",
        )
    policy = defaults | policy
    if (
        policy["supervision"] not in {"all_assistant", "final_assistant", "prefix"}
        or policy["reasoning"] not in {"preserve", "strip"}
        or policy["truncation"] != "reject"
        or type(policy["max_tokens"]) is not int
        or policy["max_tokens"] <= 0
    ):
        raise HubError(
            "preparation.policy",
            "Invalid preparation policy.",
            location="policy",
            hint="Choose all_assistant/final_assistant/prefix, preserve/strip, a positive max_tokens and truncation: reject.",
        )
    tokenizer = build_tokenizer()
    examples = []
    for record in records:
        source_payload = canonical_json(
            {"messages": record["messages"], "tools": record.get("tools", [])}
        ).decode()
        if any(token in source_payload for token in tokenizer.all_special_tokens):
            raise HubError(
                "preparation.reserved_token",
                "Source payload contains a reserved tokenizer control token.",
                location=record["record_id"],
                hint="Use a reviewed escaping/repair policy before rendering; literal control tokens cannot enter training payloads.",
            )
        turns = [i for i, m in enumerate(record["messages"]) if m["role"] == "assistant"]
        if not turns:
            raise HubError(
                "preparation.target",
                "Record has no assistant target.",
                location=record["record_id"],
                hint="Use canonicalize before preparation.",
            )
        targets = turns if policy["supervision"] == "prefix" else [turns[-1]]
        for target in targets:
            messages = (
                record["messages"][: target + 1]
                if policy["supervision"] == "prefix"
                else record["messages"]
            )
            rendered_messages, expected = [], []
            for index, message in enumerate(messages):
                supervise = message["role"] == "assistant" and (
                    policy["supervision"] == "all_assistant" or index == target
                )
                body = _body(
                    message,
                    "strip"
                    if policy["supervision"] == "prefix" and index < target
                    else policy["reasoning"],
                )
                if supervise and not re.sub(r"</?think>", "", body).strip():
                    raise HubError(
                        "preparation.empty_target",
                        "Rendering produced an empty assistant target.",
                        location=record["record_id"] + f".messages[{index}]",
                        hint="Preserve the answer/tool payload; empty wrapper targets are invalid.",
                    )
                rendered_messages.append(
                    {"role": message["role"], "body": body, "supervise": supervise}
                )
                if supervise:
                    expected.append(body + END_TURN)
            rendered_batch, spans_batch = render_jinja_template(
                [rendered_messages],
                tools=record.get("tools", []),
                chat_template=CHAT_TEMPLATE,
                return_assistant_tokens_mask=True,
            )
            rendered, spans = rendered_batch[0], spans_batch[0]
            encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
            tokens = encoded["input_ids"]
            # Every byte token for a multi-byte final character shares its
            # character offset. char_to_token(end-1) alone masks only one byte.
            mask = [
                int(any(start <= left and right <= end and left < right for start, end in spans))
                for left, right in encoded["offset_mapping"]
            ]
            if len(tokens) > policy["max_tokens"]:
                raise HubError(
                    "preparation.length",
                    f"Rendered example has {len(tokens)} tokens, over max_tokens={policy['max_tokens']}.",
                    location=record["record_id"],
                    hint="Increase the explicit budget or declare a reviewed segmentation policy; targets are never silently truncated.",
                )
            labels = [token if supervised else -100 for token, supervised in zip(tokens, mask)]
            supervised_text = tokenizer.decode(
                [token for token, supervised in zip(tokens, mask) if supervised],
                skip_special_tokens=False,
            )
            if supervised_text != "".join(expected):
                raise HubError(
                    "preparation.mask",
                    "Tokenizer/template mask does not exactly match intended targets.",
                    location=record["record_id"],
                    hint="Qualify the tokenizer, template and collator together before training.",
                )
            examples.append(
                {
                    "record_id": record["record_id"],
                    "source_record_id": record["record_id"],
                    "variant_id": digest({"record": record, "policy": policy, "target": target}),
                    "input_ids": tokens,
                    "labels": labels,
                    "attention_mask": [1] * len(tokens),
                    "assistant_mask": mask,
                    "rendered": rendered,
                    "supervised_text": supervised_text,
                    "input_tokens": len(tokens),
                    "supervised_tokens": sum(mask),
                    "span_context": {"messages": rendered_messages, "tools": copy.deepcopy(record.get("tools", [])),
                                     "tool_suffixes": [_tool_suffix(message) for message in messages]},
                    "token_offsets": [list(pair) for pair in encoded["offset_mapping"]],
                    "token_spans": _token_spans(rendered, rendered_messages, [_tool_suffix(message) for message in messages], encoded["offset_mapping"], mask),
                }
            )
    collate(examples, tokenizer.pad_token_id)
    receipt = {
        "schema_version": 2,
        "policy": policy,
        "tokenizer": "reference-byte-bpe@1",
        "template": "all-assistant-tools@1",
        "mask_method": "generation-span-all-byte-offsets@1",
        "packing": "none",
        "end_turn": {"text": END_TURN, "token_id": tokenizer.eos_token_id, "supervised": True},
        "prefix_history_reasoning": "strip"
        if policy["supervision"] == "prefix"
        else policy["reasoning"],
        "raw_control_token_policy": "reject",
        "tokenizer_digest": digest(tokenizer.backend_tokenizer.to_str()),
        "template_digest": digest(CHAT_TEMPLATE),
        "input_digest": digest(records),
        "examples_digest": digest(examples),
        "example_count": len(examples),
        "input_tokens": sum(e["input_tokens"] for e in examples),
        "supervised_tokens": sum(e["supervised_tokens"] for e in examples),
        "qualification": "offline CPU reference tokenizer; upstream Prelude tokenizer/trainer require separate qualification",
    }
    return {"examples": examples, "receipt": receipt}
