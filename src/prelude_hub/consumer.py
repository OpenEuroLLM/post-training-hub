"""The pinned Prelude CPU consumer boundary: tokenizer, template, and TRL masks.

Model weights and training engines are deliberately outside this preparation
adapter. qualification/ installs and checks the real upstream consumer stack.
"""
from __future__ import annotations

from copy import deepcopy
from collections import deque
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .data import content_text
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .preparation import _body


MARKER = "{%- if loop.index0 > ns.last_query_index %}\n            {%- generation %}"
TARGET_MARKER = "{%- if message.supervise %}\n            {%- generation %}"


def acquire_files(manifest: dict, directory: Path, *, download: bool = False) -> dict[str, Path]:
    """Acquire only named immutable files, verifying size/hash before publication."""
    if (not isinstance(manifest, dict) or set(manifest) != {"schema_version", "files"}
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1 or not isinstance(manifest["files"], dict)
            or not manifest["files"]):
        raise HubError("consumer_manifest", "Use a versioned, nonempty pinned file manifest.")
    root = Path(directory).resolve()
    paths = {}
    for name, entry in manifest["files"].items():
        if (not isinstance(name, str) or name in {"", "."} or Path(name).is_absolute() or ".." in Path(name).parts
                or "\\" in name or str(Path(name)) != name or not isinstance(entry, dict)
                or set(entry) != {"url", "sha256", "bytes"}
                or not isinstance(entry["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                or type(entry["bytes"]) is not int or not 0 < entry["bytes"] <= 40_000_000
                or not isinstance(entry["url"], str)
                or not re.match(r"^https://(?:huggingface\.co/[^/]+/[^/]+/resolve|raw\.githubusercontent\.com/[^/]+/[^/]+)/[0-9a-f]{40}/", entry["url"])):
            raise HubError("consumer_manifest", "Each file needs a safe path, immutable URL, SHA256 and bounded size.", str(name))
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise HubError("consumer_path", "Input files must remain inside the retained cache.", str(path))
        if path.exists():
            with path.open("rb") as stream:
                raw = stream.read(entry["bytes"] + 1)
        elif not download:
            raise HubError("consumer_missing", "A pinned consumer file is missing.", str(path),
                           "Run scripts/qualify_prelude.sh --download once, then rerun offline.")
        else:
            try:
                with urlopen(entry["url"], timeout=60) as response:
                    raw = response.read(entry["bytes"] + 1)
            except OSError as exc:
                raise HubError("consumer_download", str(exc), entry["url"], "Retry the bounded acquisition; no model weights are fetched.") from exc
        if len(raw) != entry["bytes"] or bytes_digest(raw) != "sha256:" + entry["sha256"]:
            raise HubError("consumer_hash", "Pinned consumer bytes differ in size or SHA256.", str(path),
                           "Preserve the diagnostic, then remove this cache file and reacquire the exact revision.")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                pending = Path(stream.name)
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.replace(pending, path)
            finally:
                pending.unlink(missing_ok=True)
        paths[name] = path
    return paths


def bind_prelude(tokenizer, upstream_template: str, *, thinking_conditioning=False) -> dict:
    """Preserve rendering and change only the explicitly selected loss target."""
    ids = tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
    base_eos = tokenizer.convert_tokens_to_ids("<eos>")
    if ids != [3, 4] or tokenizer.pad_token_id is None or tokenizer.bos_token_id != 1 or base_eos != 2 or tokenizer.eos_token_id not in (2, 4):
        raise HubError("consumer_tokenizer", "Prelude requires the pinned Qwen-token tokenizer: BOS=1, im_start=3, im_end=4 and a padding token.",
                       hint="Use qualification/inputs.json; the published base tokenizer is not interchangeable.")
    if not isinstance(upstream_template, str) or upstream_template.count(MARKER) != 1:
        raise HubError("consumer_template", "The pinned Qwen generation-marker boundary changed.",
                       hint="Review and qualify a new template revision before adapting its loss policy.")
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.chat_template = upstream_template.replace(MARKER, TARGET_MARKER)
    if thinking_conditioning:
        # A content pin and token agreement cannot prove an ignored kwarg took
        # effect. Require the native Qwen system-instruction behavior explicitly.
        tool = [{"type": "function", "function": {"name": "probe", "parameters": {"type": "object", "properties": {}}}}]
        for system, tools in ((system, tools) for system in (None, "conditioning probe")
                              for tools in ([], tool)):
            messages = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer", "supervise": True}]
            original = tokenizer.apply_chat_template(messages, tokenize=False,
                thinking_instruction=None, tools=tools)
            header = "<|im_start|>system\n"
            head = header + system if system else header if tools else ""
            if not original.startswith(head) or (tools and "# Tools" not in original.split("<|im_end|>", 1)[0]):
                raise HubError("consumer_conditioning", "The pinned template must preserve the native system and tools preamble.")
            for choice in ("think", "no_think"):
                prefix = header + (system + "\n\n" if system else "") + "/" + choice
                prefix += "" if system else "\n\n" if tools else "<|im_end|>\n"
                rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                    thinking_instruction=choice, tools=tools)
                if rendered != prefix + original[len(head):]:
                    raise HubError("consumer_conditioning", "The pinned template must apply think/no_think as native system instructions and preserve the remaining rendering.")
    return {"base_eos_token_id": base_eos, "sft_eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id, "bos_token_id": tokenizer.bos_token_id,
            "upstream_template_digest": digest(upstream_template),
            "template_digest": digest(tokenizer.chat_template), "policy": "one-assistant-prefix@1"}


def iter_prelude_examples(records, tokenizer, binding, *, max_tokens: int, chat_template_kwargs=None):
    """Yield exact token/label references while retaining only the current conversation."""
    from transformers.utils.chat_template_utils import render_jinja_template

    if type(max_tokens) is not int or max_tokens < 1:
        raise HubError("consumer_policy", "Supply a positive token limit.")
    if chat_template_kwargs is not None and (not isinstance(chat_template_kwargs, dict)
            or set(chat_template_kwargs) != {"thinking_instruction"}
            or chat_template_kwargs["thinking_instruction"] not in (None, "think", "no_think")):
        raise HubError("consumer_policy", "Use one realized native thinking_instruction choice.")
    rendering = chat_template_kwargs or {}
    for record in records:
        raw = canonical_json({"messages": record["messages"], "tools": record.get("tools", [])}).decode()
        controls = set(tokenizer.all_special_tokens) | {"<bos>", "<eos>", "<pad>", "<|im_start|>", "<|im_end|>"}
        forbidden = [token for token in controls if token not in {"<think>", "</think>"}]
        if any(token in raw for token in forbidden):
            raise HubError("consumer_control_token", "Source payload contains reserved control tokens.", record["record_id"],
                           "Repair or explicitly escape source control tokens before rendering.")
        pending = deque()
        for message in record["messages"]:
            pending.extend(call["id"] for call in message.get("tool_calls", []))
            if message["role"] == "tool" and (not pending or message["tool_call_id"] != pending.popleft()):
                raise HubError("consumer_tool_order", "Qwen rendering omits tool result IDs, so reordered parallel results lose their association.",
                               record["record_id"], "Use an explicitly reviewed order-preserving repair or an adapter that renders result identities.")
        targets = [index for index, message in enumerate(record["messages"]) if message["role"] == "assistant"]
        if not targets:
            raise HubError("consumer_target", "Record has no assistant target.", record["record_id"])
        for target in targets:
            messages = deepcopy(record["messages"][:target + 1])
            for index, message in enumerate(messages):
                # Validate ambiguous inline/separate reasoning before rendering.
                body = _body(message, "preserve")
                message["content"] = content_text(message["content"])
                message["supervise"] = index == target
                if index < target and message["role"] == "assistant":
                    message["content"] = re.sub(r"<think>.*?</think>\s*", "", message["content"], flags=re.S)
                    message["reasoning_content"] = ""
                if index == target and not re.sub(r"</?think>", "", body).strip():
                    raise HubError("consumer_empty_target", "The assistant has no answer, reasoning or tool target.", record["record_id"])
            tools = record.get("tools", [])
            rendered, spans = render_jinja_template([messages], tools=tools,
                chat_template=tokenizer.chat_template, return_assistant_tokens_mask=True, **rendering)
            encoded = tokenizer(rendered[0], add_special_tokens=False, return_offsets_mapping=True)
            tokens = encoded["input_ids"]
            if len(tokens) > max_tokens:
                raise HubError("consumer_length", f"Prefix has {len(tokens)} tokens, exceeding {max_tokens}; truncation is rejected.", record["record_id"])
            expected_mask = [int(any(start <= left < right <= end for start, end in spans[0]))
                             for left, right in encoded["offset_mapping"]]
            actual = tokenizer.apply_chat_template(messages, tools=tools, return_dict=True,
                                                  return_assistant_tokens_mask=True, **rendering)
            if actual["input_ids"] != tokens or actual["assistant_masks"] != expected_mask or not any(expected_mask):
                raise HubError("consumer_mask", "The actual tokenizer mask differs from independently rendered target offsets.", record["record_id"],
                               "Qualify tokenizer/template versions together; do not accept an empty or shifted target.")
            labels = [token if mask else -100 for token, mask in zip(tokens, expected_mask)]
            supervised = tokenizer.decode([token for token, mask in zip(tokens, expected_mask) if mask], skip_special_tokens=False)
            expected_text = "".join(rendered[0][start:end] for start, end in spans[0])
            if supervised != expected_text or not supervised.endswith("<|im_end|>"):
                raise HubError("consumer_target_bytes", "Decoded target differs from the intended assistant span or lacks EOT.", record["record_id"])
            yield {"record_id": record["record_id"], "source_record_id": record["record_id"],
                "variant_id": digest({"record": record, "target": target, "binding": binding,
                    **({"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs is not None else {})}),
                **({"source_row": record["source_locator"]["row"], "chat_template_kwargs": chat_template_kwargs}
                   if chat_template_kwargs is not None else {}),
                "target_turn": target, "input_ids": tokens, "labels": labels,
                "assistant_masks": expected_mask, "assistant_mask": expected_mask,
                "attention_mask": [1] * len(tokens), "rendered": rendered[0], "supervised_text": supervised}


def prepare_prelude(records: list[dict], tokenizer, upstream_template: str, *, max_tokens: int = 8192) -> dict:
    """Materialize the reference for existing CPU consumers and historical handoffs."""
    if not records:
        raise HubError("consumer_policy", "Supply nonempty canonical records and a positive token limit.")
    binding = bind_prelude(tokenizer, upstream_template)
    examples = list(iter_prelude_examples(records, tokenizer, binding, max_tokens=max_tokens))
    receipt = prelude_receipt(tokenizer, binding, input_digest=digest(records),
        examples_digest=digest(examples), example_count=len(examples),
        input_tokens=sum(len(row["input_ids"]) for row in examples),
        supervised_tokens=sum(sum(row["assistant_masks"]) for row in examples))
    return {"examples": examples, "receipt": receipt}


def prelude_receipt(tokenizer, binding, *, input_digest, examples_digest,
                    example_count, input_tokens, supervised_tokens):
    """Identical summary for materialized and streaming preparation."""
    return {"schema_version": 1, "policy": binding["policy"], "binding": binding,
        "tokenizer": digest(tokenizer.backend_tokenizer.to_str()),
        "template": binding["template_digest"],
        "tokenizer_digest": digest(tokenizer.backend_tokenizer.to_str()),
        "template_digest": binding["template_digest"], "packing": "none",
        "examples_digest": examples_digest, "input_digest": input_digest,
        "example_count": example_count, "input_tokens": input_tokens,
        "supervised_tokens": supervised_tokens,
        "qualification": "CPU consumer preparation only; no model weights or GPU training"}


def export_prelude_example(record, example, tokenizer):
    """Export one target in the native conversation format and check supervision."""
    target = example["target_turn"]
    messages = deepcopy(record["messages"][:target + 1])
    for index, item in enumerate(messages):
        item["content"] = content_text(item["content"])
        item["supervise"] = index == target
        if index < target and item["role"] == "assistant":
            item["content"] = re.sub(r"<think>.*?</think>\s*", "", item["content"], flags=re.S)
            item["reasoning_content"] = ""
        for call in item.get("tool_calls", []):
            call["function"]["arguments"] = json.dumps(call["function"]["arguments"], ensure_ascii=False)
    # Uniform structs preserve Arrow's message schema without changing rendering.
    messages = [{"name": None, "reasoning_content": None, "tool_call_id": None,
                 "tool_calls": [], **item} for item in messages]
    rendering = example.get("chat_template_kwargs", {})
    rendered = tokenizer.apply_chat_template(messages, tools=record["tools"], return_dict=True,
                                             return_assistant_tokens_mask=True, **rendering)
    if rendered["input_ids"] != example["input_ids"] or rendered["assistant_masks"] != example["assistant_masks"]:
        raise HubError("CAMPAIGN_CONFIG", "The conversational export does not preserve the qualified consumer's exact tokens and masks.")
    return {"messages": messages, "tools": json.dumps(record["tools"], ensure_ascii=False),
            **({"chat_template_kwargs": rendering, "conditioning": {
                "source_row": example["source_row"], "record_id": example["source_record_id"],
                "variant_id": example["variant_id"]}} if "chat_template_kwargs" in example else {})}
