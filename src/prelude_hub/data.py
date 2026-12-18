"""Bounded input readers, explicit canonical adapters and joinable observations.

None of these functions train, download data, choose a storage location or mutate
an input. Unknown source fields require an explicit mapping, retention or omission.
"""

from __future__ import annotations

import ast
import copy
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

from .errors import HubError
from .identity import digest
from .source_evidence import dimension, source_dimensions, validate_dimensions


DEDUP_RECIPE = "dedup@2"


def _fail(
    code: str,
    message: str,
    location: str,
    hint: str = "Fix the named field or use an explicit versioned mapping.",
) -> None:
    raise HubError(code, message, location=location, hint=hint)


def _object(value: Any, location: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        _fail("data.type", "Expected an object with string keys.", location)
    return value


def _fields(value: dict, allowed: set[str], required: set[str], location: str) -> None:
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        name = sorted(unknown)[0]
        hint = (
            "To preserve this source column, write mapping.json containing "
            + json.dumps({"retain": {name: name}})
            + " and repeat hub build with --mapping mapping.json. See hub inspect --schema mapping."
            if re.search(r":\d+$", location)
            else "Use a reviewed adapter for this nested field; top-level column mapping cannot hide it."
        )
        _fail("data.unknown_field", "Unaccounted field.", f"{location}.{name}", hint)
    if missing:
        _fail(
            "data.missing_field", "Required field is missing.", f"{location}.{sorted(missing)[0]}"
        )


def _text(value: Any, location: str, *, empty: bool = True) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        _fail("data.type", "Expected " + ("text." if empty else "nonempty text."), location)
    return value


def _list(value: Any, location: str) -> list:
    if not isinstance(value, list):
        _fail("data.type", "Expected a list.", location)
    return value


def _json(text: str, location: str) -> Any:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field: " + key)
            result[key] = value
        return result

    try:
        return json.loads(
            text,
            object_pairs_hook=unique,
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
        )
    except (ValueError, TypeError) as exc:
        _fail("data.invalid_json", "Invalid JSON: " + str(exc), location)


def load_rows(path: str | Path, max_rows: int = 100, max_bytes: int = 2_000_000) -> list[dict]:
    """Read a bounded local sample; refuse files larger than the byte budget.

    JSONL/CSV stop after max_rows. Parquet and Arrow process record batches.
    This is not a downloader: remote sampling must produce bounded local files.
    """
    path = Path(path)
    if type(max_rows) is not int or type(max_bytes) is not int or min(max_rows, max_bytes) <= 0:
        _fail("data.limit", "Row and byte limits must be positive integers.", str(path))
    if not path.is_file() or path.is_symlink():
        _fail("data.file", "Input must be an existing regular file, not a symlink.", str(path))
    if path.stat().st_size > max_bytes:
        _fail(
            "data.limit",
            "File exceeds the sample byte budget.",
            str(path),
            "Create a bounded sample first; full-corpus reads are not supported here.",
        )
    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            rows = _list(_json(path.read_text(encoding="utf-8"), str(path)), str(path))[:max_rows]
        elif suffix in {".jsonl", ".ndjson"}:
            rows = []
            with path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if line.strip():
                        rows.append(_json(line, f"{path}:{line_number}"))
                    if len(rows) == max_rows:
                        break
        elif suffix in {".csv", ".tsv"}:
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t" if suffix == ".tsv" else ",")
                if reader.fieldnames and len(set(reader.fieldnames)) != len(reader.fieldnames):
                    _fail("data.columns", "Duplicate column names.", str(path))
                rows = []
                for row in reader:
                    if None in row or any(v is None for v in row.values()):
                        _fail(
                            "data.columns",
                            "Row width does not match the header.",
                            f"{path}:{reader.line_num}",
                        )
                    rows.append(row)
                    if len(rows) == max_rows:
                        break
        elif suffix in {".parquet", ".arrow", ".feather"}:
            import pyarrow as pa
            import pyarrow.ipc as ipc
            import pyarrow.parquet as pq

            rows = []
            with pa.memory_map(str(path), "r") as stream:
                if suffix == ".parquet":
                    batches = pq.ParquetFile(stream).iter_batches(batch_size=max_rows)
                else:
                    try:
                        reader = ipc.open_file(stream)
                        batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
                    except pa.ArrowInvalid:
                        stream.seek(0)
                        batches = ipc.open_stream(stream)
                for batch in batches:
                    if batch.nbytes > max_bytes:
                        _fail(
                            "data.limit", "Decoded batch exceeds the sample byte budget.", str(path)
                        )
                    rows.extend(batch.slice(0, max_rows - len(rows)).to_pylist())
                    if len(rows) == max_rows:
                        break
        else:
            _fail(
                "data.format",
                "Unsupported file format.",
                str(path),
                "Use JSON, JSONL, CSV, TSV, Parquet or Arrow IPC.",
            )
    except (UnicodeError, OSError, csv.Error) as exc:
        _fail("data.read", str(exc), str(path))
    for index, row in enumerate(rows):
        _object(row, f"{path}:{index + 1}")
    return rows


def _content(value: Any, location: str) -> Any:
    if value is None or isinstance(value, str):
        return value
    blocks = _list(value, location)
    for index, block in enumerate(blocks):
        loc = f"{location}[{index}]"
        _object(block, loc)
        _fields(block, {"type", "text"}, {"type", "text"}, loc)
        if block["type"] != "text":
            _fail(
                "data.content_type",
                "This adapter supports text blocks only.",
                loc + ".type",
                "Use a qualified multimodal adapter; do not drop the block.",
            )
        _text(block["text"], loc + ".text")
    return copy.deepcopy(blocks)


def content_text(value: Any) -> str:
    """Text view of an already validated canonical content field."""
    if value is None:
        return ""
    return value if isinstance(value, str) else "".join(b["text"] for b in value)


def _schema(value: Any, location: str) -> None:
    schema = _object(value, location)
    _fields(
        schema,
        {
            "type",
            "description",
            "properties",
            "required",
            "items",
            "enum",
            "additionalProperties",
            "default",
            "title",
            "anyOf",
            "oneOf",
            "nullable",
        },
        set(),
        location,
    )
    if "properties" in schema:
        for name, child in _object(schema["properties"], location + ".properties").items():
            _schema(child, location + ".properties." + name)
    if "items" in schema:
        _schema(schema["items"], location + ".items")
    for key in ("anyOf", "oneOf"):
        if key in schema:
            for index, child in enumerate(_list(schema[key], location + "." + key)):
                _schema(child, f"{location}.{key}[{index}]")
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        _schema(schema["additionalProperties"], location + ".additionalProperties")


def _tools(value: Any, location: str) -> list[dict]:
    if isinstance(value, str):
        value = _json(value, location)
    tools = _list(value, location)
    names = set()
    for index, tool in enumerate(tools):
        loc = f"{location}[{index}]"
        _object(tool, loc)
        _fields(tool, {"type", "function"}, {"type", "function"}, loc)
        if tool["type"] != "function":
            _fail("data.tool_type", "Only function tools are supported.", loc + ".type")
        function = _object(tool["function"], loc + ".function")
        _fields(
            function,
            {"name", "description", "parameters", "strict"},
            {"name", "parameters"},
            loc + ".function",
        )
        name = _text(function["name"], loc + ".function.name", empty=False)
        if "description" in function:
            _text(function["description"], loc + ".function.description")
        if "strict" in function and type(function["strict"]) is not bool:
            _fail("data.type", "strict must be a boolean.", loc + ".function.strict")
        if name in names:
            _fail("data.tool_name", "Duplicate tool name.", loc + ".function.name")
        names.add(name)
        _schema(function["parameters"], loc + ".function.parameters")
    return copy.deepcopy(tools)


def _calls(value: Any, location: str, names: set[str]) -> list[dict]:
    if value is None:
        return []
    calls = _list(value, location)
    result = []
    for index, raw in enumerate(calls):
        loc = f"{location}[{index}]"
        call = _object(raw, loc)
        _fields(call, {"id", "type", "function"}, {"id", "type", "function"}, loc)
        _text(call["id"], loc + ".id", empty=False)
        if call["type"] != "function":
            _fail("data.tool_type", "Only function calls are supported.", loc + ".type")
        function = _object(call["function"], loc + ".function")
        _fields(function, {"name", "arguments"}, {"name", "arguments"}, loc + ".function")
        name = _text(function["name"], loc + ".function.name", empty=False)
        if name not in names:
            _fail("data.tool_name", "Call references an undeclared tool.", loc + ".function.name")
        args = function["arguments"]
        args = _json(args, loc + ".function.arguments") if isinstance(args, str) else args
        _object(args, loc + ".function.arguments")
        result.append(
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": function["name"], "arguments": copy.deepcopy(args)},
            }
        )
    return result


def _dolci(messages: list, location: str) -> tuple[list, Any]:
    """Convert literal-only Python calls; never evaluate source expressions.

    A legacy environment result may be associated only with a single outstanding
    call. Ambiguous parallel result blobs require a source-specific reviewed map.
    """
    result = []
    tools = []
    pending = []
    for index, raw in enumerate(messages):
        loc = f"{location}[{index}]"
        msg = copy.deepcopy(_object(raw, loc))
        _fields(msg, {"role", "content", "functions", "function_calls"}, {"role", "content"}, loc)
        definitions = msg.pop("functions", None)
        if definitions:
            if index != 0:
                _fail(
                    "data.dolci_tools",
                    "Dolci tool definitions must be on the first message.",
                    loc + ".functions",
                )
            tools = _tools(definitions, loc + ".functions")
        calls = msg.pop("function_calls", None)
        if calls is not None:
            _text(calls, loc + ".function_calls")
        if calls and calls.strip() != "null":
            if msg["role"] != "assistant":
                _fail("data.dolci_calls", "Only assistant turns can call tools.", loc)
            try:
                tree = ast.parse(calls)
                converted = []
                for offset, statement in enumerate(tree.body):
                    if not isinstance(statement, ast.Expr) or not isinstance(
                        statement.value, ast.Call
                    ):
                        raise ValueError("Expected a literal keyword-only function call")
                    call = statement.value
                    name = ast.unparse(call.func)
                    if (
                        not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name)
                        or call.args
                        or any(k.arg is None for k in call.keywords)
                    ):
                        raise ValueError("Expected a named function with keyword arguments")
                    args = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
                    if (
                        len(args) != len(call.keywords)
                        or _json(json.dumps(args, allow_nan=False), loc) != args
                    ):
                        raise ValueError("Arguments do not round-trip as JSON")
                    call_id = f"dolci-{index}-{offset}"
                    converted.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": args},
                        }
                    )
                    pending.append(call_id)
                msg["tool_calls"] = converted
            except (SyntaxError, ValueError, TypeError) as exc:
                _fail(
                    "data.dolci_calls",
                    "Unsupported Dolci call: " + str(exc),
                    loc + ".function_calls",
                    "Use literal keyword arguments or a reviewed semantic-repair adapter; this row has not been dropped.",
                )
        if msg["role"] == "environment":
            if len(pending) != 1:
                _fail(
                    "data.tool_association",
                    "Legacy result cannot be associated unambiguously with one call.",
                    loc,
                )
            msg.update(role="tool", tool_call_id=pending.pop())
        result.append(msg)
    return result, tools


def canonicalize(
    rows: list[dict], adapter: str = "openai", *, source_id: str = "local",
    file: str = "<memory>", mapping: dict | None = None,
) -> list[dict]:
    """Materialized compatibility interface; iter_canonicalize preserves stream identity."""
    return list(iter_canonicalize(rows, adapter, source_id=source_id, file=file, mapping=mapping))


def iter_canonicalize(
    rows,
    adapter: str = "openai",
    *,
    source_id: str = "local",
    file: str = "<memory>",
    mapping: dict | None = None,
    seen_ids=None,
    identity_fields=(),
):
    """Apply a named v1 adapter plus explicit column dispositions.

    mapping has rename {source: canonical}, retain {source: metadata_name},
    omit {source: reason}. These operate before adapter validation and are part
    of each row's provenance. No unknown field is silently accepted.
    """
    if not isinstance(adapter, str) or adapter not in {"openai", "sharegpt", "alpaca", "prompt-response", "dolci", "text"}:
        _fail("data.adapter", "Unknown adapter: " + str(adapter), file)
    mapping = copy.deepcopy(mapping or {})
    _fields(_object(mapping, "mapping"), {"rename", "retain", "omit", "dimensions"}, set(), "mapping")
    dispositions = {}
    for kind in ("rename", "retain", "omit"):
        dispositions[kind] = _object(mapping.get(kind, {}), "mapping." + kind)
        for source, target in dispositions[kind].items():
            _text(target, "mapping." + kind + "." + source, empty=False)
    assigned = [key for group in dispositions.values() for key in group]
    if len(set(assigned)) != len(assigned):
        _fail("data.mapping", "A field has multiple dispositions.", "mapping")
    dimensions = validate_dimensions(mapping.get("dimensions", {}), set(dispositions["retain"].values()))
    if (not isinstance(identity_fields, (list, tuple))
            or any(not isinstance(key, str) or not key for key in identity_fields)
            or len(set(identity_fields)) != len(identity_fields)
            or not set(identity_fields) <= set(dispositions["retain"].values())):
        _fail("data.identity", "Identity fields must name distinct explicitly retained metadata fields.", "identity_fields")
    ids = set() if seen_ids is None else seen_ids
    for index, raw in enumerate(rows):
        loc = f"{file}:{index + 1}"
        row = copy.deepcopy(_object(raw, loc))
        metadata = {}
        for source, target in dispositions["rename"].items():
            if source in row:
                if target in row and source != target:
                    _fail(
                        "data.mapping",
                        "Rename would overwrite another source field.",
                        loc + "." + source,
                    )
                row[target] = row.pop(source)
        for source, target in dispositions["retain"].items():
            if source in row:
                if target in metadata:
                    _fail(
                        "data.mapping",
                        "Two retained fields share a metadata name.",
                        loc + "." + source,
                    )
                metadata[target] = row.pop(source)
        for source in dispositions["omit"]:
            row.pop(source, None)
        common = {"id", "language", "requested_language"}
        tool_value = []
        if adapter in {"openai", "dolci"}:
            _fields(row, common | {"messages", "tools"}, {"messages"}, loc)
            messages = row["messages"]
            messages = _json(messages, loc + ".messages") if isinstance(messages, str) else messages
            messages = _list(messages, loc + ".messages")
            tool_value = row["tools"] if row.get("tools") is not None else []
            if adapter == "dolci":
                messages, dolci_tools = _dolci(messages, loc + ".messages")
                if tool_value and dolci_tools and _tools(tool_value, loc + ".tools") != dolci_tools:
                    _fail(
                        "data.dolci_tools",
                        "Conflicting top-level and message tool definitions.",
                        loc,
                    )
                tool_value = dolci_tools or tool_value
        elif adapter == "sharegpt":
            _fields(row, common | {"conversations", "tools"}, {"conversations"}, loc)
            messages = []
            for turn, item in enumerate(_list(row["conversations"], loc + ".conversations")):
                where = f"{loc}.conversations[{turn}]"
                _fields(_object(item, where), {"from", "value"}, {"from", "value"}, where)
                role_map = {"human": "user", "gpt": "assistant", "system": "system"}
                if not isinstance(item["from"], str) or item["from"] not in role_map:
                    _fail("data.role", "Unknown ShareGPT role.", where + ".from")
                messages.append({"role": role_map[item["from"]], "content": item["value"]})
            tool_value = row["tools"] if row.get("tools") is not None else []
        elif adapter == "alpaca":
            _fields(
                row, common | {"instruction", "input", "output"}, {"instruction", "output"}, loc
            )
            prompt = _text(row["instruction"], loc + ".instruction", empty=False)
            context = _text(row.get("input", ""), loc + ".input")
            messages = [
                {"role": "user", "content": prompt + ("\n\n" + context if context else "")},
                {"role": "assistant", "content": row["output"]},
            ]
        elif adapter == "prompt-response":
            _fields(row, common | {"prompt", "response"}, {"prompt", "response"}, loc)
            messages = [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["response"]},
            ]
        else:
            _fields(row, common | {"text"}, {"text"}, loc)
            messages = [{"role": "assistant", "content": row["text"]}]
        tools = _tools(tool_value, loc + ".tools")
        names = {tool["function"]["name"] for tool in tools}
        normalized, pending, seen_calls = [], set(), set()
        for turn, raw_message in enumerate(messages):
            where = f"{loc}.messages[{turn}]"
            msg = _object(raw_message, where)
            _fields(
                msg,
                {"role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name"},
                {"role", "content"},
                where,
            )
            role = msg["role"]
            if not isinstance(role, str) or role not in {"system", "user", "assistant", "tool"}:
                _fail("data.role", "Unknown role.", where + ".role")
            if role != "tool" and pending:
                _fail(
                    "data.tool_association",
                    "A tool call is missing its result before the next conversation turn.",
                    where,
                )
            out = {"role": role, "content": _content(msg["content"], where + ".content")}
            for key in ("reasoning_content", "name"):
                if key in msg and msg[key] is not None:
                    out[key] = _text(msg[key], where + "." + key)
            if "reasoning_content" in out and role != "assistant":
                _fail("data.reasoning", "Reasoning content belongs to assistant turns.", where)
            if "tool_calls" in msg:
                if role != "assistant" and msg["tool_calls"] not in (None, []):
                    _fail("data.tool_association", "Only assistants can call tools.", where)
                out["tool_calls"] = _calls(msg["tool_calls"], where + ".tool_calls", names)
                for call in out["tool_calls"]:
                    if call["id"] in seen_calls:
                        _fail("data.tool_association", "Duplicate tool call ID.", where)
                    pending.add(call["id"])
                    seen_calls.add(call["id"])
            if role == "tool":
                call_id = msg.get("tool_call_id")
                _text(call_id, where + ".tool_call_id", empty=False)
                if call_id not in pending:
                    _fail(
                        "data.tool_association",
                        "Tool result must reference an outstanding call ID.",
                        where + ".tool_call_id",
                    )
                out["tool_call_id"] = call_id
                pending.remove(call_id)
            elif "tool_call_id" in msg:
                _fail("data.tool_association", "Only tool results can reference a call ID.", where)
            if not content_text(out["content"]).strip() and not out.get("tool_calls"):
                _fail("data.empty_content", "Empty content without tool calls.", where + ".content")
            normalized.append(out)
        if not normalized or not any(m["role"] == "assistant" for m in normalized):
            _fail("data.no_target", "Conversation has no assistant target.", loc + ".messages")
        if pending:
            _fail(
                "data.tool_association",
                "Conversation ends with unresolved tool calls.",
                loc + ".messages",
            )
        source_key = row.get("id", str(index))
        if not isinstance(source_key, (str, int)) or isinstance(source_key, bool):
            _fail("data.id", "Source ID must be text or an integer.", loc + ".id")
        namespace = {key: _text(metadata.get(key), loc + ".metadata." + key, empty=False)
                     for key in identity_fields}
        record_id = digest({"source_id": source_id, "source_key": str(source_key),
                            **({"namespace": namespace} if identity_fields else {})})
        if record_id in ids:
            _fail("data.duplicate_id", "Duplicate source record ID.", loc + ".id")
        ids.add(record_id)
        languages = {}
        for source, target in (
            ("language", "declared_language"),
            ("requested_language", "requested_language"),
        ):
            languages[target] = (
                _text(row[source], loc + "." + source, empty=False) if source in row else None
            )
        yield {
                "record_id": record_id,
                "source_id": source_id,
                "source_locator": {"file": file, "row": index + 1, "key": str(source_key)},
                "adapter": adapter + "@1",
                "mapping": mapping,
                "messages": normalized,
                "tools": tools,
                "metadata": metadata,
                **({"identity_namespace": namespace} if identity_fields else {}),
                **({"dimensions": source_dimensions(dimensions, metadata, loc)} if dimensions else {}),
                **languages,
            }


def input_view(record: dict) -> str:
    return digest({"messages": record["messages"], "tools": record["tools"]})


def annotate(
    records: list[dict],
    *,
    build_id: str,
    kind: str,
    recipe_id: str | None = None,
    benchmarks: dict[str, list[str]] | None = None,
) -> dict:
    """Produce complete deterministic observations, not an eligibility decision.

    judge-a/b are expressly simulated. LID reports unknown without a detector;
    declared language is never invented as measured evidence. Decontamination
    is exact normalized matching against the supplied pinned fixture population.
    """
    if kind not in {"judge-a", "judge-b", "dedup", "decontam", "lid"}:
        _fail("annotation.kind", "Unknown annotation kind.", kind)
    if kind == "decontam" and not benchmarks:
        _fail(
            "annotation.coverage",
            "Decontamination requires explicit benchmark versions and texts.",
            kind,
        )
    if kind == "dedup" and recipe_id not in (None, DEDUP_RECIPE):
        _fail(
            "annotation.recipe",
            "Structural exact deduplication requires " + DEDUP_RECIPE + ".",
            "recipe_id",
        )
    observations = []
    for record in records:
        text = "\n".join(content_text(m["content"]) for m in record["messages"])
        normalized = " ".join(text.casefold().split())
        item = {
            "record_id": record["record_id"],
            "segment_id": "conversation",
            "input_view_hash": input_view(record),
            "status": "ok",
        }
        if kind.startswith("judge-"):
            score = int(digest({"view": input_view(record), "judge": kind})[-8:], 16) % 5 + 1
            item.update(
                score=float(score),
                raw_verdict={
                    "score": score,
                    "reason": "Deterministic CPU shim; not a quality judgment.",
                },
            )
        elif kind == "dedup":
            # Exact canonical structures preserve code, argument strings,
            # reasoning, roles, associations and complete tool definitions.
            # Source IDs/locators and metadata do not identify a duplicate.
            item["family_id"] = digest({"recipe": DEDUP_RECIPE, "view": input_view(record)})
        elif kind == "decontam":
            item["matches"] = [
                name
                for name, texts in benchmarks.items()
                if normalized in {" ".join(t.casefold().split()) for t in texts}
            ]
        else:
            item.update(
                status="unknown",
                detected_language=None,
                confidence=None,
                reason="No language detector is configured; declared language is not detection.",
            )
        observations.append(item)
    return {
        "schema_version": 1,
        "build_id": build_id,
        "kind": kind,
        "recipe_id": recipe_id or (DEDUP_RECIPE if kind == "dedup" else kind + "@1"),
        "simulation": kind.startswith("judge-"),
        "cardinality": "1:1",
        "coverage": {
            "record_ids": sorted(r["record_id"] for r in records),
            "benchmarks": {k: digest(v) for k, v in (benchmarks or {}).items()},
            "unsupported": [],
        },
        "rows": observations,
    }


def join_annotations(records: list[dict], sidecar: dict, *, build_id: str) -> dict[str, dict]:
    _fields(
        _object(sidecar, "sidecar"),
        {
            "schema_version",
            "build_id",
            "kind",
            "recipe_id",
            "simulation",
            "cardinality",
            "coverage",
            "rows",
        },
        {
            "schema_version",
            "build_id",
            "kind",
            "recipe_id",
            "simulation",
            "cardinality",
            "coverage",
            "rows",
        },
        "sidecar",
    )
    if (
        sidecar["schema_version"] != 1
        or sidecar["build_id"] != build_id
        or sidecar["cardinality"] != "1:1"
    ):
        _fail(
            "annotation.identity",
            "Sidecar version, build or cardinality does not match.",
            "sidecar",
        )
    expected = {record["record_id"]: record for record in records}
    if len(expected) != len(records):
        _fail("annotation.duplicate", "Duplicate canonical record IDs.", "records")
    coverage = _object(sidecar["coverage"], "sidecar.coverage")
    _fields(
        coverage,
        {"record_ids", "benchmarks", "unsupported"},
        {"record_ids", "benchmarks", "unsupported"},
        "sidecar.coverage",
    )
    if coverage["unsupported"] or sorted(coverage["record_ids"]) != sorted(expected):
        _fail(
            "annotation.coverage",
            "Required annotation coverage is incomplete or repeated.",
            "sidecar.coverage",
        )
    joined = {}
    for index, item in enumerate(_list(sidecar["rows"], "sidecar.rows")):
        loc = f"sidecar.rows[{index}]"
        _fields(
            _object(item, loc),
            {
                "record_id",
                "segment_id",
                "input_view_hash",
                "status",
                "score",
                "raw_verdict",
                "family_id",
                "matches",
                "detected_language",
                "confidence",
                "reason",
            },
            {"record_id", "segment_id", "input_view_hash", "status"},
            loc,
        )
        key = item["record_id"]
        if key not in expected or key in joined or item["segment_id"] != "conversation":
            _fail(
                "annotation.cardinality", "Unexpected, duplicate or wrong-segment annotation.", loc
            )
        if item["input_view_hash"] != input_view(expected[key]):
            _fail("annotation.view", "Annotation used a different canonical input view.", loc)
        if item["status"] not in {"ok", "unknown", "error"}:
            _fail("annotation.status", "Unknown annotation status.", loc + ".status")
        joined[key] = copy.deepcopy(item)
    if set(joined) != set(expected):
        _fail(
            "annotation.coverage",
            "Annotation rows do not cover the input population.",
            "sidecar.rows",
        )
    return joined


def select(records: list[dict], sidecars: list[dict], *, build_id: str, policy: dict) -> dict:
    _fields(
        _object(policy, "policy"),
        {"min_score", "deduplicate", "decontaminate", "require_lid", "languages"},
        set(),
        "policy",
    )
    threshold = policy.get("min_score")
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
    ):
        _fail("selection.policy", "min_score must be a finite number.", "policy.min_score")
    by_kind = {}
    for sidecar in sidecars:
        kind = sidecar["kind"]
        if kind in by_kind:
            _fail("selection.sidecar", "Duplicate annotation kind.", kind)
        by_kind[kind] = join_annotations(records, sidecar, build_id=build_id)
    judges = [k for k in by_kind if k.startswith("judge-")]
    requirements = [
        (threshold is not None, len(judges) == 1, "Exactly one judge"),
        (policy.get("deduplicate"), "dedup" in by_kind, "Dedup scan"),
        (policy.get("decontaminate"), "decontam" in by_kind, "Decontamination scan"),
        (policy.get("require_lid"), "lid" in by_kind, "Language scan"),
    ]
    for required, present, name in requirements:
        if required and not present:
            _fail("selection.coverage", name + " is required by the selection policy.", "policy")
    kept, rejected, families = [], [], set()
    for record in records:
        key, reasons = record["record_id"], []
        for kind, joined in by_kind.items():
            item = joined[key]
            required = (
                (kind.startswith("judge-") and threshold is not None)
                or (kind == "dedup" and policy.get("deduplicate"))
                or (kind == "decontam" and policy.get("decontaminate"))
                or (kind == "lid" and policy.get("require_lid"))
            )
            if not required:
                continue
            if item["status"] != "ok":
                _fail(
                    "selection.unknown",
                    "Required observation is "
                    + item["status"]
                    + "; it cannot establish eligibility.",
                    key + "." + kind,
                )
            if kind.startswith("judge-"):
                score = item.get("score")
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (float, int))
                    or not math.isfinite(score)
                ):
                    _fail("selection.score", "Judge score must be a finite number.", key)
                if score < threshold:
                    reasons.append("judge_below_threshold")
            elif kind == "dedup":
                if not isinstance(item.get("family_id"), str):
                    _fail("selection.observation", "Missing duplicate family.", key)
                if item["family_id"] in families:
                    reasons.append("duplicate")
            elif kind == "decontam":
                if not isinstance(item.get("matches"), list):
                    _fail("selection.observation", "Missing benchmark matches.", key)
                if item["matches"]:
                    reasons.append("benchmark_overlap")
            else:
                language = item.get("detected_language")
                if not isinstance(language, str):
                    _fail("selection.observation", "Missing detected language.", key)
                if policy.get("languages") and language not in policy["languages"]:
                    reasons.append("outside_detected_language_cohort")
        if reasons:
            rejected.append({"record_id": key, "reasons": reasons})
        else:
            kept.append(copy.deepcopy(record))
            if policy.get("deduplicate"):
                families.add(by_kind["dedup"][key]["family_id"])
    return {
        "records": kept,
        "report": {
            "input_count": len(records),
            "selected_count": len(kept),
            "rejected_count": len(rejected),
            "rejected": rejected,
            "simulation": any(s["simulation"] for s in sidecars),
            "policy": copy.deepcopy(policy),
        },
    }


def clean(records: list[dict], policy: dict) -> dict:
    """Apply declared, deterministic Prelude cleaning checks with row accounting.

    Repetition and optional script checks examine reasoning only, preserving
    answers that intentionally repeat text. Whole-answer script policies must
    be declared separately. These checks are observations of known defects,
    not a substitute for language detection or a calibrated quality judge.
    """
    allowed = {
        "reject_languages",
        "reject_unused_tokens",
        "reject_synthetic_markers",
        "reasoning_max_chars",
        "reasoning_repeat_ngram",
        "reasoning_repeat_count",
        "reasoning_forbidden_pattern",
        "answer_forbidden_pattern",
        "validate_reasoning",
        "reject_components",
        "reject_tasks",
        "assistant_max_chars",
    }
    _fields(_object(policy, "cleaning_policy"), allowed, set(), "cleaning_policy")
    for key in ("reasoning_max_chars", "reasoning_repeat_ngram", "reasoning_repeat_count", "assistant_max_chars"):
        if key in policy and (type(policy[key]) is not int or policy[key] <= 0):
            _fail("cleaning.policy", "Expected a positive integer.", "cleaning_policy." + key)
    for key in ("reject_languages", "reject_components", "reject_tasks"):
        if key in policy and (not isinstance(policy[key], list) or any(not isinstance(value, str) or not value.strip() for value in policy[key])):
            _fail("cleaning.policy", "Expected a list of nonempty text values.", "cleaning_policy." + key)
    patterns = {}
    for key in ("reasoning_forbidden_pattern", "answer_forbidden_pattern"):
        if key in policy:
            try:
                patterns[key] = re.compile(_text(policy[key], "cleaning_policy." + key))
            except re.error as exc:
                _fail("cleaning.policy", "Invalid pattern: " + str(exc), "cleaning_policy." + key)
    kept, rejected = [], []
    for record in records:
        reasons = set()
        if record["declared_language"] in policy.get("reject_languages", []):
            reasons.add("declared_language_excluded")
        for key, name in (("reject_components", "component"), ("reject_tasks", "task")):
            if policy.get(key):
                value = dimension(record, name)
                if value is None:
                    _fail("cleaning.dimension", "This cleaning rule requires an explicit source dimension.", record["record_id"] + "." + name,
                          "Declare mapping.dimensions before filtering; missing metadata cannot silently pass.")
                if value in policy[key]:
                    reasons.add(name + "_excluded")
        for message in record["messages"]:
            text = content_text(message["content"])
            if policy.get("reject_unused_tokens") and re.search(r"<unused\d+>", text):
                reasons.add("unused_model_token")
            if policy.get("reject_synthetic_markers") and "SYNTHETIC-2" in text:
                reasons.add("synthetic_marker")
            if message["role"] != "assistant":
                continue
            if "assistant_max_chars" in policy and len(text) + len(message.get("reasoning_content", "")) > policy["assistant_max_chars"]:
                reasons.add("assistant_length")
            blocks = re.findall(r"<think>(.*?)</think>", text, flags=re.S)
            if policy.get("validate_reasoning", True) and (
                text.count("<think>") != len(blocks) or text.count("</think>") != len(blocks)
            ):
                reasons.add("malformed_reasoning")
            if message.get("reasoning_content"):
                blocks.append(message["reasoning_content"])
            reasoning = "\n".join(blocks)
            answer = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
            if "reasoning_max_chars" in policy and len(reasoning) > policy["reasoning_max_chars"]:
                reasons.add("reasoning_length")
            for key, value in (
                ("reasoning_forbidden_pattern", reasoning),
                ("answer_forbidden_pattern", answer),
            ):
                if key in patterns and patterns[key].search(value):
                    reasons.add(key)
            if "reasoning_repeat_ngram" in policy:
                words = reasoning.split()
                width = policy["reasoning_repeat_ngram"]
                counts = {}
                for offset in range(len(words) - width + 1):
                    gram = tuple(words[offset : offset + width])
                    counts[gram] = counts.get(gram, 0) + 1
                if max(counts.values(), default=0) >= policy.get("reasoning_repeat_count", 3):
                    reasons.add("reasoning_repetition")
        if reasons:
            rejected.append(
                {
                    "record_id": record["record_id"],
                    "reasons": sorted(reasons),
                    "record": copy.deepcopy(record),
                }
            )
        else:
            kept.append(copy.deepcopy(record))
    return {
        "records": kept,
        "rejected": rejected,
        "report": {
            "recipe": "prelude-cleaning@1",
            "policy": copy.deepcopy(policy),
            "input_count": len(records),
            "selected_count": len(kept),
            "rejected_count": len(rejected),
        },
    }
