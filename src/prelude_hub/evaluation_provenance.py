"""Bounded evaluation populations and ordered few-shot provenance, without fetching data."""
from __future__ import annotations

from copy import deepcopy
import re

from .errors import HubError
from .identity import digest


SOURCE_FIELDS = {"id", "repository", "revision", "configuration", "split", "content_digest", "simulation"}
COLUMNS = {
    "evaluation_sources": ("evaluation_id", "source_id", "repository_digest", "revision", "configuration_digest", "split_digest", "content_digest", "simulation"),
    "evaluation_population": ("evaluation_id", "item_digest", "source_id", "row_digest", "prompt_hash", "expected_hash", "fewshot_count"),
    "evaluation_fewshot": ("evaluation_id", "item_digest", "position", "source_id", "row_digest", "prompt_hash", "expected_hash"),
}


def _need(condition, message):
    if not condition:
        raise HubError("eval_population_provenance", message, "protocol.population_provenance")


def _fields(value, names):
    _need(isinstance(value, dict) and set(value) == names, "Population provenance has missing or unknown fields.")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _pin(value):
    return isinstance(value, str) and re.fullmatch(r"(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})", value) is not None


def validate_population(value, protocol):
    """Validate retained bytes and claims; this does not authenticate an upstream repository."""
    _fields(value, {"schema_version", "sources", "items"})
    _need(type(value["schema_version"]) is int and value["schema_version"] == 1,
          "Unsupported population provenance version.")
    _need(isinstance(value["sources"], list) and bool(value["sources"]), "Retain explicit source pins.")
    sources = {}
    for source in value["sources"]:
        _fields(source, SOURCE_FIELDS)
        _need(all(_text(source[key]) for key in ("id", "repository", "configuration", "split"))
              and source["id"] not in sources and _pin(source["revision"])
              and isinstance(source["content_digest"], str)
              and re.fullmatch(r"sha256:[0-9a-f]{64}", source["content_digest"]) is not None
              and type(source["simulation"]) is bool,
              "Sources need distinct IDs, immutable revisions, bounded content digests and explicit simulation.")
        sources[source["id"]] = source
    _need(isinstance(value["items"], list), "Bind every evaluated item and its ordered few-shot examples.")
    expected = {item["id"]: item for item in protocol["items"]}
    seen, retained = set(), {name: {} for name in sources}

    def retain(source, row, prompt, answer):
        _need(isinstance(source, str) and source in sources and _text(row)
              and _text(prompt) and _text(answer), "A retained source row requires source ID, row ID, prompt and reference text.")
        record = {"row_id": row, "prompt": prompt, "expected": answer}
        _need(row not in retained[source] or retained[source][row] == record,
              "One source row cannot claim different retained content.")
        retained[source][row] = record

    for item in value["items"]:
        _fields(item, {"item_id", "source", "row_id", "prompt_hash", "expected_hash", "fewshot"})
        name = item["item_id"]
        _need(isinstance(name, str) and name in expected and name not in seen,
              "Population bindings must cover each exact evaluated item once.")
        original = expected[name]
        _need(item["prompt_hash"] == digest(original["prompt"])
              and item["expected_hash"] == digest(original["expected"]), "Item hashes differ from the retained protocol text.")
        retain(item["source"], item["row_id"], original["prompt"], original["expected"])
        _need(isinstance(item["fewshot"], list) and len(item["fewshot"]) == protocol["fewshot"],
              "Each item needs exactly the declared number of ordered few-shot examples.")
        shots = set()
        for shot in item["fewshot"]:
            _fields(shot, {"source", "row_id", "prompt", "expected"})
            retain(shot["source"], shot["row_id"], shot["prompt"], shot["expected"])
            key = (shot["source"], shot["row_id"])
            _need(key not in shots and key != (item["source"], item["row_id"])
                  and (shot["prompt"], shot["expected"]) != (original["prompt"], original["expected"]),
                  "Few-shot examples cannot repeat a source row or include the evaluated target's prompt and reference answer.")
            shots.add(key)
        seen.add(name)
    _need(seen == set(expected), "Population provenance omits an evaluated item.")
    for source, rows in retained.items():
        _need(bool(rows) and sources[source]["content_digest"] == digest([rows[key] for key in sorted(rows)]),
              "Source content digest must match its exact bounded retained rows; unused sources are not evidence.")
    return value


def fixture_population(protocol):
    """Explicit synthetic producer for the optional report-capable reference suite."""
    records, items = {}, []
    for item in protocol["items"]:
        row = {"row_id": item["id"], "prompt": item["prompt"], "expected": item["expected"]}
        records[row["row_id"]] = row
        shots = []
        for index in range(protocol["fewshot"]):
            row_id = "fewshot:" + digest([item["id"], index])
            shot = {"row_id": row_id, "prompt": f"Synthetic demonstration {index + 1} for {item['id']}.", "expected": "Reference demonstration answer."}
            records[row_id] = shot
            shots.append({"source": "synthetic", **shot})
        items.append({"item_id": item["id"], "source": "synthetic", "row_id": item["id"],
                      "prompt_hash": digest(item["prompt"]), "expected_hash": digest(item["expected"]), "fewshot": shots})
    content = digest([records[key] for key in sorted(records)])
    return {"schema_version": 1, "sources": [{"id": "synthetic", "repository": "reference/synthetic-evaluation",
        "revision": content, "configuration": "bounded-reference", "split": "fixture", "content_digest": content,
        "simulation": True}], "items": items}


def reference_protocol(overrides=None):
    from .evaluation import make_protocol, validate_protocol
    controls = deepcopy(overrides or {})
    _need("population_provenance" not in controls and "schema_version" not in controls,
          "The synthetic report preset owns its provenance; author a complete protocol for external source pins.")
    protocol = make_protocol({"context_tokens": 4096, "max_input_tokens": 3072,
                              "max_output_tokens": 1024, **controls})
    protocol.update(schema_version=2, population_provenance=fixture_population(protocol))
    validate_protocol(protocol)
    return protocol


def rendered_input(item, protocol):
    """The reference producer's explicit demonstration order, retained in runtime input hashes."""
    if protocol["schema_version"] == 1:
        return item["prompt"]
    provenance = next(row for row in protocol["population_provenance"]["items"] if row["item_id"] == item["id"])
    parts = [f"User: {shot['prompt']}\nAssistant: {shot['expected']}" for shot in provenance["fewshot"]]
    return "\n\n".join([*parts, item["prompt"]])


def append_population(evaluation_id, bundle, tables):
    protocol = bundle["effective"]["protocol"]
    value = protocol.get("population_provenance")
    if value is None:
        tables["availability"].append({"subject": evaluation_id, "requirement_id": "R14", "measure": "population_provenance",
            "status": "unavailable", "reason": "This protocol retains no upstream source pins or ordered few-shot population capture."})
        return
    validate_population(value, protocol)
    for source in value["sources"]:
        tables["evaluation_sources"].append({"evaluation_id": evaluation_id, "source_id": digest(source["id"]),
            "repository_digest": digest(source["repository"]), "revision": source["revision"],
            "configuration_digest": digest(source["configuration"]), "split_digest": digest(source["split"]),
            "content_digest": source["content_digest"], "simulation": source["simulation"]})
    for item in value["items"]:
        tables["evaluation_population"].append({"evaluation_id": evaluation_id, "item_digest": digest(item["item_id"]),
            "source_id": digest(item["source"]), "row_digest": digest(item["row_id"]),
            "prompt_hash": item["prompt_hash"], "expected_hash": item["expected_hash"], "fewshot_count": len(item["fewshot"])})
        for index, shot in enumerate(item["fewshot"]):
            tables["evaluation_fewshot"].append({"evaluation_id": evaluation_id, "item_digest": digest(item["item_id"]),
                "position": index, "source_id": digest(shot["source"]), "row_digest": digest(shot["row_id"]),
                "prompt_hash": digest(shot["prompt"]), "expected_hash": digest(shot["expected"])})
