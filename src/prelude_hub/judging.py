"""Versioned data judges with retained raw observations and independent parsing.

The CPU producer is explicitly simulated. Cache identity includes the exact
canonical message/tool view, model, prompt, rubric and response contract.
Thresholds and parsers are downstream choices and never invoke the producer.
"""
from __future__ import annotations

from copy import deepcopy
import fcntl
import json
import math
import os
import re

from .config import fields
from .data import _json, input_view, join_annotations
from .errors import HubError
from .identity import canonical_json, digest


PARSERS = {"json-score@1", "fenced-json-score@1"}
BUILTINS = {name: {
    "schema_version": 1, "id": name + "@1", "adapter": "deterministic-shim@1",
    "model": "reference-shim@1", "rubric": "Deterministic fixture score from 1 to 5; no quality claim.",
    "prompt": "Score this canonical conversation with the " + name + " fixture recipe.",
    "response_format": "json", "parser": "json-score@1",
} for name in ("judge-a", "judge-b")}


def judge_descriptor(judge: str | dict) -> dict:
    if isinstance(judge, str):
        if judge not in BUILTINS:
            raise HubError("JUDGE_RECIPE", "Choose judge-a, judge-b, or an authored versioned judge mapping.", judge)
        return deepcopy(BUILTINS[judge])
    required = {"schema_version", "id", "adapter", "model", "rubric", "prompt"}
    fields(judge, required | {"parser", "response_format"}, required, "judge")
    result = {"parser": "json-score@1", "response_format": "json", **deepcopy(judge)}
    if type(result["schema_version"]) is not int or result["schema_version"] != 1:
        raise HubError("JUDGE_RECIPE", "Only judge schema_version: 1 is supported.", "judge.schema_version")
    for key in ("id", "model", "rubric", "prompt"):
        if not isinstance(result[key], str) or not result[key].strip():
            raise HubError("JUDGE_RECIPE", "A nonempty string is required.", "judge." + key)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+@[1-9][0-9]*", result["id"]):
        raise HubError("JUDGE_RECIPE", "Judge identity must be versioned, for example curation@2.", "judge.id")
    if result["adapter"] != "deterministic-shim@1" or result["response_format"] not in ("json", "fenced_json"):
        raise HubError("JUDGE_RECIPE", "Use deterministic-shim@1 with json or fenced_json responses.", "judge.adapter")
    if not isinstance(result["parser"], str) or result["parser"] not in PARSERS:
        raise HubError("JUDGE_PARSER", "Use json-score@1 or fenced-json-score@1.", "judge.parser")
    return result


def _inference(descriptor: dict) -> dict:
    return {key: value for key, value in descriptor.items() if key != "parser"}


def _request(record: dict, descriptor: dict) -> dict:
    return {"schema_version": 1, "input_view_hash": input_view(record), "judge": _inference(descriptor)}


def shim_producer(record: dict, descriptor: dict) -> str:
    legacy = next((name for name, value in BUILTINS.items() if _inference(value) == _inference(descriptor)), None)
    key = {"view": input_view(record), "judge": legacy} if legacy else _request(record, descriptor)
    score = int(digest(key)[-8:], 16) % 5 + 1
    raw = json.dumps({"score": score, "reason": "Deterministic CPU shim; not a quality judgment."}, sort_keys=True)
    return "```json\n" + raw + "\n```" if descriptor["response_format"] == "fenced_json" else raw


def parse_verdict(raw: str, parser: str) -> dict:
    if not isinstance(parser, str) or parser not in PARSERS:
        raise HubError("JUDGE_PARSER", "Unknown versioned verdict parser.", parser)
    text = raw
    if parser == "fenced-json-score@1":
        match = re.fullmatch(r"\s*```json\s*\n(.*?)\n```\s*", raw, re.S)
        if match:
            text = match[1]
    try:
        value = _json(text, "judge.raw_verdict")
        if (not isinstance(value, dict) or set(value) - {"score", "reason"}
                or type(value.get("score")) not in (int, float) or not math.isfinite(value["score"])
                or not 1 <= value["score"] <= 5 or not isinstance(value.get("reason", ""), str)):
            raise ValueError("Expected a finite score from 1 to 5 and optional text reason.")
    except (HubError, ValueError):
        return {"status": "error", "reason": "verdict_parse_failed"}
    return {"status": "ok", "score": float(value["score"])}


def _verified_raw(store, observation_id: str, request: dict) -> dict:
    manifest = store.get(observation_id)
    payload = manifest["payload"]
    if (manifest["kind"] != "judge_observation" or payload.get("request") != request
            or payload.get("request_id") != digest(request)
            or not isinstance(payload.get("raw_verdict"), str)
            or payload.get("invocation") != {"producer": "deterministic-shim@1", "calls": 1}
            or payload.get("simulation") is not True):
        raise HubError("JUDGE_OBSERVATION", "Retained judge observation does not match its invocation contract.", observation_id)
    return payload


def _annotation(store, records: list[dict], build_id: str, descriptor: dict, references: list[str], *, parent: str | None = None) -> dict:
    rows = []
    for record, reference in zip(records, references, strict=True):
        observation = _verified_raw(store, reference, _request(record, descriptor))
        raw = observation["raw_verdict"]
        rows.append({"record_id": record["record_id"], "segment_id": "conversation", "input_view_hash": input_view(record),
                     "raw_verdict": raw, **parse_verdict(raw, descriptor["parser"])})
    kind = descriptor["id"].split("@")[0] if descriptor["id"] in {"judge-a@1", "judge-b@1"} else "judge-authored"
    sidecar = {"schema_version": 1, "build_id": build_id, "kind": kind, "recipe_id": digest(descriptor),
               "simulation": True, "cardinality": "1:1", "coverage": {
                   "record_ids": sorted(record["record_id"] for record in records), "benchmarks": {}, "unsupported": []}, "rows": rows}
    join_annotations(records, sidecar, build_id=build_id)
    payload = {"inputs": list(dict.fromkeys([build_id, *references, *([parent] if parent else [])])),
               "sidecar": sidecar, "judge": descriptor, "judge_identity": digest(_inference(descriptor)),
               "observations": references, "simulation": True}
    if parent:
        payload["parent_annotation"] = parent
    return {"annotation": store.put("annotation", payload), "sidecar": sidecar}


def judge_annotations(store, records: list[dict], *, build_id: str, judge: str | dict, producer=None) -> dict:
    descriptor = judge_descriptor(judge)
    population = store.get(build_id)
    if population["kind"] != "canonical" or population["payload"].get("records") != records:
        raise HubError("JUDGE_POPULATION", "Judge inputs must exactly match the pinned canonical population.", build_id)
    producer = producer or shim_producer
    references, calls = [], 0
    directory = store.root / "judge-requests"
    directory.mkdir(exist_ok=True)
    cached = {}
    for item in store.list("judge_observation"):
        cached.setdefault(item["payload"].get("request_id"), []).append(item["id"])
    for record in records:
        request = _request(record, descriptor)
        request_id = digest(request)
        # Per-request coordination prevents simultaneous users paying twice.
        # Other input views remain independent; no global experiment lock.
        lock_path = directory / (request_id[7:] + ".lock")
        try:
            stream = os.fdopen(os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600), "a+b")
            existing_lock = False
        except FileExistsError:
            stream = lock_path.open("a+b")
            existing_lock = True
        with stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            matches = list(cached.get(request_id, []))
            pointer = directory / (request_id[7:] + ".json")
            if pointer.exists():
                value = _json(pointer.read_bytes(), "judge.cache")
                if not isinstance(value, dict) or set(value) != {"observation"} or not isinstance(value["observation"], str):
                    raise HubError("JUDGE_OBSERVATION", "Judge cache index is malformed; rebuild this index from retained observations.", request_id)
                if value["observation"] not in matches:
                    matches.append(value["observation"])
            elif existing_lock and not matches:
                # Recover a writer interrupted between artifact publication and
                # cache-index publication. Ordinary lookups scan the store once.
                matches = [item["id"] for item in store.list("judge_observation") if item["payload"].get("request_id") == request_id]
            if len(matches) > 1:
                raise HubError("JUDGE_OBSERVATION", "Multiple retained observations claim one deterministic request.", request_id)
            if matches:
                reference = matches[0]
                _verified_raw(store, reference, request)
            else:
                raw = producer(deepcopy(record), deepcopy(descriptor))
                if not isinstance(raw, str):
                    raise HubError("JUDGE_PRODUCER", "The judge producer must return raw text.", descriptor["id"])
                reference = store.put("judge_observation", {"request_id": request_id, "request": request, "raw_verdict": raw,
                                      "invocation": {"producer": "deterministic-shim@1", "calls": 1}, "simulation": True})
                calls += 1
            cached[request_id] = [reference]
            pointer.write_bytes(canonical_json({"observation": reference}))
            references.append(reference)
    return {**_annotation(store, records, build_id, descriptor, references), "calls": calls, "reused": len(records) - calls}


def repair_judgment(store, annotation_id: str, parser: str) -> dict:
    manifest = store.get(annotation_id)
    payload = manifest["payload"]
    if manifest["kind"] != "annotation" or "judge" not in payload:
        raise HubError("JUDGE_REPAIR", "Repair requires an annotation with retained versioned judge observations.", annotation_id)
    descriptor = judge_descriptor({**payload["judge"], "parser": parser})
    build_id = payload["sidecar"]["build_id"]
    records = store.get(build_id)["payload"]["records"]
    return {**_annotation(store, records, build_id, descriptor, payload["observations"], parent=annotation_id),
            "calls": 0, "reused": len(records)}
