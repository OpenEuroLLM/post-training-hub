"""Bounded upstream data accounting and replacement edges with executable shims."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import tempfile

from .config import fields
from .data import _json, input_view
from .errors import HubError
from .execution import JobSpec, LocalBackend
from .identity import canonical_json, digest
from .preparation import prepare


PRODUCER = {"id": "fixture-generation@1", "model": "reference-generator@1", "weights": "sha256:" + "0" * 64,
            "prompt_template": "Replay each retained canonical prompt with its fixture response.", "response_format": "canonical-assistant-json@1"}
GENERATION_SCHEMA = {
    "schema_version": 1, "canonical": "sha256:<canonical-artifact-id>",
    "producer": {**PRODUCER, "weights": "sha256:<model-or-checkpoint-artifact-id>"},
    "candidates": [
        {"id": "candidate-1", "record_id": "sha256:<canonical-row-id>",
         "prompt_messages": [{"role": "user", "content": "<copy the exact retained prompt messages>"}],
         "tools": [], "raw_response": '{"role":"assistant","content":"<copy the exact retained assistant message as JSON>"}',
         "status": "generated"},
        {"id": "failed-attempt-1", "record_id": None,
         "prompt_messages": [{"role": "user", "content": "<retained prompt for the failed attempt>"}],
         "tools": [], "raw_response": None, "status": "failed"},
    ],
    "scans": [{"id": "quality-screen@1", "passed": ["candidate-1"], "rejected": [], "unknown": []}],
    "eligible": ["candidate-1"], "delivered": ["candidate-1"],
}
REPLACEMENT_SCHEMA = {"schema_version": 1, "before": "sha256:" + "1" * 64, "after": "sha256:" + "2" * 64,
    "recipe": "replacement@1", "preparation": {}, "edges": [{"operation": "replace", "before": ["sha256:<old-row>"], "after": ["sha256:<new-row>"]}]}


def _need(ok, message, location="data_capture"):
    if not ok:
        raise HubError("DATA_CAPTURE", message, location)


def _version(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]+@[1-9][0-9]*", value)


def _ids(value, *, repeated=False):
    _need(isinstance(value, list) and all(isinstance(item, str) and bool(item) for item in value), "Population IDs must be a list of nonempty strings.")
    _need(repeated or len(set(value)) == len(value), "Population IDs must be unique; delivery occurrences alone may repeat.")
    return set(value)


def _population(hub, canonical, *, rejected=False):
    canonical = hub.resolve(canonical, "canonical")
    payload = hub.store.get(canonical)["payload"]
    rows = payload["records"] + ([item["record"] for item in payload["rejected"]] if rejected else [])
    return canonical, {row["record_id"]: row for row in rows}


def _generation_payload(hub, canonical, spec):
    keys = {"schema_version", "producer", "candidates", "scans", "eligible", "delivered"}
    fields(spec, keys, keys, "generation")
    _need(type(spec["schema_version"]) is int and spec["schema_version"] == 1, "Only generation schema_version 1 is supported.")
    canonical, original = _population(hub, canonical, rejected=True)
    cleaned = set(_population(hub, canonical)[1])
    producer = spec["producer"]
    fields(producer, set(PRODUCER), set(PRODUCER), "generation.producer")
    _need(_version(producer["id"]) and _version(producer["model"]) and isinstance(producer["prompt_template"], str) and bool(producer["prompt_template"].strip())
          and producer["response_format"] == "canonical-assistant-json@1", "Producer/model versions, full prompt template and response contract are required.")
    _need(isinstance(producer["weights"], str) and bool(re.fullmatch(r"sha256:[0-9a-f]{64}", producer["weights"])), "Weights must pin a complete model/checkpoint artifact ID.")
    weights = hub.store.get(producer["weights"])
    _need(weights["kind"] in {"model", "checkpoint"}, "Weights must reference a model or checkpoint artifact.")
    _need(isinstance(spec["candidates"], list), "Candidates must retain the complete bounded attempt population.")
    candidates, records, generated = {}, set(), set()
    for candidate in spec["candidates"]:
        fields(candidate, {"id", "record_id", "prompt_messages", "tools", "raw_response", "status"},
               {"id", "record_id", "prompt_messages", "tools", "raw_response", "status"}, "generation.candidate")
        _need(isinstance(candidate["id"], str) and bool(candidate["id"]) and candidate["id"] not in candidates, "Candidate IDs must be nonempty and unique.")
        _need(isinstance(candidate["prompt_messages"], list) and isinstance(candidate["tools"], list)
              and candidate["status"] in ("generated", "failed"), "Candidate prompts/tools and generated/failed status are required.")
        if candidate["status"] == "generated":
            row_id = candidate["record_id"]
            _need(isinstance(row_id, str) and row_id in original and row_id not in records and isinstance(candidate["raw_response"], str), "Generated candidates must bind distinct retained source rows and raw responses.")
            row = original[row_id]
            _need(row["messages"][-1]["role"] == "assistant" and candidate["prompt_messages"] == row["messages"][:-1]
                  and candidate["tools"] == row["tools"] and _json(candidate["raw_response"], "generation.raw_response") == row["messages"][-1],
                  "Prompt, tools or raw response differ from the pinned source row.")
            records.add(row_id)
            generated.add(candidate["id"])
        else:
            _need(candidate["record_id"] is None and candidate["raw_response"] is None, "A failed generation cannot claim a retained generated row or response.")
        candidates[candidate["id"]] = candidate
    _need(records == set(original), "Generated candidates must cover every retained original source row exactly once.")
    _need(isinstance(spec["scans"], list), "Scans must be a list of explicit result partitions.")
    scanned, passed, scan_ids, scan_counts = set(), set(generated), set(), []
    for scan in spec["scans"]:
        fields(scan, {"id", "passed", "rejected", "unknown"}, {"id", "passed", "rejected", "unknown"}, "generation.scan")
        _need(_version(scan["id"]) and scan["id"] not in scan_ids, "Scan recipes must have distinct versioned IDs.")
        groups = [_ids(scan[key]) for key in ("passed", "rejected", "unknown")]
        population = set.union(*groups)
        _need(sum(map(len, groups)) == len(population) and population <= generated, "Scan partitions must be disjoint subsets of generated candidates.")
        scanned |= population
        passed &= groups[0]
        scan_ids.add(scan["id"])
        scan_counts.append({"id": scan["id"], "input_candidates": len(population), **{key: len(group) for key, group in zip(("passed", "rejected", "unknown"), groups)}})
    eligible = _ids(spec["eligible"])
    _need(eligible <= passed and (not eligible or bool(spec["scans"]))
          and all(candidates[item]["record_id"] in cleaned for item in eligible), "Eligibility requires cleaned rows and a passing observation from every declared scan.")
    delivered = _ids(spec["delivered"], repeated=True)
    _need(delivered <= eligible, "Delivered candidates must be eligible; delivery repetitions are occurrences, not new rows.")
    return {"schema_version": 1, "inputs": [canonical, producer["weights"]], "canonical": canonical, "authored_config": deepcopy(spec),
            "scope": "retained_bounded_candidates", "denominator": "candidate_attempts", "population_digest": digest(spec["candidates"]),
            "counts": {"input_candidates": len(candidates), "generated": len(generated), "failed": len(candidates) - len(generated),
                       "scanned_unique": len(scanned), "eligible_unique": len(eligible), "delivered_occurrences": len(spec["delivered"]), "delivered_unique": len(delivered)},
            "scan_counts": scan_counts, "simulation": True,
            "qualification": "Retained bounded producer facts; not authenticated generation, corpus totals or training commitment."}


def capture_generation(hub, canonical, spec):
    return hub.store.put("data_generation", _generation_payload(hub, canonical, spec))


def _replacement_payload(hub, before, after, edges, preparation, recipe):
    _need(_version(recipe) and isinstance(edges, list), "Replacement edges require a versioned recipe and an explicit edge list.")
    before, old = _population(hub, before)
    after, new = _population(hub, after)
    prepared = {name: prepare(list(rows.values()), preparation) for name, rows in (("before", old), ("after", new))}
    capacities = {}
    for name, bundle in prepared.items():
        grouped = {}
        for row in bundle["examples"]:
            counts = grouped.setdefault(row["source_record_id"], {"input_tokens": 0, "supervised_tokens": 0})
            for unit in counts:
                counts[unit] += row[unit]
        capacities[name] = grouped
    seen_old, seen_new, captured = set(), set(), []
    for edge in edges:
        fields(edge, {"operation", "before", "after"}, {"operation", "before", "after"}, "replacement.edge")
        left, right = _ids(edge["before"]), _ids(edge["after"])
        operation = edge["operation"]
        _need(left <= old.keys() and right <= new.keys() and not left & seen_old and not right & seen_new, "Replacement endpoints must be unique members of their exact canonical populations.")
        _need((operation in ("replace", "retain") and bool(left) and bool(right)) or (operation == "add" and not left and bool(right))
              or (operation == "remove" and bool(left) and not right), "Use replace/retain with both endpoints, add with new rows, or remove with old rows.")
        if operation == "retain":
            _need(left == right and all(input_view(old[item]) == input_view(new[item]) for item in left), "Retained edges require identical source IDs and canonical message/tool views.")
        counts = {name + "_" + unit: sum(capacities[name][item][unit] for item in members) for name, members in (("before", left), ("after", right)) for unit in ("input_tokens", "supervised_tokens")}
        counts.update({direction + "_" + unit: counts[side + "_" + unit] if operation != "retain" else 0
                       for direction, side in (("gross_removed", "before"), ("gross_added", "after")) for unit in ("input_tokens", "supervised_tokens")})
        captured.append({**deepcopy(edge), **counts})
        seen_old |= left
        seen_new |= right
    _need(seen_old == set(old) and seen_new == set(new), "Replacement edges must account for every old and new cleaned row exactly once.")
    return {"schema_version": 1, "inputs": list(dict.fromkeys([before, after])), "before": before, "after": after,
            "recipe": recipe, "preparation": prepared["before"]["receipt"]["policy"], "receipts": {name: bundle["receipt"] for name, bundle in prepared.items()},
            "edges": captured, "scope": "retained_bounded_cleaned_rows", "simulation": True,
            "qualification": "Actual reference CPU preparation capacities and explicit replacement edges; not full-corpus totals or training exposure."}


def capture_replacement(hub, before, after, edges, preparation=None, recipe="replacement@1"):
    return hub.store.put("data_transformation", _replacement_payload(hub, before, after, edges, preparation, recipe))


def _generation_result(spec):
    return {"schema_version": 1, "kind": "generation_result", "request_digest": digest(spec), "candidates": deepcopy(spec["candidates"]), "simulation": True}


def run_generation_shim(hub, canonical, spec):
    payload = _generation_payload(hub, canonical, spec)
    work = hub.store.root / "work"
    work.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="generation-", dir=work))
    (directory / "request.json").write_bytes(canonical_json(spec))
    job = JobSpec((sys.executable, "-m", "prelude_hub.data_capture", "--request", "request.json", "--output", "result.json"), directory,
                  env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])}, input_ids=tuple(payload["inputs"]), expected_outputs=("result.json",))
    execution = LocalBackend().run(job)
    _need(execution["state"] == "completed", "Fixture generation failed; inspect the retained CPU job before retrying.")
    raw = (directory / "result.json").read_bytes()
    _need(_json(raw, "generation.result") == _generation_result(spec), "Generator output does not match its versioned bounded request.")
    payload["execution"] = execution
    return hub.store.put("data_generation", payload, files={"request.json": canonical_json(spec), "result.json": raw})


def verify_data_capture(hub, artifact_id):
    manifest = hub.store.get(artifact_id)
    payload = manifest["payload"]
    if manifest["kind"] == "data_generation":
        expected = _generation_payload(hub, payload["canonical"], payload["authored_config"])
        if "execution" in payload:
            execution = payload["execution"]
            _need(execution.get("state") == "completed" and execution.get("simulation") is True and execution.get("input_ids") == expected["inputs"], "Generation execution receipt is inconsistent with its captured inputs.")
            _need(hub.store.read_file(artifact_id, "request.json") == canonical_json(payload["authored_config"])
                  and _json(hub.store.read_file(artifact_id, "result.json"), "generation.result") == _generation_result(payload["authored_config"]), "Retained generation request/result bytes do not match the capture.")
            expected["execution"] = execution
    elif manifest["kind"] == "data_transformation":
        edges = [{key: edge[key] for key in ("operation", "before", "after")} for edge in payload["edges"]]
        expected = _replacement_payload(hub, payload["before"], payload["after"], edges, payload["preparation"], payload["recipe"])
    else:
        raise HubError("DATA_CAPTURE_KIND", "Expected data_generation or data_transformation.", artifact_id)
    _need(payload == expected, "Retained data capture counters, edges or source bindings do not reproduce.")
    return expected


def capture_from_spec(hub, kind, spec, *, shim=False):
    if kind == "generation":
        fields(spec, set(GENERATION_SCHEMA), set(GENERATION_SCHEMA), "generation")
        recipe = {key: value for key, value in spec.items() if key != "canonical"}
        return (run_generation_shim if shim else capture_generation)(hub, spec["canonical"], recipe)
    if kind == "replacement":
        fields(spec, set(REPLACEMENT_SCHEMA), set(REPLACEMENT_SCHEMA), "replacement")
        _need(type(spec["schema_version"]) is int and spec["schema_version"] == 1 and not shim, "Replacement capture requires schema_version 1 and uses actual CPU preparation without a generator shim.")
        return capture_replacement(hub, spec["before"], spec["after"], spec["edges"], spec["preparation"], spec["recipe"])
    raise HubError("DATA_CAPTURE_KIND", "Choose generation or replacement.", str(kind))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bounded fixture generation worker; no model or GPU is loaded.")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads(args.request.read_bytes())
    args.output.write_bytes(canonical_json(_generation_result(spec)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
