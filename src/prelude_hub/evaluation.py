"""Evaluation evidence contracts, replaceable process adapters and immutable repairs.

The fixture evaluator measures only plumbing. Real harnesses retain ownership of
prompts, generation, extraction, judging and scientific scoring.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Protocol
from uuid import uuid4

from .errors import HubError
from .adapters import command_descriptor
from .execution import ExecutionBackend, JobSpec, LocalBackend, Site, SlurmShimBackend
from .identity import canonical_json, digest
from .producer_evidence import reference_capture, validate_capture


def _require(condition: bool, code: str, message: str, location: str,
             hint: str = "Correct the evidence at its producing adapter and import it again.") -> None:
    if not condition:
        raise HubError(code, message, location, hint)


def _fields(value: Any, required: set[str], location: str, optional: set[str] = frozenset()) -> None:
    _require(isinstance(value, dict) and required <= set(value) <= required | optional,
             "eval_fields", "Missing or unknown evidence fields; no defaults are inferred.", location)


def _integer(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def make_protocol(overrides: dict | None = None) -> dict:
    """Explicit authoring defaults for the synthetic screening suite only."""
    protocol = {
        "schema_version": 1, "suite": "prelude-cpu-screen-v1", "suite_role": "screen",
        "tokenizer": "fixture-tokenizer-v1", "template": "fixture-chat-v1",
        "adapter": "shim-eval-v1", "code_revision": "fixture-evaluator-v1",
        "runtime_revision": "python-cpu-v1", "mode": "no_think", "context_tokens": 128,
        "max_input_tokens": 64, "max_output_tokens": 64, "max_reasoning_tokens": 0,
        "truncation": "include_as_failure", "sampling": {"temperature": 0.0, "top_p": 1.0},
        "seed": 42, "stops": ["<eos>"], "scored_channel": "final", "prompt_prefilled_reasoning": False,
        "samples_per_item": 1, "retries_per_sample": 0, "serving_replicas": 1, "fewshot": 0, "tolerated_errors": 0,
        "extractor": "separate-channels-v1", "scorer": "fixture-exact-match-v1",
        "judge": "fixture-judge-v1", "rubric": "exact expected fixture answer",
        "judge_view": "scored_channel", "denominator": "all_attempts",
        "uncertainty": "none-fixture", "sandbox": "no-tools-cpu-fixture",
        "metrics": {task: {"name": "fixture_match", "units": "fraction"}
                    for task in ("nlp", "fluency", "translation", "drift")},
        "items": [
            {"id": "arithmetic-en", "language": "en", "task": "nlp", "prompt": "1 + 1?", "expected": "2"},
            {"id": "fluency-fi", "language": "fi", "task": "fluency", "prompt": "Say a greeting in Finnish.", "expected": "Hei!"},
            {"id": "translation-fi", "language": "fi", "task": "translation", "prompt": "Translate hello to Finnish.", "expected": "Hei"},
            {"id": "drift-en", "language": "en", "task": "drift", "prompt": "Reply in English: hello.", "expected": "Hello"},
        ],
    }
    protocol.update(overrides or {})
    validate_protocol(protocol)
    return protocol


PROTOCOL_FIELDS = {
    "schema_version", "suite", "suite_role", "tokenizer", "template", "adapter", "code_revision",
    "runtime_revision", "mode", "context_tokens", "max_input_tokens", "max_output_tokens",
    "max_reasoning_tokens", "truncation", "sampling", "seed", "stops", "scored_channel",
    "prompt_prefilled_reasoning", "samples_per_item", "retries_per_sample", "serving_replicas",
    "fewshot", "tolerated_errors", "extractor", "scorer", "judge", "rubric", "judge_view", "denominator", "uncertainty",
    "sandbox", "metrics", "items",
}


def validate_protocol(protocol: dict) -> None:
    _fields(protocol, PROTOCOL_FIELDS, "protocol", {"population_provenance"})
    _require(type(protocol["schema_version"]) is int and protocol["schema_version"] in (1, 2)
             and (protocol["schema_version"] == 2) == ("population_provenance" in protocol),
             "eval_version", "Protocol v2 requires population provenance; v1 retains its original fields.", "protocol.schema_version")
    for key in ("suite", "tokenizer", "template", "adapter", "code_revision", "runtime_revision",
                "extractor", "scorer", "judge", "rubric", "uncertainty", "sandbox"):
        _require(isinstance(protocol[key], str) and bool(protocol[key].strip()), "eval_identity", "An explicit nonempty identity is required.", f"protocol.{key}")
    for key, values in {"suite_role": {"screen", "selection", "holdout"}, "mode": {"think", "no_think"},
                        "truncation": {"include_as_failure"}, "scored_channel": {"final", "reasoning"},
                        "judge_view": {"scored_channel"}, "denominator": {"all_attempts"}}.items():
        _require(isinstance(protocol[key], str) and protocol[key] in values, "eval_control", "Unsupported protocol control.", f"protocol.{key}")
    for key in ("context_tokens", "max_input_tokens", "max_output_tokens", "samples_per_item", "serving_replicas"):
        _require(_integer(protocol[key], 1), "eval_count", "Expected a positive integer.", f"protocol.{key}")
    for key in ("max_reasoning_tokens", "seed", "retries_per_sample", "fewshot", "tolerated_errors"):
        _require(_integer(protocol[key]), "eval_count", "Expected a nonnegative integer.", f"protocol.{key}")
    _require(protocol["max_input_tokens"] + protocol["max_output_tokens"] <= protocol["context_tokens"]
             and protocol["max_reasoning_tokens"] <= protocol["max_output_tokens"], "eval_budget",
             "Input plus output exceeds context, or reasoning exceeds output budget.", "protocol.context_tokens")
    _require(type(protocol["prompt_prefilled_reasoning"]) is bool, "eval_control", "Prefill behavior must be explicit.", "protocol.prompt_prefilled_reasoning")
    _require(protocol["mode"] != "no_think" or protocol["scored_channel"] == "final", "eval_channel", "no_think measurements score only the final channel.", "protocol.scored_channel")
    _fields(protocol["sampling"], {"temperature", "top_p"}, "protocol.sampling")
    temperature, top_p = protocol["sampling"]["temperature"], protocol["sampling"]["top_p"]
    _require(type(temperature) in (int, float) and math.isfinite(temperature) and temperature >= 0
             and type(top_p) in (int, float) and 0 < top_p <= 1, "eval_sampling", "Sampling values must be finite and in range.", "protocol.sampling")
    _require(protocol["samples_per_item"] == 1 or temperature > 0, "eval_repetitions",
             "Repeated greedy decoding is not independent sampling.", "protocol.samples_per_item",
             "Use one sample or stochastic decoding with distinct recorded seeds.")
    _require(isinstance(protocol["stops"], list) and all(isinstance(s, str) and s for s in protocol["stops"]), "eval_stops", "Stops must be an explicit list of nonempty strings.", "protocol.stops")
    _require(isinstance(protocol["metrics"], dict) and bool(protocol["metrics"]), "eval_metrics", "Declare metrics separately for each task.", "protocol.metrics")
    for task, metric in protocol["metrics"].items():
        _fields(metric, {"name", "units"}, f"protocol.metrics.{task}")
        _require(all(isinstance(v, str) and v for v in (task, metric["name"], metric["units"])), "eval_metrics", "Metric names and units must be explicit.", f"protocol.metrics.{task}")
    _require(isinstance(protocol["items"], list) and bool(protocol["items"]), "eval_population", "An explicit nonempty item population is required.", "protocol.items")
    seen = set()
    for index, item in enumerate(protocol["items"]):
        location = f"protocol.items[{index}]"
        _fields(item, {"id", "language", "task", "prompt", "expected"}, location)
        _require(all(isinstance(v, str) and v for v in item.values()) and item["id"] not in seen
                 and item["task"] in protocol["metrics"], "eval_population", "Items need unique IDs, languages, prompts, references and declared task metrics.", location)
        seen.add(item["id"])
    if protocol["schema_version"] == 2:
        from .evaluation_provenance import validate_population
        validate_population(protocol["population_provenance"], protocol)


def _schedule(protocol: dict) -> list[tuple[dict, int, int, str]]:
    return [(item, sample, retry, digest([item["id"], sample, retry]))
            for item in protocol["items"] for sample in range(protocol["samples_per_item"])
            for retry in range(protocol["retries_per_sample"] + 1)]


def _seal(bundle: dict) -> dict:
    result = deepcopy(bundle)
    result.pop("bundle_id", None)
    result["bundle_id"] = digest(result)
    return result


def _view(attempt: dict, protocol: dict) -> str:
    return attempt["channels"][protocol["scored_channel"]]


def validate_bundle(bundle: dict) -> dict:
    """Strict import boundary: missing runtime facts remain unknown and fail."""
    _fields(bundle, {"schema_version", "kind", "bundle_id", "lock_id", "checkpoint_id", "data_build",
                     "simulation", "submitted", "resolved", "effective", "attempts", "parent_bundle_id", "repair"},
            "bundle", {"execution", "attempt_directory", "metric_evidence", "tool_evidence", "context_evidence", "qualification_scope"})
    if "qualification_scope" in bundle:
        _require(bundle["qualification_scope"] == "workflow", "eval_scope", "The supported restricted qualification scope is workflow.", "bundle.qualification_scope")
    _require(type(bundle["schema_version"]) is int and bundle["schema_version"] in (1, 2)
             and (bundle["schema_version"] == 2) == ("metric_evidence" in bundle)
             and bundle["kind"] == "eval_bundle" and type(bundle["simulation"]) is bool,
             "eval_schema", "Unsupported bundle schema or absent simulation marker.", "bundle")
    for key in ("lock_id", "checkpoint_id", "data_build"):
        _require(isinstance(bundle[key], str) and bool(bundle[key]), "eval_binding", "Bind the evaluation to immutable inputs.", f"bundle.{key}")
    _require(bundle["bundle_id"] == _seal(bundle)["bundle_id"], "eval_digest", "Bundle digest does not match retained evidence.", "bundle.bundle_id")
    for key in ("submitted", "resolved"):
        _fields(bundle[key], {"protocol", "checkpoint_id", "lock_id"}, key)
    effective = bundle["effective"]
    _fields(effective, {"protocol", "checkpoint_id", "lock_id", "unknown_overrides", "expected_attempt_ids", "simulation", "emitted_by"}, "effective")
    protocol = effective["protocol"]
    validate_protocol(protocol)
    _require(bundle["simulation"] or not any(source["simulation"] for source in protocol.get("population_provenance", {}).get("sources", [])),
             "eval_simulation", "Synthetic source provenance cannot support real evaluation evidence.", "protocol.population_provenance")
    _require(effective["unknown_overrides"] == [], "eval_overrides", "Runtime reported unknown or ignored overrides.", "effective.unknown_overrides")
    _require(effective["emitted_by"] == "runtime" and effective["simulation"] is bundle["simulation"], "eval_runtime", "Effective evidence must be emitted by the actual runtime with matching simulation status.", "effective")
    for layer in (bundle["submitted"], bundle["resolved"], effective):
        _require(layer["protocol"] == protocol, "eval_drift", "Submitted, resolved and effective protocols differ.", "effective.protocol", "Fix clamping/ignored settings in the runtime, then regenerate affected outputs.")
        _require(layer["checkpoint_id"] == bundle["checkpoint_id"] and layer["lock_id"] == bundle["lock_id"], "eval_binding", "Runtime evidence identifies different checkpoint or lock inputs.", "effective")
    schedule = _schedule(protocol)
    expected = {identity: (item, sample, retry) for item, sample, retry, identity in schedule}
    ids = effective["expected_attempt_ids"]
    _require(isinstance(ids, list) and len(ids) == len(expected) and all(isinstance(i, str) for i in ids) and set(ids) == set(expected), "eval_coverage", "Runtime expected attempts do not match population × samples × explicit attempts; replicas do not add samples.", "effective.expected_attempt_ids")
    attempts = bundle["attempts"]
    _require(isinstance(attempts, list) and len(attempts) == len(expected), "eval_coverage", "Retain every expected attempt, including failures and rejections.", "bundle.attempts")
    seen = set()
    for index, attempt in enumerate(attempts):
        location = f"attempts[{index}]"
        _fields(attempt, {"attempt_id", "item_id", "sample", "retry", "seed", "language", "task", "rendered_input",
                          "raw_output", "channels", "finish_reason", "token_counts", "verdict", "score", "error",
                          "status", "input_hash", "output_hash", "view_hash"}, location)
        identity = attempt["attempt_id"]
        _require(isinstance(identity, str) and identity in expected and identity not in seen, "eval_coverage", "Duplicate or unexpected attempt ID.", location)
        seen.add(identity)
        item, sample, retry = expected[identity]
        _require((attempt["item_id"], attempt["sample"], attempt["retry"], attempt["seed"], attempt["language"], attempt["task"])
                 == (item["id"], sample, retry, protocol["seed"] + sample, item["language"], item["task"]), "eval_population", "Attempt item, repetition, retry, seed, language or task differs from the protocol.", location)
        _fields(attempt["channels"], {"reasoning", "final", "tools"}, location + ".channels")
        _require(isinstance(attempt["raw_output"], str) and isinstance(attempt["rendered_input"], str)
                 and isinstance(attempt["channels"]["reasoning"], str) and isinstance(attempt["channels"]["final"], str)
                 and isinstance(attempt["channels"]["tools"], list), "eval_trace", "Retain rendered input, raw output and separate reasoning/final/tool channels.", location)
        if protocol["schema_version"] == 2:
            from .evaluation_provenance import rendered_input
            _require(attempt["rendered_input"] == rendered_input(item, protocol), "eval_rendered_input",
                     "Runtime input differs from the retained ordered demonstrations and target prompt.", location + ".rendered_input")
        _require(attempt["input_hash"] == digest(attempt["rendered_input"])
                 and attempt["output_hash"] == digest({"raw": attempt["raw_output"], "channels": attempt["channels"]})
                 and attempt["view_hash"] == digest(_view(attempt, protocol)), "eval_trace_digest", "Input, output or judge-view hash does not match retained text.", location)
        _fields(attempt["token_counts"], {"input", "input_untruncated", "output", "reasoning"}, location + ".token_counts")
        counts = attempt["token_counts"]
        _require(all(_integer(v) for v in counts.values()) and counts["input"] <= protocol["max_input_tokens"]
                 and counts["output"] <= protocol["max_output_tokens"] and counts["reasoning"] <= min(counts["output"], protocol["max_reasoning_tokens"]), "eval_token_count", "Token counts exceed effective budgets or are not valid counters.", location)
        _require(counts["input_untruncated"] == counts["input"], "eval_input_truncation",
                 "Input was truncated before evaluation; this protocol does not authorize prompt truncation.", location + ".token_counts")
        _require(isinstance(attempt["finish_reason"], str) and attempt["finish_reason"] in {"stop", "length", "error", "rejected"}
                 and isinstance(attempt["status"], str) and attempt["status"] in {"ok", "failed", "rejected"}, "eval_status", "Explicit completion and failure status are required.", location)
        if attempt["status"] == "ok":
            _fields(attempt["verdict"], {"status", "value"}, location + ".verdict")
            _require(attempt["error"] is None and attempt["finish_reason"] in {"stop", "length"}
                     and attempt["verdict"]["status"] == "ok" and type(attempt["verdict"]["value"]) in (int, float)
                     and math.isfinite(attempt["verdict"]["value"]) and type(attempt["score"]) in (int, float)
                     and math.isfinite(attempt["score"]), "eval_score", "Successful attempts need a finite score and valid verdict.", location)
            _require(not protocol["prompt_prefilled_reasoning"] or "</think>" in attempt["raw_output"]
                     or (attempt["channels"]["final"] == "" and attempt["score"] == 0), "eval_prefilled_reasoning",
                     "An unclosed prompt-prefilled reasoning trace cannot be judged as a final answer.", location)
            _require(attempt["finish_reason"] != "length" or attempt["score"] == 0, "eval_truncation", "This protocol counts truncated attempts as zero-score failures.", location)
        else:
            _require(isinstance(attempt["error"], dict) and bool(attempt["error"])
                     and attempt["verdict"] is None and attempt["score"] is None
                     and attempt["finish_reason"] in {"error", "rejected"}, "eval_failure", "Failed/rejected attempts retain an error and cannot receive a score.", location)
    from .tool_evidence import PROFILE, validate_capture as validate_tools
    _require((protocol["sandbox"] == PROFILE) == ("tool_evidence" in bundle), "eval_tool_capture",
             "The selected tool profile requires retained tool evidence; other profiles cannot claim it.", "bundle.tool_evidence")
    if "tool_evidence" in bundle:
        validate_tools(bundle["tool_evidence"], bundle)
    if "metric_evidence" in bundle:
        validate_capture(bundle["metric_evidence"], bundle)
    if "context_evidence" in bundle:
        from .context_evidence import validate_capture as validate_context
        validate_context(bundle["context_evidence"], bundle)
    if "execution" in bundle:
        _require(isinstance(bundle["execution"], dict) and bundle["execution"].get("state") == "completed"
                 and bundle["execution"].get("simulation") is bundle["simulation"], "eval_execution", "Execution did not complete or simulation identity differs.", "bundle.execution")
    failed = sum(a["status"] != "ok" for a in attempts)
    eligible = failed <= protocol["tolerated_errors"]
    workflow = bundle.get("qualification_scope") == "workflow"
    return {"eligible": eligible, "simulation": bundle["simulation"], "scientific_evidence": eligible and not bundle["simulation"] and not workflow,
            "attempts": len(attempts), "failed": sum(a["status"] != "ok" for a in attempts),
            "truncated": sum(a["finish_reason"] == "length" for a in attempts),
            "claim": "Bounded workflow screen; no model-quality claim" if workflow else "CPU plumbing only" if bundle["simulation"] else "protocol evidence verified; scorer owned upstream"}


class EvaluationAdapter(Protocol):
    def descriptor(self) -> dict: ...
    def run(self, lock: dict, checkpoint: dict, directory: Path, **options: Any) -> dict: ...


class CommandEvaluationAdapter:
    """Bridge to an evidence-emitting oellm-eval wrapper via request/result files.

    Current oellm-eval aggregate CSV is insufficient. The wrapper must export
    runtime controls and every attempt; missing hooks fail at the import boundary.
    """
    def __init__(self, argv: tuple[str, ...], *, simulation: bool = False, adapter_id: str = "command-evaluation@1"):
        self.argv, self.simulation = argv, simulation
        self.adapter_id = adapter_id

    def descriptor(self) -> dict:
        return command_descriptor("evaluation", self.argv, self.simulation, self.adapter_id)

    def run(self, lock: dict, checkpoint: dict, directory: Path, *, protocol: dict | None = None,
            backend: ExecutionBackend | None = None, site: Site | None = None,
            fault: str | None = None, timeout_seconds: float = 30) -> dict:
        _require(backend is None or site is None, "eval_backend_site", "Choose an explicit backend or a site, not both.",
                 "execution", "A backend already owns its site binding; no binding is silently ignored.")
        protocol = deepcopy(protocol if protocol is not None else lock.get("eval_protocol"))
        _require(protocol is not None, "eval_missing_protocol", "Evaluation requires a pre-launch protocol in the frozen lock.", "lock.eval_protocol", "Freeze an explicit suite protocol before launching evaluation.")
        validate_protocol(protocol)
        _require(isinstance(checkpoint, dict) and isinstance(checkpoint.get("checkpoint_id"), str)
                 and bool(checkpoint["checkpoint_id"]), "eval_binding", "Evaluation requires a checkpoint identity.", "checkpoint.checkpoint_id")
        _require(self.simulation or not checkpoint.get("simulation"), "eval_simulation", "A real evaluator cannot convert a simulated checkpoint into scientific evidence.", "checkpoint.simulation")
        _require(self.simulation or fault is None, "eval_fault", "Fault injection is available only in simulation.", "fault")
        attempt = Path(directory).resolve() / f"eval-{uuid4().hex}"
        attempt.mkdir(parents=True)
        request = {"lock_id": lock.get("lock_id", digest(lock)), "checkpoint_id": checkpoint["checkpoint_id"],
                   "data_build": lock.get("data_build") or (lock["arm"].get("data_build", "unknown") if isinstance(lock.get("arm"), dict) else "unknown"),
                   "protocol": protocol, "simulation": self.simulation, "fault": fault}
        _require(request["data_build"] != "unknown", "eval_binding", "Evaluation requires the selected data build identity.", "lock.data_build")
        request_path, result_path = attempt / "request.json", attempt / "result.json"
        request_path.write_bytes(canonical_json(request))
        effective_site = site or Site.local(Path(directory))
        executor = backend or (SlurmShimBackend(effective_site) if effective_site.scheduler == "slurm-shim" else LocalBackend(effective_site))
        job = JobSpec((*self.argv, "--request", str(request_path), "--output", str(result_path)), attempt,
                      env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])}, timeout_seconds=timeout_seconds,
                      input_ids=(request["lock_id"], request["checkpoint_id"]), expected_outputs=("result.json",), simulation=self.simulation)
        execution = executor.run(job)
        (attempt / "execution.json").write_bytes(canonical_json(execution))
        _require(execution["state"] == "completed", "eval_execution", f"Evaluation ended as {execution['state']}.", str(attempt), "Inspect execution.json; retry creates a separate attempt.")
        try:
            result = json.loads(result_path.read_text())
        except (OSError, ValueError) as exc:
            raise HubError("eval_output", "Worker output is missing or invalid JSON.", str(result_path), "Inspect execution.json and repair the producing adapter.") from exc
        validate_bundle(result)
        _require(result["lock_id"] == request["lock_id"] and result["checkpoint_id"] == request["checkpoint_id"]
                 and result["data_build"] == request["data_build"] and result["simulation"] is self.simulation
                 and result["submitted"]["protocol"] == protocol, "eval_request_binding", "Worker evidence differs from its frozen request.", str(result_path))
        result = _seal({**result, "execution": execution, "attempt_directory": str(attempt)})
        validate_bundle(result)
        return result


class ShimEvaluationAdapter(CommandEvaluationAdapter):
    def __init__(self):
        super().__init__((sys.executable, "-c", "from prelude_hub.evaluation import worker_main; raise SystemExit(worker_main())"), simulation=True,
                         adapter_id="prelude-shim-evaluation@1")


def _trace_hashes(attempt: dict, protocol: dict) -> None:
    attempt.update(input_hash=digest(attempt["rendered_input"]),
                   output_hash=digest({"raw": attempt["raw_output"], "channels": attempt["channels"]}),
                   view_hash=digest(_view(attempt, protocol)))


def shim_bundle(request: dict, *, capture: bool = True) -> dict:
    """Executed by the CPU worker, never used to qualify actual model quality."""
    protocol = deepcopy(request["protocol"])
    _require(protocol["schema_version"] == 2 or request.get("context_generators") is None,
             "eval_context_capture", "Explicit context generators require the report-capable protocol v2.", "request.context_generators")
    from .evaluation_provenance import rendered_input
    attempts = []
    for item, sample, retry, identity in _schedule(protocol):
        raw = item["expected"]
        prompt = rendered_input(item, protocol)
        attempt = {"attempt_id": identity, "item_id": item["id"], "sample": sample, "retry": retry,
                   "seed": protocol["seed"] + sample, "language": item["language"], "task": item["task"],
                   "rendered_input": prompt, "raw_output": raw,
                   "channels": {"reasoning": "", "final": raw, "tools": []}, "finish_reason": "stop",
                   "token_counts": {"input": len(prompt.split()), "input_untruncated": len(prompt.split()), "output": len(raw.split()), "reasoning": 0},
                   "verdict": {"status": "ok", "value": 1}, "score": 1.0, "error": None, "status": "ok"}
        _trace_hashes(attempt, protocol)
        attempts.append(attempt)
    layer = {"protocol": protocol, "checkpoint_id": request["checkpoint_id"], "lock_id": request["lock_id"]}
    effective = {**deepcopy(layer), "unknown_overrides": [], "expected_attempt_ids": [a["attempt_id"] for a in attempts], "simulation": True, "emitted_by": "runtime"}
    if request.get("fault") == "ignored":
        effective["protocol"]["max_output_tokens"] -= 1
    result = {"schema_version": 2 if capture else 1, "kind": "eval_bundle", "lock_id": request["lock_id"],
                  "checkpoint_id": request["checkpoint_id"], "data_build": request["data_build"], "simulation": True,
                  "submitted": deepcopy(layer), "resolved": deepcopy(layer), "effective": effective,
                  "attempts": attempts, "parent_bundle_id": None, "repair": None}
    if protocol["schema_version"] == 2:
        from .context_evidence import reference_capture as capture_context
        result["context_evidence"] = capture_context(result, request.get("context_generators"))
    from .tool_evidence import PROFILE, reference_capture as capture_tools
    if protocol["sandbox"] == PROFILE:
        result["tool_evidence"] = capture_tools(result)
        successful = {row["attempt_id"] for row in result["tool_evidence"]["records"] if row["success"]}
        unavailable = {record["attempt_id"] for record in result["tool_evidence"]["records"]
                       if any(row["status"] == "sandbox_error" for row in record["turns"])}
        for attempt in attempts:
            if attempt["attempt_id"] in unavailable:
                attempt.update(status="failed", finish_reason="error", score=None, verdict=None,
                               error={"code": "tool_sandbox_unavailable"})
            elif attempt["status"] == "ok" and attempt["attempt_id"] not in successful:
                attempt["verdict"]["value"] = 0
                attempt["score"] = 0.0
    if capture:
        result["metric_evidence"] = reference_capture(result)
    return _seal(result)


def worker_main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="CPU evaluation fixture worker")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())
    fault = request.get("fault")
    if fault == "exit":
        return 7
    if fault == "timeout":
        time.sleep(60)
    if fault == "missing":
        return 0
    if fault == "corrupt":
        args.output.write_text('{"incomplete":')
        return 0
    args.output.write_bytes(canonical_json(shim_bundle(request)))
    return 0


def compare_bundles(left: dict, right: dict) -> dict:
    qualifications = [validate_bundle(b) for b in (left, right)]
    _require(all(q["eligible"] for q in qualifications), "eval_ineligible",
             "Infrastructure failures exceed the declared tolerance; quality comparison is blocked.", "comparison",
             "Inspect failed attempts and retry the evaluation; do not reinterpret failures as model quality.")
    protocols = [{k: v for k, v in b["effective"]["protocol"].items() if k != "serving_replicas"} for b in (left, right)]
    _require(protocols[0] == protocols[1] and left["simulation"] is right["simulation"], "eval_incomparable", "Protocols/populations or simulation status differ.", "comparison", "Evaluate both checkpoints with the same protocol; replicas may differ.")
    rows = {a["attempt_id"]: a for a in right["attempts"]}
    pairs = [{"attempt_id": a["attempt_id"], "task": a["task"], "language": a["language"],
              "left": a["score"], "right": rows[a["attempt_id"]]["score"],
              "left_status": a["status"], "right_status": rows[a["attempt_id"]]["status"]} for a in left["attempts"]]
    metrics = {}
    for task, metric in protocols[0]["metrics"].items():
        outcomes = [p for p in pairs if p["task"] == task]
        metrics[task] = {**metric, "attempts": len(outcomes),
                         "left_mean": sum(p["left"] or 0 for p in outcomes) / len(outcomes) if outcomes else None,
                         "right_mean": sum(p["right"] or 0 for p in outcomes) / len(outcomes) if outcomes else None}
    return {"eligible": True, "simulation": left["simulation"], "claim": qualifications[0]["claim"],
            "data_builds": [left["data_build"], right["data_build"]], "checkpoints": [left["checkpoint_id"], right["checkpoint_id"]],
            "metrics": metrics, "paired_attempts": pairs, "qualification": qualifications}


def fixture_extractor(attempt: dict, *, prompt_prefilled_reasoning: bool = False) -> dict:
    """Versioned CPU fixture parser; real bundles use their owning harness parser.

    Unclosed reasoning is retained as reasoning with an empty final channel.
    The prompt-prefill flag is required because generated text may lack an
    opening tag. Structured tools remain intact.
    """
    raw = attempt["raw_output"]
    prefix = next((p for p in ("<think>", "<|channel>thought") if raw.startswith(p)), "")
    if prompt_prefilled_reasoning or prefix:
        reasoning, closed, final = raw[len(prefix):].partition("</think>")
        return {"reasoning": reasoning, "final": final if closed else "", "tools": deepcopy(attempt["channels"]["tools"])}
    return {"reasoning": "", "final": raw, "tools": deepcopy(attempt["channels"]["tools"])}


def _repair_call(adapter: Callable, *args: Any) -> Any:
    try:
        return adapter(*args)
    except Exception as exc:
        raise HubError("eval_repair_adapter", f"Repair adapter failed: {type(exc).__name__}.",
                       "repair", "Inspect the producing adapter; the original bundle is unchanged.") from exc


def replay(bundle: dict, repair: str, *, changes: dict | None = None,
           extractor: Callable | None = None, judge: Callable | None = None,
           scorer: Callable | None = None, metric_producer: Callable | None = None) -> dict:
    """Repair retained evidence without rewriting its parent or hiding required work."""
    validate_bundle(bundle)
    levels = {"numeric": 0, "extraction": 1, "judge": 2, "generation": 3}
    _require(isinstance(repair, str) and repair in levels, "eval_repair", "Unknown repair level.", "repair", "Choose numeric, extraction, judge, or generation.")
    changes = changes or {}
    numeric = {"scorer", "metrics", "uncertainty"}
    judgment = {"judge", "rubric", "judge_view"}
    extraction = {"extractor", "scored_channel"}
    changed = set(changes)
    _require(repair != "generation" and not changed - numeric - judgment - extraction, "eval_regeneration_required", "Generation or population changes require a new evaluation run.", "repair", "Run the evaluator again with a newly frozen protocol; old outputs are retained.")
    allowed = numeric | (extraction | judgment if repair == "extraction" else judgment if repair == "judge" else set())
    _require(changed <= allowed, "eval_repair_scope", "The requested changes need extraction or rejudging, not numeric rescoring alone.", "repair")
    _require(bundle["simulation"] or scorer is not None, "eval_repair_adapter", "Real repairs require an explicit upstream scorer.", "repair.scorer")
    _require(repair != "extraction" or extractor is not None, "eval_repair_adapter", "Extraction repair requires an explicit extractor.", "repair.extractor")
    result = deepcopy(bundle)
    result.pop("execution", None)
    result.pop("attempt_directory", None)
    protocol = deepcopy(bundle["effective"]["protocol"])
    protocol.update(changes)
    validate_protocol(protocol)
    items = {item["id"]: item for item in protocol["items"]}
    rejudged = repair == "judge"
    for attempt in result["attempts"]:
        if attempt["status"] != "ok":
            continue
        old_view = _view(attempt, bundle["effective"]["protocol"])
        if repair == "extraction":
            attempt["channels"] = _repair_call(extractor, deepcopy(attempt))
            _fields(attempt["channels"], {"reasoning", "final", "tools"}, "repair.channels")
        view_changed = _view(attempt, protocol) != old_view
        needs_judge = repair == "judge" or view_changed or bool(changed & judgment)
        if needs_judge:
            _require(judge is not None or bundle["simulation"], "eval_rejudge_required", "Changed judge input requires a new judgment.", attempt["attempt_id"], "Provide the upstream judge adapter; changing the extractor alone is insufficient.")
            attempt["verdict"] = _repair_call(judge, _view(attempt, protocol), items[attempt["item_id"]]) if judge else {"status": "ok", "value": int(_view(attempt, protocol) == items[attempt["item_id"]]["expected"])}
            rejudged = True
        attempt["score"] = _repair_call(scorer, attempt["verdict"]) if scorer else float(attempt["verdict"]["value"])
        if attempt["finish_reason"] == "length":
            attempt["score"] = 0
        _trace_hashes(attempt, protocol)
    for layer in ("submitted", "resolved", "effective"):
        result[layer]["protocol"] = deepcopy(protocol)
    result["parent_bundle_id"] = bundle["bundle_id"]
    result["repair"] = {"level": repair, "changed_fields": sorted(changed), "rejudged": rejudged,
                        "adapter": protocol["extractor"] if repair == "extraction" else protocol["judge"] if repair == "judge" else protocol["scorer"]}
    if "context_evidence" in result:
        from .context_evidence import rebind_capture as rebind_context
        result["context_evidence"] = rebind_context(result["context_evidence"], result)
    if "tool_evidence" in result:
        from .tool_evidence import rebind_capture
        successful = {row["attempt_id"] for row in result["tool_evidence"]["records"] if row["success"]}
        for attempt in result["attempts"]:
            if attempt["attempt_id"] not in successful and attempt["score"] is not None:
                attempt["score"] = min(0, attempt["score"])
        result["tool_evidence"] = rebind_capture(result["tool_evidence"], result)
    if "metric_evidence" in result:
        if metric_producer is not None:
            result["metric_evidence"] = _repair_call(metric_producer, deepcopy(result))
        elif bundle["simulation"] and bundle["metric_evidence"]["producer"] == "reference-metric-fixtures@1":
            result["metric_evidence"] = reference_capture(result)
        elif repair == "numeric":
            result["metric_evidence"]["protocol_digest"] = digest(protocol)
        else:
            raise HubError("eval_metric_repair_required", "Changed extraction or judging needs the metric producer to refresh dependent sufficient statistics.",
                           "repair.metric_producer", "Supply the owning metric producer; retained scalar verdicts do not recreate missing corpus, judge or harness measurements.")
    result = _seal(result)
    validate_bundle(result)
    return result
