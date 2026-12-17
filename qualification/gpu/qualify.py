"""Portable, bounded actual-GPU Hub workflow qualification.

The CPU controller never imports torch or creates allocations. Every model job
uses Hub's ordinary adapters within the explicitly supplied owned allocation.
The committed data and selection judges are synthetic; no quality claim follows.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
import math
from pathlib import Path
import re
import sys

import yaml

from prelude_hub.composition import load_adapters
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.execution import Site
from prelude_hub.gpu_adapters import GpuEvaluator, GpuTrainer, retained_checkpoint
from prelude_hub.gpu_evaluation import ADAPTER, code_revision
from prelude_hub.pinned_files import file_entry
from prelude_hub.identity import canonical_json, digest
from prelude_hub.reporting import generate_report, verify_report
from prelude_hub.review import import_review, prepare_review, verify_review
from prelude_hub.service import Hub


FIXTURES = Path(__file__).with_name("fixtures.json")
PACKET_BYTE_LIMIT = 64 * 1024 * 1024


def controller_environment() -> dict:
    lock = Path(__file__).with_name("uv.lock")
    return {"python": sys.version, "dependency_lock": {"path": str(lock), **file_entry(lock)},
            "packages": dict(sorted((item.metadata["Name"], item.version) for item in distributions()))}


def _write(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_bytes(canonical_json(value))
    pending.replace(path)


class Journal:
    """Retain every started, completed and failed stage in the campaign workspace."""
    def __init__(self, path: Path, initial: dict):
        self.path, self.value = path, {**initial, "stages": [], "status": "running"}
        _write(self.path, self.value)

    def stage(self, name, operation, *, optional=False):
        row = {"name": name, "status": "running", "started_at": datetime.now(timezone.utc).isoformat()}
        self.value["stages"].append(row)
        _write(self.path, self.value)
        print(f"Started {name}", flush=True)
        try:
            result = operation()
        except Exception as exc:
            row.update(status="unsupported" if optional and isinstance(exc, HubError) else "failed",
                       error=exc.as_dict() if isinstance(exc, HubError) else {"code": type(exc).__name__, "message": str(exc)})
            self.value["status"] = "running" if optional and isinstance(exc, HubError) else "failed"
            _write(self.path, self.value)
            if optional and isinstance(exc, HubError):
                print(f"Unsupported {name}: {exc}", flush=True)
                return None
            raise
        row.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat(), result=result)
        _write(self.path, self.value)
        print(f"Completed {name}", flush=True)
        return result


def suite_overrides(receipt: dict, worker_revision: str, stop_token: str) -> dict:
    return {"suite": "synthetic-gpu-workflow-screen@1", "suite_role": "screen", "adapter": ADAPTER,
        "code_revision": code_revision(), "runtime_revision": worker_revision,
        "tokenizer": receipt["tokenizer"], "template": receipt["template"],
        "mode": "no_think", "scored_channel": "final", "prompt_prefilled_reasoning": False,
        "context_tokens": 1024, "max_input_tokens": 512, "max_output_tokens": 8, "max_reasoning_tokens": 0,
        "sampling": {"temperature": 0.0, "top_p": 1.0}, "samples_per_item": 1,
        "retries_per_sample": 0, "serving_replicas": 1, "fewshot": 0, "seed": 7, "stops": [stop_token],
        "extractor": "literal-final-with-terminal-eos-removed@1", "scorer": "exact-match@1", "judge": "none",
        "rubric": "Literal synthetic expected answer; workflow check only, never benchmark quality.",
        "sandbox": "no-tools", "uncertainty": "none-bounded-screen",
        "metrics": {"synthetic_match": {"name": "exact_match", "units": "fraction"}},
        "items": [{"id": name, "language": language, "task": "synthetic_match", "prompt": prompt, "expected": expected}
            for name, language, prompt, expected in [
                ("screen-en", "en", "Reply with the digit 2.", "2"),
                ("screen-fi", "fi", "Sano hei.", "Hei"),
                ("screen-fr", "fr", "Écris salut.", "Salut")]]}


def campaign(args) -> dict:
    workspace = args.workspace.resolve()
    if workspace.exists() and any(workspace.iterdir()):
        raise HubError("QUALIFICATION_WORKSPACE", "Use a fresh empty workspace; earlier attempts are never overwritten.", str(workspace))
    if (not re.fullmatch(r"[1-9][0-9]*", args.allocation)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", args.runtime_revision)
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        raise HubError("QUALIFICATION_INPUT", "Supply a numeric owned allocation, observed worker runtime digest and positive learning rate.")
    site = Site.from_dict(load_config(args.site), base=args.site.resolve().parent)
    if site.scheduler != "slurm" or site.resources.get("gpus") != 1:
        raise HubError("QUALIFICATION_SITE", "The explicit Slurm site must request exactly one GPU per step.")
    ports = load_adapters(args.adapters)
    if (not isinstance(ports["trainer"], GpuTrainer) or not isinstance(ports["evaluator"], GpuEvaluator)
            or ports.get("preparer") is None):
        raise HubError("QUALIFICATION_ADAPTERS", "Configure real GpuTrainer/GpuEvaluator and an explicit CPU preparation adapter.")
    if "packages" not in ports["trainer"].identity:
        raise HubError("QUALIFICATION_PACKAGES", "Pin exact torch, transformers and accelerate versions in the training runtime before qualification.")
    workspace.mkdir(parents=True, exist_ok=True)
    journal = Journal(workspace / "qualification.json", {"schema_version": 1,
        "kind": "bounded-gpu-workflow-qualification", "simulation": True,
        "claim": "Actual GPU workflow on synthetic fixtures and simulated selection judgments; no model-quality or final-training claim.",
        "model_kind": ports["trainer"].identity["model"]["kind"], "runtime_revision": args.runtime_revision,
        "controller_environment": controller_environment(),
        "workspace": str(workspace), "site_id": site.identity(), "allocation": args.allocation,
        "inputs": {"controller": {"path": str(Path(__file__).resolve()), **file_entry(Path(__file__))},
                   "fixtures": {"path": str(FIXTURES), **file_entry(FIXTURES)},
                   "site": {"path": str(args.site.resolve()), **file_entry(args.site)},
                   "adapters": {"path": str(args.adapters.resolve()), **file_entry(args.adapters)}},
        "scope": {"steps_per_arm": 3, "partial_steps": 1, "fork_requested": not args.skip_fork,
                  "packet_byte_limit": PACKET_BYTE_LIMIT}})
    hub = Hub(workspace, allocation_id=args.allocation, **ports)
    rows = json.loads(FIXTURES.read_text())
    built = journal.stage("build", lambda: hub.build(FIXTURES, "openai", max_rows=3,
        namespace=f"qualification/gpu-fixture@{digest(rows)}/default/train"))
    selected = journal.stage("preparation-selection", lambda: hub.select(built["canonical"], "judge-a", threshold=1))
    prepared = hub.store.get(selected)["payload"]["preparation"]
    model_spec = {"schema_version": 1, "name": "Bounded GPU workflow model", "home": "qualification/gpu",
        "tokenizer": prepared["receipt"]["tokenizer"], "template": prepared["receipt"]["template"],
        "checkpoint_fixture": "gpu-runtime@1", "gpu_runtime": ports["trainer"].identity}
    model = journal.stage("register-model", lambda: hub.register("model", model_spec))
    suite_spec = {"schema_version": 1, "name": "Synthetic GPU workflow screen", "preset": "reference-eu-screen-v1",
        "overrides": suite_overrides(prepared["receipt"], args.runtime_revision, "<|im_end|>")}
    suite = journal.stage("register-suite", lambda: hub.register("suite", suite_spec))
    selected = journal.stage("scoped-selection", lambda: hub.select(built["canonical"], "judge-a", threshold=1, suite=suite))
    recipes = {}
    for arm, multiplier in (("baseline", 1), ("treatment", 0.5)):
        value = {"schema_version": 1, "name": "bounded-gpu-sft@1", "allow_repetition": True,
            "parameters": {"learning_rate": args.learning_rate * multiplier, "micro_batch_size": 1,
                "gradient_accumulation": 1, "sequence_length": 1024, "packing": False}}
        recipes[arm] = journal.stage("register-" + arm + "-recipe", lambda value=value: hub.register("recipe", value))
    spec = {"schema_version": 1, "experiment_id": "bounded-gpu-learning-rate-ablation",
        "hypothesis": "A learning-rate change preserves controlled exposure, real runtime evidence and checkpoint ancestry.",
        "purpose": "ablation", "baseline": {"data_build": selected, "base_model": model,
            "train_recipe": recipes["baseline"], "eval_suite": suite, "seed": 7, "steps": 3},
        "treatment": {"train_recipe": recipes["treatment"]}, "allowed_diffs": ["train_recipe"],
        "budget_control": {"matched_unit": "optimizer_steps"}}
    spec_path = workspace / "models/qualification/gpu/experiments/learning-rate.yaml"
    spec_path.parent.mkdir(parents=True)
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    (spec_path.parents[1] / "model.yaml").write_text(yaml.safe_dump(model_spec, sort_keys=False))
    journal.stage("plan", lambda: hub.plan(spec))
    frozen = journal.stage("freeze", lambda: hub.freeze(spec, spec_path=spec_path))
    locks = frozen["locks"]
    partial = journal.stage("baseline-partial", lambda: hub.run(locks["baseline"], site=site, stop_after_steps=1))
    baseline = journal.stage("baseline-resume", lambda: hub.run(locks["baseline"], site=site,
        parent=partial["checkpoint"], continuation="resume"))
    treatment = journal.stage("treatment", lambda: hub.run(locks["treatment"], site=site))
    runs = {"partial": partial, "baseline": baseline, "treatment": treatment}
    if not args.skip_fork:
        runs["fork"] = journal.stage("weights-only-fork", lambda: hub.run(locks["baseline"], site=site,
            parent=baseline["checkpoint"], continuation="fork"))
    comparison = journal.stage("compare", lambda: hub.compare(baseline["evaluation"], treatment["evaluation"]))
    journal.stage("remaining", lambda: hub.remaining(baseline["checkpoint"], built["canonical"]))

    def check_runtime():
        facts = {}
        for name, run in runs.items():
            payload = hub.store.get(run["run"])["payload"]
            checkpoint = hub.store.get(run["checkpoint"])["payload"]
            expected_steps = 1 if name == "partial" else 2 if name == "baseline" else 3
            expected_total = 1 if name == "partial" else 3
            expected_parents = [partial["checkpoint"]] if name == "baseline" else [baseline["checkpoint"]] if name == "fork" else []
            real = payload["training"]["simulation"] is False and payload["training"]["execution"]["simulation"] is False
            if (payload["training"]["consumption"]["committed_steps"] != expected_steps or not real
                    or checkpoint["simulation"] is not True or payload["simulation"] is not True
                    or checkpoint["total_consumption"]["committed_steps"] != expected_total
                    or checkpoint["parents"] != expected_parents or checkpoint["complete"] is not (name != "partial")):
                raise HubError("QUALIFICATION_EVIDENCE", "Runtime step counts or synthetic ancestry markers are inconsistent.", name)
            native = retained_checkpoint(hub.store, run["checkpoint"])
            if name != "partial":
                evaluation = hub.store.get(run["evaluation"])["payload"]
                if evaluation["bundle"]["simulation"] is not False or evaluation["simulation"] is not True:
                    raise HubError("QUALIFICATION_EVIDENCE", "Actual generation evidence and synthetic provenance must remain distinct.", name)
            facts[name] = {"committed_steps": expected_steps, "total_steps": checkpoint["total_consumption"]["committed_steps"],
                "native_directory": str(native), "native_files": checkpoint["checkpoint"]["files"],
                "checkpoint": run["checkpoint"], "training_attempt": payload["training"]["attempt_directory"]}
        return facts
    journal.stage("verify-runtime-and-native-files", check_runtime)
    roots = [comparison["comparison"], *[run["run"] for run in runs.values()]]
    closure = journal.stage("verify-artifact-closure", lambda: sorted({artifact for root in roots for artifact in hub.store.verify(root)}))
    inventory = []
    for identity in closure:
        item = hub.store.get(identity, verify_files=False)
        manifest = hub.store.path(identity) / "manifest.json"
        inventory.append({"id": identity, "kind": item["kind"], "manifest": {"path": str(manifest), **file_entry(manifest)},
                          "files": item["files"]})
    _write(workspace / "retained-evidence.json", {"schema_version": 1, "roots": roots, "objects": inventory,
        "claim": "Verified local artifact closure; path-and-hash handoff only, not an independently copied portable packet."})
    packet_bytes = sum(entry["size"] for item in inventory for entry in item["files"].values())
    packet = None
    if packet_bytes <= PACKET_BYTE_LIMIT:
        packet = journal.stage("portable-review-packet", lambda: prepare_review(hub, comparison["comparison"], workspace / "review-packet"), optional=True)
        if packet is not None:
            journal.stage("verify-review-packet", lambda: verify_review(workspace / "review-packet"))
            journal.stage("independent-review-import", lambda: import_review(Hub(workspace / "independent-reviewer"), workspace / "review-packet"))
    else:
        journal.value["stages"].append({"name": "portable-review-packet", "status": "declared-size-skip",
            "retained_bytes": packet_bytes, "limit": PACKET_BYTE_LIMIT,
            "reason": "Current packet exporter buffers native files; large checkpoint handoff requires a streaming exporter."})
    report = journal.stage("technical-report", lambda: generate_report(hub, comparison["comparison"], workspace / "report",
        packet=workspace / "review-packet" if packet is not None else None), optional=True)
    if report is not None:
        journal.stage("verify-report", lambda: verify_report(workspace / "report"))
    journal.value.update(status="completed_with_gaps" if any(row["status"] == "unsupported" for row in journal.value["stages"]) else "completed",
        core_workflow_checks_passed=True, real_gpu_training=True, real_gpu_generation=True,
        result={"runs": runs, "comparison": comparison["comparison"], "selection": selected,
                "canonical": built["canonical"], "locks": locks, "report": report},
        retained_evidence={"path": str(workspace / "retained-evidence.json"), **file_entry(workspace / "retained-evidence.json")})
    _write(journal.path, journal.value)
    return journal.value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("workspace", "site", "adapters"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--runtime-revision", required=True, help="Observed worker digest from gpu_evaluation.runtime_revision(); controller needs no torch")
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--skip-fork", action="store_true", help="Declare the fork unexecuted when native checkpoint storage would be excessive")
    args = parser.parse_args(argv)
    try:
        result = campaign(args)
    except HubError as exc:
        print(json.dumps({"ok": False, "error": exc.as_dict()}, ensure_ascii=False), flush=True)
        return 2
    print(json.dumps({"ok": result["status"] == "completed", "manifest": str(args.workspace.resolve() / "qualification.json"),
                      "status": result["status"], "simulation": True}, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
