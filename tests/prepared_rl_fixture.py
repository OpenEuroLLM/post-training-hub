"""Synthetic native completion producer for actual CPU subprocess workflows."""

import hashlib
import json
from pathlib import Path
import sys
import tomllib


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def pin(path):
    raw = Path(path).read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def inventory(path):
    files = {
        str(p.relative_to(path)): {k: v for k, v in pin(p).items() if k != "path"}
        for p in path.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    return {"directory": str(path), "files": files, "content_sha256": digest(files)}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def emit(prepared, source, *, fault=None, observation_status="observed_sampler_to_trainer_token_flow"):
    prepared, source = Path(prepared), Path(source)
    config = tomllib.loads((prepared / "rl.effective.toml").read_text())
    handoff = json.loads((prepared / "handoff.json").read_text())
    parent = json.loads((prepared / "parent.json").read_text())
    if inventory(Path(parent["directory"])) != parent:
        raise ValueError("Parent changed after preparation")
    if fault is None:
        fault = json.loads((source / "fault.json").read_text())
    steps = config["trainer"]["max_steps"]
    checkpoint, export = (
        prepared / f"run/checkpoints/step_{steps}/trainer",
        prepared / f"run/weights/step_{steps}",
    )
    checkpoint.mkdir(parents=True)
    export.mkdir(parents=True)
    (checkpoint / "checkpoint.bin").write_bytes(b"synthetic checkpoint")
    (export / "model.safetensors").write_bytes(b"synthetic weights")
    (export / "STABLE").touch()
    observations = prepared / "observations"
    observations.mkdir()
    (observations / "rank0.jsonl").write_text('{"simulation": true}\n')
    observation = {
        "weight_update_consistency": "request_drain",
        "status": observation_status,
        "request_consistency": {
            "terminal_closure_receipt": "a" * 64,
            "terminal_acknowledgement_receipt": "b" * 64,
        },
    }
    source_record = {
        "checkout": str(source),
        "git_commit": None,
        "files": inventory(source)["files"],
        "submodules": {},
    }
    source_record["content_sha256"] = digest({"files": source_record["files"], "submodules": {}})
    bundle = {
        "directory": str(prepared),
        "handoff": pin(prepared / "handoff.json"),
        "submitted_config": pin(prepared / "rl.toml"),
        "effective_config": pin(prepared / "rl.effective.toml"),
        "files": handoff["files"],
        "run_dir": str(prepared / "run"),
    }
    observation_id = "44444444-4444-4444-8444-444444444444"
    lifecycle = {
        "binding": {
            "prepared_handoff_sha256": bundle["handoff"]["sha256"],
            "submitted_config_sha256": bundle["submitted_config"]["sha256"],
            "effective_config_sha256": bundle["effective_config"]["sha256"],
            "source_content_sha256": source_record["content_sha256"],
            "parent_content_sha256": parent["content_sha256"],
            "observation_id": observation_id,
        },
        "observation": observation,
        "outcome": "failed" if fault else "awaiting_independent_completion_checks",
        "native_exit_code": 9 if fault else 0,
        "owned_processes_stopped": True,
        "cleanup_error": None,
        "final_drain_error": None,
        "native_command": [
            sys.executable,
            "-m",
            "prime_rl.entrypoints.rl",
            "@",
            str(prepared / "rl.toml"),
        ],
    }
    save(prepared / "run-lifecycle.json", lifecycle)
    readback = None
    if config["trainer"]["model"]["compute_dtype"] == "float32":
        (prepared / "final-readback.toml").write_text(
            "# synthetic native inference configuration\n"
        )
        readback = pin(prepared / "final-readback.toml")
    report = {
        "schema_version": 1,
        "kind": "prime_rl_run_completion",
        "status": "failed" if fault else "completed",
        "qualification": "unassessed",
        "qualified": False,
        "release_eligible": False,
        "descendant_reuse": False,
        "optimizer_completion_verified": False,
        "export_and_evaluation_verified": False,
        "prepared": bundle,
        "source": source_record,
        "parent": parent,
        "configured": {
            "max_steps": steps,
            "trainer_ranks": [0],
            "checkpoint_path": str(checkpoint),
            "export_path": str(export),
            "parent_directory": parent["directory"],
        },
        "observation_id": observation_id,
        "observation_directory": str(observations),
        "observation": observation,
        "updates": {
            "status": "observed_optimizer_steps",
            "steps": steps,
            "ranks": [0],
            "receipts": [
                {"rank": 0, "step": step, "receipt": digest(["update", step])}
                for step in range(1, steps + 1)
            ],
        },
        "artifacts": {"checkpoint": inventory(checkpoint), "export": inventory(export)},
        "final_saves": [
            {"rank": 0, "step": steps, "checkpoint_receipt": "c" * 64, "export_receipt": "d" * 64}
        ],
        "observation_journals": inventory(observations),
        "lifecycle": pin(prepared / "run-lifecycle.json"),
        "readback_config": readback,
        "failure": "synthetic failed trainer" if fault else None,
    }
    save(prepared / "run-completion.json", report)
    if fault:
        raise SystemExit(9)
