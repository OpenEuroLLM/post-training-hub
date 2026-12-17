"""Package canonical conversations with a pinned WP3 producer, before tokenization.

The hub owns annotation identity and explicit selection policy. The upstream
packer owns applying the resulting blocklist and writing/consolidating shards.
No chat field is rendered for training or masked here. Runtime paths are supplied
by the caller; the descriptor binds content and an attested environment identity.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import io
import math
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import zstandard

from .config import fields
from .data import _json, input_view, select
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .store import ArtifactStore, _read_regular


UPSTREAM_REVISION = "5d239b9afa6b4553c2b841e15db0c28513bbf38f"
UPSTREAM_REPOSITORY = "https://github.com/OpenEuroLLM/training-data-packer"
MAX_INPUT_BYTES = 64_000_000


def _require(condition, code, message, location=""):
    if not condition:
        raise HubError(code, message, location,
                       "Correct the explicit inputs or runtime; do not accept unverified packer output.")


def _files(directory: Path) -> dict[str, bytes]:
    result = {}
    for path in sorted(directory.rglob("*")):
        _require(not path.is_symlink(), "WP3_UNSAFE_OUTPUT", "Packer evidence cannot contain links.", str(path))
        if not path.is_dir():
            result[path.relative_to(directory).as_posix()] = _read_regular(path)
    return result


def _rows(data: bytes, limit: int) -> list[dict]:
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as stream:
        decoded = stream.read(limit + 1)
    _require(len(decoded) <= limit, "WP3_OUTPUT_LIMIT", "Expanded output exceeds the bounded input envelope.")
    return [_json(line, "wp3.output") for line in decoded.decode("utf-8").splitlines()]


def _normalize_metrics(value: dict) -> dict:
    normalized = deepcopy(value)
    normalized["counts"]["unique_keys"] = sorted(normalized["counts"]["unique_keys"])
    return normalized


def _verify_outputs(files: dict[str, bytes], envelopes: list[dict], expected: list[dict],
                    shard_size: int, limit: int) -> tuple[dict, dict[str, bytes]]:
    raw = "collection/release-raw/rows/records.jsonl.zst"
    raw_metrics = "collection/release-raw/rows/.records.jsonl.zst.metrics.json"
    aggregate = ["collection/release/rows/metrics.json", "collection/release/metrics.json"]
    names = [f"collection/release/rows/shard_{i:04d}.jsonl.zst"
             for i in range(math.ceil(len(expected) / shard_size))]
    expected_names = {raw, raw_metrics, *aggregate, *names}
    actual_names = {name for name in files if name.startswith(("collection/release/", "collection/release-raw/"))}
    _require(actual_names == expected_names, "WP3_OUTPUT_FILES", "Missing or unexpected package output files.")
    _require(canonical_json(_rows(files[raw], limit)) == canonical_json(expected),
             "WP3_OUTPUT_MUTATION", "Release changed canonical envelopes or membership.")
    for index, name in enumerate(names):
        _require(canonical_json(_rows(files[name], limit)) == canonical_json(expected[index * shard_size:(index + 1) * shard_size]),
                 "WP3_OUTPUT_MUTATION", "Merged shard changed canonical envelopes, order or membership.", name)
    metrics = _json(files[raw_metrics].decode("utf-8"), raw_metrics)
    # Never accept the upstream dynamic-sampler fallback, including when its CLI exits zero.
    for section in metrics.values():
        _require(isinstance(section, dict) and section.get("sampler_ratio_exceptions", 0) == 0,
                 "WP3_SAMPLER_FAILURE", "Packer reported a sampler exception or malformed metrics.")
    expected_metrics = {
        "input": {"document_read": len(envelopes)},
        "block_list": {"document_removed": len(envelopes) - len(expected),
                       "blocklist_length": len(envelopes) - len(expected)},
        "counts": {"documents": len(expected),
                   "segments": sum(row["text"].count("\n") + 1 for row in expected),
                   "characters": sum(len(row["text"]) for row in expected),
                   "unique_keys": sorted(expected[0]) if expected else []},
        "output": {"document_written": len(expected), "size_bytes": len(files[raw])},
    }
    _require(canonical_json(_normalize_metrics(metrics)) == canonical_json(expected_metrics),
             "WP3_METRICS", "Packer counts do not reconcile with verified rows.")
    for name in aggregate:
        _require(canonical_json(_normalize_metrics(_json(files[name].decode("utf-8"), name))) == canonical_json(expected_metrics),
                 "WP3_METRICS", "Aggregated metrics do not match source-stage metrics.", name)
    return expected_metrics, {name.removeprefix("collection/release/"): files[name] for name in names}


class Wp3PackerAdapter:
    """Run an externally provisioned packer with a portable, pinned descriptor.

    ``argv`` is the command prefix, for example ``(python, '-m',
    'training_data_packer.package')`` in its locked Python 3.14 environment.
    ``runtime_identity`` must identify that environment (lock, interpreter and
    package/source pins); it is a producer claim, not authenticated attestation.
    The optional simulation flag is for contract-test producers only.
    """

    def __init__(self, argv: tuple[str, ...], *, runtime_identity: str,
                 upstream_revision: str = UPSTREAM_REVISION, simulation: bool = False,
                 timeout_seconds: float = 120):
        _require(isinstance(argv, (tuple, list)) and bool(argv)
                 and all(isinstance(item, str) and bool(item) for item in argv),
                 "WP3_RUNTIME", "Supply a nonempty explicit command vector.")
        _require(isinstance(runtime_identity, str) and bool(runtime_identity.strip())
                 and upstream_revision == UPSTREAM_REVISION and type(simulation) is bool,
                 "WP3_RUNTIME", "Supply an immutable runtime identity and the qualified upstream revision.")
        _require(type(timeout_seconds) in (int, float) and math.isfinite(timeout_seconds) and timeout_seconds > 0,
                 "WP3_RUNTIME", "Timeout must be a positive finite number.")
        self.argv = tuple(argv)
        self.runtime_identity = runtime_identity
        self.simulation = simulation
        self.timeout_seconds = timeout_seconds

    def descriptor(self) -> dict:
        command = []
        for item in self.argv:
            path = Path(item)
            command.append({"file_sha256": bytes_digest(path.read_bytes())} if path.is_file() else {"argument": item})
        return {"contract": "prelude.data-packaging@1", "implementation": "wp3-packer@1",
                "simulation": self.simulation, "configuration": {
                    "repository": UPSTREAM_REPOSITORY, "revision": UPSTREAM_REVISION,
                    "runtime_identity": self.runtime_identity, "command": command,
                    "text_view": "canonical-messages-and-tools-json@1",
                    "supported_operations": ["explicit-selection", "jsonl-sharding"],
                }}

    def package(self, store: ArtifactStore, records: list[dict], *, build_id: str,
                sidecars: list[dict], policy: dict, attempt_root: str | Path,
                annotation_ids: tuple[str, ...] = (), shard_size: int = 1000,
                input_simulation: bool = False) -> dict:
        """Validate policy/sidecars, execute upstream, and retain verified artifacts.

        Return ``records`` and ``report`` with the existing selection shape,
        plus stable ``package`` and per-attempt ``receipt`` artifact IDs. Keep
        receipts separate from scientific package identity. Repeated execution
        can reproduce the package while retaining distinct immutable attempts.
        """
        fields(policy, {"min_score", "deduplicate", "decontaminate", "require_lid", "languages"}, set(), "wp3.policy")
        _require(all(type(policy[name]) is bool for name in ("deduplicate", "decontaminate", "require_lid") if name in policy),
                 "WP3_POLICY", "Scan-selection switches must be explicit booleans.")
        _require("languages" not in policy or policy.get("require_lid") is True and isinstance(policy["languages"], list)
                 and all(isinstance(value, str) and bool(value) for value in policy["languages"]),
                 "WP3_POLICY", "Language selection requires require_lid=true and an explicit list of language strings.")
        _require(type(shard_size) is int and shard_size > 0 and type(input_simulation) is bool,
                 "WP3_POLICY", "Supply a positive document shard size and explicit simulation flag.")
        _require(isinstance(records, list) and bool(records)
                 and all(isinstance(row, dict) and isinstance(row.get("record_id"), str)
                         and bool(row["record_id"]) and isinstance(row.get("messages"), list)
                         and isinstance(row.get("tools"), list) for row in records),
                 "WP3_RECORDS", "Supply nonempty canonical records with string IDs, messages and tools.")
        _require(len({row["record_id"] for row in records}) == len(records),
                 "WP3_RECORDS", "Canonical source record IDs must be unique.")
        source = store.get(build_id)
        _require(source["kind"] == "canonical" and canonical_json(source["payload"].get("records")) == canonical_json(records),
                 "WP3_INPUT_BINDING", "Records differ from the retained canonical build.")
        _require(isinstance(sidecars, list) and all(isinstance(sidecar, dict)
                 and isinstance(sidecar.get("kind"), str) and type(sidecar.get("simulation")) is bool
                 for sidecar in sidecars), "WP3_ANNOTATIONS", "Sidecars require kind and explicit simulation fields.")
        _require(not annotation_ids or len(annotation_ids) == len(sidecars),
                 "WP3_ANNOTATIONS", "Annotation references must cover all supplied sidecars.")
        annotation_simulation = False
        for reference, sidecar in zip(annotation_ids, sidecars):
            annotation = store.get(reference)
            _require(annotation["kind"] == "annotation" and canonical_json(annotation["payload"].get("sidecar")) == canonical_json(sidecar),
                     "WP3_ANNOTATIONS", "Annotation reference differs from the supplied sidecar.", reference)
            annotation_simulation |= annotation["payload"]["simulation"]
        selected = select(records, sidecars, build_id=build_id, policy=policy)
        descriptor = self.descriptor()
        simulation = (self.simulation or input_simulation or source["payload"]["simulation"] or annotation_simulation
                      or selected["report"]["simulation"])
        selected["report"]["simulation"] = simulation
        envelopes = [{"id": row["record_id"], "text": canonical_json({"messages": row["messages"], "tools": row["tools"]}).decode(),
                      "canonical": deepcopy(row), "input_view_hash": input_view(row)} for row in records]
        kept = {row["record_id"] for row in selected["records"]}
        expected = [row for row in envelopes if row["id"] in kept]
        raw_input = b"".join(canonical_json(row) + b"\n" for row in envelopes)
        _require(len(raw_input) <= MAX_INPUT_BYTES, "WP3_INPUT_LIMIT", "Canonical envelopes exceed the bounded packaging limit.")
        metadata = {"name": "hub-canonical", "licenses": ["unknown"], "id": "id", "text": "text", "suffix": ".jsonl",
                    "source": {"rows": {}}, "release": {"default": {
                        "input": "source", "pack": "tree", "sample": "full", "shard": f"{shard_size}d", "scrub": [],
                        "block": [row["id"] for row in envelopes if row["id"] not in kept]}, "rows": {}}}
        request = {"schema_version": 1, "build_id": build_id, "descriptor": descriptor,
                   "policy": policy, "sidecars": sidecars, "annotation_ids": list(annotation_ids),
                   "shard_size_documents": shard_size, "simulation": simulation}
        inputs = {"collection/source/rows/records.jsonl": raw_input,
                  "collection/metadata.yaml": canonical_json(metadata), "request.json": canonical_json(request)}
        root = Path(attempt_root).absolute()
        _require(not any(path.is_symlink() for path in (root, *root.parents)),
                 "WP3_ATTEMPT_PATH", "Attempt storage cannot be under a symlink.")
        attempt_id = str(uuid4())
        directory = root / attempt_id
        directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        for name, data in inputs.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        commands = []
        receipt = {"schema_version": 1, "inputs": [build_id, *annotation_ids], "attempt_id": attempt_id,
                   "descriptor": descriptor, "simulation": simulation, "execution_simulation": self.simulation,
                   "verification_scope": "retained_bytes_and_claims_consistency", "producer_authenticated": False,
                   "started_at": datetime.now(timezone.utc).isoformat(), "commands": commands,
                   "request_digest": digest(request)}
        env = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
        env.update(CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                   PACKER_GIT_SHA=UPSTREAM_REVISION)
        receipt["execution"] = {"timeout_seconds": self.timeout_seconds, "environment_digest": digest(env),
                                "guards": {key: env[key] for key in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                                    "HIP_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PACKER_GIT_SHA")},
                                "slurm_environment_removed": True}
        try:
            for mode in ("lint", "release", "merge"):
                argv = [*self.argv, "--collection-dir", str(directory / "collection"), "--mode", mode]
                if mode != "lint":
                    argv += ["--workers", "1"]
                command = {"mode": mode, "argv": argv, "exit_code": None}
                commands.append(command)
                with (directory / f"{mode}.log").open("wb") as log:
                    result = subprocess.run(argv, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=self.timeout_seconds, check=False)
                command["exit_code"] = result.returncode
                _require(result.returncode == 0, "WP3_PROCESS", "Upstream packer command failed.", mode)
            evidence = _files(directory)
            _require(all(evidence.get(name) == data for name, data in inputs.items()),
                     "WP3_INPUT_MUTATION", "Packer changed its immutable request, metadata or source envelopes.")
            metrics, shards = _verify_outputs(evidence, envelopes, expected, shard_size, len(raw_input) * 2 + 4096)
            _require(self.descriptor() == descriptor, "WP3_RUNTIME_DRIFT", "Command bytes changed during packaging.")
            package = store.put("wp3_package", {"schema_version": 1, "inputs": [build_id, *annotation_ids],
                "descriptor": descriptor, "simulation": simulation, "population": build_id,
                "request": request, "records": selected["records"], "selection": selected["report"],
                "metrics": metrics, "shard_document_counts": [len(expected[i:i + shard_size]) for i in range(0, len(expected), shard_size)],
                "metrics_scope": "canonical-json observation text; output bytes refer to release-raw",
                "operation": "verified_explicit_selection_and_sharding"}, files=shards)
            receipt.update(status="succeeded", package=package, finished_at=datetime.now(timezone.utc).isoformat())
            receipt["inputs"].append(package)
            receipt_id = store.put("wp3_attempt", receipt, files=evidence)
            return {**selected, "package": package, "receipt": receipt_id}
        except (HubError, OSError, ValueError, KeyError, TypeError, zstandard.ZstdError, subprocess.TimeoutExpired) as exc:
            error = exc if isinstance(exc, HubError) else HubError("WP3_EXECUTION", str(exc))
            receipt.update(status="failed", error=error.as_dict(), finished_at=datetime.now(timezone.utc).isoformat())
            # Preserve both submitted inputs and observed regular bytes, including
            # offending metrics/shards. Links and devices are never imported.
            failed_files = {"submitted/" + name: data for name, data in inputs.items()}
            for path in sorted(directory.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    failed_files[path.relative_to(directory).as_posix()] = _read_regular(path)
            receipt_id = store.put("wp3_attempt", receipt, files=failed_files)
            raise HubError(error.code, error.message, error.location,
                           f"Failed attempt retained as {receipt_id}; inspect it before a fresh retry.") from exc
