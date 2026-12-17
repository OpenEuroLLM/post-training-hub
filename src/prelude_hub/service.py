"""Application use cases. Domain decisions stay independent of CLI and scheduler."""

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import asdict
from uuid import uuid4

import yaml

from .config import ARM_FIELDS, load_config, resolve_experiment
from .adapters import describe_adapters
from .data import annotate, canonicalize, clean, load_rows, select
from .errors import HubError
from .evaluation import (
    ShimEvaluationAdapter,
    compare_bundles,
    fixture_extractor,
    make_protocol,
    replay,
    validate_bundle,
)
from .execution import Site
from .identity import bytes_digest, digest
from .lineage import remaining
from .preparation import prepare
from .registration import registered_payload
from .store import ArtifactStore
from .verification import verification_operation
from .training import ShimTrainer, _request, rl_preflight, training_schedule, validate_prepared, validate_training_result


KINDS = {
    "run": "run",
    "run-request": "run_request",
    "model": "model",
    "recipe": "recipe",
    "framework": "framework",
    "suite": "suite",
    "build": "selection",
    "lock": "lock",
    "ckpt": "checkpoint",
    "eval": "evaluation",
    "compare": "comparison",
    "source": "source",
    "canonical": "canonical",
    "decision": "decision",
    "note": "note",
    "dataset-review": "dataset_review",
    "generation": "data_generation",
    "replacement": "data_transformation",
    "eval-run": "evaluation_run",
    "eval-request": "evaluation_request",
    "merge-run": "merge_run",
    "merge-request": "merge_request",
}


def implementation_identity() -> dict:
    # Test-player orchestration and optional source acquisition are not part of
    # executing an already-built scientific lock. Their outputs have their own
    # provenance; editing a test scenario must not invalidate a frozen run.
    code = {
        p.name: bytes_digest(p.read_bytes())
        for p in sorted(Path(__file__).parent.glob("*.py"))
        if p.name not in {"agent_lab.py", "sampling.py", "catalog.py"} and not p.name.startswith("lab_")
    }
    dependency_lock = Path(__file__).resolve().parents[2] / "uv.lock"
    if not dependency_lock.exists():
        raise HubError(
            "DEPENDENCY_LOCK",
            "The reproducible environment lock is missing.",
            str(dependency_lock),
            "Run from the reference checkout installed with uv sync --locked.",
        )
    return {
        "code_digest": digest(code),
        "dependency_digest": bytes_digest(dependency_lock.read_bytes()),
    }


def _validate_adapter_execution(result: dict, site: Site, input_ids: list[str], *, simulation: bool = True) -> None:
    execution = result.get("execution")
    if (
        not isinstance(execution, dict)
        or execution.get("state") != "completed"
        or type(execution.get("exit_code")) is not int or execution["exit_code"] != 0
        or execution.get("simulation") is not simulation
        or execution.get("site_id") != site.identity()
        or execution.get("input_ids") != input_ids
        or execution.get("missing_outputs") != []
    ):
        raise HubError("ADAPTER_EXECUTION", "Adapter evidence lacks a successful execution bound to the requested site and inputs.",
                       hint="Repair the adapter's execution receipt; a returned payload alone cannot establish success.")
    if execution.get("schema_version") == 2 or "allocation" in execution:
        from .execution_evidence import validate_allocation
        validate_allocation(execution.get("allocation"), execution)


class Hub:
    def __init__(self, workspace: str | Path, state: str | Path | None = None, *, trainer=None, evaluator=None, packager=None, preparer=None, allocation_id=None):
        self.workspace = Path(workspace).resolve()
        self.state = Path(state or self.workspace / ".hub")
        self._store = None
        self.packager = packager
        self.preparer = preparer
        self.allocation_id = allocation_id
        self.trainer = trainer if trainer is not None else ShimTrainer()
        self.evaluator = evaluator if evaluator is not None else ShimEvaluationAdapter()

    def register(self, kind: str, spec: dict) -> str:
        if kind == "dataset-review":
            from .admission import assess_admission
            spec = deepcopy(spec)
            for field, artifact_kind in (("source", "source"), ("canonical", "canonical")):
                if isinstance(spec.get(field), str):
                    spec[field] = self.resolve(spec[field], artifact_kind)
            assessment = assess_admission(spec)
            source = self.resolve(assessment["source"], "source")
            canonical = self.resolve(assessment["canonical"], "canonical")
            if self.store.get(canonical)["payload"]["source"] != source:
                raise HubError("ADMISSION_SOURCE", "The quality review source differs from the canonical build's source.", "source")
            return self.store.put("dataset_review", {"inputs": [source, canonical], "authored_config": spec,
                                                      "assessment": assessment, "simulation": True})
        return self.store.put(kind, registered_payload(kind, spec))

    def register_framework(self, path: Path) -> str:
        from .composition import load_adapters
        ports = load_adapters(path)
        return self.store.put("framework", {"schema_version": 1, "authored_config": load_config(path),
            "adapters": describe_adapters(ports["trainer"], ports["evaluator"]), "simulation": True})

    @verification_operation
    def evaluate(self, reference: str, suite: str, *, site: Site | None = None) -> dict:
        from .observation import evaluate
        return evaluate(self, reference, suite, site=site)

    @verification_operation
    def merge(self, parents: list[str], *, weights: list | None = None, site: Site | None = None, allow_partial: bool = False) -> dict:
        from .merging import merge_checkpoints
        return merge_checkpoints(self, parents, weights=weights, site=site, allow_partial=allow_partial)

    def _validate_lock_configuration(self, lock: dict) -> None:
        if lock.get("schema_version", 1) >= 2:
            if ("framework" in lock and lock.get("adapters") !=
                    self.store.get(self.resolve(lock["framework"], "framework"))["payload"]["adapters"]):
                raise HubError("ADAPTER_DRIFT", "Lock adapters differ from its registered framework.")
            from .settings import parameters
            expected = parameters(self.store.get(self.resolve(lock["train_recipe"], "recipe"))["payload"].get("parameters"))
            if lock.get("training_config") != expected:
                raise HubError("CONFIG_RECIPE_MISMATCH", "Frozen training settings differ from the retained recipe.", "training_config",
                               "Restore the original lock, or register the changed recipe and freeze a new experiment.")
            authored_arms = lock.get("experiment_arms", {})
            resolved = self.plan({"schema_version": 1, "experiment_id": lock.get("experiment_id"),
                "hypothesis": lock.get("hypothesis"), "baseline": authored_arms.get("baseline"),
                "treatment": authored_arms.get("treatment"), "allowed_diffs": lock.get("allowed_diffs"),
                "population_control": lock.get("population_control"), "purpose": lock.get("purpose"),
                "budget_control": lock.get("budget_control")})
            arms = resolved["arms"]
            if (lock.get("arm") not in arms or resolved["changes"] != lock.get("changes")
                    or any(lock.get(key) != arms[lock["arm"]].get(key) for key in ARM_FIELDS)):
                raise HubError("LOCK_INPUTS", "Frozen arm fields differ from the retained experiment controls.")
            dependencies = {arm[key] for arm in arms.values()
                            for key in ("data_build", "base_model", "train_recipe", "eval_suite", "framework") if key in arm}
            if not dependencies <= set(lock.get("inputs", [])):
                raise HubError("LOCK_INPUTS", "Retain both arms' inputs so population controls can be independently verified.")
            suite = self.store.get(self.resolve(lock["eval_suite"], "suite"))["payload"]
            model = self.store.get(self.resolve(lock["base_model"], "model"))["payload"]
            prepared = self.store.get(self.resolve(lock["data_build"], "selection"))["payload"]["preparation"]["receipt"]
            if lock.get("eval_protocol") != suite["protocol"]:
                raise HubError("LOCK_INPUTS", "Frozen evaluation protocol differs from its retained suite.")
            if "gpu_runtime" in model:
                if (lock.get("gpu_runtime") != digest(model["gpu_runtime"])
                        or lock["adapters"]["training"]["configuration"].get("gpu_runtime") != model["gpu_runtime"]):
                    raise HubError("GPU_RUNTIME_BINDING", "Frozen model and trainer runtime identities differ.")
            if any(lock.get(key) != model[key] or lock.get(key) != suite["protocol"][key]
                   or lock.get(key) != prepared[key] for key in ("tokenizer", "template")):
                raise HubError("LOCK_INPUTS", "Frozen model, suite and preparation identities disagree.")
            if lock.get("budget_report") != resolved["statistics"][lock["arm"]]:
                raise HubError("LOCK_INPUTS", "Frozen budget differs from the retained population and training schedule.")

    def _training_parent(self, parent: dict | None, continuation: str) -> dict | None:
        if parent is None:
            return None
        if "checkpoint" in parent:
            return parent["checkpoint"]
        if "model_state" in parent:
            from .merging import validate_merge
            result = validate_merge(self, parent)
            if continuation != "fork":
                raise HubError("resume_state_missing", "A merge has model state but no optimizer/scheduler state.",
                               hint="Use --continuation fork for a new training stage from merged weights.")
            return {"checkpoint_id": result["state_id"], "full_state": None, "simulation": True}
        raise HubError("MERGE_RUNTIME_UNAVAILABLE", "This checkpoint records ancestry only, without model state.",
                       hint="Create a weighted merge with hub merge before evaluation or a training fork.")

    def _admission(self, canonical: str, review: str | None) -> dict:
        if review is None:
            return {"status": "unreviewed", "final_candidate": False,
                    "reasons": ["Diagnostic CPU ablations only; complete dataset admission before proposing a training candidate."]}
        from .admission import assess_admission
        payload = self.store.get(self.resolve(review, "dataset_review"))["payload"]
        assessment = assess_admission(payload["authored_config"])
        if (assessment != payload["assessment"] or assessment["canonical"] != canonical
                or assessment["source"] != self.store.get(canonical)["payload"]["source"]
                or payload.get("inputs") != [assessment["source"], canonical]):
            raise HubError("ADMISSION_BINDING", "The dataset review is not bound to this canonical population.", canonical)
        return assessment

    def _lock_admission(self, lock: dict) -> dict:
        build = self.store.get(self.resolve(lock["data_build"], "selection"))["payload"]
        assessment = self._selection_admission(build)
        purpose = lock.get("purpose")
        if purpose not in ("ablation", "final_training") or lock.get("data_admission") != assessment:
            raise HubError("ADMISSION_LOCK", "The lock's admission claim differs from its retained dataset review.", "data_admission",
                           "Freeze from the actual selected build; changing a lock flag cannot qualify its data.")
        if purpose == "final_training" and not assessment["final_candidate"]:
            raise HubError("FINAL_DATA_INELIGIBLE", "Experiment-only or unreviewed data cannot enter final training.", "purpose")
        return assessment

    def _checkpoint_admission(self, checkpoint_id: str) -> list[dict]:
        """Re-derive inherited eligibility; a new clean dataset cannot wash out ancestry."""
        visited, active = {}, set()

        def visit(reference: str) -> tuple[str, list[dict]]:
            if reference in active:
                raise HubError("LINEAGE_CYCLE", "Checkpoint admission ancestry contains a cycle.", reference)
            if reference in visited:
                return visited[reference]
            active.add(reference)
            value = self.store.get(self.resolve(reference, "checkpoint"))["payload"]
            inherited = {}
            signatures = set()
            for parent in value["parents"]:
                signature, entries = visit(parent)
                signatures.add(signature)
                inherited.update({entry["checkpoint"]: entry for entry in entries})
            native = value.get("checkpoint")
            if native is None:
                if value.get("operation") != "weight_merge_simulation" or not inherited:
                    raise HubError("ADMISSION_ANCESTRY", "Checkpoint lacks a training lock or retained merge ancestry.", reference)
                signature = value.get("model_signature")
            else:
                lock_id = self.resolve(native["lock_id"], "lock")
                lock = self.store.get(lock_id)["payload"]
                assessment = self._lock_admission(lock)
                signature = digest({key: lock[key] for key in ("base_model", "tokenizer", "template")})
                start = value.get("start", {})
                if value["parents"] != ([start["parent"]] if start.get("parent") else []):
                    raise HubError("ADMISSION_ANCESTRY", "Checkpoint parents differ from its retained starting state.", reference)
                if lock["purpose"] == "final_training" and any(not entry["assessment"]["final_candidate"] for entry in inherited.values()):
                    raise HubError("FINAL_ANCESTRY_INELIGIBLE", "Final training inherits experiment-only or unreviewed data.", reference,
                                   "Start from an eligible checkpoint, or keep this descendant an ablation.")
                inherited[reference] = {"checkpoint": reference, "lock": lock_id, "assessment": assessment}
            if value.get("model_signature") != signature or any(item != signature for item in signatures):
                raise HubError("FORK_MODEL_MISMATCH", "Checkpoint ancestry crosses model/tokenizer/template families.", reference)
            active.remove(reference)
            visited[reference] = signature, list(inherited.values())
            return visited[reference]

        return visit(checkpoint_id)[1]

    def _continuation_admission(self, lock: dict, parent_id: str | None, continuation: str) -> None:
        if parent_id is None:
            return
        parent = self.store.get(parent_id)["payload"]
        if continuation == "fork" and parent.get("model_signature") != digest(
            {key: lock[key] for key in ("base_model", "tokenizer", "template")}
        ):
            raise HubError("FORK_MODEL_MISMATCH", "Parent weights belong to another model/tokenizer/template family.", parent_id,
                           "Fork with the parent's model binding, or start fresh from the newly registered base model.")
        ancestry = self._checkpoint_admission(parent_id)
        if lock["purpose"] == "final_training" and any(not entry["assessment"]["final_candidate"] for entry in ancestry):
            raise HubError("FINAL_ANCESTRY_INELIGIBLE", "Final training cannot inherit experiment-only or unreviewed data.", parent_id,
                           "Start from an eligible checkpoint, or keep this descendant an ablation.")

    @property
    def store(self) -> ArtifactStore:
        if self._store is None:
            self._store = ArtifactStore(self.state)
        return self._store

    def resolve(self, reference: str, kind: str | None = None) -> str:
        if reference.startswith("sha256:"):
            result = reference
        else:
            prefix_kind, separator, prefix = reference.partition(":")
            if not separator or prefix_kind not in KINDS or len(prefix) < 6:
                raise HubError(
                    "INVALID_REFERENCE",
                    "Use a full sha256 ID or a typed prefix of at least 6 characters.",
                    reference,
                )
            candidates = [
                item
                for item in self.store.list(KINDS[prefix_kind])
                if item["id"][7:].startswith(prefix)
            ]
            if len(candidates) != 1:
                raise HubError(
                    "AMBIGUOUS_REFERENCE",
                    f"Reference matches {len(candidates)} artifacts.",
                    reference,
                    "Use a longer prefix from hub status or hub inspect.",
                )
            result = candidates[0]["id"]
        actual = self.store.get(result)["kind"]
        if kind is not None and actual != kind:
            raise HubError("ARTIFACT_KIND", f"Expected {kind}, received {actual}.", reference)
        return result

    def build(
        self,
        path: Path,
        adapter: str,
        *,
        mapping: dict | None = None,
        cleaning: dict | None = None,
        recipe: dict | None = None,
        max_rows: int = 100,
        namespace: str | None = None,
        key_policy: str = "id",
    ) -> dict:
        from .data import _json

        if type(max_rows) is not int or max_rows <= 0 or not isinstance(key_policy, str) or key_policy not in {"id", "content"}:
            raise HubError("SOURCE_POLICY", "Use a positive row limit and key_policy id or content.")
        if not path.is_file() or path.is_symlink():
            raise HubError("SOURCE_FILE", "Build input must be a regular file, not a symlink.", str(path))
        with path.open("rb") as stream:
            source_bytes = stream.read(2_000_001)
        if len(source_bytes) > 2_000_000:
            raise HubError(
                "SAMPLE_TOO_LARGE",
                "Local samples are limited to 2 MB.",
                str(path),
                "Use a bounded subset; the build command never reads a full corpus.",
            )
        source_namespace = {
            "local_file_sha256": bytes_digest(source_bytes),
            "record_key": "id_or_immutable_file_row",
        }
        source_provenance = {
            "local_file": path.name,
            "sampling": {"method": "bounded_file", "limit": max_rows},
            "qualification": "sample-only",
        }
        envelope = _json(source_bytes, str(path)) if path.suffix.lower() == ".json" else None
        pinned = isinstance(envelope, dict) and set(envelope) == {"rows", "provenance"}
        if pinned:
            provenance = envelope["provenance"]
            if (
                not isinstance(provenance, dict)
                or not isinstance(envelope["rows"], list)
                or not isinstance(provenance.get("repo"), str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", provenance["repo"])
                or not isinstance(provenance.get("revision"), str)
                or not re.fullmatch(r"[0-9a-f]{40}", provenance["revision"])
                or not isinstance(provenance.get("file"), str)
                or "\\" in provenance["file"] or "\x00" in provenance["file"]
                or any(part in {"", ".", ".."} for part in provenance["file"].split("/"))
                or provenance.get("sample_digest") != digest(envelope["rows"])
            ):
                raise HubError("SOURCE_PROVENANCE", "Sampling envelope has missing or inconsistent immutable provenance.", str(path), "Verify repo, full revision, source file and sample_digest; do not substitute a mutable revision.")
            rows = envelope["rows"][:max_rows]
            source_provenance["upstream_sample"] = provenance
            source_namespace = {"repo": provenance["repo"], "revision": provenance["revision"], "file": provenance["file"], "record_key": key_policy}
        else:
            with TemporaryDirectory(prefix="hub-input-") as scratch:
                captured = Path(scratch) / path.name
                captured.write_bytes(source_bytes)
                rows = load_rows(captured, max_rows=max_rows)
        if namespace is not None:
            if not isinstance(namespace, str) or not re.fullmatch(r"[^@\s]+@(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})/[^/\s]+/[^/\s]+", namespace):
                raise HubError("SOURCE_NAMESPACE", "Namespace must pin dataset@revision/config/split.", "namespace", "Use a full 40-character commit or sha256:64-character digest; mutable names such as main are not accepted.")
            source_namespace = {"declared": namespace, "record_key": key_policy}
        explicit_identity = namespace is not None or pinned
        # Validate the complete mapping before using it to reason about identity.
        # The canonicalizer remains the single authority for column dispositions.
        canonicalize([], adapter, mapping=mapping)
        effective_mapping = {key: dict(value) for key, value in (mapping or {}).items()}
        if key_policy == "content":
            source_namespace["record_key"] = "raw_row_content_sha256@1"
            raw_keys = [digest(row) for row in rows]
            if len(set(raw_keys)) != len(raw_keys):
                raise HubError("DUPLICATE_SOURCE_KEY", "Content-key policy found identical source rows.", str(path), "Supply distinct stable upstream IDs to preserve duplicate rows as separate entities.")
            renamed_id = effective_mapping.get("rename", {}).get("id", "id")
            if renamed_id == "id" and "id" not in effective_mapping.get("omit", {}) and "id" not in effective_mapping.get("retain", {}):
                effective_mapping.get("rename", {}).pop("id", None)
                effective_mapping.setdefault("retain", {}).setdefault("id", "identity_source_id")
        records = canonicalize(rows, adapter, source_id=digest(source_namespace), file=path.name, mapping=effective_mapping or None)
        if explicit_identity and key_policy == "id":
            renames = effective_mapping.get("rename", {})
            id_fields = {key for key, target in renames.items() if target == "id"}
            if "id" not in renames:
                id_fields.add("id")
            if "id" in effective_mapping.get("retain", {}) or "id" in effective_mapping.get("omit", {}) or any(not any(key in row and str(row[key]) for key in id_fields) for row in rows):
                raise HubError("STABLE_SOURCE_KEY", "A dataset namespace requires a stable source ID on every row.", str(path), "Map the upstream ID to id, or explicitly choose --key-policy content. Local row positions are not stable dataset IDs.")
        if key_policy == "content":
            for record, raw_key in zip(records, raw_keys):
                record["source_locator"]["key"] = raw_key
                record["record_id"] = digest({"source_id": digest(source_namespace), "source_key": raw_key})
        source = self.store.put(
            "source",
            {
                "provenance": source_provenance,
                "namespace": source_namespace,
                "selected_rows": len(rows),
                "simulation": True,
            },
            files={path.name: source_bytes},
        )
        cleaned = clean(records, cleaning or {})
        canonical = self.store.put(
            "canonical",
            {
                "inputs": [source],
                "source": source,
                **({"schema_version": 2, "authored_recipe": deepcopy(recipe), "recipe_digest": digest(recipe)} if recipe is not None else {}),
                "adapter": adapter,
                "mapping": mapping,
                "cleaning": cleaned["report"],
                "records": cleaned["records"],
                "rejected": cleaned["rejected"],
                "simulation": True,
            },
        )
        return {"source": source, "canonical": canonical, "rows": len(cleaned["records"]),
                "rejected_rows": len(cleaned["rejected"]),
                "rejection_reasons": dict(Counter(reason for row in cleaned["rejected"] for reason in row["reasons"])),
                "identity_scope": "dataset" if explicit_identity else "source-file"}

    def select(self, canonical: str, judge: str | dict, threshold: float = 2, *, producer=None, review: str | None = None, preparation: dict | None = None, recipe: dict | None = None, suite: str | None = None) -> str:
        canonical = self.resolve(canonical, "canonical")
        if type(threshold) in (int, float):
            threshold = float(threshold)
        review = self.resolve(review, "dataset_review") if review else None
        admission = self._admission(canonical, review)
        if review and not admission["eligible_experiment"]:
            raise HubError("DATASET_NOT_ADMITTED", "The reviewed dataset is not eligible for an experiment.", review,
                           "Resolve quality and coverage findings; a license override cannot bypass missing or rejected quality evidence.")
        records = self.store.get(canonical)["payload"]["records"]
        sidecars, references = [], []
        scope = self.resolve(suite, "suite") if suite else None
        benchmarks = ({scope: [item["prompt"] for item in self.store.get(scope)["payload"]["protocol"]["items"]]}
                      if scope else {"fixture-screen-v1": ["protected benchmark exact text"]})
        for kind in ("dedup", "decontam"):
            sidecar = annotate(
                records,
                build_id=canonical,
                kind=kind,
                benchmarks=benchmarks,
            )
            sidecars.append(sidecar)
            payload = {"inputs": [canonical], "sidecar": sidecar, "simulation": True}
            if kind == "decontam":
                from .scan_evidence import capture_scan
                payload["inputs"] += [scope] if scope else []
                payload["scan_evidence"] = capture_scan(
                    records, canonical, sidecar, suite_id=scope,
                    protocol=self.store.get(scope)["payload"]["protocol"] if scope else None,
                )
            references.append(
                self.store.put(
                    "annotation", payload
                )
            )
        from .judging import judge_annotations
        judged = judge_annotations(self.store, records, build_id=canonical, judge=judge, producer=producer)
        sidecars.append(judged["sidecar"])
        references.append(judged["annotation"])
        policy = {"min_score": threshold, "deduplicate": True, "decontaminate": True}
        if self.packager is None:
            selected = select(records, sidecars, build_id=canonical, policy=policy)
        else:
            selected = self.packager.package(self.store, records, build_id=canonical,
                sidecars=sidecars, policy=policy, attempt_root=self.store.root / "packaging-attempts",
                annotation_ids=tuple(references), input_simulation=self.store.get(canonical)["payload"]["simulation"])
            references.append(selected["package"])
        prepared = (self.preparer.prepare if self.preparer else prepare)(selected["records"], preparation)
        return self.store.put(
            "selection",
            {
                "schema_version": 2,
                "inputs": [canonical, *references, *([review] if review else []), *([scope] if scope else [])],
                **({"authored_recipe": deepcopy(recipe), "recipe_digest": digest(recipe)} if recipe is not None else {}),
                "judge": self.store.get(judged["annotation"])["payload"]["judge"],
                "decontamination_suite": scope,
                "dataset_review": review,
                "admission": admission,
                "population": canonical,
                "records": selected["records"],
                "selection": selected["report"],
                **({"packaging": selected["package"], "packaging_adapter": self.packager.descriptor()} if self.packager else {}),
                **({"preparation_adapter": self.preparer.descriptor()} if self.preparer else {}),
                "preparation": prepared,
                "simulation": True,
                "decontamination_scope": scope or "fixture-screen-v1 only; not a corpus clean claim",
            },
        )

    def _selection_admission(self, build: dict) -> dict:
        if "mix_members" not in build:
            return self._admission(build["population"], build.get("dataset_review"))
        assessments = [self._selection_admission(self.store.get(self.resolve(item["selection"], "selection"))["payload"])
                       for item in build["mix_members"]]
        return {"status": "mixed", "final_candidate": all(a["final_candidate"] for a in assessments),
                "eligible_experiment": all(a.get("eligible_experiment", a.get("status") == "unreviewed") for a in assessments),
                "members": assessments,
                "reasons": sorted({reason for a in assessments for reason in a.get("reasons", [])})}

    def diff_data(self, left: str, right: str) -> dict:
        references = [self.resolve(ref) for ref in (left, right)]
        artifacts = [self.store.get(ref) for ref in references]
        if any(item["kind"] not in {"canonical", "selection"} for item in artifacts):
            raise HubError("DATA_DIFF", "Compare two canonical populations or selected builds.")
        members = [{row["record_id"]: row for row in item["payload"]["records"]} for item in artifacts]
        left_ids, right_ids = map(set, members)
        reasons = [dict(Counter(reason for row in item["payload"].get("rejected", []) for reason in row["reasons"]))
                   for item in artifacts]
        return {"left": references[0], "right": references[1], "left_rows": len(left_ids), "right_rows": len(right_ids),
                "added": sorted(right_ids - left_ids), "removed": sorted(left_ids - right_ids),
                "changed": sorted(row for row in left_ids & right_ids if members[0][row] != members[1][row]),
                "rejection_reasons": {"left": reasons[0], "right": reasons[1]}}

    def mix(self, members: list[dict], *, recipe: dict | None = None) -> str:
        if (not isinstance(members, list) or len(members) < 2
                or any(not isinstance(m, dict) or set(m) != {"selection", "weight"}
                       or not isinstance(m["selection"], str) or type(m["weight"]) is not int
                       or not 0 < m["weight"] <= 100 for m in members)):
            raise HubError("MIX_MEMBERS", "A mix requires at least two selection/weight entries; weights are integers from 1 to 100.")
        members = [{**m, "selection": self.resolve(m["selection"], "selection")} for m in members]
        if len({m["selection"] for m in members}) != len(members):
            raise HubError("MIX_MEMBERS", "Each selection may occur once; change its weight instead of duplicating it.")
        builds = [self.store.get(m["selection"])["payload"] for m in members]
        records = [r for b in builds for r in b["records"]]
        if not records or len({r["record_id"] for r in records}) != len(records):
            raise HubError("MIX_OVERLAP", "Mix members must have distinct source row identities and nonempty data.",
                           hint="Remove overlapping sources or select disjoint subsets; row duplication is not a weight.")
        policies = [b["preparation"]["receipt"]["policy"] for b in builds]
        if any(policy != policies[0] for policy in policies[1:]):
            raise HubError("MIX_PREPARATION", "Mix members must share one explicit preparation policy.")
        adapter = self.preparer.descriptor() if self.preparer else None
        if any(build.get("preparation_adapter") != adapter for build in builds):
            raise HubError("MIX_PREPARATION", "Mix members must use the currently bound preparation adapter.",
                           hint="Select every member with the same preparation adapter, then mix with that binding.")
        binding_keys = ("tokenizer", "template", "tokenizer_digest", "template_digest")
        bindings = [{key: build["preparation"]["receipt"].get(key) for key in binding_keys} for build in builds]
        if any(binding != bindings[0] for binding in bindings[1:]):
            raise HubError("MIX_PREPARATION", "Mix members must use identical tokenizer and template identities.")
        preparation = (self.preparer.prepare if self.preparer else prepare)(records, policies[0])
        if {key: preparation["receipt"].get(key) for key in binding_keys} != bindings[0]:
            raise HubError("MIX_PREPARATION", "The bound preparer differs from the members' retained tokenization.",
                           hint="Re-select the members under the intended tokenizer and template; existing tokens cannot be relabelled.")
        from .source_evidence import canonical_sources
        populations = [b["population"] for b in builds]
        sources = sorted({source for pop in populations for source in canonical_sources(self, self.store.get(pop)["payload"])})
        population = self.store.put("canonical", {"schema_version": 2, "operation": "mix", "inputs": populations,
            "sources": sources,
            "records": records, "rejected": [], "simulation": True})
        capacity = deepcopy(preparation["receipt"])
        # Interleave members, retaining inner weighted schedules and each original
        # source row. Weights multiply prepared examples, never source identities.
        preparation["examples"] = [{**row,
            "unweighted_variant_id": row.get("unweighted_variant_id", row["variant_id"]),
            "variant_id": digest({"member": member["selection"], "variant": row["variant_id"], "draw": draw})}
            for index in range(max(len(build["preparation"]["examples"]) for build in builds))
            for build, member in zip(builds, members)
            for row in build["preparation"]["examples"][index:index + 1]
            for draw in range(member["weight"])]
        examples = preparation["examples"]
        preparation["receipt"].update(examples_digest=digest(examples), example_count=len(examples),
            input_tokens=sum(e["input_tokens"] for e in examples), supervised_tokens=sum(e["supervised_tokens"] for e in examples))
        payload = {"schema_version": 2, "inputs": [population, *[m["selection"] for m in members]],
            "mix_members": members, "population": population, "records": records, "preparation": preparation,
            "unique_capacity": capacity, "selection": {"selected": len(records)}, "simulation": True,
            **({"preparation_adapter": adapter} if adapter is not None else {}),
            **({"authored_recipe": deepcopy(recipe), "recipe_digest": digest(recipe)} if recipe is not None else {})}
        payload["admission"] = self._selection_admission(payload)
        if not payload["admission"]["eligible_experiment"]:
            raise HubError("DATASET_NOT_ADMITTED", "A mix contains a rejected dataset; mixing cannot remove its admission restrictions.")
        return self.store.put("selection", payload)

    def plan(self, spec: dict) -> dict:
        resolved = resolve_experiment(spec)
        arms, builds = resolved["arms"], {}
        for name, arm in arms.items():
            for field, kind in (
                ("data_build", "selection"),
                ("base_model", "model"),
                ("train_recipe", "recipe"),
                ("eval_suite", "suite"),
            ):
                arm[field] = self.resolve(arm[field], kind)
            if "framework" in arm:
                arm["framework"] = self.resolve(arm["framework"], "framework")
            builds[name] = self.store.get(arm["data_build"])["payload"]
            if not builds[name]["records"]:
                raise HubError("EMPTY_SELECTION", "An ablation arm has no usable examples.", name)
        resolved["changes"] = resolve_experiment(
            {**spec, "baseline": arms["baseline"], "treatment": arms["treatment"]}
        )["changes"]
        if "framework" in resolved["changes"]:
            descriptors = [self.store.get(arm["framework"])["payload"]["adapters"] if "framework" in arm
                           else describe_adapters(self.trainer, self.evaluator) for arm in arms.values()]
            if descriptors[0] == descriptors[1]:
                raise HubError("NO_FRAMEWORK_TREATMENT", "Both arms resolve to the same adapter descriptors; choose a different framework implementation.")
        control = resolved["population_control"]
        if control == "same_canonical" and builds["baseline"]["population"] != builds["treatment"]["population"]:
            raise HubError("DIFFERENT_POPULATIONS", "Judge ablations must use the same pre-judge canonical population.")
        from .populations import check_populations
        population_changes = check_populations(self, arms, builds, control, final=resolved["purpose"] == "final_training")
        populations = {name: self.store.get(build["population"])["payload"] for name, build in builds.items()}
        from .source_evidence import canonical_sources, record_sources
        sources = {name: canonical_sources(self, population) for name, population in populations.items()}
        admissions = {name: self._selection_admission(build) for name, build in builds.items()}
        if resolved["purpose"] == "final_training" and any(not item["final_candidate"] for item in admissions.values()):
            raise HubError("FINAL_DATA_INELIGIBLE", "Final training requires admitted data in both arms; an experiment-only override is never sufficient.",
                           "purpose", "Inspect dataset reviews and use eligible sources, or keep this a diagnostic ablation.")
        statistics = {}
        for name, build in builds.items():
            preparation = build["preparation"]
            validate_prepared(preparation)
            scheduled, occurrences, _, _ = training_schedule(
                {
                    "lock": arms[name],
                    "prepared": preparation,
                    "continuation": "fresh",
                    "parent": None,
                    "attempt_id": "plan",
                }
            )
            statistics[name] = {
                "selected_rows": len(build["records"]),
                "unique_rows": len({r["record_id"] for r in build["records"]}),
                "scheduled_rows": len(scheduled),
                "scheduled_unique_rows": len({row["record_id"] for row in occurrences}),
                "supervised_tokens": sum(
                    sum(label != -100 for label in row["labels"]) for row in scheduled
                ),
                "input_tokens": sum(len(row["input_ids"]) for row in scheduled),
                "optimizer_steps": arms[name]["steps"],
                "repeat_factor": arms[name]["steps"] / build.get("unique_capacity", preparation["receipt"])["example_count"],
                "capacity": {
                    "prepared_examples": build.get("unique_capacity", preparation["receipt"])["example_count"],
                    "input_tokens": build.get("unique_capacity", preparation["receipt"])["input_tokens"],
                    "supervised_tokens": build.get("unique_capacity", preparation["receipt"])["supervised_tokens"],
                },
                "languages": dict(
                    Counter(r["declared_language"] or "unknown" for r in build["records"])
                ),
            }
            source_map = record_sources(self, populations[name])
            statistics[name]["sources"] = [{"source": source,
                "selected_rows": sum(source_map[r["record_id"]] == source for r in build["records"]),
                "scheduled_rows": sum(source_map[r["record_id"]] == source for r in scheduled),
                "input_tokens": sum(r["input_tokens"] for r in scheduled if source_map[r["record_id"]] == source),
                "supervised_tokens": sum(r["supervised_tokens"] for r in scheduled if source_map[r["record_id"]] == source)}
                for source in sources[name]]
            recipe = self.store.get(arms[name]["train_recipe"])["payload"]
            from .settings import parameters
            if any(len(row["input_ids"]) > parameters(recipe.get("parameters"))["sequence_length"] for row in preparation["examples"]):
                raise HubError("TRAINING_SEQUENCE_LENGTH", "Prepared examples exceed the recipe sequence_length.", name,
                               "Increase the explicit recipe budget or rebuild preparation; shims never silently truncate targets.")
            if (len({row.get("unweighted_variant_id", row["variant_id"]) for row in scheduled}) < len(scheduled)
                    and not recipe.get("allow_repetition", False)):
                raise HubError(
                    "INSUFFICIENT_CAPACITY",
                    "Budget exceeds unique examples without a repetition policy.",
                    name,
                    "Lower steps or explicitly permit repetition in the training recipe.",
                )
        unit = resolved["budget_control"]["matched_unit"]
        if statistics["baseline"][unit] != statistics["treatment"][unit]:
            raise HubError(
                "UNMATCHED_BUDGET",
                f"Arms differ in matched {unit}: {statistics['baseline'][unit]} versus {statistics['treatment'][unit]}.",
                "budget_control",
            )
        members = {
            name: {r["record_id"] for r in build["records"]} for name, build in builds.items()
        }
        return {
            **resolved,
            "statistics": statistics,
            "data_admission": admissions,
            "population": builds["baseline"]["population"],
            "populations": {name: build["population"] for name, build in builds.items()},
            "sources": sources,
            "population_changes": population_changes,
            "membership": {
                "shared": sorted(members["baseline"] & members["treatment"]),
                "baseline_only": sorted(members["baseline"] - members["treatment"]),
                "treatment_only": sorted(members["treatment"] - members["baseline"]),
            },
            "simulation": True,
            "claim": "CPU workflow qualification; scores are not model quality evidence.",
        }

    def freeze(self, spec: dict, *, spec_path: Path | None = None) -> dict:
        plan = self.plan(spec)
        implementation = implementation_identity()
        adapters = describe_adapters(self.trainer, self.evaluator)
        from .review import _source_checkout
        source_checkout = _source_checkout()
        from .settings import parameters
        home = self.store.get(plan["arms"]["baseline"]["base_model"])["payload"].get("home", "prelude/reference")
        if spec_path is not None:
            try:
                parts = spec_path.resolve().relative_to(self.workspace / "models").parts
            except ValueError as exc:
                raise HubError("MODEL_HOME", "Experiment files belong under models/<line>/<release>/experiments/.", str(spec_path)) from exc
            if len(parts) != 4 or parts[2] != "experiments":
                raise HubError("MODEL_HOME", "Use models/<line>/<release>/experiments/<name>.yaml.", str(spec_path))
            home = "/".join(parts[:2])
        if not isinstance(home, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", home):
            raise HubError("MODEL_HOME", "A model home must be <line>/<release>.", str(home))
        for name, arm in plan["arms"].items():
            receipt = self.store.get(arm["data_build"])["payload"]["preparation"]["receipt"]
            model = self.store.get(arm["base_model"])["payload"]
            if any(receipt.get(key) != model[key] for key in ("tokenizer", "template")):
                raise HubError("PREPARATION_BINDING", "Prepared examples do not use the frozen model's tokenizer and template.", name,
                               "Rebuild preparation for this model; matching evaluation settings cannot relabel existing training tokens.")
        locks = {}
        for name, arm in plan["arms"].items():
            suite = self.store.get(arm["eval_suite"])["payload"]
            model = self.store.get(arm["base_model"])["payload"]
            if any(suite["protocol"][key] != model[key] for key in ("tokenizer", "template")):
                raise HubError(
                    "EVAL_TEMPLATE_MISMATCH",
                    "The evaluation tokenizer/template differs from the frozen model.",
                    name,
                    "Create a suite with the model's tokenizer and template, then freeze again.",
                )
            lock = {
                **arm,
                "schema_version": 2,
                "source_checkout": source_checkout,
                "training_config": parameters(self.store.get(arm["train_recipe"])["payload"].get("parameters")),
                "population_control": plan["population_control"],
                "experiment_id": plan["experiment_id"],
                "model_home": home,
                "arm": name,
                "hypothesis": plan["hypothesis"],
                "purpose": plan["purpose"],
                "data_admission": plan["data_admission"][name],
                "spec_digest": plan["spec_digest"],
                "adapters": self.store.get(arm["framework"])["payload"]["adapters"] if "framework" in arm else adapters,
                "experiment_arms": plan["arms"],
                "changes": plan["changes"],
                "allowed_diffs": plan["allowed_diffs"],
                "budget_control": plan["budget_control"],
                "eval_protocol": suite["protocol"],
                "tokenizer": model["tokenizer"],
                "template": model["template"],
                **implementation,
                "inputs": sorted({member[key] for member in plan["arms"].values()
                                  for key in ("data_build", "base_model", "train_recipe", "eval_suite", "framework") if key in member}),
                "simulation": True,
                "budget_report": plan["statistics"][name],
            }
            runtime = model.get("gpu_runtime")
            if runtime is not None:
                configured = lock["adapters"]["training"]["configuration"].get("gpu_runtime")
                if configured != runtime:
                    raise HubError("GPU_RUNTIME_BINDING", "The model's pinned runtime differs from the configured trainer.", name)
                lock["gpu_runtime"] = digest(runtime)
            locks[name] = self.store.put("lock", lock)
        return {"locks": locks, "plan": plan}

    @staticmethod
    def _restoration_hint(lock: dict) -> str:
        source = lock.get("source_checkout", {})
        commit = source.get("commit")
        if commit and source.get("tracked_dirty") is False and source.get("untracked_code") is False:
            return f"Restore commit {commit}: git worktree add <directory> {commit}; run uv sync --locked there, then resume with the same --state and lock. Fork under a new lock for changed science."
        return "This lock has no clean restorable Git commit. Restore its original retained checkout and uv.lock, or freeze a new experiment and fork; a commit alone cannot restore uncommitted code."

    @verification_operation
    def run(
        self,
        reference: str,
        *,
        scheduler: str = "local",
        site: Site | None = None,
        fault: str | None = None,
        granularity: str = "row",
        parent: str | None = None,
        continuation: str = "fresh",
        stop_after_steps: int | None = None,
    ) -> dict:
        lock_id = self.resolve(reference, "lock")
        lock = {**self.store.get(lock_id)["payload"], "lock_id": lock_id}
        configured_adapters = describe_adapters(self.trainer, self.evaluator)
        if lock.get("adapters") != configured_adapters:
            differences = "; ".join(f"{role}: expected {digest(lock.get('adapters', {}).get(role))}, configured {digest(value)}"
                                    for role, value in configured_adapters.items() if lock.get("adapters", {}).get(role) != value)
            raise HubError("ADAPTER_DRIFT", "Configured bridges differ from the lock. " + differences, lock_id,
                           "Use --adapters FILE with the original bridges to reproduce, or freeze a new experiment for this adapter change.")
        if any(lock.get(key) != value for key, value in implementation_identity().items()):
            raise HubError(
                "IMPLEMENTATION_DRIFT",
                "Code or dependency lock changed after this experiment was frozen.",
                lock_id,
                self._restoration_hint(lock),
            )
        self._lock_admission(lock)
        self._validate_lock_configuration(lock)
        build = self.store.get(lock["data_build"])["payload"]
        directory = site.work_root if site else self.store.root / "work"
        site = site or Site("reference-" + scheduler, directory, self.store.root, scheduler)
        parent_id = self.resolve(parent, "checkpoint") if parent else None
        parent_wrapper = self.store.get(parent_id)["payload"] if parent_id else None
        parent_payload = self._training_parent(parent_wrapper, continuation)
        self._continuation_admission(lock, parent_id, continuation)
        execution_options = {"site": deepcopy(site)}
        if site.scheduler == "slurm":
            from .execution import SlurmAllocationBackend
            if self.allocation_id is None:
                raise HubError("SLURM_ALLOCATION", "Supply --allocation JOB_ID for your running single-node allocation.")
            execution_options = {"backend": SlurmAllocationBackend(site, self.allocation_id)}
        elif self.allocation_id is not None:
            raise HubError("SLURM_ALLOCATION", "An allocation ID requires an explicit Slurm site.")
        training_options = {}
        real_training = not configured_adapters["training"]["simulation"]
        real_evaluation = not configured_adapters["evaluation"]["simulation"]
        if real_training and parent_id:
            from .gpu_adapters import retained_checkpoint
            training_options["parent_directory"] = retained_checkpoint(self.store, parent_id)
        if stop_after_steps is not None:
            if not real_training:
                raise HubError("GPU_STOP_LIMIT", "Use --stop-after-steps with a real GPU trainer; CPU faults use --fault partial.")
            training_options["stop_after_steps"] = stop_after_steps
        start = {"parent": parent_id, "continuation": continuation, "granularity": granularity}
        origin = parent_wrapper.get("origin", parent_wrapper["start"]) if continuation == "resume" and parent_wrapper else start
        run_identity = digest({"lock": lock_id, **start})
        lock = {**lock, "run_identity": run_identity, "starting_state": start}
        site_config = asdict(site)
        site_config["work_root"], site_config["storage_root"] = (
            str(site.work_root),
            str(site.storage_root),
        )
        for field in ("modules", "container_options", "container_binds"):
            site_config[field] = list(getattr(site, field))
        site_config["schema_version"] = 1
        request_id = self.store.put(
            "run_request",
            {
                "request_id": uuid4().hex,
                "schema_version": 2,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "inputs": [lock_id, *([parent_id] if parent_id else [])],
                "lock": lock_id,
                "site": site.identity(),
                "site_config": site_config,
                "start": start,
                "origin": origin,
                "run_identity": run_identity,
                **({"operational": {"stop_after_steps": stop_after_steps}} if stop_after_steps is not None else {}),
                "simulation": True,
            },
        )
        checkpoint = None
        try:
            training = self.trainer.run(
                deepcopy(lock),
                deepcopy(build["preparation"]),
                directory,
                **execution_options,
                **training_options,
                fault=fault,
                granularity=granularity,
                parent=deepcopy(parent_payload),
                continuation=continuation,
            )
            if not isinstance(training, dict) or not isinstance(training.get("attempt_id"), str) or not training["attempt_id"]:
                raise HubError("ADAPTER_TRAINING_EVIDENCE", "The trainer returned no identifiable runtime attempt.")
            expected_request = _request(lock, build["preparation"], training["attempt_id"], granularity,
                                        parent_payload, continuation, fault, not real_training)
            validate_training_result(expected_request, {
                key: value for key, value in training.items() if key not in {"execution", "attempt_directory"}
            })
            _validate_adapter_execution(training, site, [lock_id, expected_request["preparation_id"]], simulation=not real_training)
            counters = ("committed_steps", "input_tokens", "supervised_tokens")
            prior = parent_wrapper.get("total_consumption", parent_wrapper["consumption"]) if continuation == "resume" and parent_wrapper else {}
            total_consumption = {key: training["consumption"][key] + prior.get(key, 0) for key in counters}
            complete = total_consumption["committed_steps"] == lock["steps"]
            parents = [parent_id] if parent_id else []
            checkpoint_files = None
            if real_training:
                from .gpu_adapters import checkpoint_paths
                checkpoint_files = checkpoint_paths(training)
            checkpoint = (self.store.put_paths if real_training else self.store.put)(
                "checkpoint",
                {
                    "inputs": [lock_id, request_id, *parents],
                    "parents": parents,
                    "checkpoint": training["checkpoint"],
                    "consumption": training["consumption"],
                    "planned_steps": lock["steps"],
                    "complete": complete,
                    "total_consumption": total_consumption,
                    "start": start,
                    "origin": origin,
                    "run_identity": run_identity,
                    "model_signature": digest(
                        {key: lock[key] for key in ("base_model", "tokenizer", "template")}
                    ),
                    "simulation": True,
                },
                files=checkpoint_files,
            )
            if not complete:
                receipt = self.store.put(
                    "run",
                    {
                        "inputs": [request_id, lock_id, checkpoint],
                        "request": request_id,
                        "lock": lock_id,
                        "checkpoint": checkpoint,
                        "state": "incomplete",
                        "training": training,
                        "simulation": True,
                    },
                )
                return {
                    "run": receipt,
                    "lock": lock_id,
                    "checkpoint": checkpoint,
                    "state": "incomplete",
                    "simulation": True,
                    "next": "Resume from this checkpoint to finish the frozen total step target, or retry from the original start. This partial checkpoint is not comparison evidence.",
                }
            evaluation_options = {}
            if real_evaluation:
                from .gpu_adapters import retained_checkpoint
                evaluation_options["checkpoint_directory"] = retained_checkpoint(self.store, checkpoint)
            evaluated = self.evaluator.run(
                deepcopy(lock), deepcopy(training["checkpoint"]), directory,
                **execution_options, **evaluation_options,
            )
            validate_bundle(evaluated)
            if (evaluated["lock_id"] != lock_id
                    or evaluated["checkpoint_id"] != training["checkpoint"]["checkpoint_id"]
                    or evaluated["data_build"] != lock["data_build"]
                    or evaluated["simulation"] is not (not real_evaluation)
                    or evaluated["effective"]["protocol"] != lock["eval_protocol"]):
                raise HubError("ADAPTER_EVALUATION_BINDING", "Evaluator returned evidence for different frozen inputs or protocol.")
            _validate_adapter_execution(evaluated, site, [lock_id, training["checkpoint"]["checkpoint_id"]], simulation=not real_evaluation)
            evaluation_attachments = None
            if real_evaluation:
                from .gpu_adapters import evaluation_files
                evaluation_attachments = evaluation_files(evaluated)
            evaluation = self.store.put(
                "evaluation",
                {
                    "inputs": [lock_id, checkpoint],
                    "bundle": evaluated,
                    "simulation": True,
                    "data_build": lock["data_build"],
                    "checkpoint": checkpoint,
                    "planned_steps": lock["steps"],
                    "committed_steps": total_consumption["committed_steps"],
                    "training_consumption": total_consumption,
                    "start": start,
                    "origin": origin,
                    "run_identity": run_identity,
                },
                files=evaluation_attachments,
            )
            receipt = self.store.put(
                "run",
                {
                    "inputs": [request_id, lock_id, checkpoint, evaluation],
                    "request": request_id,
                    "lock": lock_id,
                    "state": "succeeded",
                    "checkpoint": checkpoint,
                    "evaluation": evaluation,
                    "training": training,
                    "simulation": True,
                },
            )
        except Exception as exc:
            failure = (
                exc
                if isinstance(exc, HubError)
                else HubError(
                    "ADAPTER_FAILURE",
                    f"{type(exc).__name__}: {exc}",
                    request_id,
                    "Inspect the retained worker evidence; retry creates a separate attempt.",
                )
            )
            self.store.put(
                "run",
                {
                    "inputs": [request_id, lock_id, *([checkpoint] if checkpoint else [])],
                    "request": request_id,
                    "lock": lock_id,
                    "state": "failed",
                    "error": failure.as_dict(),
                    **({"checkpoint": checkpoint, "training": training} if checkpoint else {}),
                    "simulation": True,
                },
            )
            raise failure from exc
        return {
            "run": receipt,
            "lock": lock_id,
            "checkpoint": checkpoint,
            "evaluation": evaluation,
            "state": "succeeded",
            "simulation": True,
        }

    @verification_operation
    def retry(self, reference: str, **site_override) -> dict:
        prior = self.store.get(self.resolve(reference, "run"))["payload"]
        request = self.store.get(prior["request"])["payload"]
        start = request["start"]
        binding = site_override or {"site": Site.from_dict(request["site_config"])}
        return self.run(
            prior["lock"],
            parent=start["parent"],
            continuation=start["continuation"],
            granularity=start["granularity"],
            **request.get("operational", {}),
            **binding,
        )

    def note(self, scope: str, decision: str, reason: str) -> dict:
        if not scope or decision not in {"defer", "blocked", "observation"} or not reason.strip():
            raise HubError(
                "INVALID_NOTE", "Supply a scope, decision (defer/blocked/observation) and reason."
            )
        note_id = self.store.put(
            "note",
            {
                "scope": scope,
                "decision": decision,
                "reason": reason,
                "note_id": uuid4().hex,
                "simulation": True,
                "effect": "records uncertainty; does not advance a recommendation",
            },
        )
        return {
            "note": note_id,
            "scope": scope,
            "decision": decision,
            "next": "Continue investigating; promotion still requires eligible comparison evidence.",
        }

    @verification_operation
    def comparison_payload(self, left: str, right: str) -> dict:
        ids = [self.resolve(item, "evaluation") for item in (left, right)]
        payloads = [self.store.get(item)["payload"] for item in ids]
        if any(item.get("mode") == "observational" for item in payloads):
            raise HubError("OBSERVATIONAL_COMPARISON", "Independent checkpoint evaluations are observational; author a paired experiment for controlled comparisons.")
        comparison = compare_bundles(*(item["bundle"] for item in payloads))
        if not comparison["simulation"] and any(item["simulation"] for item in payloads):
            comparison["execution_simulation"] = False
            comparison["simulation"] = True
            comparison["claim"] = "Real model execution in a diagnostic campaign; inherited synthetic or unqualified inputs cannot establish release quality."
            for qualification in comparison["qualification"]:
                qualification.update(scientific_evidence=False, claim=comparison["claim"])
        locks = [
            self.store.get(self.resolve(item["bundle"]["lock_id"], "lock"))["payload"]
            for item in payloads
        ]
        shared = (
            "model_home",
            "purpose",
            "experiment_id",
            "spec_digest",
            "hypothesis",
            "experiment_arms",
            "changes",
            "allowed_diffs",
            "budget_control",
            "code_digest",
            "dependency_digest",
            "tokenizer",
            "template",
            "eval_protocol",
        )
        if any(lock.get("schema_version", 1) >= 2 for lock in locks):
            shared = (*shared, "population_control")
        if (
            any(key not in lock for key in shared for lock in locks)
            or any(locks[0][key] != locks[1][key] for key in shared)
            or {lock.get("arm") for lock in locks} != {"baseline", "treatment"}
            or comparison["checkpoints"][0] == comparison["checkpoints"][1]
        ):
            raise HubError(
                "INCOMPARABLE_ARMS",
                "A controlled comparison requires distinct baseline and treatment checkpoints from the same frozen experiment.",
                "comparison",
                "Run both locks from one freeze; compare generations in separately authored experiments.",
            )
        if "framework" not in locks[0].get("changes", []) and locks[0]["adapters"] != locks[1]["adapters"]:
            raise HubError("INCOMPARABLE_ARMS", "Adapters changed without a declared framework ablation.")
        if "framework" in locks[0].get("changes", []) and locks[0]["adapters"] == locks[1]["adapters"]:
            raise HubError("NO_FRAMEWORK_TREATMENT", "A framework comparison requires different adapter descriptors.")
        for lock in locks:
            if "framework" in lock and lock["adapters"] != self.store.get(self.resolve(lock["framework"], "framework"))["payload"]["adapters"]:
                raise HubError("ADAPTER_DRIFT", "Lock adapters differ from its registered framework.")
        actual_changes = [key for key in sorted(ARM_FIELDS) if locks[0].get(key) != locks[1].get(key)]
        if (
            actual_changes != locks[0]["changes"]
            or set(actual_changes) != set(locks[0]["allowed_diffs"])
            or not actual_changes
            or any(
                {key: lock[key] for key in ARM_FIELDS if key in lock} != lock["experiment_arms"].get(lock["arm"])
                for lock in locks
            )
            or any(
                item["bundle"]["data_build"] != item["data_build"]
                or item["data_build"] != lock["data_build"]
                for item, lock in zip(payloads, locks)
            )
        ):
            raise HubError(
                "UNCONTROLLED_ABLATION",
                "Runtime arm differences do not match the frozen scientific choices.",
                "comparison",
                "Restore the locked inputs or author and freeze a new experiment.",
            )
        for lock in locks:
            self._lock_admission(lock)
            self._validate_lock_configuration(lock)
        if (
            any(
                type(item.get("planned_steps")) is not int
                or item["planned_steps"] != lock["steps"]
                or item.get("committed_steps") != item["planned_steps"]
                or not isinstance(item.get("training_consumption"), dict)
                or any(
                    type(item["training_consumption"].get(key)) is not int
                    or item["training_consumption"][key] < 0
                    for key in ("committed_steps", "input_tokens", "supervised_tokens")
                )
                or item["training_consumption"]["committed_steps"] != item["committed_steps"]
                or not isinstance(item.get("start"), dict)
                or not isinstance(item.get("checkpoint"), str)
                for item, lock in zip(payloads, locks)
            )
            or payloads[0].get("origin", payloads[0]["start"]) != payloads[1].get("origin", payloads[1]["start"])
        ):
            raise HubError(
                "INCOMPARABLE_EXECUTION",
                "Both arms must commit their planned budget from the same starting state.",
                "comparison",
                "Inspect completion and parent/continuation evidence; run matched complete arms.",
            )
        checkpoints = [
            self.store.get(self.resolve(item["checkpoint"], "checkpoint"))["payload"]
            for item in payloads
        ]
        if any(
            checkpoint.get("complete") is not True
            or not isinstance(checkpoint.get("checkpoint"), dict)
            or checkpoint["checkpoint"].get("checkpoint_id") != item["bundle"]["checkpoint_id"]
            or checkpoint["checkpoint"].get("lock_id") != item["bundle"]["lock_id"]
            or checkpoint.get("planned_steps") != item["planned_steps"]
            or checkpoint.get("start") != item["start"]
            or checkpoint.get("run_identity") != item.get("run_identity")
            or checkpoint.get("total_consumption") != item["training_consumption"]
            or checkpoint.get("origin") != item.get("origin")
            for checkpoint, item in zip(checkpoints, payloads)
        ):
            raise HubError(
                "CHECKPOINT_EVIDENCE_MISMATCH",
                "Evaluation commitment and starting-state evidence differs from its retained checkpoint.",
                "comparison",
                "Repair the producing adapter; do not infer missing checkpoint evidence.",
            )
        comparison["data_builds"] = [item["data_build"] for item in payloads]
        budgets = [lock["budget_report"] for lock in locks]
        realized = [
            {
                "optimizer_steps": item["training_consumption"]["committed_steps"],
                "scheduled_rows": item["training_consumption"]["committed_steps"],
                "selected_rows": budget["selected_rows"],
                "input_tokens": item["training_consumption"]["input_tokens"],
                "supervised_tokens": item["training_consumption"]["supervised_tokens"],
            }
            for item, budget in zip(payloads, budgets)
        ]
        unit = locks[0]["budget_control"]["matched_unit"]
        if realized[0][unit] != realized[1][unit]:
            raise HubError(
                "UNMATCHED_REALIZED_BUDGET",
                f"Committed arms differ in matched {unit}: {realized[0][unit]} versus {realized[1][unit]}.",
                "comparison",
                "Inspect sampler offsets and retained consumption; plan and run matched exposure.",
            )
        comparison["purpose"] = locks[0]["purpose"]
        comparison["data_admission"] = [lock["data_admission"] for lock in locks]
        comparison["ancestry_data_admission"] = [self._checkpoint_admission(item["checkpoint"]) for item in payloads]
        comparison["final_data_candidate"] = [all(entry["assessment"]["final_candidate"] for entry in entries)
                                                for entries in comparison["ancestry_data_admission"]]
        comparison["experiment_id"] = locks[0]["experiment_id"]
        comparison["model_home"] = locks[0]["model_home"]
        comparison["spec_digest"] = locks[0]["spec_digest"]
        comparison["realized_changes"] = {
            key: {lock["arm"]: lock[key] for lock in locks} for key in actual_changes
        }
        comparison["starting_state"] = payloads[0].get("origin", payloads[0]["start"])
        comparison["budget_control"] = locks[0]["budget_control"]
        comparison["training_budgets"] = budgets
        comparison["realized_training_budgets"] = realized
        comparison["unmatched_quantities"] = sorted(
            {key for key in budgets[0] if budgets[0][key] != budgets[1][key]}
            | {key for key in realized[0] if realized[0][key] != realized[1][key]}
        )
        # Imported and repaired evaluations must reach independently validated
        # run evidence before they can influence comparisons or recommendations.
        from .review import validate_evaluation_evidence
        _, _, successful_runs = validate_evaluation_evidence(self, ids)
        if all("training_config" in lock for lock in locks):
            retained = [self.store.get(reference)["payload"] for reference in successful_runs]
            effective = [next(run["training"]["configuration_receipt"]["effective"] for run in retained
                              if run.get("checkpoint") == item["checkpoint"]) for item in payloads]
            comparison["effective_training_configuration"] = {lock["arm"]: value for lock, value in zip(locks, effective)}
            comparison["effective_training_parameters_equal"] = effective[0] == effective[1]
        if any(lock.get("schema_version", 1) >= 2 for lock in locks):
            comparison["schema_version"] = 2
            comparison["candidates"] = [{"arm": lock["arm"], "lock": item["bundle"]["lock_id"],
                "checkpoint": item["checkpoint"], "data_build": lock["data_build"], "evaluation": reference}
                for lock, item, reference in zip(locks, payloads, ids)]
        return {**comparison, "inputs": ids}

    @verification_operation
    def compare(self, left: str, right: str) -> dict:
        payload = self.comparison_payload(left, right)
        artifact = self.store.put("comparison", payload)
        return {"comparison": artifact, **payload}

    @verification_operation
    def recommend(self, scope: str, target: str, evidence: list[str], rationale: str,
                  *, expected: str | None = None, action: str = "promote") -> str:
        match = re.fullmatch(r"simulation/([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)/(sft|rl|eval|data)", scope)
        if not match:
            raise HubError("UNKNOWN_SCOPE", "Use simulation/<model-line>/<release>/<sft|rl|eval|data>.", scope)
        target = self.resolve(target)
        if self.store.get(target)["kind"] not in {"selection", "lock", "checkpoint"}:
            raise HubError("DECISION_TARGET", "Choose a data build, arm lock or checkpoint from the comparison.", target)
        evidence = [self.resolve(item, "comparison") for item in evidence]
        expected = self.resolve(expected, "decision") if expected else None
        for reference in evidence:
            item = self.store.get(reference)["payload"]
            inputs = item.get("inputs", [])
            if not isinstance(inputs, list) or len(inputs) != 2:
                raise HubError("INELIGIBLE_EVIDENCE", "Comparison is missing its evaluation inputs.", reference)
            verified = self.comparison_payload(*inputs)
            if item != verified:
                raise HubError("INELIGIBLE_EVIDENCE", "Comparison claims differ from retained execution evidence.", reference)
            if verified["model_home"] != match[1]:
                raise HubError("EVIDENCE_OUT_OF_SCOPE", "Comparison belongs to a different model release.", scope,
                               "Run and compare an experiment under the target model's release home.")
        return self.store.decide(scope, target, evidence, rationale, expected=expected, action=action)

    def replay(self, reference: str, repair: str, changes: dict | None = None) -> dict:
        original = self.resolve(reference, "evaluation")
        payload = self.store.get(original)["payload"]
        required = {
            "checkpoint",
            "planned_steps",
            "committed_steps",
            "start",
            "run_identity",
            "training_consumption",
            "origin",
        }
        if payload.get("mode") == "observational":
            required = {"subject", "suite", "evaluation_spec", "bundle"}
        if required - set(payload):
            raise HubError(
                "EVAL_BINDING_MISSING",
                "Evaluation lacks required execution bindings: "
                + ", ".join(sorted(required - set(payload))),
                original,
                "Retain this diagnostic bundle; import its original checkpoint and runtime evidence before canonical repair.",
            )
        if payload["bundle"]["simulation"] is not True:
            raise HubError("UNQUALIFIED_PRODUCER", "Real evaluation repairs require a qualified producer outside this CPU controller.", original)
        options = {}
        registered = {
            "judge": {"fixture-judge-v1": lambda view, item: {"status": "ok", "value": int(view == item["expected"])},
                      "fixture-judge-v2": lambda view, item: {"status": "ok", "value": int(view.strip().casefold() == item["expected"].strip().casefold())}},
            "scorer": {"fixture-exact-match-v1": lambda verdict: float(verdict["value"]),
                       "fixture-score-v2": lambda verdict: round(float(verdict["value"]), 6)},
        }
        for role, adapters in registered.items():
            name = (changes or {}).get(role, payload["bundle"]["effective"]["protocol"][role])
            if name not in adapters:
                raise HubError("REPAIR_ADAPTER_UNAVAILABLE", f"The named {role} is not registered.", f"changes.{role}",
                               "Registered CPU adapters: " + ", ".join(adapters))
            options[role] = adapters[name]
        if repair == "extraction":
            if (changes or {}).get("extractor", "fixture-channel-parser-v1") != "fixture-channel-parser-v1":
                raise HubError("EXTRACTOR_UNAVAILABLE", "The named extractor is not registered.",
                               "changes.extractor", "Use fixture-channel-parser-v1, the registered CPU extraction adapter.")
            protocol = payload["bundle"]["effective"]["protocol"]
            options["extractor"] = partial(
                fixture_extractor, prompt_prefilled_reasoning=protocol["prompt_prefilled_reasoning"]
            )
            changes = {**(changes or {}), "extractor": "fixture-channel-parser-v1"}
        bundle = replay(payload["bundle"], repair, changes=changes, **options)
        result = self.store.put("evaluation", {**payload, "inputs": [original],
                                                "bundle": bundle, "simulation": bundle["simulation"]})
        return {"evaluation": result, "parent": original, "repair": repair,
                "mode": payload.get("mode", "controlled")}

    @verification_operation
    def remaining(self, checkpoint: str, population: str, policy: str = "report") -> dict:
        checkpoint = self.resolve(checkpoint, "checkpoint")
        population = self.resolve(population, "canonical")
        canonical = self.store.get(population)["payload"]

        def source_namespaces(canonical_payload):
            from .source_evidence import canonical_sources
            return [self.store.get(source)["payload"].get("namespace", {})
                    for source in canonical_sources(self, canonical_payload)]

        def source_file_scoped(canonical_payload):
            return any(not namespace or "local_file_sha256" in namespace for namespace in source_namespaces(canonical_payload))

        def namespace_scheme(namespace):
            if "declared" in namespace:
                dataset, pinned = namespace["declared"].split("@", 1)
                revision = pinned.split("/", 1)[0]
                return (dataset, revision), "declared", namespace["record_key"]
            if "repo" in namespace:
                return (namespace["repo"], namespace["revision"]), "sample-file", namespace["record_key"]
            return None

        target_schemes = [namespace_scheme(namespace) for namespace in source_namespaces(canonical)]

        ancestor_cache = {}

        def checkpoint_canonical(payload):
            # Pure lineage checkpoints have no execution lock. They retain the
            # generic domain contract; executed checkpoints resolve the exact
            # source namespace through retained scientific inputs.
            lock_id = payload.get("checkpoint", {}).get("lock_id")
            if not lock_id:
                return None
            if lock_id not in ancestor_cache:
                lock = self.store.get(self.resolve(lock_id, "lock"))["payload"]
                selection = self.store.get(self.resolve(lock["data_build"], "selection"))["payload"]
                ancestor_cache[lock_id] = self.store.get(self.resolve(selection["population"], "canonical"))["payload"]
            return ancestor_cache[lock_id]

        def checkpoint_file_scoped(payload):
            ancestor = checkpoint_canonical(payload)
            return ancestor is not None and source_file_scoped(ancestor)

        def checkpoint_records(payload):
            ancestor = checkpoint_canonical(payload)
            return ancestor["records"] if ancestor is not None else None

        def checkpoint_namespace_ambiguous(payload):
            ancestor = checkpoint_canonical(payload)
            prior_schemes = [namespace_scheme(namespace) for namespace in source_namespaces(ancestor)] if ancestor is not None else []
            return any(target and prior and target[0] == prior[0] and target[1:] != prior[1:]
                       for target in target_schemes for prior in prior_schemes)

        return remaining(
            self.store,
            checkpoint,
            canonical["records"],
            policy=policy,
            file_scoped=source_file_scoped(canonical),
            checkpoint_file_scoped=checkpoint_file_scoped,
            checkpoint_records=checkpoint_records,
            checkpoint_namespace_ambiguous=checkpoint_namespace_ambiguous,
        )

    def status(self, **query) -> dict:
        from .discovery import status
        return status(self, **query)


def synthetic_rows() -> list[dict]:
    return [
        {
            "id": f"fixture-{i}",
            "language": lang,
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
        }
        for i, (lang, question, answer) in enumerate(
            [
                ("en", "What is two plus two?", "Four."),
                ("fi", "Tervehdi lyhyesti.", "Hei!"),
                ("de", "Nenne eine Farbe.", "Blau."),
                ("fr", "Dis bonjour.", "Bonjour !"),
                ("en", "Write Python addition.", "def add(a, b): return a + b"),
                ("fi", "Mikä on Suomen pääkaupunki?", "Helsinki."),
                ("de", "Was ist eins plus eins?", "Zwei."),
                ("en", "Say thanks.", "Thank you."),
            ]
        )
    ]


def initialize(workspace: Path, *, in_place: bool = False) -> dict:
    workspace = workspace.resolve()
    spec_path = workspace / "models/prelude/reference/experiments/judge-ab.yaml"
    if spec_path.exists():
        raise HubError(
            "WORKSPACE_EXISTS",
            "The starter campaign already exists.",
            str(spec_path),
            "Use hub plan on the existing experiment or choose a fresh directory.",
        )
    if not in_place and workspace.exists() and any(workspace.iterdir()):
        raise HubError(
            "WORKSPACE_NOT_EMPTY",
            "Initialization needs an empty directory.",
            str(workspace),
            "Choose a fresh campaign directory; existing files are never replaced.",
        )
    fixture = workspace / "fixtures/conversations.jsonl"
    authored = [fixture, spec_path, spec_path.parents[1] / "model.yaml"]
    if in_place:
        protected = [*authored, workspace / ".gitignore", workspace / ".hub"]
        paths = {path for target in protected for path in [target, *target.parents] if path == workspace or workspace in path.parents}
        if any(path.is_symlink() for path in paths) or any(path.exists() for path in authored):
            raise HubError("WORKSPACE_CONFLICT", "A starter file already exists or its path is a symlink.", str(workspace),
                           "Keep the existing files; use a fresh workspace or a separate release home.")
    workspace.mkdir(parents=True, exist_ok=True)
    hub = Hub(workspace)
    fixture.parent.mkdir(exist_ok=True)
    with fixture.open("x") as stream:
        stream.write(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in synthetic_rows())
        )
    built = hub.build(fixture, "openai", namespace=f"reference/conversations@{digest(synthetic_rows())}/default/train")
    model_spec = {"schema_version": 1, "name": "prelude-cpu-reference", "home": "prelude/reference",
                  "tokenizer": "reference-byte-bpe@1", "template": "all-assistant-tools@1",
                  "checkpoint_fixture": "reference-cpu-weights@1"}
    model = hub.register("model", model_spec)
    recipe = hub.store.put(
        "recipe", {"name": "prelude-sft-reference@1", "allow_repetition": True, "simulation": True}
    )
    suite = hub.store.put(
        "suite",
        {
            "protocol": make_protocol(
                {"tokenizer": "reference-byte-bpe@1", "template": "all-assistant-tools@1"}
            ),
            "simulation": True,
        },
    )
    baseline, treatment = (
        hub.select(built["canonical"], judge, suite=suite) for judge in ("judge-a", "judge-b")
    )
    spec = {
        "schema_version": 1,
        "experiment_id": "prelude-reference-judge-ab",
        "hypothesis": "Changing the judge preserves a controlled and auditable data ablation.",
        "baseline": {
            "data_build": baseline,
            "base_model": model,
            "train_recipe": recipe,
            "eval_suite": suite,
            "seed": 42,
            "steps": 4,
        },
        "treatment": {"data_build": treatment},
        "allowed_diffs": ["data_build"],
        "budget_control": {"matched_unit": "optimizer_steps"},
    }
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    with spec_path.open("x") as stream:
        stream.write(yaml.safe_dump(spec, sort_keys=False))
    with (spec_path.parents[1] / "model.yaml").open("x") as stream:
        stream.write(yaml.safe_dump(model_spec, sort_keys=False))
    ignore = workspace / ".gitignore"
    if in_place and ignore.exists():
        previous = ignore.read_text()
        additions = [line for line in ("/.hub/", "/samples/") if line not in previous.splitlines()]
        if additions:
            with ignore.open("a") as stream:
                stream.write(("\n" if previous and not previous.endswith("\n") else "") + "\n".join(additions) + "\n")
    else:
        with ignore.open("x") as stream:
            stream.write("/.hub/\n/samples/\n")
    return {
        "workspace": str(workspace),
        "experiment": str(spec_path),
        **built,
        "next": f"hub --workspace {workspace} plan {spec_path}",
    }


def demo(workspace: Path) -> dict:
    initialized = initialize(workspace)
    hub = Hub(workspace)
    frozen = hub.freeze(load_config(initialized["experiment"]))
    runs = {
        name: hub.run(lock, scheduler="local" if name == "baseline" else "slurm-shim")
        for name, lock in frozen["locks"].items()
    }
    comparison = hub.compare(*(runs[name]["evaluation"] for name in ("baseline", "treatment")))
    remainder = hub.remaining(runs["baseline"]["checkpoint"], initialized["canonical"])
    merged = hub.merge([run["checkpoint"] for run in runs.values()])["checkpoint"]
    merged_remainder = hub.remaining(merged, initialized["canonical"])
    rl = rl_preflight(hub.store.root / "work")
    archive = Path(rl["archive"])
    rl["artifact"] = hub.store.put(
        "rl_preflight",
        {
            "simulation": True,
            "result": rl["result"],
            "execution": rl["execution"],
            "archive_digest": rl["archive_id"],
        },
        files={
            "rollout/" + name: (archive / name).read_bytes()
            for name in ("manifest.json", "traces.json")
        },
    )
    decision = hub.recommend(
        "simulation/prelude/reference/sft",
        frozen["plan"]["arms"]["treatment"]["data_build"],
        [comparison["comparison"]],
        "CPU workflow and evidence contracts passed.",
    )
    return {
        "simulation": True,
        "claim": "Workflow qualification only; no model quality measured.",
        **initialized,
        "locks": frozen["locks"],
        "runs": runs,
        "comparison": comparison,
        "remaining": remainder,
        "merged_remaining": merged_remainder,
        "rl": rl,
        "decision": decision,
        "next": f"hub --workspace {workspace} status",
    }
