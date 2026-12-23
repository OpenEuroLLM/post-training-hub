"""Import scoped observations without turning them into qualification assertions."""

import os
from pathlib import Path
import re
import tempfile

from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .native_config_io import load_mapping
from .store import _read_regular


KIND = "qualification_observations"
GAPS = ["complete_observed_runtime_missing", "host_stack_identity_missing",
        "effective_configuration_not_verified", "architecture_equivalence_not_reviewed",
        "loaded_library_and_operator_identity_missing", "full_workload_identity_missing"]


def _need(condition, message):
    if not condition:
        raise HubError("QUALIFICATION_IMPORT", message)


def _observation(key, *, architecture, framework, cluster, scope, outcome, real, simulation,
                 measures, limits, gaps):
    return {"key": key, "architecture_id": architecture, "framework": framework,
            "cluster": cluster, "native_scope": scope, "outcome": outcome,
            "real_gpu_execution": real, "simulation": simulation, "measures": measures,
            "limits": limits, "qualification_gaps": gaps,
            "registry_eligible": False, "release_eligible": False}


def _lumi_ledger(value):
    """One explicit adapter for the retained, reviewed 18 December public ledger.

    These are assertions in a pinned summary, not a replay of its private GPU
    artifacts. Never infer full configuration or runtime from package labels.
    """
    _need(type(value.get("schema_version")) is int and value["schema_version"] == 1 and value.get("site") == "lumi"
          and value.get("real_gpu_execution") is True and type(value.get("simulation")) is bool,
          "Expected the scoped LUMI Prelude GPU ledger with explicit execution and lineage.")
    architecture = value["real_model"]["architecture_id"]
    revision = value["runtime"]["native_base_revision"]
    _need(isinstance(architecture, str) and bool(architecture) and isinstance(revision, str)
          and re.fullmatch(r"[a-f0-9]{40}", revision) is not None, "Missing architecture/source identity.")
    limits = value["limits"]
    _need(isinstance(limits, list) and all(isinstance(item, str) for item in limits), "Missing ledger limits.")
    failures = value.get("retained_failures", [])
    _need(isinstance(failures, list) and all(isinstance(item, str) for item in failures), "Malformed retained failures.")
    observations = []
    _need(value["startup"]["checkpoint_readback"]["probe_token_count"] == 64
          and value["startup"]["checkpoint_readback"]["probe_attention"] == "sdpa"
          and value["sparse_supervision_64k"]["actual_input_shape"] == [1, 65536]
          and value["dense_supervision_two_node"]["tokens_per_example"] == 65536
          and value["dense_supervision_two_node"]["nodes"] == 2
          and value["dense_supervision_two_node"]["checkpoint_step"] == 2
          and value["dense_supervision_two_node"]["final_step"] == 4,
          "Ledger measurements do not establish the supported historical scopes.")
    for key, scope in (
        ("startup", "Bounded startup training; separate 64-token SDPA checkpoint probe"),
        ("sparse_supervision_64k", "65,536-token sparse-supervision training"),
        ("dense_supervision_two_node", "Two-node 65,536-token dense-supervision training and step-2 to step-4 continuation"),
    ):
        item = value[key]
        measures = {name: item[name] for name in (
            "actual_input_shape", "tokens_per_example", "supervised_tokens_per_batch",
            "supervised_tokens_per_example", "assistant_mask_tokens_per_example", "optimizer_steps",
            "nodes", "gpus_per_node", "checkpoint_step", "final_step", "observed_ranks",
            "native_resume_fingerprints_ranks", "resumed_batches_per_rank",
        ) if name in item}
        _need(all(type(number) is int and number >= 0
                  for measure in measures.values()
                  for number in (measure if isinstance(measure, list) else [measure])),
              "Ledger measurements must be nonnegative integer counts/shapes.")
        patch = item["integration_patch_sha256"]
        _need(isinstance(patch, str) and len(patch) == 64
              and all(char in "0123456789abcdef" for char in patch), "Missing executed patch identity.")
        observations.append(_observation(key, architecture=architecture,
            framework={"repository": "OpenEuroLLM/post-training", "revision": revision,
                       "integration_patch_sha256": "sha256:" + patch}, cluster="lumi", scope=scope,
            outcome=item["status"], real=True, simulation=value["simulation"], measures=measures,
            limits=[*limits, *failures,
                    "Imported public ledger assertions; private raw artifacts were not replayed by this import."],
            gaps=list(GAPS)))
    return observations


def _collection(path):
    from .native_runtime_review import review_collection

    review = review_collection(path)
    observation = _observation("native_observations", architecture=None, framework=None, cluster=None,
        scope="Native attachment and first training microstep observations only",
        outcome=review["status"], real=None, simulation=review["simulation"],
        measures={key: review[key] for key in ("expected_ranks", "observed_ranks", "complete_ranks")},
        limits=["Observation completeness does not prove GPU execution, an optimizer update or a qualified runtime."],
        gaps=sorted(set([*GAPS, *review["qualification_gaps"], *[gap["code"] for gap in review["gaps"]]])))
    observation["receipts"] = {"collection_id": review["collection_id"], "native_review_id": review["review_id"]}
    return review, [observation]


def validate_import(value):
    """The observation channel is deliberately ineligible for registry matching."""
    _need(isinstance(value, dict) and set(value) == {
        "schema_version", "kind", "source", "observations", "import_id"}
        and type(value["schema_version"]) is int and value["schema_version"] == 1
        and value["kind"] == KIND
        and value["import_id"] == digest({key: item for key, item in value.items() if key != "import_id"}),
        "Imported observations changed or have an unsupported format.")
    source = value["source"]
    _need(isinstance(source, dict) and set(source) == {"kind", "sha256", "bytes"}
          and isinstance(source["kind"], str) and isinstance(source["sha256"], str)
          and re.fullmatch(r"sha256:[a-f0-9]{64}", source["sha256"]) is not None
          and type(source["bytes"]) is int and source["bytes"] >= 0, "Invalid imported source pin.")
    _need(isinstance(value["observations"], list) and bool(value["observations"]), "Import has no observations.")
    keys = []
    for item in value["observations"]:
        required = {"key", "architecture_id", "framework", "cluster", "native_scope", "outcome",
                    "real_gpu_execution", "simulation", "measures", "limits", "qualification_gaps",
                    "registry_eligible", "release_eligible"}
        _need(isinstance(item, dict) and required <= set(item) <= required | {"receipts"}
              and item["registry_eligible"] is False and item["release_eligible"] is False
              and all(isinstance(item[key], str) and item[key] for key in ("key", "native_scope", "outcome"))
              and all(item[key] is None or type(item[key]) is bool for key in ("real_gpu_execution", "simulation"))
              and all(item[key] is None or isinstance(item[key], str) and bool(item[key]) for key in ("architecture_id", "cluster"))
              and (item["framework"] is None or isinstance(item["framework"], dict))
              and isinstance(item["measures"], dict)
              and all(isinstance(item[key], list) and item[key]
                      and all(isinstance(entry, str) for entry in item[key]) for key in ("limits", "qualification_gaps")),
              "Observations must retain their scope, gaps and ineligible status.")
        keys.append(item["key"])
    _need(len(keys) == len(set(keys)), "Observation keys must be unique within an import.")
    return value


def import_receipt(source, output):
    """Read a stopped collection or a supported public ledger; create a new file."""
    source, output = Path(source), Path(output)
    if source.is_dir():
        _need(not output.resolve().is_relative_to(source.resolve()), "Write imports outside the immutable collection.")
        review, observations = _collection(source)
        raw = _read_regular(source / "report.json")
        _need(bytes_digest(raw) == review["collection_report_sha256"], "Collection changed during import.")
        kind = "native_sft_collection"
    else:
        raw = _read_regular(source)
        value = load_mapping(source)
        _need(raw == _read_regular(source), "Receipt changed during import.")
        kind = value.get("kind")
        _need(kind == "native_prelude9b_gpu_qualification",
              "Unsupported receipt. Use a stopped native SFT collection or the public LUMI Prelude GPU ledger.")
        try:
            observations = _lumi_ledger(value)
        except (KeyError, TypeError, AttributeError) as error:
            raise HubError("QUALIFICATION_IMPORT", "Supported GPU ledger has missing or malformed scope fields.",
                           hint="Use the intact public ledger; import cannot reconstruct missing evidence.") from error
    body = {"schema_version": 1, "kind": KIND,
            "source": {"kind": kind, "sha256": bytes_digest(raw), "bytes": len(raw)},
            "observations": observations}
    result = validate_import({**body, "import_id": digest(body)})
    # Publish a complete file atomically, without replacing a previous import.
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".qualification-", delete=False) as handle:
        pending = Path(handle.name)
        try:
            handle.write(canonical_json(result))
            handle.flush()
            os.fsync(handle.fileno())
            os.link(pending, output)
        finally:
            pending.unlink()
    return result
