"""Qualify the real WP3 adapter separately from offline contract-test producers.

Run with the hub interpreter; provide an already provisioned upstream Python
3.14 runtime and clean source checkout. This script installs/downloads nothing.
All generated records are synthetic. Full evidence stays in the chosen output.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess

from prelude_hub.data import annotate, canonicalize
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, canonical_json, digest
from prelude_hub.store import ArtifactStore
from prelude_hub.wp3 import UPSTREAM_REVISION, Wp3PackerAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packer-python", required=True, type=Path)
    parser.add_argument("--packer-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.packer_source.resolve()
    def git(*parts):
        return subprocess.check_output(["git", *parts], cwd=source, text=True).strip()
    assert git("rev-parse", "HEAD") == UPSTREAM_REVISION
    assert git("status", "--porcelain") == ""
    env = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
    env.update(CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    inspect_code = """
import importlib.metadata, json, sys, training_data_packer
print(json.dumps({'python': sys.version, 'module_file': training_data_packer.__file__,
 'packages': {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}}))
"""
    runtime = json.loads(subprocess.check_output([str(args.packer_python), "-B", "-c", inspect_code], env=env, text=True))
    assert runtime["python"].startswith("3.14.")
    assert Path(runtime.pop("module_file")).resolve() == source / "training_data_packer/__init__.py"
    assert not any(name in {"torch", "triton", "megatron-core"} or name.startswith(("nvidia-", "cuda-")) for name in runtime["packages"])
    runtime.update(upstream_revision=UPSTREAM_REVISION, lock_digest=bytes_digest((source / "uv.lock").read_bytes()),
                   source_location_verified=True, producer_authenticated=False)
    (args.output / "runtime.json").write_bytes(canonical_json(runtime))
    fixture = Path(__file__).with_name("fixtures.json")
    raw = json.loads(fixture.read_text())
    records = canonicalize(raw, "openai", source_id=digest({"fixture": bytes_digest(fixture.read_bytes())}),
                           file="fixtures.json", mapping={"retain": {"extras": "extras"}})
    store = ArtifactStore(args.output / "store")
    build = store.put("canonical", {"records": records, "simulation": True,
                                   "source_description": "committed synthetic WP3 qualification fixture"})
    sidecar = annotate(records, build_id=build, kind="judge-a", recipe_id="synthetic-wp3-selection-fixture@1")
    for row, score in zip(sidecar["rows"], [5, 5, 5, 5, 5, 1], strict=True):
        row["score"] = score
        row["raw_verdict"] = {"score": score, "reason": "Synthetic explicit fixture observation; no model judgment."}
    annotation = store.put("annotation", {"inputs": [build], "sidecar": sidecar, "simulation": True})
    adapter = Wp3PackerAdapter((str(args.packer_python), "-B", "-m", "training_data_packer.package"), runtime_identity=digest(runtime))
    kwargs = dict(build_id=build, sidecars=[sidecar], policy={"min_score": 2},
                  attempt_root=args.output / "attempts", annotation_ids=(annotation,), shard_size=2)
    first = adapter.package(store, records, **kwargs)
    second = adapter.package(store, records, **kwargs)
    assert first["records"] == second["records"] == records[:-1]
    assert first["package"] == second["package"]
    assert first["receipt"] != second["receipt"]
    package = store.get(first["package"])
    assert package["payload"]["shard_document_counts"] == [2, 2, 1]
    assert package["payload"]["simulation"]
    for result in (first, second):
        receipt = store.get(result["receipt"])["payload"]
        assert not receipt["execution_simulation"]
        assert receipt["status"] == "succeeded"
        assert [command["exit_code"] for command in receipt["commands"]] == [0, 0, 0]
        store.verify(result["receipt"])
    invalid = deepcopy(kwargs)
    invalid["annotation_ids"] = ()
    invalid["sidecars"][0]["rows"][0]["input_view_hash"] = "stale"
    try:
        adapter.package(store, records, **invalid)
    except HubError as error:
        assert error.code == "annotation.view"
    else:
        raise AssertionError("Stale annotation reached the upstream producer")
    assert len(store.list("wp3_attempt")) == 2
    assert git("status", "--porcelain") == ""
    report = {
        "schema_version": 1, "scope": "actual_wp3_adapter_on_synthetic_cpu_fixtures",
        "upstream_revision": UPSTREAM_REVISION, "runtime_identity": digest(runtime),
        "upstream_lock_digest": runtime["lock_digest"], "python": runtime["python"],
        "adapter_source_digest": bytes_digest(Path(__file__).parents[2].joinpath("src/prelude_hub/wp3.py").read_bytes()),
        "qualifier_digest": bytes_digest(Path(__file__).read_bytes()), "fixture_digest": bytes_digest(fixture.read_bytes()),
        "package": first["package"], "receipts": [first["receipt"], second["receipt"]],
        "data_simulation": True, "execution_simulation": False, "producer_authenticated": False,
        "checks": {"canonical_records_exact": True, "blocked_id_absent": True,
                   "membership_order_preserved": True, "shard_sizes": [2, 2, 1],
                   "independent_metrics_reconciled": True, "repeat_package_identical": True,
                   "attempt_receipts_distinct": True, "stale_sidecar_blocked_before_execution": True,
                   "input_rows": 6, "output_rows": 5, "upstream_cli_successes": 6},
        "boundaries": ["no conversation PII masking", "no random sampling or upsampling", "no trainer export", "no GPU qualification"],
    }
    (args.output / "qualification.json").write_bytes(canonical_json(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
