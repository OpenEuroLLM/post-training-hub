"""Run this synthetic-only generator inside the schema-2 checkout's /workspace sandbox."""
import json
from pathlib import Path

from prelude_hub.config import load_config
from prelude_hub.identity import canonical_json
from prelude_hub.reporting import generate_report
from prelude_hub.review import prepare_review, verify_review
from prelude_hub.service import Hub, initialize, implementation_identity

workspace = Path("/workspace")
initialized = initialize(workspace)
hub = Hub(workspace)
frozen = hub.freeze(load_config(initialized["experiment"]))
runs = {arm: hub.run(lock) for arm, lock in frozen["locks"].items()}
comparison = hub.compare(runs["baseline"]["evaluation"], runs["treatment"]["evaluation"])["comparison"]
scope = "simulation/prelude/reference/sft"
first = hub.recommend(scope, frozen["plan"]["arms"]["baseline"]["data_build"], [comparison], "Synthetic historical compatibility fixture; no quality claim.")
second = hub.recommend(scope, frozen["plan"]["arms"]["treatment"]["data_build"], [comparison], "Synthetic second decision for immutable history reading.", expected=first, action="supersede")
packet = prepare_review(hub, comparison, workspace / "packet")
assert verify_review(workspace / "packet")["report"] == packet["report"]
report = generate_report(hub, comparison, workspace / "report", packet=workspace / "packet")
manifest = {"schema_version": 1, "fixture_kind": "synthetic-historical-compatibility",
            "producer_commit": "2231eae86014f5090dfd04163ddc98d739b405cd",
            "scientific_identity": implementation_identity(), "comparison": comparison,
            "canonical": initialized["canonical"], "locks": frozen["locks"], "runs": runs,
            "packet_id": packet["report"]["packet_id"], "report_id": report["report_id"],
            "scope": scope, "decisions": [first, second],
            "remaining": hub.remaining(runs["baseline"]["checkpoint"], initialized["canonical"]),
            "object_ids": [item["id"] for item in hub.store.list()],
            "license": "Apache-2.0; generated from the repository's authored synthetic fixtures only",
            "source_data": "No downloaded dataset, historical Prelude measurement, user text or credentials.",
            "simulation": True}
(workspace / "fixture.json").write_bytes(canonical_json(manifest))
print(json.dumps({"objects": len(manifest["object_ids"]), "packet_id": manifest["packet_id"]}))
