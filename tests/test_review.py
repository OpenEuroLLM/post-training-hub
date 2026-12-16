"""Portable author/reviewer handoff and independent evidence-boundary failures."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, canonical_json, digest
from prelude_hub import review
from prelude_hub.review import import_review, prepare_review, verify_review
from prelude_hub.service import Hub, initialize


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    info = initialize(tmp_path_factory.mktemp("author") / "campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    spec["experiment_id"] = "/private/research/DO_NOT_COPY"
    frozen = hub.freeze(spec)
    partial = hub.run(frozen["locks"]["baseline"], fault="uncommitted")
    baseline = hub.run(frozen["locks"]["baseline"], parent=partial["checkpoint"], continuation="resume")
    treatment = hub.run(frozen["locks"]["treatment"], scheduler="slurm-shim")
    repaired = [hub.replay(run["evaluation"], "numeric", {"scorer": "fixture-score-v2"}) for run in (baseline, treatment)]
    compared = hub.compare(*(item["evaluation"] for item in repaired))
    return hub, compared["comparison"], frozen, [partial, baseline, treatment]


@pytest.fixture
def packet(campaign, tmp_path, monkeypatch):
    hub, comparison, _, _ = campaign
    monkeypatch.setattr(review, "_source_checkout", lambda *args: {"commit": "a" * 40, "tracked_dirty": True, "untracked_code": False})
    path = tmp_path / "private-packet"
    result = prepare_review(hub, comparison, path)
    return path, result["report"]


def read(path):
    return json.loads(path.read_bytes())


def reseal(packet, mutate):
    manifest = read(packet / "packet.json")
    mutate(manifest)
    manifest["packet_id"] = digest({key: value for key, value in manifest.items() if key != "packet_id"})
    (packet / "packet.json").write_bytes(canonical_json(manifest))


def clone_hub(hub, tmp_path):
    state = tmp_path / "state"
    shutil.copytree(hub.store.root / "objects", state / "objects")
    return Hub(tmp_path, state)


def test_complete_private_handoff_is_independently_verified_imported_and_rerun(campaign, packet, tmp_path):
    author, comparison, frozen, runs = campaign
    path, report = packet
    assert verify_review(path) == {"verified": True, "locations_verified": False, "producer_authenticated": False,
                                   "verification_scope": "retained_bytes_and_claims_consistency", "report": report}
    assert set(report["runs"]) == {run["run"] for run in runs}
    assert set(report["successful_runs"]) == {run["run"] for run in runs[1:]}
    assert report["experiment_id"].startswith("[redacted")
    assert report["purpose"] == "ablation"
    assert [b["optimizer_steps"] for b in report["training_budgets"]] == [4, 4]
    assert all(item["left_mean"] == item["right_mean"] == 1 for item in report["outcomes"].values())
    raw = canonical_json(report).decode()
    assert str(author.workspace) not in raw and "DO_NOT_COPY" not in raw
    assert "Say a greeting" not in raw and "Translate hello" not in raw
    assert report["classification"] == review.CLASSIFICATION and report["simulation"]
    reviewer = Hub(tmp_path / "reviewer")
    imported = import_review(reviewer, path)
    assert imported["locks"] == frozen["locks"]
    assert imported == import_review(reviewer, path)
    assert imported["count"] == len(imported["imported"]) == report["object_count"]
    assert reviewer.comparison_payload(*report["evaluations"]) == author.store.get(comparison)["payload"]
    reruns = [reviewer.run(imported["locks"][arm]) for arm in ("baseline", "treatment")]
    repairs = [reviewer.replay(run["evaluation"], "numeric", {"scorer": "fixture-score-v2"}) for run in reruns]
    assert reviewer.compare(*(item["evaluation"] for item in repairs))["metrics"] == author.store.get(comparison)["payload"]["metrics"]
    assert reviewer.store.recommendation("simulation/prelude/reference/sft") is None


def test_committed_report_locations_are_explicitly_non_authoritative(packet):
    path, report = packet
    assert verify_review(path, {**report, "locations": []})["locations_verified"] is False
    with pytest.raises(HubError, match="REVIEW_LOCATION"):
        verify_review(path, {**report, "locations": {"packet": "not-fetched://external"}})
    with pytest.raises(HubError, match="REVIEW_REPORT"):
        verify_review(path, {**report, "code_digest": "changed"})
    with pytest.raises(HubError, match="REVIEW_REPORT"):
        verify_review(path, [])
    (path / "review.json").write_text("{}")
    with pytest.raises(HubError, match="REVIEW_REPORT"):
        verify_review(path)


@pytest.mark.parametrize("damage", ["bytes", "missing", "extra", "directory"])
def test_packet_requires_exact_files_bytes_and_directory_shape(packet, damage):
    path, _ = packet
    retained = path / next(iter(read(path / "packet.json")["files"]))
    if damage == "bytes":
        retained.write_bytes(retained.read_bytes() + b" ")
    elif damage == "missing":
        retained.unlink()
    elif damage == "extra":
        (path / "unexpected").write_text("oops")
    else:
        (path / "empty").mkdir()
    with pytest.raises(HubError, match="REVIEW_BYTES|REVIEW_FILES"):
        verify_review(path)


@pytest.mark.parametrize("kind", ["file_link", "directory_link", "root_link", "fifo"])
def test_packets_reject_links_and_nonregular_files_without_blocking(packet, tmp_path, kind):
    path, _ = packet
    if kind == "root_link":
        link = tmp_path / "link"
        link.symlink_to(path, target_is_directory=True)
        path = link
    elif kind == "file_link":
        (path / "link").symlink_to(path / "packet.json")
    elif kind == "directory_link":
        (path / "link").symlink_to(path / "objects", target_is_directory=True)
    else:
        os.mkfifo(path / "pipe")
    with pytest.raises(HubError, match="REVIEW_PATH"):
        verify_review(path)


@pytest.mark.parametrize("change,code", [
    ({"schema_version": True}, "REVIEW_SCHEMA"),
    ({"classification": "PUBLIC"}, "REVIEW_SCHEMA"),
    ({"extra": 1}, "REVIEW_SCHEMA"),
    ({"objects": []}, "REVIEW_SCHEMA"),
    ({"objects": [42]}, "REVIEW_SCHEMA"),
    ({"roots": {}}, "REVIEW_SCHEMA"),
    ({"source_checkout": {}}, "REVIEW_SCHEMA"),
    ({"source_checkout": {"commit": "bad", "tracked_dirty": None, "untracked_code": None}}, "REVIEW_SCHEMA"),
    ({"source_checkout": {"commit": None, "tracked_dirty": 1, "untracked_code": None}}, "REVIEW_SCHEMA"),
    ({"files": {}}, "REVIEW_SCHEMA"),
    ({"files": {"../escape": {}}}, "REVIEW_PATH"),
])
def test_packet_manifest_schema_is_strict(packet, change, code):
    path, _ = packet
    reseal(path, lambda manifest: manifest.update(change))
    with pytest.raises(HubError, match=code):
        verify_review(path)


def test_manifest_digest_and_file_metadata_are_independent(packet):
    path, _ = packet
    manifest = read(path / "packet.json")
    manifest["packet_id"] = "changed"
    (path / "packet.json").write_bytes(canonical_json(manifest))
    with pytest.raises(HubError, match="REVIEW_DIGEST"):
        verify_review(path)
    reseal(path, lambda body: next(iter(body["files"].values())).update(size=True))
    with pytest.raises(HubError, match="REVIEW_SCHEMA"):
        verify_review(path)


def test_resealed_packet_cannot_hide_corrupt_artifact_manifest(packet):
    path, _ = packet
    name = next(name for name in read(path / "packet.json")["files"] if name.endswith("manifest.json"))
    raw = read(path / name)
    raw["payload"]["invented_claim"] = True
    data = canonical_json(raw)
    (path / name).write_bytes(data)
    reseal(path, lambda body: body["files"][name].update(sha256=bytes_digest(data), size=len(data)))
    with pytest.raises(HubError):
        verify_review(path)


def test_omitting_ancestor_receipt_cannot_hide_partial_training(campaign, packet):
    _, _, _, runs = campaign
    path, _ = packet
    missing = runs[0]["run"]
    shutil.rmtree(path / "objects" / missing[7:])
    def omit(body):
        body["objects"].remove(missing)
        body["roots"]["runs"].remove(missing)
        body["files"] = {name: value for name, value in body["files"].items() if not name.startswith("objects/" + missing[7:] + "/")}
    reseal(path, omit)
    with pytest.raises(HubError, match="REVIEW_RUN_MISSING"):
        verify_review(path)


def test_unrelated_declared_artifacts_are_not_part_of_review_closure(campaign, packet):
    hub, _, _, _ = campaign
    path, _ = packet
    extra = hub.store.put("unrelated-review-test", {"value": "not review evidence"})
    name = "objects/" + extra[7:] + "/manifest.json"
    raw = canonical_json(hub.store.get(extra))
    (path / name).parent.mkdir()
    (path / name).write_bytes(raw)
    def extend(body):
        body["objects"].append(extra)
        body["files"][name] = {"sha256": bytes_digest(raw), "size": len(raw)}
    reseal(path, extend)
    with pytest.raises(HubError, match="REVIEW_CLOSURE"):
        verify_review(path)


def test_missing_successful_run_and_forged_comparison_cannot_be_exported(campaign, tmp_path):
    original, comparison, _, runs = campaign
    hub = clone_hub(original, tmp_path)
    bad = deepcopy(hub.store.get(comparison)["payload"])
    bad["eligible"] = False
    with pytest.raises(HubError, match="REVIEW_COMPARISON"):
        prepare_review(hub, hub.store.put("comparison", bad), tmp_path / "bad")
    bad["inputs"] = []
    with pytest.raises(HubError, match="REVIEW_COMPARISON"):
        prepare_review(hub, hub.store.put("comparison", bad), tmp_path / "bad")
    shutil.rmtree(hub.store.path(runs[1]["run"]))
    with pytest.raises(HubError, match="REVIEW_RUN_MISSING"):
        prepare_review(hub, comparison, tmp_path / "missing")


def test_publication_never_overwrites_and_racing_authors_get_one_packet(campaign, tmp_path):
    hub, comparison, _, _ = campaign
    target = tmp_path / "shared"
    def publish():
        try:
            return prepare_review(hub, comparison, target)
        except HubError as exc:
            return exc.code
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: publish(), range(2)))
    assert sum(isinstance(result, dict) for result in results) == 1
    assert "REVIEW_EXISTS" in results and verify_review(target)["verified"]
    with pytest.raises(HubError, match="REVIEW_EXISTS"):
        prepare_review(hub, comparison, target)
    assert list(tmp_path.glob(".pending-review-*")) == []


def test_interrupted_publication_cleans_stage_and_preserves_prior_evidence(campaign, tmp_path, monkeypatch):
    hub, comparison, _, _ = campaign
    def interrupt(*args):
        raise OSError("interrupted publication")
    monkeypatch.setattr(review.os, "rename", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        prepare_review(hub, comparison, tmp_path / "new")
    assert not (tmp_path / "new").exists() and list(tmp_path.glob(".pending-review-*")) == []
    hub.store.get(comparison)


def test_import_checks_destination_identity_before_claiming_success(packet, tmp_path, monkeypatch):
    path, _ = packet
    hub = Hub(tmp_path / "reviewer")
    monkeypatch.setattr(hub.store, "put", lambda *args: "sha256:" + "0" * 64)
    with pytest.raises(HubError, match="REVIEW_IMPORT"):
        import_review(hub, path)


def test_metadata_reading_rejects_missing_invalid_and_nondictionary_json(tmp_path):
    path = tmp_path / "metadata.json"
    with pytest.raises(HubError, match="REVIEW_READ"):
        review._json(path)
    path.write_text("{")
    with pytest.raises(HubError, match="REVIEW_READ"):
        review._json(path)
    path.write_text("[]")
    with pytest.raises(HubError, match="REVIEW_SCHEMA"):
        review._json(path)


@pytest.mark.parametrize("dirty,untracked,expected", [("", "docs/report.md\0", False), (" M tracked.py\n", "src/new.py\0", True), ("", "uv.lock\0", True), ("", "", False)])
def test_source_checkout_discloses_tracked_and_untracked_scientific_code(monkeypatch, dirty, untracked, expected):
    results = iter(["b" * 40, dirty, untracked])
    monkeypatch.setattr(review.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=next(results)))
    assert review._source_checkout() == {"commit": "b" * 40, "tracked_dirty": bool(dirty), "untracked_code": expected}


@pytest.mark.parametrize("failure", [OSError("missing git"), subprocess.TimeoutExpired("git", 5)])
def test_source_checkout_missing_context_is_explicitly_unknown(monkeypatch, failure):
    def fail(*args, **kwargs):
        raise failure
    monkeypatch.setattr(review.subprocess, "run", fail)
    assert review._source_checkout() == {"commit": None, "tracked_dirty": None, "untracked_code": None}


def test_source_checkout_rejects_invalid_commit_response(monkeypatch):
    monkeypatch.setattr(review.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="not-a-commit"))
    with pytest.raises(HubError, match="REVIEW_GIT"):
        review._source_checkout()


def test_dependency_cycles_and_malformed_parent_lists_are_explicit():
    root = "sha256:" + "a" * 64
    for payload, code in [({"parents": [root]}, "REVIEW_CYCLE"), ({"parents": {}}, "REVIEW_DEPENDENCY"), ({"inputs": [4]}, "REVIEW_DEPENDENCY")]:
        store = SimpleNamespace(get=lambda _: {"payload": payload})
        with pytest.raises(HubError, match=code):
            review._closure(store, [root])


def test_failed_evaluation_ancestor_retains_validated_training_for_future_forks(campaign, tmp_path, monkeypatch):
    original, _, frozen, _ = campaign
    hub = clone_hub(original, tmp_path)
    original_run = hub.evaluator.run
    def fail(*args, **kwargs):
        raise HubError("TEST_EVALUATOR_FAILURE", "Synthetic evaluator failure")
    monkeypatch.setattr(hub.evaluator, "run", fail)
    with pytest.raises(HubError, match="TEST_EVALUATOR_FAILURE"):
        hub.run(frozen["locks"]["baseline"])
    failure = next(item for item in hub.store.list("run") if item["payload"]["state"] == "failed")
    review._validate_run(hub, failure["id"])
    monkeypatch.setattr(hub.evaluator, "run", original_run)
    runs = [hub.run(frozen["locks"][arm], parent=failure["payload"]["checkpoint"], continuation="fork") for arm in ("baseline", "treatment")]
    compared = hub.compare(*(item["evaluation"] for item in runs))
    packet = tmp_path / "fork-review"
    result = prepare_review(hub, compared["comparison"], packet)
    assert failure["id"] in result["report"]["runs"]
    assert verify_review(packet)["verified"]
    bad = deepcopy(failure["payload"])
    bad["error"]["code"] = 4
    with pytest.raises(HubError, match="REVIEW_RUN"):
        review._validate_run(hub, hub.store.put("run", bad))


@pytest.mark.parametrize("damage,code", [
    ("missing_training", "REVIEW_RUN"), ("no_attempt", "REVIEW_RUN"),
    ("training_count", "consumption_rows|consumption_count"), ("execution", "ADAPTER_EXECUTION"),
    ("inputs", "REVIEW_RUN"), ("checkpoint", "REVIEW_CHECKPOINT"),
    ("request", "REVIEW_REQUEST"), ("origin", "REVIEW_REQUEST"), ("start", "REVIEW_REQUEST"),
    ("site", "REVIEW_REQUEST"), ("false_incomplete", "REVIEW_RUN"),
])
def test_immutable_but_false_run_claims_fail_independent_validation(campaign, tmp_path, damage, code):
    original, _, _, runs = campaign
    hub = clone_hub(original, tmp_path)
    run = deepcopy(hub.store.get(runs[1]["run"])["payload"])
    if damage == "missing_training":
        del run["training"]
    elif damage == "no_attempt":
        run["training"] = {}
    elif damage == "training_count":
        run["training"]["consumption"]["committed_steps"] = 0
    elif damage == "execution":
        run["training"]["execution"]["site_id"] = "wrong-site"
    elif damage == "inputs":
        run["inputs"] = []
    elif damage == "checkpoint":
        run["checkpoint"] = runs[2]["checkpoint"]
    elif damage == "false_incomplete":
        run["state"] = "incomplete"
        run["inputs"].remove(run.pop("evaluation"))
    else:
        request = deepcopy(hub.store.get(run["request"])["payload"])
        if damage == "request":
            del request["request_id"]
        elif damage == "origin":
            request["origin"] = {}
        elif damage == "start":
            request["start"] = {}
        else:
            request["site"] = "changed"
        run["request"] = hub.store.put("run_request", request)
    with pytest.raises(HubError, match=code):
        review._validate_run(hub, hub.store.put("run", run))


@pytest.mark.parametrize("damage", ["scores", "parent", "fields", "schema", "inputs"])
def test_repairs_must_reproduce_registered_transform_and_exact_parent(campaign, tmp_path, damage):
    original, comparison, _, _ = campaign
    hub = clone_hub(original, tmp_path)
    artifact = hub.store.get(comparison)["payload"]["inputs"][0]
    payload = deepcopy(hub.store.get(artifact)["payload"])
    bundle = payload["bundle"]
    if damage == "scores":
        bundle["attempts"][0]["score"] = 0.25
    elif damage == "parent":
        bundle["parent_bundle_id"] = "wrong-parent"
    elif damage == "fields":
        bundle["repair"]["changed_fields"] = ["not-a-field"]
    elif damage == "schema":
        bundle["repair"] = []
    else:
        payload["inputs"] *= 2
    bundle["bundle_id"] = digest({key: value for key, value in bundle.items() if key != "bundle_id"})
    forged = hub.store.put("evaluation", payload)
    before = {item["id"] for item in hub.store.list()}
    with pytest.raises(HubError, match="REVIEW_REPAIR"):
        review._validate_repairs(hub, [forged], [forged], set())
    assert {item["id"] for item in hub.store.list()} == before


def test_corrected_evidence_can_retain_superseded_unavailable_extractor(campaign, tmp_path):
    from prelude_hub.evaluation import replay
    original, _, _, runs = campaign
    hub = clone_hub(original, tmp_path)
    corrected, historical = [], []
    for run in runs[1:]:
        payload = hub.store.get(run["evaluation"])["payload"]
        flawed = replay(payload["bundle"], "extraction", changes={"extractor": "legacy-wrapper-v0"},
                        extractor=lambda attempt: {"reasoning": "", "final": "WRAPPER " + attempt["raw_output"], "tools": []})
        prior = hub.store.put("evaluation", {**payload, "inputs": [run["evaluation"]], "bundle": flawed})
        historical.append(prior)
        corrected.append(hub.replay(prior, "extraction", {"extractor": "fixture-channel-parser-v1"})["evaluation"])
    compared = hub.compare(*corrected)
    path = tmp_path / "corrected-review"
    result = prepare_review(hub, compared["comparison"], path)
    assert verify_review(path)["verified"]
    assert all(item in read(path / "packet.json")["objects"] for item in historical)
    assert result["report"]["evaluations"] == corrected
    # A superseded, unavailable transform cannot itself be accepted evidence.
    with pytest.raises(HubError, match="EXTRACTOR_UNAVAILABLE"):
        hub.compare(*historical)


def location_descriptors(packet_id):
    ownership = {"retention_owner": "post-training-team", "retention": "retain through 2029-12-31", "access": "restricted; request access from retention owner"}
    return [
        {"backend": "huggingface", "repo": "example-team/private-evidence", "revision": "a" * 40,
         "subdir": "packets/paired-experiment", **ownership},
        {"backend": "internal", "uri": "https://evidence.example.org/packets/paired-experiment",
         "version": packet_id, **ownership},
    ]


def test_pinned_retention_declarations_are_checked_without_claiming_remote_retrieval(packet):
    path, report = packet
    locations = location_descriptors(report["packet_id"])
    checked = verify_review(path, {**report, "locations": locations})
    assert checked["verified"] and checked["locations_verified"] is False
    assert checked["report"] == report
    locations[1]["uri"] = "s3://evidence-bucket/packets/paired-experiment"
    review._validate_locations(locations, report["packet_id"])


@pytest.mark.parametrize("locations", [None, {}, "https://store.example.org/packet", [None], [[]],
    [{"backend": "untyped"}], [{"backend": None}], [{"backend": "internal"}]])
def test_location_descriptors_require_typed_list_and_complete_fields(locations):
    with pytest.raises(HubError, match="REVIEW_LOCATION"):
        review._validate_locations(locations, "sha256:" + "a" * 64)


@pytest.mark.parametrize("backend,change", [
    (0, {"revision": "main"}), (0, {"revision": "latest"}), (0, {"revision": "a" * 39}),
    (0, {"repo": "just-a-name"}), (0, {"repo": "org/repo/extra"}),
    (0, {"subdir": "../escape"}), (0, {"subdir": "/absolute"}), (0, {"subdir": "."}),
    (0, {"subdir": "nested//packet"}), (0, {"subdir": "nested\\packet"}),
    (0, {"retention_owner": ""}), (0, {"retention": "  "}), (0, {"access": None}),
    (0, {"access": "private\nsecret"}), (0, {"token": "DO_NOT_DISCLOSE"}),
    (1, {"version": "latest"}), (1, {"version": "sha256:" + "b" * 64}),
    (1, {"uri": "https://user:DO_NOT_DISCLOSE@evidence.example.org/packet"}),
    (1, {"uri": "https://evidence.example.org/packet?signature=DO_NOT_DISCLOSE"}),
    (1, {"uri": "https://evidence.example.org/packet#DO_NOT_DISCLOSE"}),
    (1, {"uri": "https://evidence.example.org/packet?"}),
    (1, {"uri": "https://evidence.example.org/packet#"}),
    (1, {"uri": "https://evidence.example.org/packet with space"}),
    (1, {"uri": "https://evidence.example.org/packet\\other"}),
    (1, {"uri": "file:///private/packet"}), (1, {"uri": "https:///missing-host/packet"}),
    (1, {"uri": "https://[invalid-host/packet"}),
])
def test_mutable_unsafe_or_ambiguous_retention_locations_fail_without_echoing_secrets(backend, change):
    pin = "sha256:" + "a" * 64
    descriptor = location_descriptors(pin)[backend] | change
    with pytest.raises(HubError, match="REVIEW_LOCATION") as error:
        review._validate_locations([descriptor], pin)
    assert "DO_NOT_DISCLOSE" not in str(error.value)


def test_committed_report_cannot_smuggle_mutable_hf_metadata(packet):
    path, report = packet
    descriptor = location_descriptors(report["packet_id"])[0]
    descriptor.update(revision="main", retention_owner="", access="unverified")
    with pytest.raises(HubError, match="REVIEW_LOCATION"):
        verify_review(path, {**report, "locations": [descriptor]})


def _forge_score(hub, original_id, *, declare_repair=False):
    from prelude_hub.evaluation import _seal
    if declare_repair:
        original_id = hub.replay(original_id, "numeric", {})["evaluation"]
        payload = deepcopy(hub.store.get(original_id)["payload"])
    else:
        payload = deepcopy(hub.store.get(original_id)["payload"])
        payload["inputs"] = [original_id]
    payload["bundle"]["attempts"][0]["verdict"]["value"] = 0
    payload["bundle"]["attempts"][0]["score"] = 0.0
    payload["bundle"] = _seal(payload["bundle"])
    return hub.store.put("evaluation", payload)


@pytest.mark.parametrize("intermediate", [False, True])
def test_forged_evaluation_cannot_gain_verified_status_through_runtime_ancestry(campaign, tmp_path, intermediate):
    from prelude_hub.reporting import build_report
    original, comparison, frozen, runs = campaign
    hub = clone_hub(original, tmp_path)
    forged = _forge_score(hub, runs[2]["evaluation"], declare_repair=intermediate)
    if intermediate:
        forged = hub.replay(forged, "numeric", {})["evaluation"]
    inputs = [runs[1]["evaluation"], forged]
    with pytest.raises(HubError, match="REVIEW_REPAIR"):
        review.validate_evaluation_evidence(hub, inputs)
    fake = deepcopy(hub.store.get(comparison)["payload"])
    fake["inputs"] = inputs
    fake_id = hub.store.put("comparison", fake)
    for operation in (
        lambda: prepare_review(hub, fake_id, tmp_path / "forged-packet"),
        lambda: build_report(hub, fake_id),
        lambda: hub.compare(*inputs),
        lambda: hub.recommend("simulation/prelude/reference/sft", frozen["plan"]["arms"]["treatment"]["data_build"], [fake_id], "forged"),
    ):
        with pytest.raises(HubError, match="REVIEW_REPAIR"):
            operation()


def _legacy_extraction(hub, original_id, *, wrapper=True):
    from prelude_hub.evaluation import replay
    payload = hub.store.get(original_id)["payload"]
    bundle = replay(payload["bundle"], "extraction", changes={"extractor": "legacy-wrapper-v0"},
                    extractor=lambda attempt: {"reasoning": "", "final": ("WRAPPER " if wrapper else "") + attempt["raw_output"], "tools": []})
    return hub.store.put("evaluation", {**payload, "inputs": [original_id], "bundle": bundle})


@pytest.mark.parametrize("changed", ["verdict", "status", "tools", "raw", "undeclared_protocol", "forbidden_change"])
def test_unavailable_historical_extractor_cannot_launder_other_evidence(campaign, tmp_path, changed):
    from prelude_hub.evaluation import _seal, _trace_hashes
    original, _, _, runs = campaign
    hub = clone_hub(original, tmp_path)
    legacy_id = _legacy_extraction(hub, runs[2]["evaluation"], wrapper=changed != "verdict")
    payload = deepcopy(hub.store.get(legacy_id)["payload"])
    bundle = payload["bundle"]
    first = bundle["attempts"][0]
    if changed == "verdict":
        first["verdict"]["value"] = 0
        first["score"] = 0.0
    elif changed == "status":
        first.update(status="failed", verdict=None, score=None, error={"code": "invented"}, finish_reason="error")
    elif changed == "tools":
        first["channels"]["tools"] = [{"PRIVATE": "invented"}]
    elif changed == "raw":
        first["raw_output"] = "invented generation"
    elif changed == "undeclared_protocol":
        for layer in ("submitted", "resolved", "effective"):
            bundle[layer]["protocol"]["uncertainty"] = "invented"
    else:
        bundle["repair"]["changed_fields"] = ["extractor", "seed"]
    _trace_hashes(first, bundle["effective"]["protocol"])
    from prelude_hub.producer_evidence import reference_capture
    bundle["metric_evidence"] = reference_capture(bundle)
    payload["bundle"] = _seal(bundle)
    forged = hub.store.put("evaluation", payload)
    corrected = hub.replay(forged, "extraction", {"extractor": "fixture-channel-parser-v1"})["evaluation"]
    with pytest.raises(HubError, match="REVIEW_REPAIR"):
        review.validate_evaluation_evidence(hub, [runs[1]["evaluation"], corrected])


def test_numeric_replay_cannot_clear_unavailable_historical_extraction(campaign, tmp_path):
    original, _, _, runs = campaign
    hub = clone_hub(original, tmp_path)
    legacy = _legacy_extraction(hub, runs[2]["evaluation"])
    numeric = hub.replay(legacy, "numeric", {})["evaluation"]
    with pytest.raises(HubError, match="REVIEW_REPAIR"):
        review.validate_evaluation_evidence(hub, [runs[1]["evaluation"], numeric])


@pytest.mark.parametrize("change", ["score", "generation"])
def test_self_consistent_fabricated_root_is_not_claimed_as_authenticated_execution(campaign, tmp_path, change):
    """An internally consistent producer assertion is not proof of its execution."""
    from prelude_hub.evaluation import _seal, _trace_hashes
    original, _, _, runs = campaign
    hub = clone_hub(original, tmp_path)
    producer = deepcopy(hub.store.get(runs[2]["run"])["payload"])
    evaluation = deepcopy(hub.store.get(producer["evaluation"])["payload"])
    attempt = evaluation["bundle"]["attempts"][0]
    attempt["verdict"]["value"] = 0
    attempt["score"] = 0.0
    if change == "generation":
        attempt["raw_output"] = "fabricated runtime generation"
        attempt["channels"]["final"] = attempt["raw_output"]
        attempt["token_counts"]["output"] = len(attempt["raw_output"].split())
        _trace_hashes(attempt, evaluation["bundle"]["effective"]["protocol"])
    from prelude_hub.producer_evidence import reference_capture
    evaluation["bundle"]["metric_evidence"] = reference_capture(evaluation["bundle"])
    evaluation["bundle"] = _seal(evaluation["bundle"])
    fabricated_evaluation = hub.store.put("evaluation", evaluation)
    producer["evaluation"] = fabricated_evaluation
    producer["inputs"] = [producer["request"], producer["lock"], producer["checkpoint"], fabricated_evaluation]
    fabricated_run = hub.store.put("run", producer)
    # An entirely asserted packet need not reveal a second, genuine receipt.
    shutil.rmtree(hub.store.path(runs[2]["run"]))
    compared = hub.compare(runs[1]["evaluation"], fabricated_evaluation)
    packet = tmp_path / "asserted-packet"
    result = prepare_review(hub, compared["comparison"], packet)
    checked = verify_review(packet)
    assert checked["verified"] is True
    assert checked["producer_authenticated"] is result["report"]["producer_authenticated"] is False
    assert checked["verification_scope"] == result["report"]["verification_scope"] == "retained_bytes_and_claims_consistency"
    assert fabricated_run in checked["report"]["successful_runs"]
    assert runs[2]["run"] not in checked["report"]["runs"]


def test_repair_validation_requires_explicit_prevalidated_runtime_roots(campaign):
    hub, comparison, _, runs = campaign
    evaluations = hub.store.get(comparison)["payload"]["inputs"]
    closure = review._closure(hub.store, evaluations)
    with pytest.raises(HubError, match="REVIEW_REPAIR"):
        review._validate_repairs(hub, closure, evaluations, set())
    for run in runs[1:]:
        review._validate_run(hub, run["run"])
    review._validate_repairs(hub, closure, evaluations, {run["evaluation"] for run in runs[1:]})


def test_policy_visibility_distinguishes_exact_builtin_from_custom_identifiers():
    from prelude_hub.admission import DEFAULT_POLICY
    builtin = {"policy": DEFAULT_POLICY, "policy_digest": digest(DEFAULT_POLICY)}
    assert review._policy_identity(builtin) == {"id": DEFAULT_POLICY["id"], "policy_digest": digest(DEFAULT_POLICY), "builtin": True}
    custom_policy = {**DEFAULT_POLICY, "id": "dataset-admission@2"}
    custom = {"policy": custom_policy, "policy_digest": digest(custom_policy)}
    assert review._policy_identity(custom) == {"id": "dataset-admission@2", "policy_digest": digest(custom_policy), "builtin": False}
    assert review._policy_identity({}) == {"id": None, "policy_digest": None, "builtin": False}
    assert review._policy_identity({**builtin, "policy_digest": "sha256:" + "0" * 64})["builtin"] is False
