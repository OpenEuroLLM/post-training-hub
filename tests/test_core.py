"""Storage, identity, authoring and checkpoint invariants C01–C06, P01–P02, T02–T04."""
from concurrent.futures import ThreadPoolExecutor
import os

import pytest

from prelude_hub.config import fields, load_config, resolve_experiment
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, canonical_json, digest
from prelude_hub.lineage import merge, remaining
from prelude_hub.store import ArtifactStore


def test_canonical_identity_and_actionable_errors():
    assert digest({"b": 2, "a": "ä"}) == digest({"a": "ä", "b": 2})
    assert canonical_json({"a": "ä"}) == b'{"a":"\xc3\xa4"}'
    assert bytes_digest(b"abc") == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    for value in [float("nan"), object()]:
        with pytest.raises(HubError, match="INVALID_JSON"):
            digest(value)
    error = HubError("E", "message", "field", "fix")
    assert error.as_dict() == {"code": "E", "message": "message", "location": "field", "hint": "fix"}
    assert str(error) == "E [field]: message\nNext: fix"
    assert str(HubError("E", "message")) == "E: message"


@pytest.fixture
def store(tmp_path):
    return ArtifactStore(tmp_path / "state")


def test_artifacts_are_content_addressed_and_all_reads_verified(store):
    payload = {"value": "stable"}
    first = store.put("source", payload, {"parts/a.json": b"[]", "empty": b""})
    assert store.put("source", payload, {"empty": b"", "parts/a.json": b"[]"}) == first
    assert store.get(first)["payload"] == {**payload, "simulation": True}
    assert store.read_file(first, "parts/a.json") == b"[]"
    assert [x["id"] for x in store.list()] == [first]
    assert store.list("different") == []
    assert store.list("source")[0]["id"] == first
    (store.objects / ".pending-hidden").mkdir()
    assert len(store.list()) == 1
    with pytest.raises(HubError, match="UNLISTED_FILE"):
        store.read_file(first, "unlisted")


@pytest.mark.parametrize("name", ["", "/outside", "../outside", "a/../b", "a\\b", "a//b", "./a", "manifest.json"])
def test_file_paths_cannot_escape_or_shadow_manifest(store, name):
    with pytest.raises(HubError, match="UNSAFE_PATH"):
        store.put("source", {}, {name: b"value"})
    assert not list(store.objects.iterdir())


@pytest.mark.parametrize("identity", [None, "sha256:abc", "../bad", "md5:" + "0" * 64])
def test_invalid_artifact_ids(store, identity):
    with pytest.raises(HubError, match="INVALID_ID"):
        store.get(identity)


def test_missing_invalid_corrupt_and_extra_bytes_fail_closed(store):
    missing = digest("missing")
    with pytest.raises(HubError, match="MISSING_ARTIFACT"):
        store.get(missing)
    obj = store.put("source", {}, {"data": b"valid"})
    path = store.path(obj)
    (path / "extra").write_bytes(b"stray")
    with pytest.raises(HubError, match="INCOMPLETE_ARTIFACT"):
        store.get(obj)
    (path / "extra").unlink()
    (path / "data").write_bytes(b"wrong")
    with pytest.raises(HubError, match="CORRUPT_ARTIFACT"):
        store.get(obj)
    (path / "data").unlink()
    with pytest.raises(HubError, match="INCOMPLETE_ARTIFACT"):
        store.get(obj)
    (path / "manifest.json").write_text('{"partial":')
    with pytest.raises(HubError, match="MISSING_ARTIFACT"):
        store.get(obj)
    (path / "manifest.json").write_text('{}')
    with pytest.raises(HubError, match="CORRUPT_ARTIFACT"):
        store.get(obj)


def install_manifest(store, value):
    identity = digest(value)
    path = store.path(identity)
    path.mkdir()
    (path / "manifest.json").write_bytes(canonical_json(value))
    return identity


def test_unsupported_manifest_version_is_rejected(store):
    obj = install_manifest(store, {"schema_version": 2, "kind": "source", "payload": {}, "files": {}})
    with pytest.raises(HubError, match="INVALID_MANIFEST"):
        store.get(obj)


@pytest.mark.parametrize("location", ["directory", "manifest", "file"])
def test_artifact_symlinks_are_not_accepted(store, tmp_path, location):
    obj = store.put("source", {}, {"data": b"valid"})
    path = store.path(obj)
    if location == "directory":
        moved = tmp_path / "outside"
        path.rename(moved)
        path.symlink_to(moved, target_is_directory=True)
    else:
        target = path / ("manifest.json" if location == "manifest" else "data")
        moved = tmp_path / "outside"
        target.rename(moved)
        target.symlink_to(moved)
    with pytest.raises(HubError, match="UNSAFE_PATH"):
        store.get(obj)


def test_interrupted_artifact_publication_preserves_prior_state(store, monkeypatch):
    prior = store.put("source", {"generation": 1}, {"data": b"v1"})
    original = os.rename
    def fail_publish(source, destination):
        raise OSError("injected storage interruption")
    monkeypatch.setattr("prelude_hub.store.os.rename", fail_publish)
    with pytest.raises(OSError, match="interruption"):
        store.put("source", {"generation": 2}, {"data": b"v2"})
    assert store.read_file(prior, "data") == b"v1"
    assert not list(store.objects.glob(".pending-*"))
    monkeypatch.setattr("prelude_hub.store.os.rename", original)
    assert store.put("source", {"generation": 2}) != prior


def test_concurrent_artifact_publication_converges(store):
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda _: store.put("source", {"shared": True}, {"nested/data": b"x" * 5000}), range(32)))
    assert len(set(ids)) == 1
    assert store.read_file(ids[0], "nested/data") == b"x" * 5000
    assert not list(store.objects.glob(".pending-*"))


def test_shared_ancestry_and_simulation_cannot_be_laundered(store):
    root = store.put("source", {"simulation": True})
    left = store.put("build", {"inputs": [root]})
    right = store.put("build", {"inputs": [root]})
    with pytest.raises(HubError, match="SIMULATION_LAUNDERING"):
        store.put("build", {"inputs": [left], "simulation": False})
    final = store.put("build", {"inputs": [left, right]})
    assert store.get(final)["payload"]["simulation"] is True
    assert set(store.verify(final)) == {root, left, right, final}
    (store.path(root) / "manifest.json").unlink()
    with pytest.raises(HubError, match="MISSING_ARTIFACT"):
        store.verify(final)


def recommendation_inputs(store, *, simulation=True):
    target = store.put("selection", {"simulation": simulation})
    evidence = store.put("comparison", {"inputs": [target], "eligible": True,
                                        "data_builds": [target], "simulation": simulation})
    return target, evidence


def test_recommendation_cas_history_actions_and_scope_isolation(store):
    target, evidence = recommendation_inputs(store)
    assert store.recommendation("simulation/prelude/v1/sft") is None
    first = store.decide("simulation/prelude/v1/sft", target, [evidence], "Passed fixture checks")
    assert store.recommendation("simulation/prelude/v1/sft")["target"] == target
    with pytest.raises(HubError, match="STALE_RECOMMENDATION"):
        store.decide("simulation/prelude/v1/sft", target, [evidence], "stale update")
    second = store.decide("simulation/prelude/v1/sft", target, [evidence], "Wait for real qualification", expected=first, action="defer")
    assert store.recommendation("simulation/prelude/v1/sft")["target"] == target
    assert store.get(second)["payload"]["previous"] == first
    other = store.decide("simulation/prelude/v2/sft", target, [evidence], "Independent release")
    assert other != first
    empty = store.decide("simulation/prelude/v3/sft", target, [evidence], "No promotion yet", action="retain")
    assert store.get(empty)["payload"]["target"] is None


def test_concurrent_recommendation_updates_one_wins(store):
    target, evidence = recommendation_inputs(store)
    def decide(index):
        try:
            return store.decide("simulation/shared/v1/sft", target, [evidence], f"review {index}")
        except HubError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(decide, range(6)))
    assert outcomes.count("STALE_RECOMMENDATION") == 5
    assert store.recommendation("simulation/shared/v1/sft")["decision_id"] in outcomes


def test_decisions_require_relevant_eligible_nonlaundered_evidence(store):
    target, evidence = recommendation_inputs(store)
    with pytest.raises(HubError, match="INVALID_DECISION"):
        store.decide("", target, [evidence], "rationale")
    with pytest.raises(HubError, match="MISSING_EVIDENCE"):
        store.decide("simulation/test", target, [], "rationale")
    with pytest.raises(HubError, match="INELIGIBLE_EVIDENCE"):
        store.decide("simulation/test", target, [target], "rationale")
    unrelated = store.put("comparison", {"eligible": True, "data_builds": []})
    with pytest.raises(HubError, match="UNRELATED_EVIDENCE"):
        store.decide("simulation/test", target, [unrelated], "rationale")
    with pytest.raises(HubError, match="SIMULATION_ONLY"):
        store.decide("prelude/real/sft", target, [evidence], "rationale")
    with pytest.raises(HubError, match="UNQUALIFIED_PRODUCER"):
        store.put("comparison", {"eligible": True, "data_builds": [target], "simulation": False})


def experiment():
    return {"schema_version": 1, "experiment_id": "test", "hypothesis": "a controlled change",
            "baseline": {"data_build": "build-a", "base_model": "model", "train_recipe": "recipe",
                         "eval_suite": "suite", "seed": 42, "steps": 4},
            "treatment": {"data_build": "build-b"}, "allowed_diffs": ["data_build"]}


def test_flat_config_and_language_scalars(tmp_path):
    path = tmp_path / "experiment.yaml"
    path.write_text("schema_version: 1\nlanguage: no\nflag: false\ndate: 2026-12-16\n")
    data = load_config(path)
    assert data["language"] == "no"
    assert data["flag"] is False
    assert data["date"] == "2026-12-16"
    fields(data, set(data), {"schema_version"}, "config")
    result = resolve_experiment(experiment())
    assert result["changes"] == ["data_build"]
    assert result["budget_control"]["matched_unit"] == "optimizer_steps"
    assert result["arms"]["treatment"]["seed"] == 42


@pytest.mark.parametrize("text,code", [
    ("schema_version: 1\nkey: 1\nkey: 2", "DUPLICATE_KEY"),
    ("schema_version: 1\n1: value", "DUPLICATE_KEY"),
    ("schema_version: 1\nkey: &v 1", "IMPLICIT_INHERITANCE"),
    ("schema_version: 1\nkey: *v", "IMPLICIT_INHERITANCE"),
    ("[broken", "CONFIG_READ"), ("- list", "INVALID_CONFIG"), ("schema_version: 2", "SCHEMA_VERSION")])
def test_config_rejects_ambiguity(tmp_path, text, code):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    with pytest.raises(HubError, match=code):
        load_config(path)


def test_missing_config_and_fields(tmp_path):
    with pytest.raises(HubError, match="CONFIG_READ"):
        load_config(tmp_path / "missing")
    with pytest.raises(HubError, match="INVALID_CONFIG"):
        fields([], set(), set(), "config")
    with pytest.raises(HubError, match="INVALID_FIELDS"):
        fields({"unknown": True}, {"known"}, {"known"}, "config")


@pytest.mark.parametrize("change,code", [
    ({"schema_version": 2}, "SCHEMA_VERSION"), ({"experiment_id": ""}, "INVALID_CONFIG"),
    ({"allowed_diffs": ["data_build", "data_build"]}, "INVALID_DIFFS"),
    ({"allowed_diffs": [None]}, "INVALID_DIFFS"), ({"allowed_diffs": []}, "UNCONTROLLED_ABLATION"),
    ({"budget_control": {"matched_unit": "wall_clock"}}, "UNSUPPORTED_BUDGET"),
    ({"population_control": "best_effort"}, "POPULATION_CONTROL"),
    ({"treatment": {"framework": "another-framework"}, "allowed_diffs": ["framework"]}, "FRAMEWORK_CONTROL"),
    ({"baseline": {}}, "INVALID_FIELDS"),
])
def test_invalid_experiment(change, code):
    spec = experiment() | change
    with pytest.raises(HubError, match=code):
        resolve_experiment(spec)


@pytest.mark.parametrize("field,value", [("seed", True), ("steps", 0), ("data_build", ""), ("base_model", [])])
def test_invalid_arm_types(field, value):
    spec = experiment()
    spec["baseline"][field] = value
    if field in spec["treatment"]:
        spec["treatment"][field] = value
        spec["allowed_diffs"] = []
    with pytest.raises(HubError, match="INVALID_CONFIG"):
        resolve_experiment(spec)


def checkpoint(store, rows, parents=(), granularity="row"):
    return store.put("checkpoint", {"inputs": list(parents), "parents": list(parents), "simulation": True,
                                    "consumption": {"granularity": granularity, "committed_record_ids": rows}})


def population():
    return [{"record_id": key, "messages": [{"role": "assistant", "content": message}]} for key, message in [("a", "same"), ("b", "same"), ("c", "other"), ("d", "last")]]


def test_remainders_branches_merges_and_duplicate_families(store):
    root = checkpoint(store, ["a"])
    left, right = checkpoint(store, ["c"], [root]), checkpoint(store, ["d"], [root])
    independent = checkpoint(store, [])
    combined = merge(store, [left, right])
    assert remaining(store, left, population())["remaining"] == ["b", "d"]
    assert remaining(store, independent, population())["remaining"] == ["a", "b", "c", "d"]
    report = remaining(store, combined, population())
    assert report["ancestry_checkpoints"] == 4
    assert report["committed_source_records"] == ["a", "c", "d"]
    assert report["remaining"] == ["b"]
    assert remaining(store, combined, population(), policy="exclude_seen_families")["remaining"] == []
    assert remaining(store, combined, population(), policy="report")["unseen_records_in_seen_families"] == ["b"]


def test_coarse_consumption_is_unknown_and_blocks_exclusion(store):
    parent = checkpoint(store, None, granularity="checkpoint")
    child = checkpoint(store, ["a"], [parent])
    result = remaining(store, child, population(), policy="report")
    assert result["status"] == "unknown" and result["remaining"] is None
    with pytest.raises(HubError, match="UNKNOWN_CONSUMPTION"):
        remaining(store, child, population())


def test_lineage_bad_policies_kinds_records_and_parents(store):
    root = checkpoint(store, ["a"])
    with pytest.raises(HubError, match="REPLAY_POLICY"):
        remaining(store, root, population(), policy="guess")
    wrong = store.put("source", {})
    with pytest.raises(HubError, match="ARTIFACT_KIND"):
        remaining(store, wrong, population())
    invalid = checkpoint(store, None)
    with pytest.raises(HubError, match="CONSUMPTION_EVIDENCE"):
        remaining(store, invalid, population())
    with pytest.raises(HubError, match="DUPLICATE_RECORD"):
        remaining(store, root, population() * 2)
    for parents in [[], [root], [root, root]]:
        with pytest.raises(HubError, match="MERGE_PARENTS"):
            merge(store, parents)
    with pytest.raises(HubError, match="ARTIFACT_KIND"):
        merge(store, [root, wrong])


def test_cycles_fail_even_for_custom_repository_adapter(store, monkeypatch):
    # An injected repository models externally imported ancestry cycles. Content
    # addressed filesystem objects cannot practically self-hash a cycle.
    manifests = {"a": {"kind": "checkpoint", "payload": {"inputs": ["b"], "parents": ["b"], "consumption": {"granularity": "row", "committed_record_ids": []}}},
                 "b": {"kind": "checkpoint", "payload": {"inputs": ["a"], "parents": ["a"], "consumption": {"granularity": "row", "committed_record_ids": []}}}}
    monkeypatch.setattr(store, "get", manifests.__getitem__)
    with pytest.raises(HubError, match="LINEAGE_CYCLE"):
        store.verify("a")
    with pytest.raises(HubError, match="LINEAGE_CYCLE"):
        remaining(store, "a", population())


def test_failed_recommendation_publication_is_retryable(store, monkeypatch):
    target, evidence = recommendation_inputs(store)
    initial = store.decide("simulation/recovery", target, [evidence], "initial")
    original = os.replace
    def interrupt(source, destination):
        raise OSError("publication interrupted")
    monkeypatch.setattr("prelude_hub.store.os.replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        store.decide("simulation/recovery", target, [evidence], "next", expected=initial)
    assert store.recommendation("simulation/recovery")["decision_id"] == initial
    monkeypatch.setattr("prelude_hub.store.os.replace", original)
    recovered = store.decide("simulation/recovery", target, [evidence], "next", expected=initial)
    assert store.recommendation("simulation/recovery")["decision_id"] == recovered
    assert not list((store.root / "recommendations").glob("*.pending"))


def test_returned_file_bytes_are_reverified(store, monkeypatch):
    obj = store.put("source", {}, {"data": b"valid"})
    target = store.path(obj) / "data"
    from prelude_hub import store as store_module
    original = store_module._read_regular
    reads = 0
    def change_between_reads(path):
        nonlocal reads
        if path == target:
            reads += 1
            if reads == 2:
                return b"modified after manifest verification"
        return original(path)
    monkeypatch.setattr(store_module, "_read_regular", change_between_reads)
    with pytest.raises(HubError, match="CORRUPT_ARTIFACT"):
        store.read_file(obj, "data")


@pytest.mark.parametrize("kind,payload,files", [("", {}, None), ("source", None, None), ("source", [], None),
                                               ("source", {}, []), ("source", {}, {"part": "text"}),
                                               ("source", {"inputs": "wrong"}, None),
                                               ("source", {"simulation": "false"}, None)])
def test_store_public_boundary_rejects_wrong_types(store, kind, payload, files):
    with pytest.raises(HubError):
        store.put(kind, payload, files)


@pytest.mark.parametrize("manifest", [None, [], {"schema_version": 1, "kind": "source", "payload": [], "files": {}},
                                     {"schema_version": 1, "kind": "", "payload": {}, "files": {}}])
def test_untrusted_manifest_shapes_raise_domain_errors(store, manifest):
    identity = install_manifest(store, manifest)
    with pytest.raises(HubError):
        store.get(identity)


def test_nonstring_json_keys_cannot_collide_with_string_keys():
    with pytest.raises(HubError, match="INVALID_JSON"):
        digest({1: "value"})


def test_unused_diff_permission_requires_explicit_actual_experiment():
    spec = experiment()
    spec["allowed_diffs"].append("seed")
    with pytest.raises(HubError):
        resolve_experiment(spec)


@pytest.mark.parametrize("allowed,code", [([], "NO_TREATMENT"), (["data_build"], "UNUSED_DIFFS")])
def test_experiment_needs_an_actual_treatment(allowed, code):
    spec = experiment()
    spec["treatment"] = {}
    spec["allowed_diffs"] = allowed
    with pytest.raises(HubError, match=code):
        resolve_experiment(spec)


def test_scheduled_rows_is_an_explicit_budget_unit():
    spec = experiment()
    spec["budget_control"] = {"matched_unit": "scheduled_rows"}
    assert resolve_experiment(spec)["budget_control"] == {"matched_unit": "scheduled_rows"}


def test_config_never_silently_reinterprets_octal_or_sexagesimal_seeds(tmp_path):
    path = tmp_path / "scalars.yaml"
    path.write_text("schema_version: 1\nleading_zero: 012\nsexagesimal: 1:10\nexplicit_octal: 0o12\ndecimal: 12\n")
    assert load_config(path) == {"schema_version": 1, "leading_zero": "012", "sexagesimal": "1:10", "explicit_octal": 10, "decimal": 12}


def test_merge_requires_known_model_signature_agreement(tmp_path):
    store = ArtifactStore(tmp_path)
    first = store.put("checkpoint", {"model_signature": "generation-a", "simulation": True})
    second = store.put("checkpoint", {"model_signature": "generation-b", "simulation": True})
    with pytest.raises(HubError, match="MERGE_INCOMPATIBLE"):
        merge(store, [first, second])


def test_listing_corruption_is_diagnostic_and_never_a_matching_reference(store):
    artifact = store.put("source", {"simulation": True})
    (store.path(artifact) / "manifest.json").write_text("{broken")
    assert store.list("source") == []
    diagnostics = store.list()
    assert diagnostics[0]["id"] == artifact
    assert diagnostics[0]["kind"] == "corrupt"
    assert diagnostics[0]["payload"]["error"]["code"] == "MISSING_ARTIFACT"
