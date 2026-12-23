"""Scoped evidence remains visible without inheriting unobserved coverage."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from prelude_hub import entrypoint, qualification_advice as advice, qualification_import as importer
from prelude_hub import qualification_registry as registry
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, digest
from test_native_runtime_review import collection
from test_qualification_registry import target as registry_target, record, write


ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/qualifications/lumi-prelude9b-20261218.json"


@pytest.fixture
def target(tmp_path):
    return registry_target.__wrapped__(tmp_path)


def catalog(target, *, evidence=True):
    home, spec, original = target
    write(home / "evidence.json", record(original))
    return write(home / "targets.json", {"schema_version": 1, "targets": [spec],
                                        "evidence": ["evidence.json"] if evidence else []})


def test_public_ledger_import_preserves_three_scopes_and_never_promotes(tmp_path):
    output = tmp_path / "import.json"
    result = importer.import_receipt(LEDGER, output)
    assert json.loads(output.read_bytes()) == result
    assert result["source"] == {"kind": "native_prelude9b_gpu_qualification",
        "bytes": LEDGER.stat().st_size, "sha256": bytes_digest(LEDGER.read_bytes())}
    assert len(result["observations"]) == 3
    startup, sparse, dense = result["observations"]
    assert startup["measures"]["actual_input_shape"] == [1, 1808]
    assert sparse["measures"]["supervised_tokens_per_example"] == 15
    assert dense["measures"]["assistant_mask_tokens_per_example"] == 65517
    assert all(item["real_gpu_execution"] is True and item["simulation"] is True for item in result["observations"])
    assert all(item["registry_eligible"] is False and item["release_eligible"] is False for item in result["observations"])
    assert all("host_stack_identity_missing" in item["qualification_gaps"] for item in result["observations"])
    assert "scheduler/RNG" in " ".join(dense["limits"])
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        importer.import_receipt(LEDGER, output)
    assert output.read_bytes() == before and not list(tmp_path.glob(".qualification-*"))


def test_collection_import_checks_bindings_without_copying_private_values(tmp_path):
    retained = collection(tmp_path / "collection")
    before = {path: path.read_bytes() for path in retained.rglob("*") if path.is_file()}
    result = importer.import_receipt(retained, tmp_path / "import.json")
    observed = result["observations"][0]
    assert observed["outcome"] == "observations_complete"
    assert observed["real_gpu_execution"] is None and observed["architecture_id"] is None
    assert observed["measures"]["complete_ranks"] == [0, 1]
    assert observed["registry_eligible"] is False
    assert "CANARY" not in json.dumps(result)
    assert before == {path: path.read_bytes() for path in retained.rglob("*") if path.is_file()}
    with pytest.raises(HubError, match="outside"):
        importer.import_receipt(retained, retained / "bad.json")
    (retained / "execution/process-result.json").write_text("{}")
    with pytest.raises(HubError, match="invalid or changed"):
        importer.import_receipt(retained, tmp_path / "corrupt.json")
    assert not (tmp_path / "corrupt.json").exists()


def test_import_refuses_unsupported_or_changed_receipts(tmp_path, monkeypatch):
    path = write(tmp_path / "unsupported.json", {"kind": "rl_run", "real_gpu_execution": True})
    with pytest.raises(HubError, match="Unsupported receipt"):
        importer.import_receipt(path, tmp_path / "output.json")
    original = importer.load_mapping
    def changing(path):
        value = original(path)
        Path(path).write_text("{}")
        return value
    monkeypatch.setattr(importer, "load_mapping", changing)
    with pytest.raises(HubError, match="changed during import"):
        importer.import_receipt(path, tmp_path / "output.json")


@pytest.mark.parametrize("field,value", [("real_gpu_execution", False), ("simulation", None),
    ("limits", None), ("real_model", {"architecture_id": ""}),
    ("runtime", {"native_base_revision": "floating"})])
def test_ledger_requires_explicit_typed_scope(tmp_path, field, value):
    ledger = json.loads(LEDGER.read_bytes())
    ledger[field] = value
    path = write(tmp_path / "ledger.json", ledger)
    with pytest.raises(HubError):
        importer.import_receipt(path, tmp_path / "output.json")


@pytest.mark.parametrize("field,value", [("startup", None), ("runtime", []),
    ("real_model", {}), ("sparse_supervision_64k", "bad"), ("retained_failures", "bad")])
def test_malformed_supported_ledger_is_actionable_before_output(tmp_path, field, value):
    ledger = json.loads(LEDGER.read_bytes())
    ledger[field] = value
    path = write(tmp_path / "ledger.json", ledger)
    with pytest.raises(HubError) as raised:
        importer.import_receipt(path, tmp_path / "output.json")
    assert raised.value.code == "QUALIFICATION_IMPORT"
    assert not (tmp_path / "output.json").exists()


def test_malformed_status_is_actionable_via_cli(tmp_path, capsys):
    ledger = json.loads(LEDGER.read_bytes())
    ledger["startup"]["status"] = {"unexpected": True}
    path = write(tmp_path / "ledger.json", ledger)
    assert entrypoint.main(["qualification", "import", str(path), "--output", str(tmp_path / "out.json"), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "QUALIFICATION_IMPORT"


@pytest.mark.parametrize("field,value", [("actual_input_shape", [1, 2048]),
    ("optimizer_steps", "six"), ("integration_patch_sha256", "unknown")])
def test_long_context_scope_is_not_inferred_from_a_label(tmp_path, field, value):
    ledger = json.loads(LEDGER.read_bytes())
    ledger["sparse_supervision_64k"][field] = value
    path = write(tmp_path / "ledger.json", ledger)
    with pytest.raises(HubError):
        importer.import_receipt(path, tmp_path / "output.json")


@pytest.mark.parametrize("change", ["tamper", "promote", "duplicate", "source", "empty"])
def test_import_manifest_rejects_corruption_or_promotion(tmp_path, change):
    value = importer.import_receipt(LEDGER, tmp_path / "import.json")
    if change in {"tamper", "promote"}:
        value["observations"][0]["registry_eligible"] = True
    elif change == "duplicate":
        value["observations"].append(value["observations"][0])
    elif change == "source":
        value["source"]["sha256"] = "sha256:" + "x" * 64
    else:
        value["observations"] = []
    if change != "tamper":
        value["import_id"] = digest({key: item for key, item in value.items() if key != "import_id"})
    with pytest.raises(HubError):
        importer.validate_import(value)


def test_catalog_makes_real_scope_visible_but_keeps_all_unknowns():
    result = registry.check_registry(ROOT / "qualification/environment/targets.yaml")
    assert len(result["results"]) == 27
    assert {row["status"] for row in result["results"]} == {"unknown"}
    assert len(result["observations"]) == 3
    assert len(result["results"][0]["related_observations"]) == 3
    assert all(not row["evidence"] for row in result["results"])
    text = advice.describe(result)
    assert "27 unknown" in text and "65,536-token dense" in text and "do not satisfy coverage" in text


def test_frontdoor_filters_unrelated_architectures_but_keeps_site_source_differences(target):
    home, spec, _ = target
    path = catalog(target)
    importer.import_receipt(LEDGER, home / "observations.json")
    config = json.loads(path.read_bytes())
    config["observations"] = ["observations.json"]
    write(path, config)
    result = advice.advice_for_run(home / "run.json", site=home / "site.json", targets=path)
    assert result["observations"] == []
    spec["architecture"]["id"] = "Prelude-9B"
    config["targets"] = [spec]
    write(path, config)
    result = advice.advice_for_run(home / "run.json", site=home / "site.json", targets=path)
    assert len(result["observations"]) == 3
    assert "Coverage differs:" in advice.describe(result)
    for observed in result["observations"]:
        assert "framework.revision" in observed["coverage_differences"]
        assert "runtime.cluster" in observed["coverage_differences"]
        assert "full_workload_identity_missing" in observed["qualification_gaps"]
    assert advice.advice_for_run(home / "unregistered.json", targets=path)["observations"] == []


def test_selected_site_uses_only_its_registered_runtime_and_workload(target):
    home, spec, original = target
    spec["architecture"]["id"] = "Prelude-9B"
    importer.import_receipt(LEDGER, home / "observations.json")
    second_site = json.loads((home / "site.json").read_bytes())
    second_site["container"]["image"] = "/second/image.sif"
    write(home / "second-site.json", second_site)
    second_runtime = json.loads((home / "runtime.json").read_bytes())
    second_runtime["cluster"] = "lumi"
    write(home / "second-runtime.json", second_runtime)
    write(home / "second-workload.json", {"sequence_lengths": [2048], "supervised_tokens": [15]})
    second = dict(spec, id="second", site="second-site.json", runtime="second-runtime.json", workload="second-workload.json")
    path = write(home / "targets.json", {"schema_version": 1, "targets": [spec, second],
        "evidence": [], "observations": ["observations.json"]})
    first = advice.advice_for_run(home / "run.json", site=home / "site.json", targets=path)
    assert {row["target"] for row in first["results"]} == {spec["id"]}
    assert len(first["observations"]) == 3
    second_result = advice.advice_for_run(home / "run.json", site=home / "second-site.json", targets=path)
    assert {row["target"] for row in second_result["results"]} == {"second"}
    assert all("runtime.cluster" not in item["coverage_differences"] for item in second_result["observations"])
    unbound = advice.advice_for_run(home / "run.json", targets=path)
    assert len(unbound["results"]) == 8 and len(unbound["observations"]) == 3
    assert all(row["status"] == "unknown" and "site" in row["differences"] for row in unbound["results"])
    assert "runtime.cluster" in unbound["results"][0]["related_observations"][0]["coverage_differences"]
    assert "runtime.cluster" not in unbound["results"][-1]["related_observations"][0]["coverage_differences"]
    assert "Scoped observations retained: 3" in advice.brief(unbound)
    # Even byte-identical site files are distinct bindings until explicitly paired.
    write(home / "unpaired-site.json", json.loads((home / "site.json").read_bytes()))
    unpaired = advice.advice_for_run(home / "run.json", site=home / "unpaired-site.json", targets=path)
    assert len(unpaired["results"]) == 1 and unpaired["observations"] == []
    assert "for the selected site" in unpaired["results"][0]["differences"][0]
    # A null intended site does not grant a pairing either.
    spec["site"] = None
    write(path, {"schema_version": 1, "targets": [spec], "evidence": []})
    assert advice.advice_for_run(home / "run.json", site=home / "site.json", targets=path)["results"][0]["capability"] == "site_binding"


@pytest.mark.parametrize("field,value", [("sft.max_seq_length", 32768),
    ("new_key", "unclassified")])
def test_advice_warns_after_material_native_change(target, field, value):
    home, _, _ = target
    path = catalog(target)
    native = json.loads((home / "native.json").read_bytes())
    parts = field.split(".")
    parent = native if len(parts) == 1 else native[parts[0]]
    parent[parts[-1]] = value
    write(home / "native.json", native)
    result = advice.advice_for_run(home / "run.json", site=home / "site.json", targets=path)
    row = next(row for row in result["results"] if row["capability"] == "sft_capacity")
    assert row["status"] == "changed" and "inputs.native." + field in row["differences"]
    assert result["current_runtime"] == "unknown" and result["runtime_verified"] is False


@pytest.mark.parametrize("key,value", [("framework", {"repository": "fork/post-training", "revision": "d" * 40}),
    ("runtime", {"host_stack_sha256": digest("new-host")})])
def test_new_fork_or_host_cannot_inherit_declared_coverage(target, key, value):
    home, _, _ = target
    path = catalog(target)
    name = "run.json" if key == "framework" else "runtime.json"
    config = json.loads((home / name).read_bytes())
    if key == "framework":
        config["owner"] = value
    else:
        config.update(value)
    write(home / name, config)
    result = advice.advice_for_run(home / "run.json", site=home / "site.json", targets=path)
    row = next(row for row in result["results"] if row["capability"] == "sft_capacity")
    assert row["status"] in {"unknown", "changed"} and not result["runtime_verified"]


def test_unknown_binding_keeps_reviewed_evidence_visible_without_a_match(target):
    home, spec, original = target
    pending = deepcopy(original)
    pending["unknown"] = ["runtime.driver"]
    result = next(row for row in registry.match(pending, [record(original)]) if row["capability"] == "sft_capacity")
    assert result["status"] == "unknown" and result["evidence"] == []
    assert result["related_scopes"][0]["native_scope"] == "SYNTHETIC TEST DOUBLE"
    path = catalog(target)
    result = advice.advice_for_run(home / "run.json", targets=path)
    assert all(row["status"] == "unknown" and "site" in row["differences"] for row in result["results"])


def test_declared_match_never_verifies_current_runtime(target):
    home, _, _ = target
    result = advice.advice_for_run(home / "run.json", site=home / "site.json", targets=catalog(target))
    assert next(row for row in result["results"] if row["capability"] == "sft_capacity")["status"] == "matched"
    assert result["runtime_verified"] is False and result["current_runtime"] == "unknown"
    assert "current worker runtime unverified" in advice.brief(result)


def test_two_k_receipt_cannot_qualify_a_32k_run(target):
    home, spec, _ = target
    native = json.loads((home / "native.json").read_bytes())
    native["sft"]["max_seq_length"] = 2048
    write(home / "native.json", native)
    write(home / "workload.json", {"sequence_lengths": [2048], "supervised_tokens": [2000]})
    small = registry.load_target(spec, home)
    write(home / "evidence.json", record(small))
    catalog_path = write(home / "targets.json", {"schema_version": 1, "targets": [spec], "evidence": ["evidence.json"]})
    native["sft"]["max_seq_length"] = 32768
    write(home / "native.json", native)
    write(home / "workload.json", {"sequence_lengths": [32768], "supervised_tokens": [32700]})
    result = advice.advice_for_run(home / "run.json", site=home / "site.json", targets=catalog_path)
    row = next(row for row in result["results"] if row["capability"] == "sft_capacity")
    assert row["status"] == "changed"
    assert set(row["differences"]) == {"inputs.native.sft.max_seq_length", "inputs.workload.sequence_lengths", "inputs.workload.supervised_tokens"}
    assert result["runtime_verified"] is False


def test_missing_default_catalog_and_explicit_invalid_catalog_differ(tmp_path, monkeypatch):
    missing = tmp_path / "missing.json"
    monkeypatch.setattr(advice, "DEFAULT_TARGETS", missing)
    result = advice.advice_for_run(tmp_path)
    assert result["results"][0]["status"] == "unknown"
    assert "catalog unavailable" in result["results"][0]["differences"][0]
    with pytest.raises(HubError, match="Explicit qualification catalog"):
        advice.advice_for_run(tmp_path, targets=missing)
    write(missing, {"schema_version": 1, "targets": [], "evidence": []})
    assert "pairing" in advice.advice_for_run(tmp_path)["results"][0]["differences"][0]


@pytest.mark.parametrize("machine", [False, True])
def test_public_import_and_check_frontdoors(tmp_path, capsys, machine):
    flags = ["--json"] if machine else []
    assert entrypoint.main(["qualification", "import", str(LEDGER), "--output", str(tmp_path / "import.json"), *flags]) == 0
    text = capsys.readouterr().out
    assert len(json.loads(text)["result"]["observations"]) == 3 if machine else "Registry eligible: false" in text
    assert entrypoint.main(["qualification", "check", "--targets", str(ROOT / "qualification/environment/targets.yaml"), *flags]) == 0
    text = capsys.readouterr().out
    assert len(json.loads(text)["result"]["results"]) == 27 if machine else "27 unknown" in text


def test_public_readonly_command_refuses_allocation(tmp_path, capsys):
    assert entrypoint.main(["qualification", "check", "--targets", "unused", "--allocation", "42", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "USAGE"


@pytest.mark.parametrize("existing", [True, False])
def test_import_output_errors_have_local_actionable_hint(tmp_path, capsys, existing):
    output = tmp_path / "import.json" if existing else tmp_path / "missing" / "import.json"
    if existing:
        output.write_text("preserve")
    assert entrypoint.main(["qualification", "import", str(LEDGER), "--output", str(output), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert "new --output in an existing directory" in error["hint"]
    assert "sft status" not in error["hint"]
    if existing:
        assert output.read_text() == "preserve"


def test_human_output_escapes_controls():
    assert advice.plain("before\n\x1bafter") == r"before\n\x1bafter"
    assert "matched" in advice.brief({"results": [{"status": "matched", "differences": []}]})
