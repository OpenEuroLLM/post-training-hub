"""Standalone native SFT authoring preserves the shared science and attempt rules."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import yaml

from prelude_hub import campaign, config as configuration, native_handoff, sft_run
from prelude_hub.cli import main
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest
from prelude_hub.pinned_files import file_entry
from test_campaign import inputs as inputs, tokenizer as tokenizer, write_yaml
from test_native_handoff import native as native, finish


@pytest.fixture
def standalone(native):
    campaign_path, binding, output = native
    root = campaign_path.parent / "sft/standalone"
    root.mkdir(parents=True)
    shutil.copy2(campaign_path.parent / "model.yaml", root / "model.yaml")
    shutil.copy2(campaign_path.parent / "configs/sft-native.yaml", root / "train.yaml")
    authored = yaml.safe_load(campaign_path.read_text())
    write_yaml(root / "run.yaml", {
        "schema_version": 1, "kind": "sft_run", "name": authored["name"],
        "model": "model.yaml", "owner": {"repository": campaign.UPSTREAM, "revision": campaign.REVISION},
        "native_config": "train.yaml",
    })
    return root / "run.yaml", binding, output


def test_check_frontdoor_shows_unpaired_selected_site_without_qualification(standalone, tmp_path, capsys):
    path, binding, _ = standalone
    catalog = tmp_path / "targets.json"
    catalog.write_text(json.dumps({"schema_version": 1, "targets": [], "evidence": []}))
    assert main(["sft", "check", str(path), "--bindings", str(binding),
                 "--qualification-targets", str(catalog)]) == 0
    text = capsys.readouterr().out
    assert "Declared qualification coverage: 1 unknown" in text
    assert "current worker runtime unverified" in text
    result = sft_run.check_sft_run(path, bindings=binding, qualification_targets=catalog)
    assert result["qualification_advice"]["runtime_verified"] is False
    assert result["ready_for_training"] is False
    catalog.write_text('{"schema_version":99,"targets":[],"evidence":[]}')
    with pytest.raises(HubError, match="Explicit qualification catalog"):
        sft_run.check_sft_run(path, qualification_targets=catalog)
    binding.write_text('{}')
    with pytest.raises(HubError, match="Bind site_config"):
        sft_run.check_sft_run(path, bindings=binding)


@pytest.mark.parametrize("use_directory", [False, True])
def test_independent_run_needs_only_three_authored_files(standalone, tmp_path, capsys, monkeypatch, use_directory):
    path, binding, output = standalone
    argument = path.parent if use_directory else path
    # Remove all campaign machinery, including its native file: the run must
    # remain usable in isolation, not merely redirect to the old front door.
    home = path.parents[2]
    (home / "campaign.yaml").unlink()
    (home / "model.yaml").unlink()
    for folder in ("configs", "experiments", "release"):
        shutil.rmtree(home / folder)
    monkeypatch.chdir(tmp_path)
    assert main(["sft", "check", str(argument)]) == 0
    printed = capsys.readouterr().out
    assert "SFT run:" in printed and "Campaign:" not in printed
    assert "native producer validates" in printed and "No training" not in printed
    result = sft_run.check_sft_run(path)
    assert result["kind"] == "sft_run" and result["status"] == "authored_plan"
    assert result["ready_for_training"] is result["ready_for_release"] is False
    assert result["files"] == {name: file_entry(path.parent / name) for name in ("run.yaml", "model.yaml", "train.yaml")}
    assert main(["sft", "prepare", str(argument), "--bindings", str(binding), "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    assert "SFT run:" in printed and "No training or submission performed" in printed
    assert not (tmp_path / ".hub").exists()
    manifest = native_handoff._verify_handoff(output)
    assert manifest["authored_files"] == result["files"]
    assert manifest["kind"] == "native_campaign_handoff" and manifest["schema_version"] == 2
    assert manifest["status"] == "prepared_only" and manifest["release_eligible"] is False


def test_standalone_and_campaign_produce_identical_science(native, standalone, tmp_path):
    campaign_path, binding, _ = native
    path, _, output = standalone
    independent = sft_run.prepare_sft_run(path, binding, output)
    previous = campaign.prepare_campaign(campaign_path, binding, tmp_path / "campaign-handoff")
    assert independent["run"] == previous["campaign"] and "campaign" not in independent
    assert independent["kind"] == "sft_run" and independent["runtime_qualified"] is False
    a, b = Path(independent["output"]), Path(previous["output"])
    for name in ("source.jsonl", "upstream-template.jinja", "effective-template.jinja", "preparation.json", "prepared.jsonl"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    left, right = [yaml.safe_load((directory / "config.yaml").read_text()) for directory in (a, b)]
    # These are the only generated config values. Assert their actual targets
    # before substituting, so normalization cannot hide an incorrect path.
    for directory, config in ((a, left), (b, right)):
        manifest = native_handoff._verify_handoff(directory)
        assert config["run_name"] == Path(manifest["run_directory"]).name
        assert config["data"]["chat_template_path"] == str(directory / "effective-template.jinja")
        assert config["data"]["preparation_reference"] == str(directory / "preparation.json")
        assert config["data"]["datasets"][0]["path"] == str(directory / "prepared.jsonl")
    comparable = deepcopy(left)
    comparable["run_name"] = right["run_name"]
    for key in ("chat_template_path", "preparation_reference"):
        comparable["data"][key] = right["data"][key]
    comparable["data"]["datasets"][0]["path"] = right["data"]["datasets"][0]["path"]
    assert comparable == right
    manifests = [native_handoff._verify_handoff(directory) for directory in (a, b)]
    for key in ("native_frozen_files", "training_owner", "integration_patch", "site_pins", "declared_model", "local_model_files", "local_tokenizer_files", "worker_guard"):
        assert manifests[0][key] == manifests[1][key]
    # Metadata format stays compatible; independent preparation does not add a
    # new receipt schema merely to change the front-door noun.
    assert set(manifests[0]) == set(manifests[1])


def test_campaign_notes_do_not_change_run_identity_or_prevent_resume(standalone, tmp_path):
    path, binding, output = standalone
    notes = path.parents[2] / "campaigns/prelude.md"
    notes.parent.mkdir()
    notes.write_text("Try this standalone SFT run.\n")
    before = sft_run.check_sft_run(path)["files"]
    sft_run.prepare_sft_run(path, binding, output)
    finish(output, tmp_path / "first-collection")
    original_handoff = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    notes.write_text("Evaluation suggested a different checkpoint; preserve the earlier run.\n")
    assert sft_run.check_sft_run(path)["files"] == before
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    resumed = tmp_path / "resumed"
    sft_run.prepare_sft_run(path, binding, resumed)
    parent, child = [native_handoff._verify_handoff(p) for p in (output, resumed)]
    assert child["run_directory"] == parent["run_directory"]
    assert child["parent_handoff_id"] == parent["handoff_id"] and child["continuation"] == "resume"
    assert child["files"]["config.yaml"] == parent["files"]["config.yaml"]
    assert child["execution_directory"] != parent["execution_directory"]
    assert child["simulation"] is True
    assert {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()} == original_handoff


@pytest.mark.parametrize("change", ["native", "model-pin", "model-bytes", "site", "recipe-formatting"])
def test_changed_run_or_site_requires_new_run_not_resume(standalone, tmp_path, change):
    path, binding, output = standalone
    sft_run.prepare_sft_run(path, binding, output)
    finish(output, tmp_path / "collection")
    old_manifest = (output / "manifest.json").read_bytes()
    values = yaml.safe_load(binding.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(binding, values)
    if change == "native":
        recipe = path.parent / "train.yaml"
        config = yaml.safe_load(recipe.read_text())
        config["training"]["learning_rate"] *= 2
        write_yaml(recipe, config)
    elif change == "model-pin":
        model = path.parent / "model.yaml"
        doc = yaml.safe_load(model.read_text())
        doc["revision"] = "b" * 40
        write_yaml(model, doc)
    elif change == "model-bytes":
        (tmp_path / "model/config.json").write_text('{"changed":true}')
    elif change == "site":
        (tmp_path / "site.env").write_text("export HF_HOME=/different\n")
    else:
        recipe = path.parent / "train.yaml"
        recipe.write_text(recipe.read_text() + "\n# Byte identity is intentionally strict for resume.\n")
    with pytest.raises(HubError, match="Resume inputs"):
        sft_run.prepare_sft_run(path, binding, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()
    assert (output / "manifest.json").read_bytes() == old_manifest


def test_copied_run_can_change_science_without_changing_original(standalone, tmp_path):
    path, binding, output = standalone
    original = sft_run.check_sft_run(path)["files"]
    copied = tmp_path / "copied-run"
    shutil.copytree(path.parent, copied)
    run = yaml.safe_load((copied / "run.yaml").read_text())
    run["name"] = "other-release-shorter"
    write_yaml(copied / "run.yaml", run)
    config = yaml.safe_load((copied / "train.yaml").read_text())
    config["training"]["max_steps"] += 1
    write_yaml(copied / "train.yaml", config)
    assert sft_run.check_sft_run(path)["files"] == original
    first = sft_run.prepare_sft_run(path, binding, output)
    second = sft_run.prepare_sft_run(copied / "run.yaml", binding, tmp_path / "other-handoff")
    assert first["run"] != second["run"]
    first_config = yaml.safe_load((output / "config.yaml").read_text())
    second_config = yaml.safe_load((tmp_path / "other-handoff/config.yaml").read_text())
    assert second_config["training"]["max_steps"] == first_config["training"]["max_steps"] + 1
    assert first_config["run_name"] != second_config["run_name"]


@pytest.mark.parametrize("key,value", [
    ("schema_version", True), ("schema_version", 2), ("kind", "campaign"),
    ("name", None), ("name", ""), ("name", "contains spaces"),
    ("unknown", "typo"), ("config", {"training": {"max_steps": 2}}),
    ("owner", {"repository": campaign.UPSTREAM, "revision": "main"}),
    ("owner", {"repository": campaign.UPSTREAM, "revision": "a" * 40}),
    ("owner", {"repository": "another/trainer", "revision": campaign.REVISION}),
    ("owner", {"repository": campaign.UPSTREAM, "revision": campaign.REVISION, "typo": True}),
])
def test_invalid_metadata_and_unknown_producer_rejected(standalone, key, value):
    path, _, _ = standalone
    document = yaml.safe_load(path.read_text())
    document[key] = value
    write_yaml(path, document)
    with pytest.raises(HubError):
        sft_run.check_sft_run(path)


def test_missing_and_duplicate_descriptor_keys_rejected(standalone):
    path, _, _ = standalone
    original = path.read_text()
    path.write_text(original + "name: duplicate\n")
    with pytest.raises(HubError, match="DUPLICATE_KEY"):
        sft_run.check_sft_run(path)
    document = yaml.safe_load(original)
    document.pop("model")
    write_yaml(path, document)
    with pytest.raises(HubError, match="missing"):
        sft_run.check_sft_run(path)


@pytest.mark.parametrize("field", ["model", "native_config"])
@pytest.mark.parametrize("reference", [None, "", "/absolute.yaml", "../escaped.yaml", "run.yaml"])
def test_input_references_are_distinct_and_confined(standalone, field, reference):
    path, _, _ = standalone
    document = yaml.safe_load(path.read_text())
    document[field] = reference
    write_yaml(path, document)
    with pytest.raises(HubError, match="relative file|inside this run|separate files"):
        sft_run.check_sft_run(path)


def test_native_and_model_cannot_reference_same_file(standalone):
    path, _, _ = standalone
    document = yaml.safe_load(path.read_text())
    document["native_config"] = "./model.yaml"
    write_yaml(path, document)
    with pytest.raises(HubError, match="separate files"):
        sft_run.check_sft_run(path)


@pytest.mark.parametrize("field", ["model", "native_config"])
def test_symlink_cannot_escape_run_directory(standalone, tmp_path, field):
    path, _, _ = standalone
    document = yaml.safe_load(path.read_text())
    original = path.parent / document[field]
    elsewhere = tmp_path / (field + ".yaml")
    original.rename(elsewhere)
    original.symlink_to(elsewhere)
    with pytest.raises(HubError, match="stay inside"):
        sft_run.check_sft_run(path)


@pytest.mark.parametrize("field,value", [("unexpected", True), ("revision", "main"), ("schema_version", 2)])
def test_model_pins_remain_strict(standalone, field, value):
    path, _, _ = standalone
    model = path.parent / "model.yaml"
    document = yaml.safe_load(model.read_text())
    document[field] = value
    write_yaml(model, document)
    with pytest.raises(HubError):
        sft_run.check_sft_run(path)


def test_cli_resolves_workspace_and_binding_relative_paths(standalone, tmp_path, capsys, monkeypatch):
    path, binding, output = standalone
    elsewhere = tmp_path / "unrelated-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    prefix = ["--workspace", str(tmp_path), "sft"]
    reference = str(path.relative_to(tmp_path))
    assert main([*prefix, "check", reference, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["kind"] == "sft_run"
    assert main([*prefix, "prepare", reference, "--bindings", binding.name, "--output", output.name, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["output"] == str(output) and result["kind"] == "sft_run"
    assert not (elsewhere / output.name).exists() and not (tmp_path / ".hub").exists()


@pytest.mark.parametrize("external", [False, True])
def test_sft_collect_uses_existing_receipt_and_collector(standalone, tmp_path, capsys, external):
    path, binding, output = standalone
    sft_run.prepare_sft_run(path, binding, output)
    args = ["--workspace", str(tmp_path), "sft", "collect", output.name, "--output", "collected"]
    if external:
        finish(output, tmp_path / "first-collection")
        manifest = native_handoff._verify_handoff(output)
        receipt = Path(manifest["execution_directory"]) / "process-result.json"
        args += ["--execution-receipt", str(receipt.relative_to(tmp_path)), "--json"]
    assert main(args) == 0
    printed = capsys.readouterr().out
    report = json.loads((tmp_path / "collected/report.json").read_text())
    assert report["kind"] == "native_training_collection" and report["release_eligible"] is False
    if external:
        result = json.loads(printed)["result"]
        assert result["simulation"] is True and result["execution_source"] == "explicit_path"
    else:
        assert "Native training:" in printed and report["execution_source"] is None
    assert not (tmp_path / ".hub").exists()


@pytest.mark.parametrize("flag", ["--state", "--adapters", "--allocation"])
def test_sft_commands_refuse_execution_flags_without_side_effects(standalone, tmp_path, capsys, flag):
    path, _, _ = standalone
    assert main(["--workspace", str(tmp_path), flag, "unused", "sft", "check", str(path), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "USAGE" and "SFT commands" in error["message"]
    assert not (tmp_path / ".hub").exists()


def test_checked_example_keeps_native_settings_in_native_file():
    path = Path(__file__).parents[1] / "models/prelude/next/sft/baseline/run.yaml"
    result = sft_run.check_sft_run(path)
    assert result["native_config"] == "train.yaml" and set(result["files"]) == {"run.yaml", "model.yaml", "train.yaml"}
    assert result["owner"]["revision"] == campaign.REVISION


@pytest.mark.parametrize("key,value", [
    ("method", "dpo"), ("backend", "other"), ("model", []), ("data", "bad"), ("sft", None),
    ("offline", False), ("prefetch_assets", True), ("container", {}), ("slurm", {}),
    ("paths", {}), ("run_name", "hidden-run"),
    ("model.name_or_path", "/competing/model"), ("model.tokenizer_name_or_path", "/competing/tokenizer"),
    ("data.datasets", []), ("data.chat_template", "hidden"), ("data.chat_template_path", "hidden"),
    ("data.chat_template_sha256", "hidden"), ("data.preparation_reference", "hidden"),
    ("data.preparation_sha256", "hidden"),
])
def test_binding_independent_adapter_contract_fails_check_and_prepare(standalone, tmp_path, key, value):
    path, _, output = standalone
    recipe = path.parent / "train.yaml"
    document = yaml.safe_load(recipe.read_text())
    if "." in key:
        section, field = key.split(".")
        document[section][field] = value
    else:
        document[key] = value
    write_yaml(recipe, document)
    with pytest.raises(HubError) as checked:
        sft_run.check_sft_run(path)
    # Invalid authored settings must fail before asking for unavailable assets.
    with pytest.raises(HubError) as prepared:
        sft_run.prepare_sft_run(path, tmp_path / "no-bindings.yaml", output)
    assert checked.value.code == prepared.value.code == "NATIVE_PREPARATION"
    assert str(checked.value) == str(prepared.value)
    assert not output.exists()


@pytest.mark.parametrize("field", ["model", "native_config"])
@pytest.mark.parametrize("reference", ["missing.yaml", ".", "empty-directory"])
def test_missing_and_directory_references_return_structured_errors(standalone, capsys, field, reference):
    path, _, _ = standalone
    (path.parent / "empty-directory").mkdir()
    document = yaml.safe_load(path.read_text())
    document[field] = reference
    write_yaml(path, document)
    assert main(["sft", "check", str(path), "--json"]) == 2
    response = json.loads(capsys.readouterr().out)
    assert response["ok"] is False and response["error"]["code"] in {"CONFIG_READ", "UNSAFE_PATH"}
    assert "regular" in response["error"]["message"]


@pytest.mark.parametrize("field", ["model", "native_config"])
@pytest.mark.parametrize("directory_link", [False, True])
def test_internal_symlinks_are_rejected_including_parent_components(standalone, field, directory_link):
    path, _, _ = standalone
    document = yaml.safe_load(path.read_text())
    original = path.parent / document[field]
    real = path.parent / "real"
    real.mkdir()
    original.rename(real / original.name)
    if directory_link:
        (path.parent / "alias").symlink_to(real, target_is_directory=True)
        document[field] = "alias/" + original.name
        write_yaml(path, document)
    else:
        original.symlink_to(real / original.name)
    with pytest.raises(HubError, match="without symlinks"):
        sft_run.check_sft_run(path)


def test_run_descriptor_itself_cannot_be_a_symlink(standalone):
    path, _, _ = standalone
    source = path.with_name("actual-run.yaml")
    path.rename(source)
    path.symlink_to(source)
    with pytest.raises(HubError, match="without symlinks"):
        sft_run.check_sft_run(path)


@pytest.mark.parametrize("raw,code", [
    (b"\xff", "CONFIG_READ"), (b"[not, a, mapping]", "INVALID_CONFIG"),
    (b"method: sft\nmethod: dpo\n", "DUPLICATE_KEY"),
    (b"value: &hidden 1\nother: *hidden\n", "IMPLICIT_INHERITANCE"),
    (b"value: [\n", "CONFIG_READ"),
])
def test_pinned_parser_preserves_strict_yaml_errors(standalone, raw, code):
    path, _, _ = standalone
    (path.parent / "train.yaml").write_bytes(raw)
    with pytest.raises(HubError) as error:
        sft_run.check_sft_run(path)
    assert error.value.code == code


def test_unpinned_parser_returns_structured_invalid_utf8_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_bytes(b"\xff")
    with pytest.raises(HubError, match="CONFIG_READ"):
        configuration.load_mapping(path)


@pytest.mark.parametrize("name", ["run.yaml", "model.yaml", "train.yaml"])
def test_standalone_parses_and_pins_same_bytes_during_concurrent_edit(standalone, monkeypatch, name):
    path, binding, output = standalone
    target = path.parent / name
    before = target.read_bytes()
    old = yaml.safe_load(before)
    original_parse = configuration.parse_mapping
    edits = []

    def concurrent_edit(text, location):
        if Path(location) == target:
            changed = deepcopy(old)
            if name == "run.yaml":
                changed["name"] = "concurrently-edited"
            elif name == "model.yaml":
                changed["revision"] = "c" * 40
            else:
                changed["training"]["max_steps"] = 99
            write_yaml(target, changed)
            edits.append(target)
        return original_parse(text, location)

    monkeypatch.setattr(configuration, "parse_mapping", concurrent_edit)
    result = sft_run.prepare_sft_run(path, binding, output)
    manifest = native_handoff._verify_handoff(output)
    assert edits == [target]
    assert manifest["authored_files"][name] == {"sha256": bytes_digest(before), "bytes": len(before)}
    assert file_entry(target) != manifest["authored_files"][name]
    if name == "run.yaml":
        assert result["run"] == old["name"]
    elif name == "model.yaml":
        assert manifest["declared_model"] == old
    else:
        assert yaml.safe_load((output / "config.yaml").read_text())["training"] == old["training"]


@pytest.mark.parametrize("relative", ["campaign.yaml", "model.yaml", "configs/sft.yaml", "configs/sft-native.yaml"])
def test_campaign_also_parses_and_pins_same_bytes(native, monkeypatch, relative):
    path, _, _ = native
    target = path.parent / relative
    before = target.read_bytes()
    original_parse = configuration.parse_mapping

    def concurrent_edit(text, location):
        if Path(location) == target:
            target.write_bytes(before + b"\n# Written after the retained snapshot was read.\n")
        return original_parse(text, location)

    monkeypatch.setattr(configuration, "parse_mapping", concurrent_edit)
    authored, documents, pins = campaign._campaign(path)
    assert authored["kind"] == "campaign" and documents["training"]["schema_version"] == 2
    assert pins[relative] == {"sha256": bytes_digest(before), "bytes": len(before)}
    assert file_entry(target) != pins[relative]


@pytest.mark.parametrize("mutation", [None, "changed", "added", "removed", "symlink-directory", "bound-root-symlink"])
def test_local_checkpoint_inventory_pin_is_verified_before_preparation(standalone, tmp_path, mutation):
    from prelude_hub.identity import digest

    path, binding, output = standalone
    model_path = path.parent / "model.yaml"
    model = yaml.safe_load(model_path.read_text())
    model.pop("repository")
    model.pop("revision")
    inventory = campaign._inventory(tmp_path / "model")
    model.update(schema_version=2, checkpoint={"inventory_sha256": digest(inventory)})
    write_yaml(model_path, model)
    assert sft_run.check_sft_run(path)["status"] == "authored_plan"
    if mutation == "bound-root-symlink":
        (tmp_path / "model-alias").symlink_to(tmp_path / "model", target_is_directory=True)
        bindings = yaml.safe_load(binding.read_text())
        bindings["model_path"] = str(tmp_path / "model-alias")
        write_yaml(binding, bindings)
    elif mutation == "symlink-directory":
        external = tmp_path / "external-shards"
        external.mkdir()
        (external / "weight.safetensors").write_bytes(b"unbound-weights")
        (tmp_path / "model/shards").symlink_to(external, target_is_directory=True)
        # The old inventory skipped this directory and silently kept the same pin.
        assert campaign._inventory(tmp_path / "model") == inventory
    elif mutation == "changed":
        (tmp_path / "model/config.json").write_text('{"changed":true}')
    elif mutation == "added":
        (tmp_path / "model/extra.json").write_text('{}')
    elif mutation == "removed":
        next((tmp_path / "model").iterdir()).unlink()
    if mutation not in (None, "bound-root-symlink"):
        with pytest.raises(HubError, match="checkpoint inventory|nonempty|internal symlinks"):
            sft_run.prepare_sft_run(path, binding, output)
        assert not output.exists()
    else:
        sft_run.prepare_sft_run(path, binding, output)
        manifest = native_handoff._verify_handoff(output)
        assert manifest["declared_model"] == model
        assert manifest["local_model_files"] == inventory
        assert "repository" not in model and "revision" not in model


@pytest.mark.parametrize("checkpoint", [None, {}, {"inventory_sha256": None},
    {"inventory_sha256": "a" * 64}, {"inventory_sha256": "sha256:" + "A" * 64},
    {"inventory_sha256": "sha256:" + "a" * 64, "path": "/unbound"}])
def test_local_checkpoint_descriptor_rejects_missing_or_ambiguous_identity(standalone, checkpoint):
    path, _, _ = standalone
    model_path = path.parent / "model.yaml"
    model = yaml.safe_load(model_path.read_text())
    model.pop("repository")
    model.pop("revision")
    model.update(schema_version=2, checkpoint=checkpoint)
    write_yaml(model_path, model)
    with pytest.raises(HubError):
        sft_run.check_sft_run(path)
