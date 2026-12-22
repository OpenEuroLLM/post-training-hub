"""Fork selection cannot inherit another producer's support or scientific claims."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from prelude_hub import campaign, native_handoff, sft_run
from prelude_hub.cli import main
from prelude_hub.errors import HubError
from prelude_hub.sft_implementation import (
    MEGATRON_OWNER, MEGATRON_SOURCE, require_preparation, resolve_implementation,
    validate_megatron_recipe,
)
from test_campaign import inputs as inputs, tokenizer as tokenizer, write_yaml
from test_native_handoff import native as native
from test_sft_run import standalone as standalone
from test_sft_sources import add_source

ROOT = Path(__file__).parents[1]


def recipe():
    return {"megatron_args": json.loads((ROOT / "qualification/megatron/proposed-control.json").read_text())["megatron_args"]}


@pytest.mark.parametrize("value", ["0", "-1", "²", "٥", pytest.param("9" * 5000, id="unsupported-integer")])
def test_public_check_rejects_invalid_sequence_lengths(standalone, value):
    path, _, _ = standalone
    select(path, "megatron-prelude", MEGATRON_OWNER)
    config = recipe()
    config["megatron_args"][config["megatron_args"].index("--seq-length") + 1] = value
    write_yaml(path.parent / "train.yaml", config)
    with pytest.raises(HubError, match="--seq-length"):
        sft_run.check_sft_run(path)


def select(path, name, owner=None):
    authored = yaml.safe_load(path.read_text())
    authored["implementation"] = name
    if owner is not None:
        authored["owner"] = owner
    write_yaml(path, authored)


@pytest.mark.parametrize("schema", [1, 2])
def test_explicit_trl_preserves_default_native_preparation(standalone, tmp_path, schema):
    path, bindings, output = standalone
    if schema == 2:
        add_source(path, bindings)
    before = sft_run.check_sft_run(path)
    default = sft_run.prepare_sft_run(path, bindings, output)
    select(path, "post-training-trl")
    after = sft_run.check_sft_run(path)
    explicit = sft_run.prepare_sft_run(path, bindings, tmp_path / "explicit")
    assert before["implementation"] == after["implementation"]
    assert after["implementation"]["preparation_supported"] is True
    assert after["implementation"]["runtime_qualified"] is False
    assert before["files"]["run.yaml"] != after["files"]["run.yaml"]
    left, right = [native_handoff._verify_handoff(Path(run["output"])) for run in (default, explicit)]
    for key in ("training_owner", "native_frozen_files", "integration_patch", "site_pins"):
        assert left[key] == right[key]
    for name in ("prepared.jsonl", "effective-template.jinja", "source.jsonl", "preparation.json"):
        assert (output / name).read_bytes() == (Path(explicit["output"]) / name).read_bytes()


@pytest.mark.parametrize("schema", [1, 2])
def test_megatron_selection_reports_exact_source_and_unqualified_preparation(standalone, schema, capsys):
    path, bindings, _ = standalone
    if schema == 2:
        add_source(path, bindings)
    select(path, "megatron-prelude", MEGATRON_OWNER)
    write_yaml(path.parent / "train.yaml", recipe())
    original = (path.parent / "train.yaml").read_bytes()
    checked = sft_run.check_sft_run(path)
    selected = checked["implementation"]
    assert selected["name"] == "megatron-prelude" and selected["framework"] == "megatron"
    assert selected["owner"] == MEGATRON_OWNER and selected["source"] == MEGATRON_SOURCE
    assert selected["source"]["fork"]["additional_uncommitted_changes"] is True
    assert selected["preparation_supported"] is True
    assert selected["runtime_qualified"] is selected["release_eligible"] is False
    assert "explicit exploration" in selected["limitation"]
    assert checked["ready_for_training"] is checked["ready_for_release"] is False
    assert (path.parent / "train.yaml").read_bytes() == original
    assert main(["sft", "check", str(path)]) == 0
    rendered = capsys.readouterr().out
    assert "Implementation: megatron-prelude" in rendered
    assert "runtime and release qualification remain separate" in rendered


@pytest.mark.parametrize("name", [None, [], {}, "", "megatron", "megatron-other", True])
def test_unknown_implementation_cannot_fall_back_to_trl(standalone, name):
    path, _, _ = standalone
    select(path, name)
    with pytest.raises(HubError, match="Choose post-training-trl"):
        sft_run.check_sft_run(path)


@pytest.mark.parametrize("name", ["post-training-trl", "megatron-prelude"])
def test_owner_cannot_alias_a_different_revision_or_fork(name):
    owner = {"repository": campaign.UPSTREAM, "revision": campaign.REVISION} if name == "post-training-trl" else MEGATRON_OWNER
    for mutation in ({"revision": "main"}, {"repository": "another/fork"}, {"patch": "hidden"}):
        with pytest.raises(HubError, match="exact native owner"):
            resolve_implementation({"implementation": name, "owner": {**owner, **mutation}})


def test_identity_results_are_detached_and_match_retained_provenance():
    authored = {"implementation": "megatron-prelude", "owner": deepcopy(MEGATRON_OWNER)}
    resolved = resolve_implementation(authored)
    provenance = json.loads((ROOT / "qualification/megatron/provenance.json").read_text())["source_repositories"]
    assert resolved["owner"] == provenance["team_sft"]
    assert resolved["source"]["base"]["revision"] == provenance["megatron"]["base"]
    assert resolved["source"]["vendor_patch"]["sha256"] == provenance["megatron"]["vendor_patch_sha256"]
    assert resolved["source"]["converter"]["revision"] == provenance["bridge"]["revision"]
    resolved["source"]["fork"].clear()
    resolved["owner"].clear()
    assert resolve_implementation(authored)["source"]["fork"] and authored["owner"] == MEGATRON_OWNER
    require_preparation({"preparation_supported": True})
    with pytest.raises(HubError, match="Native preparation is unavailable"):
        require_preparation({"preparation_supported": False})


@pytest.mark.parametrize("args", [None, {}, [], "--packed-sft", [None], [""]])
def test_malformed_native_arguments_are_rejected(args):
    with pytest.raises(HubError):
        validate_megatron_recipe({"megatron_args": args})


@pytest.mark.parametrize("extra", [["--bf16"], ["--hidden-size=4096"], ["--save", "/output"], ["--data-cache-path", "/cache"]])
def test_duplicate_equivalent_and_site_options_are_rejected(extra):
    config = recipe()
    config["megatron_args"].extend(extra)
    with pytest.raises(HubError):
        validate_megatron_recipe(config)


@pytest.mark.parametrize("flag", [
    "--tensor-model-parallel-size", "--pipeline-model-parallel-size", "--context-parallel-size",
    "--vocab-size", "--make-vocab-size-divisible-by", "--tokenizer-model", "--data-path", "--load",
])
@pytest.mark.parametrize("change", ["missing", "wrong", "trailing"])
def test_unsupported_layout_vocabulary_and_asset_paths_are_rejected(flag, change):
    config = recipe()
    args = config["megatron_args"]
    index = args.index(flag)
    if change == "wrong":
        args[index + 1] = "0"
    else:
        del args[index:index + 2]
        if change == "trailing":
            args.append(flag)
    with pytest.raises(HubError):
        validate_megatron_recipe(config)


@pytest.mark.parametrize("flag", ["--packed-sft", "--calculate-per-token-loss", "--reset-position-ids", "--reset-attention-mask"])
def test_boundary_and_loss_contracts_are_required(flag):
    config = recipe()
    config["megatron_args"].remove(flag)
    with pytest.raises(HubError, match="explicit packed-row boundaries"):
        validate_megatron_recipe(config)


def test_native_recipe_is_preserved_without_renormalizing_science():
    config = recipe()
    original = deepcopy(config)
    validate_megatron_recipe(config)
    assert config == original
    config["model"] = {"hidden_size": 4096}
    with pytest.raises(HubError, match="INVALID_FIELDS"):
        validate_megatron_recipe(config)


def test_explicit_layout_is_left_to_native_world_and_batch_validation():
    config = recipe()
    args = config["megatron_args"]
    for flag, value in (("--context-parallel-size", "2"), ("--pipeline-model-parallel-size", "2"), ("--seq-length", "65536")):
        args[args.index(flag) + 1] = value
    original = deepcopy(config)
    assert validate_megatron_recipe(config) == 65536
    assert config == original
