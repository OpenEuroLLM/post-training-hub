"""Real CPU tokenization and immutable preparation-adapter bindings."""
from copy import deepcopy
from pathlib import Path
import shutil

import pytest

from prelude_hub.consumer import prepare_prelude
from prelude_hub.errors import HubError
from prelude_hub.gpu_training import file_entry
from prelude_hub.identity import canonical_json, digest
from prelude_hub.preparation import prepare
from prelude_hub.preparation_adapters import PRELUDE_POLICY, PreludePreparer, ReferenceGpuPreparer
from prelude_hub.training import validate_prepared
from test_consumer import TEMPLATE, records
from test_consumer import tokenizer as tokenizer


@pytest.fixture
def binding(tmp_path, tokenizer):
    directory = tmp_path / "tokenizer"
    tokenizer.save_pretrained(directory)
    files = {path.relative_to(directory).as_posix(): file_entry(path) for path in directory.rglob("*") if path.is_file()}
    template = tmp_path / "template.jinja"
    template.write_text(TEMPLATE)
    return directory, files, template


def test_prelude_adapter_runs_actual_consumer_and_adds_only_accounting(binding):
    from transformers import AutoTokenizer
    directory, files, template = binding
    source = records()
    original = deepcopy(source)
    adapter = PreludePreparer(directory, files, template)
    result = adapter.prepare(source)
    expected = prepare_prelude(source, AutoTokenizer.from_pretrained(directory, local_files_only=True), TEMPLATE)
    for row in expected["examples"]:
        row["input_tokens"] = len(row["input_ids"])
        row["supervised_tokens"] = sum(label != -100 for label in row["labels"])
    expected["receipt"]["examples_digest"] = digest(expected["examples"])
    assert result == expected and source == original
    validate_prepared(result)
    assert [row["target_turn"] for row in result["examples"]] == [1, 3]
    assert result["receipt"]["input_tokens"] == sum(row["input_tokens"] for row in result["examples"])
    assert result["receipt"]["supervised_tokens"] == sum(row["supervised_tokens"] for row in result["examples"])
    assert result == adapter.prepare(source, result["receipt"]["policy"])


def test_descriptor_is_content_bound_and_independent_of_site_paths(binding, tmp_path):
    directory, files, template = binding
    adapter = PreludePreparer(directory, files, template, max_tokens=256)
    descriptor = adapter.descriptor()
    moved = tmp_path / "other-site"
    shutil.copytree(directory, moved)
    moved_template = tmp_path / "elsewhere.jinja"
    shutil.copyfile(template, moved_template)
    assert PreludePreparer(moved, files, moved_template, max_tokens=256).descriptor() == descriptor
    assert str(tmp_path) not in canonical_json(descriptor).decode()
    assert descriptor["configuration"]["max_tokens"] == 256
    assert descriptor["configuration"]["policy"] == PRELUDE_POLICY
    assert descriptor["configuration"]["tokenizer_files"] == files
    descriptor["configuration"]["tokenizer_files"].clear()
    files.clear()
    assert adapter.descriptor()["configuration"]["tokenizer_files"]


@pytest.mark.parametrize("policy", [{}, {"max_tokens": 8}, {"supervision": "all_assistant"}, "other", [], False])
def test_prelude_unsupported_policies_are_never_ignored(binding, policy):
    with pytest.raises(HubError, match="PREPARATION_POLICY"):
        PreludePreparer(*binding).prepare(records(), policy)


@pytest.mark.parametrize("limit", [True, 0, -1, 2.5])
def test_prelude_budget_validation(binding, limit):
    with pytest.raises(HubError, match="PREPARATION_POLICY"):
        PreludePreparer(*binding, max_tokens=limit)


def test_prelude_explicit_budget_rejects_long_examples(binding):
    with pytest.raises(HubError, match="consumer_length"):
        PreludePreparer(*binding, max_tokens=1).prepare(records())


def test_pinned_tokenizer_changes_fail_before_loading(binding):
    directory, files, template = binding
    adapter = PreludePreparer(*binding)
    (directory / "tokenizer.json").write_text("changed after binding")
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        adapter.prepare(records())
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        PreludePreparer(directory, files, template)


def test_template_changes_missing_symlinks_and_encoding_fail(binding, tmp_path):
    directory, files, template = binding
    adapter = PreludePreparer(*binding)
    template.write_text(TEMPLATE + "changed")
    with pytest.raises(HubError, match="PREPARATION_TEMPLATE"):
        adapter.descriptor()
    template.unlink()
    with pytest.raises(HubError, match="PREPARATION_TEMPLATE"):
        PreludePreparer(directory, files, template)
    retained = tmp_path / "retained.jinja"
    retained.write_text(TEMPLATE)
    template.symlink_to(retained)
    with pytest.raises(HubError, match="PREPARATION_TEMPLATE"):
        PreludePreparer(directory, files, template)
    template.unlink()
    template.write_bytes(b"\xff")
    with pytest.raises(HubError, match="PREPARATION_TEMPLATE"):
        PreludePreparer(directory, files, template)


def test_unreadable_template_is_actionable(binding, monkeypatch):
    directory, files, template = binding
    read_bytes = Path.read_bytes
    def denied(path):
        if path == template:
            raise OSError("permission denied fixture")
        return read_bytes(path)
    monkeypatch.setattr(Path, "read_bytes", denied)
    with pytest.raises(HubError, match="PREPARATION_TEMPLATE"):
        PreludePreparer(directory, files, template)


@pytest.mark.parametrize("policy", [None, {}, {"supervision": "prefix", "max_tokens": 512}, {"reasoning": "strip"}])
def test_reference_gpu_preparer_preserves_reference_examples_exactly(policy):
    source = records()
    expected = prepare(source, policy)
    adapter = ReferenceGpuPreparer()
    actual = adapter.prepare(source, policy)
    assert actual["examples"] == expected["examples"]
    expected["receipt"].update(tokenizer=expected["receipt"]["tokenizer_digest"], template=expected["receipt"]["template_digest"])
    assert actual == expected
    validate_prepared(actual)
    descriptor = adapter.descriptor()
    assert descriptor["configuration"]["tokenizer_kind"] == "reference-byte-bpe@1"
    assert descriptor["configuration"]["tokenizer_digest"] == actual["receipt"]["tokenizer"]
    assert descriptor["configuration"]["template_digest"] == actual["receipt"]["template"]


def test_reference_adapter_preserves_policy_rejections():
    adapter = ReferenceGpuPreparer()
    with pytest.raises(HubError, match="PREPARATION_POLICY"):
        adapter.prepare(records(), PRELUDE_POLICY)
    with pytest.raises(HubError, match="preparation.policy"):
        adapter.prepare(records(), {"unknown": True})


def test_prelude_loader_is_explicitly_offline(binding, monkeypatch):
    from transformers import AutoTokenizer
    load = AutoTokenizer.from_pretrained
    calls = []
    def observed(path, **kwargs):
        calls.append((path, kwargs))
        return load(path, **kwargs)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", observed)
    PreludePreparer(*binding).prepare(records())
    assert calls == [(str(binding[0]), {"local_files_only": True, "trust_remote_code": False})]


@pytest.mark.parametrize("failure", [AttributeError("incompatible metadata"), ImportError("missing optional tokenizer package")])
def test_prelude_loader_environment_failure_is_actionable(binding, monkeypatch, failure):
    from transformers import AutoTokenizer
    def broken(*args, **kwargs):
        raise failure
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", broken)
    with pytest.raises(HubError, match="TOKENIZER_RUNTIME") as caught:
        PreludePreparer(*binding).prepare(records())
    assert "qualification/gpu" in caught.value.hint
    assert "metadata unchanged" in caught.value.hint
