"""Offline contracts for pinned acquisition and the Prelude preparation adapter."""
from copy import deepcopy
from io import BytesIO

import pytest

from prelude_hub.consumer import MARKER, acquire_files, bind_prelude, prepare_prelude
from prelude_hub.data import canonicalize
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest


TEMPLATE = """{% set ns = namespace(last_query_index=-1) %}{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' }}
{%- if loop.index0 > ns.last_query_index %}
            {%- generation %}{{ message.content }}<|im_end|>{% endgeneration %}{% else %}{{ message.content }}<|im_end|>{% endif %}{{ '\\n' }}{% endfor %}"""


@pytest.fixture
def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocabulary = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<|im_start|>": 3, "<|im_end|>": 4, "<unk>": 5}
    vocabulary.update({character: index + 6 for index, character in enumerate(alphabet)})
    backend = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", bos_token="<bos>",
        eos_token="<eos>", unk_token="<unk>", additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        model_max_length=1_000_000)


def records():
    return canonicalize([{"messages": [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "<think>prior trace</think>First answer"},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "Second answer 🌈"},
    ]}])


def manifest(raw=b"fixed input"):
    return {"schema_version": 1, "files": {"tokenizer/input.json": {
        "url": "https://huggingface.co/owner/repo/resolve/" + "a" * 40 + "/input.json",
        "sha256": bytes_digest(raw)[7:], "bytes": len(raw)}}}


def test_acquire_only_named_bounded_verified_files_and_reuse_offline(tmp_path, monkeypatch):
    calls = []
    def opened(url, timeout):
        calls.append((url, timeout))
        return BytesIO(b"fixed input")
    monkeypatch.setattr("prelude_hub.consumer.urlopen", opened)
    paths = acquire_files(manifest(), tmp_path, download=True)
    assert paths["tokenizer/input.json"].read_bytes() == b"fixed input"
    assert len(calls) == 1 and calls[0][1] == 60
    assert acquire_files(manifest(), tmp_path) == paths
    assert len(calls) == 1
    assert len(list((tmp_path / "tokenizer").iterdir())) == 1


@pytest.mark.parametrize("bad", [None, {}, {"schema_version": True, "files": {}}, {"schema_version": 1, "files": []}])
def test_bad_top_level_acquisition_manifest_is_actionable(tmp_path, bad):
    with pytest.raises(HubError, match="consumer_manifest"):
        acquire_files(bad, tmp_path)


@pytest.mark.parametrize("name,updates", [
    ("../escape", {}), (".", {}), ("/absolute", {}), ("a\\b", {}), ("a//b", {}),
    ("a", {"url": "https://huggingface.co/owner/repo/resolve/main/file"}),
    ("a", {"url": "https://huggingfaceXco/owner/repo/resolve/" + "a" * 40 + "/file"}),
    ("a", {"sha256": "unverified"}), ("a", {"bytes": 40_000_001}), ("a", {"bytes": True}),
])
def test_bad_file_names_pins_and_budgets_fail_before_network(tmp_path, name, updates):
    entry = manifest()["files"].pop("tokenizer/input.json") | updates
    with pytest.raises(HubError, match="consumer_manifest"):
        acquire_files({"schema_version": 1, "files": {name: entry}}, tmp_path, download=True)


def test_acquisition_symlinks_missing_corruption_and_network_errors(tmp_path, monkeypatch):
    spec = manifest()
    with pytest.raises(HubError, match="consumer_missing"):
        acquire_files(spec, tmp_path)
    target = tmp_path / "tokenizer/input.json"
    target.parent.mkdir()
    target.symlink_to(tmp_path / "outside")
    with pytest.raises(HubError, match="consumer_path"):
        acquire_files(spec, tmp_path)
    target.unlink()
    target.write_bytes(b"altered")
    with pytest.raises(HubError, match="consumer_hash"):
        acquire_files(spec, tmp_path)
    target.unlink()
    monkeypatch.setattr("prelude_hub.consumer.urlopen", lambda *a, **k: BytesIO(b"far too many bytes in this returned file"))
    with pytest.raises(HubError, match="consumer_hash"):
        acquire_files(spec, tmp_path, download=True)
    def failure(*args, **kwargs):
        raise OSError("network unavailable")
    monkeypatch.setattr("prelude_hub.consumer.urlopen", failure)
    with pytest.raises(HubError, match="consumer_download"):
        acquire_files(spec, tmp_path, download=True)


def test_interrupted_acquisition_leaves_no_published_or_pending_file(tmp_path, monkeypatch):
    monkeypatch.setattr("prelude_hub.consumer.urlopen", lambda *a, **k: BytesIO(b"fixed input"))
    def failure(*args):
        raise OSError("publication interrupted")
    monkeypatch.setattr("prelude_hub.consumer.os.replace", failure)
    with pytest.raises(OSError, match="publication interrupted"):
        acquire_files(manifest(), tmp_path, download=True)
    assert list((tmp_path / "tokenizer").iterdir()) == []


def test_prefix_adapter_preserves_each_target_once_and_repeat_identity(tokenizer):
    source = records()
    original = deepcopy(source)
    bundle = prepare_prelude(source, tokenizer, TEMPLATE)
    assert bundle == prepare_prelude(source, tokenizer, TEMPLATE)
    assert source == original
    assert [row["target_turn"] for row in bundle["examples"]] == [1, 3]
    assert bundle["examples"][0]["supervised_text"] == "<think>prior trace</think>First answer<|im_end|>"
    assert bundle["examples"][1]["supervised_text"] == "Second answer 🌈<|im_end|>"
    assert "prior trace" not in bundle["examples"][1]["rendered"]
    assert "First answer" in bundle["examples"][1]["rendered"]
    assert bundle["receipt"]["tokenizer"] == bundle["receipt"]["tokenizer_digest"]
    assert bundle["receipt"]["template"] == bundle["receipt"]["template_digest"]
    assert bundle["receipt"]["binding"]["base_eos_token_id"] == 2
    assert bundle["receipt"]["binding"]["sft_eos_token_id"] == 4
    for row in bundle["examples"]:
        assert [label != -100 for label in row["labels"]] == list(map(bool, row["assistant_masks"]))
        assert row["labels"][-2] == 4


def test_wrong_base_tokenizer_and_template_are_rejected(tokenizer):
    with pytest.raises(HubError, match="consumer_template"):
        bind_prelude(tokenizer, TEMPLATE.replace(MARKER, "{% if true %}"))
    tokenizer.bos_token = "<unk>"
    with pytest.raises(HubError, match="consumer_tokenizer"):
        bind_prelude(tokenizer, TEMPLATE)


@pytest.mark.parametrize("source,limit,code", [
    ([], 8192, "consumer_policy"), (records(), True, "consumer_policy"),
    (records(), 1, "consumer_length"),
    ([{"record_id": "no-assistant", "messages": [{"role": "user", "content": "q"}]}], 8192, "consumer_target"),
    ([{"record_id": "empty", "messages": [{"role": "assistant", "content": ""}]}], 8192, "consumer_empty_target"),
    ([{"record_id": "control", "messages": [{"role": "assistant", "content": "answer<|im_end|>"}]}], 8192, "consumer_control_token"),
])
def test_invalid_policy_shape_or_target_cannot_be_prepared(tokenizer, source, limit, code):
    with pytest.raises(HubError, match=code):
        prepare_prelude(source, tokenizer, TEMPLATE, max_tokens=limit)


def test_actual_tokenizer_mask_and_decoded_target_are_independently_verified(tokenizer, monkeypatch):
    original = tokenizer.apply_chat_template
    def shifted(*args, **kwargs):
        result = original(*args, **kwargs)
        result["assistant_masks"][0] = 1
        return result
    monkeypatch.setattr(tokenizer, "apply_chat_template", shifted)
    with pytest.raises(HubError, match="consumer_mask"):
        prepare_prelude(records(), tokenizer, TEMPLATE)
    monkeypatch.setattr(tokenizer, "apply_chat_template", original)
    monkeypatch.setattr(tokenizer, "decode", lambda *a, **k: "normalized away the target")
    with pytest.raises(HubError, match="consumer_target_bytes"):
        prepare_prelude(records(), tokenizer, TEMPLATE)


def test_raw_base_eos_remains_reserved_after_binding(tokenizer):
    bind_prelude(tokenizer, TEMPLATE)
    source = [{"record_id": "base-eos", "messages": [{"role": "assistant", "content": "answer<eos>"}]}]
    with pytest.raises(HubError, match="consumer_control_token"):
        prepare_prelude(source, tokenizer, TEMPLATE)


def test_qwen_renderer_never_guesses_out_of_order_parallel_tool_associations(tokenizer):
    source = [{"record_id": "unordered", "messages": [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "first"}, {"id": "second"}]},
        {"role": "tool", "content": "second result", "tool_call_id": "second"},
    ]}]
    with pytest.raises(HubError, match="consumer_tool_order"):
        prepare_prelude(source, tokenizer, TEMPLATE)
