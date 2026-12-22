"""Hub only propagates original choices; the native producer owns sampling."""

import json

import pytest

from prelude_hub import native_data as data, native_handoff as nh, campaign
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, bytes_digest
from prelude_hub.pinned_files import file_entry
from test_campaign import inputs as inputs, write_yaml
from test_consumer import tokenizer as tokenizer, TEMPLATE
from test_native_data import preparation as preparation, assert_clean
from test_native_handoff import native as native, finish


CONDITIONED_TEMPLATE = (
    """{%- set instruction = thinking_instruction | default(none) -%}
{%- if instruction is not none -%}
{%- if messages[0].role == 'system' -%}
{%- set messages = [dict(messages[0], content=messages[0].content + '\\n\\n/' + instruction)] + messages[1:] -%}
{%- else -%}
{%- set messages = [{'role':'system', 'content':'/' + instruction}] + messages -%}
{%- endif -%}{%- endif -%}
{%- if tools -%}
{%- if messages[0].role == 'system' -%}
{%- set messages = [dict(messages[0], content=messages[0].content + '\\n\\n# Tools')] + messages[1:] -%}
{%- else -%}
{%- set messages = [{'role':'system', 'content':'# Tools'}] + messages -%}
{%- endif -%}{%- endif -%}"""
    + TEMPLATE
)


def write_rows(path, rows):
    path.write_bytes(b"".join(canonical_json(row) + b"\n" for row in rows))


def fixture_freezer(source, identities, output, *, seed, omission_probability, transform):
    """Synthetic decisions; actual native execution is qualified separately."""
    output.mkdir()
    names = [json.loads(line) for line in identities.read_bytes().splitlines()]
    decisions = [
        {
            **name,
            "retained_for_conditioning": True,
            "has_reasoning": False,
            "thinking_instruction": "no_think",
        }
        for name in names
    ]
    write_rows(output / "conditioning-decisions.jsonl", decisions)
    manifest = {
        "schema_version": 1,
        "kind": "native_frozen_thinking_conditioning",
        "policy_boundary": "original-transformed-nonempty-occurrences-before-prefix-expansion@1",
        "source": file_entry(source),
        "identities": file_entry(identities),
        "decisions": {
            "file": "conditioning-decisions.jsonl",
            "pin": file_entry(output / "conditioning-decisions.jsonl"),
        },
        "seed": seed,
        "omission_probability": omission_probability,
        "transform": transform,
        "source_rows": len(names),
        "conditioning_rows": len(names),
    }
    (output / "conditioning-reference.json").write_bytes(canonical_json(manifest))


def enable(preparation):
    paths, config, _ = preparation
    config["thinking_conditioning"] = {"enable": True, "default_mode_omission_probability": 0.5}
    template = CONDITIONED_TEMPLATE
    paths["chat_template"].write_text(template)
    return paths, config, bytes_digest(template.encode())[7:]


def test_original_occurrences_keep_choices_across_variants(preparation):
    paths, config, template_hash = enable(preparation)
    original = json.loads(paths["train_data"].read_text())
    write_rows(paths["train_data"], [original, original])
    with data.prepare_data(
        paths, config, template_hash, conditioning_freezer=fixture_freezer
    ) as prepared:
        root = prepared.directory
        examples = [
            json.loads(row)
            for row in (root / "preparation-examples.jsonl").read_bytes().splitlines()
        ]
        exported = [json.loads(row) for row in (root / "prepared.jsonl").read_bytes().splitlines()]
        assert prepared.source_rows == 2 and prepared.examples == 6
        assert [row["source_row"] for row in examples] == [1] * 3 + [2] * 3
        assert len({row["source_record_id"] for row in examples}) == 2
        assert len({row["variant_id"] for row in examples}) == 6
        assert all(
            row["chat_template_kwargs"] == {"thinking_instruction": "no_think"} for row in exported
        )
        assert all(
            row["rendered"].startswith("<|im_start|>system\n/no_think\n\n# Tools")
            for row in examples
        )
        assert all(
            row["conditioning"]["variant_id"] == example["variant_id"]
            for row, example in zip(exported, examples)
        )
        assert prepared.reference["receipt"]["conditioning"]["pin"] == file_entry(
            root / "conditioning-reference.json"
        )
        assert not (root / "canonical-records.pending.jsonl").exists()
    assert_clean(paths)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("source_rows", 100),
        ("seed", 99),
        ("source", {}),
        ("identities", {}),
        ("transform", "other"),
        ("decisions", {}),
    ],
)
def test_manifest_binding_mismatch_aborts(preparation, field, value):
    paths, config, template_hash = enable(preparation)

    def corrupt(*args, **kwargs):
        fixture_freezer(*args, **kwargs)
        path = args[2] / "conditioning-reference.json"
        manifest = json.loads(path.read_bytes())
        manifest[field] = value
        path.write_bytes(canonical_json(manifest))

    with pytest.raises(HubError, match="SFT_CONDITIONING"):
        with data.prepare_data(paths, config, template_hash, conditioning_freezer=corrupt):
            pass
    assert_clean(paths)


@pytest.mark.parametrize(
    "field,value",
    [
        ("retained_for_conditioning", False),
        ("thinking_instruction", "bad"),
        ("source_row", 2),
        ("record_id", "other"),
    ],
)
def test_variant_decision_mismatch_aborts(preparation, field, value):
    paths, config, template_hash = enable(preparation)

    def corrupt(*args, **kwargs):
        fixture_freezer(*args, **kwargs)
        path = args[2] / "conditioning-decisions.jsonl"
        rows = [json.loads(row) for row in path.read_bytes().splitlines()]
        rows[0][field] = value
        write_rows(path, rows)
        manifest_path = args[2] / "conditioning-reference.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["decisions"]["pin"] = file_entry(path)
        manifest_path.write_bytes(canonical_json(manifest))

    with pytest.raises(HubError, match="SFT_CONDITIONING"):
        with data.prepare_data(paths, config, template_hash, conditioning_freezer=corrupt):
            pass
    assert_clean(paths)


def test_enabled_requires_producer_freezer(preparation):
    paths, config, template_hash = enable(preparation)
    with pytest.raises(HubError, match="pinned native producer freezer"):
        with data.prepare_data(paths, config, template_hash):
            pass


def test_conditioned_handoff_collection_and_resume(native, monkeypatch, tmp_path):
    path, bindings, output = native
    config_path = path.parent / "configs/sft-native.yaml"
    import yaml

    config = yaml.safe_load(config_path.read_text())
    config["thinking_conditioning"] = {"enable": True, "default_mode_omission_probability": 0.5}
    write_yaml(config_path, config)
    (tmp_path / "template.jinja").write_text(CONDITIONED_TEMPLATE)
    model_path = path.parent / "model.yaml"
    model = yaml.safe_load(model_path.read_text())
    model["chat_template"]["sha256"] = bytes_digest(CONDITIONED_TEMPLATE.encode())[7:]
    write_yaml(model_path, model)
    monkeypatch.setattr(
        nh,
        "_freeze_conditioning",
        lambda checkout, python, patch, *args, **kwargs: fixture_freezer(*args, **kwargs),
    )
    campaign.prepare_campaign(path, bindings, output)
    frozen = yaml.safe_load((output / "config.yaml").read_text())
    assert frozen["data"]["frozen_thinking_conditioning"] is True
    report = finish(output, tmp_path / "collection")
    for name in (
        "conditioning-reference.json",
        "conditioning-identities.jsonl",
        "conditioning-decisions.jsonl",
    ):
        assert report["retained_files"]["handoff/" + name] == file_entry(output / name)
    values = yaml.safe_load(bindings.read_text())
    values.update(continuation="resume", resume_handoff=str(output))
    write_yaml(bindings, values)
    resumed = tmp_path / "resumed"
    campaign.prepare_campaign(path, bindings, resumed)
    assert (resumed / "conditioning-decisions.jsonl").read_bytes() == (
        output / "conditioning-decisions.jsonl"
    ).read_bytes()


@pytest.mark.parametrize(
    "choice", [[], {}, {"thinking_instruction": True}, {"thinking_instruction": "bad"}]
)
def test_consumer_rejects_unrealized_policy(tokenizer, choice):
    from prelude_hub.consumer import iter_prelude_examples

    with pytest.raises(HubError, match="realized native"):
        list(iter_prelude_examples([], tokenizer, {}, max_tokens=1024, chat_template_kwargs=choice))


def test_export_checks_exact_conditioned_tokens(tokenizer):
    from prelude_hub.consumer import bind_prelude, iter_prelude_examples, export_prelude_example
    from test_consumer import records

    source = records()[0]
    binding = bind_prelude(tokenizer, TEMPLATE)
    example = next(
        iter_prelude_examples(
            [source],
            tokenizer,
            binding,
            max_tokens=4096,
            chat_template_kwargs={"thinking_instruction": "no_think"},
        )
    )
    example["input_ids"][0] += 1
    with pytest.raises(HubError, match="exact tokens and masks"):
        export_prelude_example(source, example, tokenizer)


def test_unhandled_native_source_transform_is_explicit(tmp_path):
    with pytest.raises(HubError, match="original native source transform"):
        list(
            data._conditioned_records(
                [],
                {},
                tmp_path,
                tmp_path / "source",
                {},
                {"thinking_conditioning": {"enable": True}},
                {"adapter": "unknown"},
                fixture_freezer,
            )
        )


@pytest.mark.parametrize("failure", [None, "json", "utf8", "stdout", "source"])
@pytest.mark.parametrize("transform", [None, "dolci_tool_use"])
def test_freezer_process_result_binds_actual_exported_source(
    tmp_path, monkeypatch, failure, transform
):
    from pathlib import Path

    source, identities, output = tmp_path / "source", tmp_path / "identities", tmp_path / "output"
    write_rows(source, [{"messages": []}])
    write_rows(
        identities, [{"source_row": 1, "record_id": "row", "raw_row_digest": bytes_digest(b"row")}]
    )
    commands = []

    def exported(checkout, root, patch):
        assert patch.read_bytes() == b"selected patch"
        producer = root / "producer"
        directory = producer / "src/post_training/data"
        directory.mkdir(parents=True)
        for name in ("thinking.py", "transforms.py", "frozen_conditioning.py"):
            (directory / name).write_bytes(b"# synthetic source marker\n")
        return producer

    def run(argv, cwd):
        commands.append(argv)
        fixture_freezer(
            source,
            identities,
            output,
            seed=42,
            omission_probability=0.5,
            transform=transform,
        )
        path = output / "conditioning-reference.json"
        manifest = json.loads(path.read_bytes())
        manifest["source_files"] = {
            name: file_entry(cwd / "src/post_training/data" / name)
            for name in ("thinking.py", "transforms.py", "frozen_conditioning.py")
        }
        if failure == "source":
            manifest["source_files"] = {}
        path.write_bytes(canonical_json(manifest))
        if failure == "json":
            return b"FROZEN_CONDITIONING_RESULT {\n"
        if failure == "utf8":
            return b"\xff"
        if failure == "stdout":
            return b"FROZEN_CONDITIONING_RESULT {}\n"
        return b"FROZEN_CONDITIONING_RESULT " + canonical_json(manifest) + b"\n"

    monkeypatch.setattr(nh, "_source", exported)
    monkeypatch.setattr(nh, "_run", run)
    if failure:
        with pytest.raises(HubError):
            nh._freeze_conditioning(
                tmp_path,
                "python",
                b"selected patch",
                source,
                identities,
                output,
                seed=42,
                omission_probability=0.5,
                transform=transform,
            )
    else:
        nh._freeze_conditioning(
            tmp_path,
            "python",
            b"selected patch",
            source,
            identities,
            output,
            seed=42,
            omission_probability=0.5,
            transform=transform,
        )
        assert ("--transform" in commands[0]) == (transform is not None)
        assert not Path(commands[0][1]).exists()


@pytest.mark.parametrize(
    "template", [TEMPLATE, "{{ thinking_instruction|default('') }}" + TEMPLATE]
)
def test_conditioning_template_must_apply_system_instruction(tokenizer, template):
    from prelude_hub.consumer import bind_prelude

    with pytest.raises(HubError, match="native system instructions"):
        bind_prelude(tokenizer, template, thinking_conditioning=True)


def test_conditioning_template_probe_works_with_and_without_existing_system(tokenizer):
    from prelude_hub.consumer import bind_prelude

    bind_prelude(tokenizer, CONDITIONED_TEMPLATE, thinking_conditioning=True)


@pytest.mark.parametrize("change", ["ignore-tools", "preamble"])
def test_conditioning_template_tools_branch_is_qualified(tokenizer, change):
    from prelude_hub.consumer import bind_prelude

    template = (
        CONDITIONED_TEMPLATE.replace(
            "if instruction is not none", "if instruction is not none and not tools"
        )
        if change == "ignore-tools"
        else CONDITIONED_TEMPLATE.replace("# Tools", "# Other")
    )
    with pytest.raises(HubError, match="consumer_conditioning"):
        bind_prelude(tokenizer, template, thinking_conditioning=True)


@pytest.mark.parametrize("change", ["claim-file", "no-records", "bad-exit"])
def test_incomplete_worker_claims_never_complete_conditioned_collection(tmp_path, change):
    from prelude_hub.native_training import _attempt_workers

    claim = tmp_path / "claimed-node-0"
    if change == "claim-file":
        claim.write_text("not a directory")
    else:
        claim.mkdir()
        if change == "bad-exit":
            (claim / "start").write_text("malformed\n")
            (claim / "exit").write_text("256\n")
    result = _attempt_workers(
        {"worker_guard": "slurm-shared@1", "execution_directory": str(tmp_path)}, {}, None
    )
    assert result["all_nodes_completed"] is False
    assert result["nodes"][0]["exit_code"] is None
