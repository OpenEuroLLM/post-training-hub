import copy
import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prelude_hub import catalog
from prelude_hub.errors import HubError
from prelude_hub.identity import digest

REVISION = "a" * 40


def source(identifier="example", files=None, **metadata):
    return {
        "id": identifier,
        "scope": "registry",
        "license": "fixture-only",
        "live_metadata": {
            "resolved_revision": REVISION,
            "canonical_repo": "test/fixture",
            "candidate_data_files": files or ["data/train-00000-of-00002.jsonl"],
            **metadata,
        },
    }


def sample(rows=None, file="data/train-00000-of-00002.jsonl", **extra):
    rows = rows or [
        {
            "id": "row",
            "messages": [
                {"role": "user", "content": "Fixture question"},
                {"role": "assistant", "content": "Fixture answer"},
            ],
        }
    ]
    return {
        "rows": rows,
        "provenance": {
            "revision": REVISION,
            "file": file,
            "row_locators": [{"line": i + 1} for i in range(len(rows))],
            "sample_digest": digest(rows),
            **extra,
        },
    }


def fake_reader(repo, revision, file, **kwargs):
    rows = sample()["rows"]
    if kwargs.get("where"):
        rows[0][kwargs["where"][0]] = kwargs["where"][1]
    result = sample(
        rows, file=file, where=list(kwargs["where"]) if kwargs.get("where") else None, repo=repo
    )
    result["provenance"]["revision"] = revision
    return result


@pytest.fixture
def readers(monkeypatch):
    monkeypatch.setattr(catalog, "sample_file", fake_reader)
    monkeypatch.setattr(catalog, "sample_parquet_pages", fake_reader)
    monkeypatch.setattr(catalog, "sample_jsonl_window", fake_reader)
    monkeypatch.setattr(catalog, "existing_hf_token", lambda: None)


def inventory_file(tmp_path, entries=None, components=None):
    path = tmp_path / "inventory.json"
    catalog.save_json(
        path,
        {
            "schema_version": 1,
            "datasets": entries if entries is not None else [source()],
            "propella_subsources": components or [],
        },
    )
    return path


def test_atomic_publication_preserves_valid_sample_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "sample.json"
    catalog.save_json(path, {"valid": True})
    with monkeypatch.context() as scoped:
        scoped.setattr(
            catalog.os,
            "replace",
            lambda *args: (_ for _ in ()).throw(OSError("injected publication failure")),
        )
        with pytest.raises(OSError):
            catalog.save_json(path, {"valid": False})
    assert json.loads(path.read_text()) == {"valid": True}
    assert not list(tmp_path.glob(".sample-*"))


def test_concurrent_output_directory_fails_with_recovery_hint(tmp_path):
    with catalog.output_lock(tmp_path):
        with pytest.raises(HubError, match="catalog.busy"):
            with catalog.output_lock(tmp_path):
                pass
        with catalog.output_lock(tmp_path / "another-user"):
            pass
    with catalog.output_lock(tmp_path):
        pass


@pytest.mark.parametrize(
    "name,expected",
    [
        ("smoltalk2-multiturn-if", "SFT/multi_turn_reasoning_if_think"),
        ("finepdfs-eu35-replay", "data/eng_Latn"),
        ("dolci-instruct-dpo-en", "en/shard00"),
        ("silo-sft-v1-eu-bridge", "data/train-00004"),
        ("nemotron-specialized", "Nemotron-Pretraining-InfiniByte"),
        ("nemotron-terminal", "dataset_adapters/code"),
        ("euromultisynth-parent", "data/fi/"),
        ("prelude-ratio-study", "mixes/r03_"),
    ],
)
def test_explicit_source_strata(name, expected):
    files = ["mixes/r03_fixture.parquet"] if name == "prelude-ratio-study" else None
    assert catalog.choose_files(source(name, files=files))[0].startswith(expected)


def test_file_selection_refuses_unknown_formats_and_selects_late_shards():
    assert catalog.choose_files(source(files=["README.md"])) == []
    assert catalog.choose_files(source(files=["data.parquet"])) == ["data.parquet"]
    assert catalog.choose_files(source(files=["train-00000-of-00001.parquet"])) == [
        "train-00000-of-00001.parquet"
    ]
    assert catalog.choose_files(source()) == [
        "data/train-00000-of-00002.jsonl",
        "data/train-00001-of-00002.jsonl",
    ]


def test_acquisition_cache_revalidates_identity_and_digests(tmp_path, readers, monkeypatch):
    entry = source()
    first = catalog.acquire(entry, tmp_path, None)
    assert first["status"] == "sampled" and first["sampled_file_count"] == 2
    with monkeypatch.context() as scoped:
        scoped.setattr(
            catalog,
            "sample_file",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("must use cache")),
        )
        assert catalog.acquire(entry, tmp_path, None)["status"] == "sampled"
    stored = tmp_path / "example" / "sample-0.json"
    bad = json.loads(stored.read_text())
    bad["rows"][0]["id"] = "corrupted"
    catalog.save_json(stored, bad)
    assert catalog.acquire(entry, tmp_path, None)["status"] == "sampled"
    assert json.loads(stored.read_text())["rows"][0]["id"] == "row"
    stored.write_text("{interrupted cache")
    assert catalog.acquire(entry, tmp_path, None)["status"] == "sampled"
    assert catalog.acquire(source("silo-sft-v1-en"), tmp_path, None)["status"] == "sampled"
    assert catalog.acquire(source("silo-sft-v1-eu-bridge"), tmp_path, None)["status"] == "sampled"


def test_cache_missing_schema_is_not_trusted(tmp_path):
    path = tmp_path / "invalid.json"
    catalog.save_json(path, {"rows": [], "provenance": {}})
    assert catalog.cached_sample(path) is None
    assert catalog.cached_sample(tmp_path / "missing") is None


def test_acquisition_unavailable_files_failed_parsing_and_partial_success(
    tmp_path, readers, monkeypatch
):
    assert catalog.acquire({"id": "local"}, tmp_path, None)["status"] == "blocked"
    assert catalog.acquire(source(files=["README.md"]), tmp_path, None)["status"] == "blocked"

    def sometimes(repo, revision, file, **kwargs):
        if "00001" in file:
            raise HubError("sample.limit", "Bounded request exceeded.")
        return fake_reader(repo, revision, file, **kwargs)

    monkeypatch.setattr(catalog, "sample_file", sometimes)
    assert catalog.acquire(source(), tmp_path, None)["status"] == "partial"

    def private_error(*args, **kwargs):
        raise ValueError("RESTRICTED_SOURCE_TEXT")

    monkeypatch.setattr(catalog, "sample_parquet_pages", private_error)
    result = catalog.acquire(
        source("bad", files=["data.parquet"], gated=True), tmp_path, "fixture-token"
    )
    assert result["status"] == "blocked"
    assert "RESTRICTED_SOURCE_TEXT" not in json.dumps(result)


def test_diagnostic_preference_views_keep_both_unchanged_alternatives():
    prompt = [{"role": "user", "content": "Question"}]
    row = {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": "A"}],
        "rejected": [{"role": "assistant", "content": "B"}],
    }
    before = copy.deepcopy(row)
    views = catalog.diagnostic_views("dolci-instruct-dpo-en", row)
    assert [v[0] for v in views] == ["chosen", "rejected"] and row == before
    assert views[0][1]["messages"] == prompt + row["chosen"]
    strings = catalog.diagnostic_views(
        "dolci-instruct-dpo-en", {"prompt": "Q", "chosen": "A", "rejected": "B"}
    )
    assert strings[1][1]["messages"][-1]["content"] == "B"
    intellect = catalog.diagnostic_views(
        "intellect-3-sft", {"prompt": prompt, "completion": [{"role": "assistant", "content": "A"}]}
    )
    assert intellect[0][1]["original_prompt"] == prompt
    reward = catalog.diagnostic_views(
        "prelude-reward-modeling",
        {
            "messages": prompt,
            "response_a": {"content": "A"},
            "response_b": {"content": "B", "reasoning": "R"},
            "preference": {"prob_a_better": 0.9},
        },
    )
    assert reward[0][0] == "response_a" and reward[1][0] == "response_b"
    assert reward[0][1]["preference"] == {"prob_a_better": 0.9}


def test_real_sample_qualification_uses_all_boundaries_and_records_source_rejection():
    row = sample()["rows"][0] | {
        "domain": "fixture",
        "judge_score": 5,
        "persona": None,
        "language": "fi",
    }
    result = catalog.qualify_records("euromultisynth-parent", sample([row]))
    assert result["status"] == "sample_qualified"
    assert result["rows"][0]["annotation_kinds"] == [
        "dedup",
        "decontam",
        "lid",
        "judge-a",
        "judge-b",
    ]
    assert result["rows"][0]["preparation"]["end_turn"]["supervised"]
    rejected = catalog.qualify_records(
        "dolci-think-sft-translated", sample([sample()["rows"][0] | {"filter_pass": False}])
    )
    assert (
        rejected["status"] == "sample_findings"
        and rejected["rows"][0]["status"] == "source_rejected"
    )
    assert catalog.qualify_records("dolci-think-sft-en", sample())["status"] == "sample_qualified"
    assert catalog.qualify_records("not_sft_schema", sample())["status"] == "unsupported_contract"


@pytest.mark.parametrize("source_id,change,rejection", [
    ("dolci-think-sft-en", {"messages": [{"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Broken <unused17> answer"}]}, "cleaning_rejected"),
    ("dolci-think-sft-translated", {"filter_pass": False}, "source_rejected"),
])
def test_rejected_real_sample_views_cannot_enter_annotation_selection_or_preparation(monkeypatch, source_id, change, rejection):
    seen = []
    original = catalog.annotate

    def observing(records, **kwargs):
        seen.append((kwargs["kind"], len(records)))
        return original(records, **kwargs)

    monkeypatch.setattr(catalog, "annotate", observing)
    row = sample()["rows"][0] | change
    report = catalog.qualify_records(source_id, sample([row]))
    item = report["rows"][0]
    assert report["status"] == "sample_findings" and item["status"] == rejection
    assert item["canonical_records"] == 1 and item["eligible_records"] == 0
    assert item["judge_a_selected"] == item["judge_b_selected"] == 0
    assert item["preparation"]["example_count"] == 0
    assert seen == [(kind, 0) for kind in ("dedup", "decontam", "lid", "judge-a", "judge-b")]
    assert item["preparation_scope"] == "cleaned_eligible_capacity_before_judge_selection"


@pytest.mark.parametrize(
    "kwargs,code",
    [
        ({"python_tools": ["definition"]}, "sample.tools"),
        ({"xml_tools": ["definition"]}, "sample.tools"),
        ({"custom_instructions": "Act differently"}, "sample.instructions"),
    ],
)
def test_no_silent_source_instructions_or_tools(kwargs, code):
    row = sample()["rows"][0] | {"chat_template_kwargs": kwargs}
    result = catalog.qualify_records("smoltalk2-multiturn-if", sample([row]))
    assert result["rows"][0]["code"] == code


def test_qualification_records_parser_preparation_and_unexpected_failures(monkeypatch):
    row = sample()["rows"][0] | {"unknown": "SECRET"}
    result = catalog.qualify_records("synth-long-context-sft", sample([row]))
    assert result["rows"][0]["code"] == "data.unknown_field"
    assert "SECRET" not in json.dumps(result)
    import prelude_hub.preparation as preparation

    with monkeypatch.context() as scoped:
        scoped.setattr(
            preparation,
            "prepare",
            lambda *a, **k: (_ for _ in ()).throw(HubError("preparation.length", "too long")),
        )
        result = catalog.qualify_records("synth-long-context-sft", sample())
        assert result["rows"][0]["status"] == "preparation_blocked"
    monkeypatch.setattr(
        catalog,
        "annotate",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("injected transport failure")),
    )
    result = catalog.qualify_records("synth-long-context-sft", sample())
    assert result["rows"][0]["status"] == "unsupported_contract"


def test_qualify_catalog_preserves_blocked_sources_and_components(tmp_path):
    path = tmp_path / "raw.json"
    catalog.save_json(path, sample())
    dataset = {
        "id": "synth-long-context-sft",
        "status": "partial",
        "samples": [{"status": "blocked"}, {"status": "sampled", "path": str(path)}],
    }
    component = {"id": "fixture", "status": "sampled", "path": str(path)}
    results = {
        "datasets": [dataset],
        "propella_subsources": [component, {"id": "missing", "status": "blocked"}],
    }
    catalog.qualify_catalog(results)
    assert dataset["samples"][0] == {"status": "blocked"}
    assert dataset["samples"][1]["qualification"]["status"] == "sample_qualified"
    assert component["qualification"]["status"] == "sample_qualified"


def test_component_index_reads_metadata_and_only_source_columns(monkeypatch):
    target = io.BytesIO()
    pq.write_table(
        pa.table({"source": ["a", "a", "b", "c"], "text": ["private"] * 4}),
        target,
        row_group_size=2,
    )

    class MemoryRange(io.BytesIO):
        transferred = 0
        requests = []

    monkeypatch.setattr(catalog, "RangeFile", lambda *args: MemoryRange(target.getvalue()))
    index = catalog.component_index("file.parquet")
    assert {c["source"] for c in index["candidates"]} == {"a", "b", "c"}
    assert "private" not in json.dumps(index)


def test_every_component_gets_own_sample_or_explicit_missing_result(tmp_path, readers, monkeypatch):
    def index(file):
        if "00000" in file:
            raise ValueError("metadata unavailable")
        return {
            "file": file,
            "candidates": [
                {
                    "source": "a",
                    "file": file,
                    "row_group": 0,
                    "decoded_bytes": 100 if "00001" in file else 200,
                }
            ],
        }

    monkeypatch.setattr(catalog, "component_index", index)
    inventory = {
        "propella_subsources": [
            {"id": "a", "sample_value": "a"},
            {"id": "missing", "sample_value": "missing"},
        ]
    }
    events = []
    result = catalog.acquire_components(inventory, tmp_path, 2, events.append)
    assert [r["status"] for r in result] == ["sampled", "blocked"]
    assert result[0]["permission"] == "diagnostic_only" and events
    assert "00001" in result[0]["file"]
    assert catalog.acquire_components(inventory, tmp_path, 2)[0]["status"] == "sampled"
    file = Path(result[0]["path"])
    bad = json.loads(file.read_text())
    bad["rows"][0]["id"] = "changed"
    catalog.save_json(file, bad)
    assert catalog.acquire_components(inventory, tmp_path, 2)[0]["status"] == "blocked"
    bad["rows"][0]["source"] = "other_component"
    bad["provenance"]["sample_digest"] = digest(bad["rows"])
    catalog.save_json(file, bad)
    assert "sample.component" in catalog.acquire_components(inventory, tmp_path, 2)[0]["reason"]


def test_coverage_report_is_complete_without_source_text(tmp_path):
    result = {
        "datasets": [
            {
                "id": "available",
                "status": "partial",
                "samples": [
                    {
                        "status": "sampled",
                        "row_locators": [{}],
                        "qualification": {"status": "sample_qualified"},
                        "rows": [{"messages": "private source text"}],
                        "source_schema": "private embedded metadata",
                    },
                    {"status": "blocked", "code": "sample.limit", "reason": "too large"},
                ],
            },
            {
                "id": "task",
                "status": "sampled",
                "samples": [
                    {"status": "sampled", "qualification": {"status": "unsupported_contract"}}
                ],
            },
            {
                "id": "finding",
                "status": "sampled",
                "samples": [
                    {
                        "status": "sampled",
                        "qualification": {
                            "status": "sample_findings",
                            "rows": [
                                {"status": "passed"},
                                {"status": "preparation_blocked", "code": "preparation.length"},
                            ],
                        },
                    }
                ],
            },
            {"id": "pending", "status": "sampled", "samples": [{"status": "sampled"}]},
            {"id": "absent", "status": "blocked", "samples": [], "reason": "missing"},
        ],
        "propella_subsources": [
            {
                "id": "component",
                "status": "sampled",
                "row_locators": [{}],
                "qualification": {"status": "sample_qualified", "rows": []},
            },
            {
                "id": "bad",
                "status": "blocked",
                "reason": "unavailable",
                "qualification": {"rows": [{"status": "failed", "code": "data.type"}]},
            },
        ],
    }
    path = tmp_path / "report.md"
    catalog.coverage_report(result, path)
    text = path.read_text()
    assert "5 catalog entries" in text and "2 named Propella components" in text
    assert "preparation.length" in text and "distinct RL/task contract" in text
    assert "No sample" not in text
    manifest = json.loads((tmp_path / "SAMPLE_MANIFEST.json").read_text())
    assert len(manifest["datasets"]) == 5 and len(manifest["propella_subsources"]) == 2
    assert "private" not in json.dumps(manifest)


def test_swe_rebench_uses_explicit_bounded_exception(tmp_path, readers, monkeypatch):
    observed = []

    def record(repo, revision, file, **kwargs):
        observed.append(kwargs)
        return fake_reader(repo, revision, file, **kwargs)

    monkeypatch.setattr(catalog, "sample_parquet_pages", record)
    item = source("swe-rebench", files=["trajectories.parquet"])
    result = catalog.acquire(item, tmp_path, None)
    assert result["status"] == "sampled"
    assert observed[0]["max_bytes"] == 64 * 1024 * 1024
    assert observed[0]["max_rows"] == 1
    assert observed[0]["max_decoded_bytes"] == 1024 * 1024 * 1024
    assert observed[0]["where"] == ("file_row_number", "65536")
    assert catalog.acquire(item, tmp_path, None)["status"] == "sampled"
    assert len(observed) == 1


@pytest.mark.parametrize("change", ["row", "revision"])
def test_qualification_never_accepts_changed_retained_bytes(tmp_path, change):
    path = tmp_path / "sample.json"
    original = sample(repo="test/fixture")
    metadata = {"status": "sampled", "path": str(path), **original["provenance"]}
    if change == "row":
        original["rows"][0]["messages"][1]["content"] = "edited"
    else:
        original["provenance"]["revision"] = "b" * 40
    catalog.save_json(path, original)
    with pytest.raises(HubError, match="catalog.sample_changed"):
        catalog.qualify_catalog(
            {"datasets": [{"id": "synth-long-context-sft", "samples": [metadata]}]}
        )


def test_catalog_application_incremental_modes_and_progress(tmp_path, readers, monkeypatch):
    inventory = inventory_file(tmp_path, [source("one"), source("two")])
    output = tmp_path / "output"
    events = []
    first = catalog.run_catalog(inventory, output, only=["one"], progress=events.append)
    assert [r["id"] for r in first["datasets"]] == ["one"] and events
    result = catalog.run_catalog(inventory, output, only=["two"])
    assert [r["id"] for r in result["datasets"]] == ["one", "two"]
    monkeypatch.setattr(
        catalog, "acquire_components", lambda *args: [{"id": "component", "status": "blocked"}]
    )
    result = catalog.run_catalog(inventory, output, mode="components")
    assert len(result["propella_subsources"]) == 1
    assert (
        catalog.run_catalog(inventory, output, mode="qualify")["datasets"][0][
            "canonical_qualification"
        ]
        == "see_per_file_results"
    )
    path = tmp_path / "report.md"
    catalog.run_catalog(inventory, output, mode="report", report_path=path)
    assert path.exists()


@pytest.mark.parametrize(
    "kwargs,code",
    [
        ({"mode": "magic"}, "catalog.options"),
        ({"workers": 0}, "catalog.options"),
        ({"only": ["absent"]}, "catalog.source"),
        ({"only": ["example"], "mode": "qualify"}, "catalog.options"),
    ],
)
def test_invalid_catalog_options(tmp_path, kwargs, code):
    with pytest.raises(HubError, match=code):
        catalog.run_catalog(inventory_file(tmp_path), tmp_path / "output", **kwargs)


@pytest.mark.parametrize(
    "value",
    [
        [],
        {},
        {"schema_version": True, "datasets": [], "propella_subsources": []},
        {"schema_version": 1, "datasets": [{"id": 1}], "propella_subsources": []},
        {
            "schema_version": 1,
            "datasets": [{"id": "same"}, {"id": "same"}],
            "propella_subsources": [],
        },
        {"schema_version": 1, "datasets": [{"id": "../escape"}], "propella_subsources": []},
    ],
)
def test_malformed_catalog(tmp_path, value):
    path = tmp_path / "inventory.json"
    catalog.save_json(path, value)
    with pytest.raises(HubError, match="catalog.inventory"):
        catalog.run_catalog(path, tmp_path / "output")
    with pytest.raises(HubError, match="catalog.inventory"):
        catalog.run_catalog(tmp_path / "missing", tmp_path / "output")


def test_cli_delegates_all_modes(tmp_path, monkeypatch):
    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        kwargs["progress"]({"status": "fixture"})

    monkeypatch.setattr(catalog, "run_catalog", run)
    for arguments, mode in [
        ([], "acquire"),
        (["--components"], "components"),
        (["--qualify"], "qualify"),
        (["--report"], "report"),
    ]:
        assert catalog.main(arguments) == 0
        assert calls[-1]["mode"] == mode
