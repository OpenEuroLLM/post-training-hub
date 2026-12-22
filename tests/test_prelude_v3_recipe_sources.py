"""The retained materialized mix may repeat original IDs through oversampling."""

from pathlib import Path

import pytest
import yaml

from prelude_hub.data import iter_canonicalize


@pytest.mark.parametrize("stage", ["stage1", "safety", "short-think", "long-context"])
def test_materialized_mix_preserves_repeated_occurrences_and_original_identity(stage):
    root = Path(__file__).resolve().parents[1]
    policy = yaml.safe_load((root / "models/prelude/next/sft/2026-12-22-v3-repeat" / stage / "source.yaml").read_text())
    row = {
        "id": "original-example",
        "source": "synthetic-component",
        "lang": "fi",
        "n_tokens": 12,
        "tools": None,
        "messages": [
            {"role": "user", "content": "Kerro tervehdys.", "functions": None, "function_calls": None},
            {"role": "assistant", "content": "Hei!", "functions": None, "function_calls": None},
        ],
    }
    inputs = [row, row, {**row, "source": "another-synthetic-component"}]
    kwargs = {key: policy[key] for key in ("adapter", "mapping", "identity_fields")}
    records = list(iter_canonicalize(inputs, source_id="immutable-materialized-input", **kwargs))
    assert len(records) == len({record["record_id"] for record in records}) == 3
    assert [record["metadata"]["original_id"] for record in records] == [row["id"]] * 3
    assert [record["metadata"]["source"] for record in records] == [item["source"] for item in inputs]
    assert [record["source_locator"]["row"] for record in records] == [1, 2, 3]
    assert all(record["declared_language"] == "fi" for record in records)
    assert all(record["metadata"]["n_tokens"] == 12 for record in records)
    assert all("upstream_revision" not in record["metadata"] for record in records)
    assert records == list(iter_canonicalize(inputs, source_id="immutable-materialized-input", **kwargs))
