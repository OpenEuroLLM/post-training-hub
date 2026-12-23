"""Fail closed on document/mask drift and invalid isolation interventions."""

from copy import deepcopy

import pytest
import torch

from qualification.trl.packed_inputs import audit_batch, perturbation_inputs


def fixture():
    expected = [
        {"id": "a", "input_ids": [1, 20, 21, 2], "assistant_masks": [0, 0, 1, 1]},
        {"id": "b", "input_ids": [1, 22, 23, 2], "assistant_masks": [1, 0, 1, 1]},
    ]
    packed = {
        "seq_lengths": [4, 4],
        "input_ids": [1, 20, 21, 2, 1, 22, 23, 2],
        "assistant_masks": [0, 0, 1, 1, 1, 0, 1, 1],
    }
    batch = {
        "input_ids": torch.tensor([packed["input_ids"]]),
        "labels": torch.tensor([[-100, -100, 21, 2, -100, -100, 23, 2]]),
        "position_ids": torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]]),
    }
    return expected, packed, batch


def test_boundary_target_is_masked_even_if_document_first_mask_is_one():
    expected, packed, batch = fixture()
    result = audit_batch(packed, batch, expected)
    assert result["boundaries"] == [0, 4, 8]
    assert result["labels"][4] == result["shifted_labels"][3] == -100
    assert result["supervised_targets"] == 4


@pytest.mark.parametrize(
    "fault",
    [
        "position",
        "boundary_label",
        "assistant_label",
        "token",
        "mask",
        "missing_document",
        "duplicate_document",
        "length",
        "padding",
    ],
)
def test_rejects_bad_packing(fault):
    expected, packed, batch = fixture()
    if fault == "position":
        batch["position_ids"][0, 4] = 4
    elif fault == "boundary_label":
        batch["labels"][0, 4] = 1
    elif fault == "assistant_label":
        batch["labels"][0, 2] = -100
    elif fault == "token":
        batch["input_ids"][0, 2] = 24
    elif fault == "mask":
        packed["assistant_masks"][2] = 2
    elif fault == "missing_document":
        expected.pop()
    elif fault == "duplicate_document":
        expected.append(deepcopy(expected[0]))
    elif fault == "length":
        packed["seq_lengths"] = [3, 4]
    else:
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    with pytest.raises(ValueError):
        audit_batch(packed, batch, expected)


def intervention(replacement=None, **kwargs):
    expected, packed, batch = fixture()
    audit = audit_batch(packed, batch, expected)
    replacement = replacement or {"input_ids": [1, 25, 26, 2], "assistant_masks": [0, 0, 1, 1]}
    settings = {
        "document_a": 0,
        "document_b": 1,
        "replacement": replacement,
        "protected_ids": [1, 2],
        "vocab_size": 30,
    } | kwargs
    return batch, perturbation_inputs(batch, audit, **settings)


def test_intervention_preserves_geometry_b_and_source_batch():
    original, (baseline, changed, evidence) = intervention()
    assert changed["input_ids"].tolist() == [[1, 25, 26, 2, 1, 22, 23, 2]]
    assert original["input_ids"].tolist() == [[1, 20, 21, 2, 1, 22, 23, 2]]
    assert baseline["labels"].tolist() == [[-100] * 6 + [23, 2]]
    assert original["labels"][0, 2] == 21
    assert torch.equal(baseline["labels"], changed["labels"])
    assert torch.equal(baseline["position_ids"], changed["position_ids"])
    assert [x["position"] for x in evidence["changes"]] == [1, 2]


@pytest.mark.parametrize(
    "tokens,masks",
    [
        ([1, 25, 2], [0, 0, 1]),
        ([1, 25, 26, 2], [0, 1, 1, 1]),
        ([3, 25, 26, 2], [0, 0, 1, 1]),
        ([1, 2, 26, 2], [0, 0, 1, 1]),
        ([1, 30, 26, 2], [0, 0, 1, 1]),
        ([1, 20, 21, 2], [0, 0, 1, 1]),
    ],
)
def test_rejects_invalid_or_null_intervention(tokens, masks):
    with pytest.raises(ValueError):
        intervention({"input_ids": tokens, "assistant_masks": masks})


def test_rejects_reverse_causality_and_control_token_changes():
    with pytest.raises(ValueError, match="earlier A"):
        intervention(document_a=1, document_b=0)
    with pytest.raises(ValueError, match="added/control"):
        intervention(protected_ids=[1, 2, 20])
