"""Independent failure injection for the bounded CPU normalization probe."""

import copy
import hashlib

import pytest
import torch

import cpu_gradient_probe as probe


def receipts():
    reference = probe.oracle()
    result = []
    for rank in range(2):
        rows = []
        for mode in probe.MODES:
            gradient = (reference if mode in probe.MATCHING_MODES else probe.fault_oracle(mode))["gradient"]
            denominator = (None if mode == "native_mean_of_means" else
                           24 if mode == "native_mask_ignored" else 6)
            rows.append({"mode": mode, "gradient": gradient.tolist(),
                         "update": (probe.initial_weights() - probe.LEARNING_RATE * gradient).tolist(),
                         "local_counts": [1, 0] if rank == 0 else [2, 3],
                         "global_denominator": denominator,
                         "scales": [1 / denominator] if mode.startswith("native_") and denominator else []})
        result.append(rows)
    return result


def test_independent_reference_and_expected_controls():
    result = probe.evaluate(receipts())
    assert result["passed"]
    assert result["reference"]["supervised_tokens"] == 6
    assert probe.oracle()["gradient"].shape == (11, 11)
    assert torch.equal(probe.oracle()["gradient"], probe.oracle(change_padding=True)["gradient"])
    # PAD is a real output class even when positions containing PAD are masked.
    assert probe.oracle()["gradient"][:, 0].abs().sum() > 0
    # An input used only at ignored positions has no objective gradient.
    assert torch.count_nonzero(probe.oracle()["gradient"][0]) == 0


@pytest.mark.parametrize("mode", probe.MODES)
def test_each_mode_rejects_wrong_gradient_or_update(mode):
    for field in ("gradient", "update"):
        values = receipts()
        index = probe.MODES.index(mode)
        if mode in probe.MATCHING_MODES:
            values[0][index][field][2][3] += 0.1
        else:
            for rank in values:
                rank[index][field] = copy.deepcopy(receipts()[0][0][field])
        assert not probe.evaluate(values)["passed"]


@pytest.mark.parametrize("field", ["gradient", "update"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_negative_control_is_never_success(field, bad):
    values = receipts()
    values[1][1][field][0][0] = bad
    with pytest.raises(ValueError, match="finite"):
        probe.evaluate(values)


@pytest.mark.parametrize("field", ["gradient", "update"])
def test_missing_matrix_rows_rejected(field):
    values = receipts()
    values[0][0][field].pop()
    with pytest.raises(ValueError, match="complete"):
        probe.evaluate(values)


def test_missing_rank_mode_and_wrong_order_rejected():
    for values in ([], receipts()[:1], [receipts()[0][:-1], receipts()[1]]):
        with pytest.raises(ValueError, match="every mode"):
            probe.evaluate(values)
    values = receipts()
    values[1][0]["mode"] = "trl_global_tokens"
    with pytest.raises(ValueError, match="Modes"):
        probe.evaluate(values)


def test_wrong_denominator_and_microbatch_counts_rejected():
    values = receipts()
    values[0][0]["global_denominator"] = 12
    assert not probe.evaluate(values)["passed"]
    values = receipts()
    values[0][0]["local_counts"] = [1, 1]
    with pytest.raises(ValueError, match="microbatch"):
        probe.evaluate(values)


@pytest.mark.parametrize("mode", [mode for mode in probe.MODES if mode not in probe.MATCHING_MODES])
def test_arbitrary_wrong_gradient_cannot_pass_negative_control(mode):
    values = receipts()
    index = probe.MODES.index(mode)
    for rank in values:
        rank[index]["gradient"] = torch.zeros(11, 11).tolist()
        rank[index]["update"] = probe.initial_weights().tolist()
    assert not probe.evaluate(values)["passed"]


@pytest.mark.parametrize("scales", [[], [0.5], [1 / 6, 1 / 6], [float("nan")]])
def test_native_scaling_observation_must_match(scales):
    values = receipts()
    values[0][0]["scales"] = scales
    assert not probe.evaluate(values)["passed"]


def test_source_pin_and_extraction_fail_closed(tmp_path):
    path = tmp_path / "native.py"
    path.write_text("def loss(value):\n    return value / 6\n")
    pins = {"native": {"native.py": hashlib.sha256(path.read_bytes()).hexdigest()}}
    probe.verify_sources({"native": tmp_path}, pins)
    namespace = {}
    probe.extract(path, {"loss"}, namespace)
    assert namespace["loss"](12) == 2
    with pytest.raises(ValueError, match="Missing source function"):
        probe.extract(path, {"missing"}, namespace)
    path.write_text("def loss(value):\n    return value / 12\n")
    with pytest.raises(ValueError, match="Source changed"):
        probe.verify_sources({"native": tmp_path}, pins)


def test_extracted_methods_keep_real_super_dispatch(tmp_path):
    path = tmp_path / "trainer.py"
    path.write_text("class Trainer:\n    def compute_loss(self, x):\n        return x / 6\n"
                    "class SFTTrainer(Trainer):\n    def compute_loss(self, x):\n"
                    "        return super().compute_loss(x) * 2\n")
    namespace = {}
    probe.extract(path, {"compute_loss"}, namespace, "Trainer")
    probe.extract(path, {"compute_loss"}, namespace, "SFTTrainer", "Trainer")
    assert namespace["SFTTrainer"]().compute_loss(12) == 4
    with pytest.raises(AssertionError, match="excluded"):
        probe.forbidden()


@pytest.mark.parametrize("fault", ["padding", "token_count"])
def test_oracle_drift_cannot_qualify_receipts(monkeypatch, fault):
    values = receipts()
    original = probe.oracle
    def corrupted(change_padding=False):
        result = original(change_padding)
        if fault == "padding" and change_padding:
            result["gradient"][0, 0] = 1.0
        if fault == "token_count":
            result["supervised_tokens"] = 7
        return result
    monkeypatch.setattr(probe, "oracle", corrupted)
    with pytest.raises(AssertionError, match="padding|token count"):
        probe.evaluate(values)
