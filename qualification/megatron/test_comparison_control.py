"""Contracts for identities, timing windows, normalization and failure closure."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

import comparison_control as c

ROWS = c.load_rows(Path(__file__).with_name("common-rows-released.jsonl"))


class Device:
    def __init__(self):
        self.calls = []
    def synchronize(self):
        self.calls.append("sync")
    def reset_peak_memory_stats(self):
        self.calls.append("reset")
    def max_memory_allocated(self):
        self.calls.append("peak")
        return 100


def recorder(tmp_path, framework="trl", rank=0, counts=(2, 0, 2)):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ticks = iter(range(1000))
    value = c.Recorder(tmp_path, rank, copy.deepcopy(ROWS), framework, Device(), counts=counts,
                       aggregate=lambda elapsed, peak: [elapsed + 1, peak + 1], clock=lambda: next(ticks))
    value.native_dp_rank = rank % 2
    return value


def consume(rec):
    indices = [rec.step * 8 % 16 + rec.rank] if rec.framework == "trl" else [
        (rec.step * 8 + micro * 2 + rec.native_dp_rank) % 16 for micro in range(4)]
    rec.consume(indices)


def fill_rank_traces(output):
    for rank in range(8):
        path = output / f"rank-{rank}.jsonl"
        if not path.exists():
            path.write_text('{"test_double": true}\n')


def test_pins_and_exclusive_writes(tmp_path):
    path = tmp_path / "one.json"
    c.write_new(path, {"ok": True})
    assert c.file_pin(path)["bytes"] == path.stat().st_size
    assert c.source_pin(test_pins_and_exclusive_writes)["path"] == __file__
    with pytest.raises(FileExistsError):
        c.write_new(path, {})
    owner = NS(x=1)
    with pytest.raises(RuntimeError), c.replaced(owner, "x", 2) as original:
        assert original == 1 and owner.x == 2
        raise RuntimeError()
    assert owner.x == 1
    c.need(True, "yes")
    with pytest.raises(ValueError, match="no"):
        c.need(False, "no")
    assert c.cpu(None) is None and c.cpu(torch.tensor([3])) == [3]


def test_source_binding():
    pins = json.loads(Path(c.__file__).with_name("gradient-source-pins.json").read_text())
    for group, expected in pins.items():
        sources = {name: {"path": "/vendor/" + name, "sha256": digest} for name, digest in expected.items()}
        c.verify_known_sources(sources, group)
        key = next(iter(sources))
        with pytest.raises(ValueError, match="Require one"):
            c.verify_known_sources({k: v for k, v in sources.items() if k != key}, group)
        bad = copy.deepcopy(sources)
        bad[key]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="Known training source changed"):
            c.verify_known_sources(bad, group)
        bad = copy.deepcopy(sources)
        bad["duplicate"] = {**sources[key], "path": "/duplicate/" + key}
        with pytest.raises(ValueError, match="Require one"):
            c.verify_known_sources(bad, group)


@pytest.mark.parametrize("mutation", ["hash", "count", "mask", "duplicate"])
def test_rows_fail_closed(tmp_path, monkeypatch, mutation):
    rows = copy.deepcopy(ROWS)
    if mutation == "count":
        rows.pop()
    if mutation == "mask":
        rows[0]["loss_mask"][0] = 1
    if mutation == "duplicate":
        rows[1]["id"] = rows[0]["id"]
    path = tmp_path / "rows"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    if mutation != "hash":
        monkeypatch.setattr(c, "ROWS_SHA", c.file_pin(path)["sha256"])
    with pytest.raises(ValueError):
        c.load_rows(path)


def test_windows():
    parser = argparse.ArgumentParser()
    c.add_windows(parser)
    assert c.windows(parser.parse_args([])) == (2, 0, 2)
    assert c.windows(parser.parse_args(["--warmup-steps", "10", "--measured-steps", "20"])) == (2, 10, 20)
    for counts in [(1, 0, 2), (2, -1, 2), (2, 1, 0), (True, 0, 2)]:
        with pytest.raises(ValueError):
            c.windows(NS(**dict(zip(("diagnostic_steps", "warmup_steps", "measured_steps"), counts))))


def test_rank_max():
    tensor = NS(tolist=lambda: [2.0, 123.0])
    calls = []
    fake = NS(float64="fp64", tensor=lambda *a, **kw: (calls.append((a, kw)), tensor)[1],
              distributed=NS(get_world_size=lambda: 8, ReduceOp=NS(MAX="max"),
                             all_reduce=lambda *a, **kw: calls.append((a, kw))))
    assert c.rank_max(fake, 1.0, 100) == [2.0, 123.0]
    assert calls[1][1] == {"op": "max"}
    fake.distributed.get_world_size = lambda: 7
    with pytest.raises(ValueError):
        c.rank_max(fake, 1.0, 100)


@pytest.mark.parametrize("framework", ["trl", "megatron"])
def test_longer_windows_sampling_and_completion(tmp_path, framework):
    rec = recorder(tmp_path, framework, rank=3, counts=(2, 3, 5))
    for step in range(10):
        rec.begin()
        consume(rec)
        rec.updated()
        rec.finish()
    rec.completed()
    events = rec.events
    assert [e["phase"] for e in events] == ["diagnostic"] * 2 + ["warmup"] * 3 + ["measured"] * 5
    assert all(e["max_rank_elapsed_seconds"] == 2 and e["elapsed_seconds"] == 1 for e in events)
    assert rec.device.calls[:4] == ["sync", "reset", "sync", "peak"]
    with pytest.raises(FileNotFoundError):
        c.completion(rec, NS(hf_model=tmp_path), {}, {"iteration": 10})
    fill_rank_traces(tmp_path)
    receipt = c.completion(rec, NS(hf_model=tmp_path), {}, {"iteration": 10})
    assert receipt["completed_steps"] == 10 and not receipt["gradient_parity_qualified"]
    assert receipt["step_windows"] == {"diagnostic": 2, "warmup": 3, "measured": 5}
    assert set(receipt["rank_traces"]) == set(map(str, range(8))) and receipt["world_size"] == 8
    with pytest.raises(ValueError):
        rec.begin()
    with pytest.raises(FileExistsError):
        recorder(tmp_path, framework, rank=3)


@pytest.mark.parametrize("fault", ["overlap", "outside", "bad_indices", "permutation", "missing_update",
                                    "duplicate_update", "duration", "memory", "aggregate", "no_native_rank"])
def test_recorder_detects_faults(tmp_path, fault):
    rec = recorder(tmp_path, "megatron" if fault == "no_native_rank" else "trl")
    with pytest.raises(ValueError):
        if fault == "outside":
            rec.consume([0])
        rec.begin()
        if fault == "overlap":
            rec.begin()
        if fault == "bad_indices":
            rec.consume([True])
        consume(rec)
        if fault == "permutation":
            rec.sample_ids = [4]  # Frozen repeated token rows cannot hide index swaps.
        if fault != "missing_update":
            rec.updated()
        if fault == "duplicate_update":
            rec.updated()
        if fault == "duration":
            rec.clock = lambda: float("nan")
        if fault == "memory":
            rec.device.max_memory_allocated = lambda: 0
        if fault == "aggregate":
            rec.aggregate = lambda *args: [0, 0]
        if fault == "no_native_rank":
            rec.native_dp_rank = None
        rec.finish()
    assert not (tmp_path / "training-complete.json").exists()


def test_idle_and_constructor_failures(tmp_path):
    rec = recorder(tmp_path)
    for operation in (rec.finish, rec.updated, rec.completed):
        with pytest.raises(ValueError):
            operation()
    for kwargs in ({"rank": 8}, {"framework": "unknown"}, {"counts": (2, 0, 0)}):
        with pytest.raises(ValueError):
            recorder(tmp_path / str(len(str(kwargs))), **kwargs)


def test_optimizer_and_actual_shifted_batch(tmp_path):
    params = [torch.zeros(2, dtype=torch.float32)]
    group = dict(params=params, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    assert c.optimizer_groups(NS(param_groups=[group]))[0]["parameter_elements"] == 2
    group["betas"] = [0.9, 0.999]
    assert c.optimizer_groups(NS(param_groups=[group]))[0]["parameter_dtypes"] == ["torch.float32"]
    for groups in ([], [{**group, "lr": 1.0}], [{**group, "params": []}]):
        with pytest.raises(ValueError):
            c.optimizer_groups(NS(param_groups=groups))
    rec = recorder(tmp_path)
    row = ROWS[0]
    inputs = {"input_ids": torch.tensor([row["tokens"][:-1]]), "attention_mask": torch.ones(1, 512),
              "labels": torch.tensor([[t if m else -100 for t, m in zip(row["tokens"][:-1], row["loss_mask"][:-1])]])}
    c.verify_trl_batch(rec, inputs, [0], rec.denominator)
    assert rec.sample_ids == []  # Observation cannot double-count sampler consumption.
    with pytest.raises(ValueError):
        c.verify_trl_batch(rec, inputs, [0, 1], rec.denominator)
    for denominator in (rec.denominator + 1, rec.denominator + 0.9, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            c.verify_trl_batch(rec, inputs, [0], denominator)
