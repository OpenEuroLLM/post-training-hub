"""CPU tests for the actual diagnostic observer functions, without GPU imports."""
import ast
import functools
from pathlib import Path
from types import SimpleNamespace

import pytest

from native_training_control import bound_loss_mask


def test_actual_loss_partial_binding():
    mask = object()
    def native(loss_mask, output_tensor=None, model=None):
        return None
    assert bound_loss_mask(functools.partial(native, mask, model=object())) is mask
    assert bound_loss_mask(functools.partial(native, loss_mask=mask)) is mask
    assert bound_loss_mask(functools.partial(native, None)) is None
    for value in [native, functools.partial(lambda output: None, object())]:
        with pytest.raises(RuntimeError):
            bound_loss_mask(value)


def observer_function(name, namespace):
    path = Path(__file__).with_name("native_training_control.py")
    tree = ast.parse(path.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    function = next(node for node in main.body if isinstance(node, ast.FunctionDef) and node.name == name)
    code = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(code, str(path), "exec"), namespace)
    return namespace[name]


def test_timed_step_flushes_norms_after_clock_stops():
    events, receipts = [], []
    state = {"step": 2, "norm_records": 0, "pending_norm_records": []}
    class Norm:
        def __float__(self):
            events.append("norm_scalar_conversion")
            return 5.0
    def original(*args, **kwargs):
        events.append("native_step")
        state["norm_records"] += 1
        state["pending_norm_records"].append({"kind": "global-pre-clip-norm", "value": Norm()})
        return "actual_native_result"
    moments = iter([10.0, 12.0])
    def clock():
        events.append("clock")
        return next(moments)
    def write(receipt):
        events.append("write")
        receipts.append(receipt)
    function = observer_function("step", {
        "functools": functools, "original_step": original, "state": state,
        "time": SimpleNamespace(monotonic=clock), "write": write,
        "torch": SimpleNamespace(cuda=SimpleNamespace(
            synchronize=lambda: events.append("synchronize"),
            reset_peak_memory_stats=lambda: events.append("reset_peak"),
            max_memory_allocated=lambda: 123)),
    })
    assert function() == "actual_native_result"
    assert events == ["synchronize", "reset_peak", "clock", "native_step", "synchronize",
                      "clock", "norm_scalar_conversion", "write", "write"]
    assert receipts[0]["written_after_timer"]
    assert receipts[1]["elapsed_seconds"] == 2 and state["step"] == 3


@pytest.mark.parametrize("step,expected_records", [(0, 4), (2, 0)])
def test_sampler_keeps_assertions_without_timed_writes(step, expected_records):
    records = []
    namespace = {"state": {"step": step}, "rows": [None] * 16,
                 "original_iter": lambda _: iter([[0], [2], [4], [6]]), "write": records.append}
    function = observer_function("sample", namespace)
    assert list(function(SimpleNamespace(data_parallel_rank=0))) == [[0], [2], [4], [6]]
    assert len(records) == expected_records
    namespace["original_iter"] = lambda _: iter([[1]])
    with pytest.raises(AssertionError):
        list(function(SimpleNamespace(data_parallel_rank=0)))
