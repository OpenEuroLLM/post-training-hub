"""Replay native tensor serialization into the hub contract using actual CPU arithmetic.

One observed CPU result fills two synthetic capture records. This tests the
serialization boundary, not two independent frameworks. Run with
qualification/.venv/bin/python; this test deliberately requires torch.
"""

from copy import deepcopy
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

import torch

from qualification.framework_handoff import check
from qualification.framework_handoff.test_check import fixture


def test_native_patch_to_hub_contract(tmp_path):
    root = Path(__file__).parent
    pin = json.loads((root / "NATIVE_PIN.json").read_text())
    patch = root / pin["patch"]
    assert "sha256:" + hashlib.sha256(patch.read_bytes()).hexdigest() == pin["patch_sha256"]
    subprocess.run(["git", "apply", str(patch.resolve())], cwd=tmp_path, check=True)
    module_path = tmp_path / "src/post_training/utils/framework_handoff.py"
    spec = spec_from_file_location("native_handoff", module_path)
    producer = module_from_spec(spec)
    spec.loader.exec_module(producer)
    torch.manual_seed(31)
    model = torch.nn.Linear(2, 4, bias=False)
    inputs = torch.tensor([1, 2])
    targets = torch.tensor([2, 3])
    positions = torch.tensor([0, 1])
    mask = torch.tensor([False, True])
    attention = torch.tensor([[True, False], [True, True]])
    scores = model(torch.eye(2)).log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    loss = -(scores * mask).sum()
    loss.backward()
    observed = producer.observe_case(
        "single",
        input_ids=inputs,
        target_ids=targets,
        position_ids=positions,
        loss_mask=mask,
        attention_allowed=attention,
        loss_denominator=1,
        target_logprobs=scores,
        loss=loss,
        logical_gradients={"weight": model.weight.grad},
    )
    request, source, destination = fixture()
    request["cases"] = {"single": observed["batch"]}
    request["tensors"] = producer.logical_tensor_inventory(model.state_dict())
    for name, values in observed["numerics"].items():
        request["numerics"][name]["coordinates"] = values["coordinates"]
    for capture in (source, destination):
        capture.update(
            request=check.digest(request),
            tensors=deepcopy(request["tensors"]),
            cases=deepcopy(request["cases"]),
            numerics=deepcopy(observed["numerics"]),
        )
    # Real CPU arithmetic in a synthetic architecture/runtime does not qualify production.
    report = check.compare(request, source, destination)
    assert report["status"] == "incomplete" and report["simulation"]
    assert all(metric["max_abs_delta"] == 0 for metric in report["metrics"].values())
    destination["numerics"]["gradients"]["values"][0] += 1
    assert check.compare(request, source, destination)["status"] == "failed"
