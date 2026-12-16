"""Independently exercise review M7 through public model registration and resume."""
from copy import deepcopy
from pathlib import Path

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.service import Hub, initialize


def test_same_named_model_registration_cannot_change_a_retained_resume_family(tmp_path):
    info = initialize(tmp_path / "resume")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    frozen = hub.freeze(spec)
    original_lock = frozen["locks"]["baseline"]
    partial = hub.run(original_lock, fault="uncommitted")
    model_spec = load_config(Path(info["experiment"]).parents[1] / "model.yaml")
    original_model = spec["baseline"]["base_model"]
    assert hub.register("model", model_spec) == original_model
    # The display name is unchanged, but a distinct registered model remains a
    # distinct immutable identity; it never replaces the old lock's base model.
    other_model = hub.register("model", {**model_spec, "home": "prelude/later-release"})
    assert other_model != original_model
    revised = deepcopy(spec)
    revised["baseline"]["base_model"] = other_model
    new_lock = hub.freeze(revised)["locks"]["baseline"]
    with pytest.raises(HubError, match="resume_incompatible"):
        hub.run(new_lock, parent=partial["checkpoint"], continuation="resume")
    failed = [item["payload"] for item in hub.store.list("run") if item["payload"]["state"] == "failed"]
    assert len(failed) == 1 and failed[0]["error"]["code"] == "resume_incompatible"
    # Resume also traverses and checks the parent's signature, before creating
    # another request; the check is not limited to weights-only forks.
    corrupt = {**hub.store.get(partial["checkpoint"])["payload"], "model_signature": "another-family"}
    corrupt_id = hub.store.put("checkpoint", corrupt)
    requests = len(hub.store.list("run_request"))
    with pytest.raises(HubError, match="FORK_MODEL_MISMATCH"):
        hub.run(original_lock, parent=corrupt_id, continuation="resume")
    assert len(hub.store.list("run_request")) == requests
    resumed = hub.run(original_lock, parent=partial["checkpoint"], continuation="resume")
    assert resumed["state"] == "succeeded"
    assert hub.store.get(original_lock)["payload"]["base_model"] == original_model
