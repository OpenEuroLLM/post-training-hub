"""Swap consumer frameworks without changing the controller or execution sites."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

from prelude_hub.adapters import command_descriptor, describe_adapters
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.evaluation import CommandEvaluationAdapter, ShimEvaluationAdapter
from prelude_hub.registration import SCHEMAS, registered_payload
from prelude_hub.service import Hub, initialize
from prelude_hub.training import CommandTrainer, ShimTrainer


@pytest.fixture
def campaign(tmp_path):
    info = initialize(tmp_path / "campaign")
    return Hub(info["workspace"]), load_config(info["experiment"])


def alternative_adapters():
    trainer = CommandTrainer((sys.executable, "-c", "from prelude_hub.worker import main; raise SystemExit(main())", "train"),
                             simulation=True, adapter_id="alternate-training-bridge@1")
    evaluator = CommandEvaluationAdapter((sys.executable, "-c", "from prelude_hub.evaluation import worker_main as evaluate; raise SystemExit(evaluate())"),
                                        simulation=True, adapter_id="alternate-evaluation-bridge@1")
    return trainer, evaluator


def test_alternate_framework_bridges_share_controller_and_execution_contracts(campaign, monkeypatch):
    original, spec = campaign
    trainer, evaluator = alternative_adapters()
    hub = Hub(original.workspace, trainer=trainer, evaluator=evaluator)
    def never_fallback(*args, **kwargs):
        raise AssertionError("Controller silently constructed its default shim")
    monkeypatch.setattr(ShimTrainer, "run", never_fallback)
    monkeypatch.setattr(ShimEvaluationAdapter, "run", never_fallback)
    frozen = hub.freeze(spec)
    runs = [hub.run(frozen["locks"][name], scheduler=site) for name, site in [("baseline", "local"), ("treatment", "slurm-shim")]]
    assert all(run["state"] == "succeeded" for run in runs)
    assert hub.compare(*(run["evaluation"] for run in runs))["eligible"]
    lock = hub.store.get(frozen["locks"]["baseline"])["payload"]
    assert lock["adapters"]["training"]["implementation"] == "alternate-training-bridge@1"
    assert lock["adapters"]["evaluation"]["implementation"] == "alternate-evaluation-bridge@1"
    assert str(Path(sys.executable).parent) not in str(lock["adapters"])
    with pytest.raises(HubError, match="ADAPTER_DRIFT"):
        original.run(frozen["locks"]["baseline"])


def test_script_identity_is_content_based_and_changes_block_launch(campaign, tmp_path):
    original, spec = campaign
    wrapper = tmp_path / "training.py"
    wrapper.write_text("from prelude_hub.worker import main\nraise SystemExit(main())\n")
    clone = tmp_path / "different-location.py"
    clone.write_bytes(wrapper.read_bytes())
    first = CommandTrainer((sys.executable, str(wrapper), "train"), simulation=True)
    second = CommandTrainer((sys.executable, str(clone), "train"), simulation=True)
    assert first.descriptor() == second.descriptor()
    hub = Hub(original.workspace, trainer=first)
    lock = hub.freeze(spec)["locks"]["baseline"]
    wrapper.write_text(wrapper.read_text() + "# a changed adapter implementation\n")
    with pytest.raises(HubError, match="ADAPTER_DRIFT"):
        hub.run(lock)
    assert hub.store.list("run_request") == []


@pytest.mark.parametrize("role,argv,simulation,identity", [
    ("unknown", ("python",), True, "x@1"), ("training", (), True, "x@1"),
    ("training", (None,), True, "x@1"), ("training", ("python",), "yes", "x@1"),
    ("training", ("python",), True, ""),
])
def test_invalid_command_descriptor_is_actionable(role, argv, simulation, identity):
    with pytest.raises(HubError, match="ADAPTER_DESCRIPTOR"):
        command_descriptor(role, argv, simulation, identity)


def test_descriptors_require_valid_contracts_and_preserve_real_execution_flags():
    with pytest.raises(HubError, match="ADAPTER_DESCRIPTOR"):
        describe_adapters(object(), ShimEvaluationAdapter())
    class Wrong:
        def descriptor(self):
            return {"contract": "unsupported"}
    with pytest.raises(HubError, match="ADAPTER_DESCRIPTOR"):
        describe_adapters(Wrong(), ShimEvaluationAdapter())
    real = describe_adapters(CommandTrainer(("unused",), simulation=False), ShimEvaluationAdapter())
    assert real["training"]["simulation"] is False
    assert real["evaluation"]["simulation"] is True
    descriptor = describe_adapters(ShimTrainer(), ShimEvaluationAdapter())
    assert descriptor["training"]["contract"] == "prelude.training@1"
    assert descriptor["evaluation"]["contract"] == "prelude.evaluation@1"


def test_register_new_generation_recipe_and_short_suite_then_run(campaign):
    hub, original = campaign
    specs = deepcopy(SCHEMAS)
    specs["model"]["home"] = "prelude/v2.1"
    specs["model"].pop("checkpoint_fixture")
    specs["suite"]["overrides"] = {"seed": 17, "serving_replicas": 2}
    ids = {kind: hub.register(kind, spec) for kind, spec in specs.items()}
    assert ids == {kind: hub.register(kind, spec) for kind, spec in specs.items()}
    for kind, artifact in ids.items():
        payload = hub.store.get(artifact)["payload"]
        assert payload["authored_config"] == specs[kind]
        assert payload["simulation"]
    assert hub.store.get(ids["model"])["payload"]["checkpoint_fixture"] == "reference-cpu-weights@1"
    protocol = hub.store.get(ids["suite"])["payload"]["protocol"]
    assert protocol["seed"] == 17 and protocol["serving_replicas"] == 2
    spec = deepcopy(original)
    spec["experiment_id"] = "prelude-second-generation"
    spec["baseline"].update(base_model=ids["model"], train_recipe=ids["recipe"], eval_suite=ids["suite"])
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        canonical = hub.store.get(spec[arm]["data_build"])["payload"]["population"]
        spec[arm]["data_build"] = hub.select(canonical, judge, suite=ids["suite"])
    frozen = hub.freeze(spec)
    lock = hub.store.get(frozen["locks"]["baseline"])["payload"]
    assert lock["model_home"] == "prelude/v2.1"
    assert lock["base_model"] != original["baseline"]["base_model"]
    assert hub.run(frozen["locks"]["baseline"])["state"] == "succeeded"
    assert original["baseline"]["base_model"] in [item["id"] for item in hub.store.list("model")]


@pytest.mark.parametrize("kind,updates,code", [
    ("model", {"schema_version": True}, "SCHEMA_VERSION"),
    ("model", {"name": ""}, "REGISTER_VALUE"),
    ("model", {"home": "models/prelude/v2"}, "MODEL_HOME"),
    ("model", {"home": "../escape"}, "MODEL_HOME"),
    ("model", {"tokenizer": ""}, "REGISTER_VALUE"),
    ("recipe", {"allow_repetition": "yes"}, "REGISTER_VALUE"),
    ("recipe", {"learning_rate": 0.1}, "INVALID_FIELDS"),
    ("suite", {"preset": "unqualified-real-suite"}, "SUITE_PRESET"),
    ("suite", {"overrides": []}, "REGISTER_VALUE"),
    ("suite", {"overrides": {"ignored_option": 1}}, "eval_fields"),
])
def test_registration_rejects_ignored_settings_and_invalid_identity(kind, updates, code):
    with pytest.raises(HubError, match=code):
        registered_payload(kind, deepcopy(SCHEMAS[kind]) | updates)


def test_registration_requires_supported_kinds_and_does_not_mutate_specs():
    with pytest.raises(HubError, match="REGISTER_KIND"):
        registered_payload("unknown", {})
    spec = deepcopy(SCHEMAS["suite"])
    spec.pop("overrides")
    before = deepcopy(spec)
    assert registered_payload("suite", spec)["protocol"]["suite"] == "reference-eu-screen-v1"
    assert spec == before
