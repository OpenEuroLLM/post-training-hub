"""Hub handoffs with explicitly fabricated native execution, never GPU qualification."""
from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.execution import Site
from prelude_hub.gpu_adapters import GpuEvaluator, GpuTrainer, retained_checkpoint
from prelude_hub.gpu_training import file_entry, runtime_identity, train
from prelude_hub.identity import digest
from prelude_hub.preparation_adapters import PreludePreparer, ReferenceGpuPreparer
from prelude_hub.preparation import build_tokenizer
from prelude_hub.service import Hub, initialize
from prelude_hub.training import _request
from prelude_hub.wp3 import Wp3PackerAdapter
from test_gpu_training import fake_runner, runtime
from test_gpu_adapters import captured_bundle, gpu_protocol
from test_consumer import tokenizer as tokenizer
from test_preparation_adapters import binding as binding
from test_wp3 import producer


def fake_execution(site, inputs):
    return {"state": "completed", "exit_code": 0, "simulation": False,
            "site_id": site.identity(), "input_ids": inputs, "missing_outputs": [],
            "fixture_notice": "Fabricated CPU port test, not GPU or model-quality evidence"}


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    info = initialize(tmp_path / "campaign")
    config = runtime()
    config["model"]["vocab_size"] = 4096
    tokenizer = tmp_path / "tokenizer"
    actual_tokenizer = build_tokenizer()
    actual_tokenizer.save_pretrained(tokenizer)
    files = {file.name: file_entry(file) for file in tokenizer.iterdir() if file.is_file()}
    hub = Hub(info["workspace"], trainer=GpuTrainer(("explicit-fake-native-training",), config),
              evaluator=GpuEvaluator(("explicit-fake-native-evaluation",), tokenizer=tokenizer, files=files),
              preparer=ReferenceGpuPreparer())
    spec = load_config(info["experiment"])
    original_model = hub.store.get(spec["baseline"]["base_model"])["payload"]
    protocol = gpu_protocol(actual_tokenizer, template=digest(actual_tokenizer.chat_template))
    spec["baseline"]["base_model"] = hub.store.put("model", {**original_model, "gpu_runtime": runtime_identity(config),
        "tokenizer": protocol["tokenizer"], "template": protocol["template"]})
    suite = hub.store.get(spec["baseline"]["eval_suite"])["payload"]
    spec["baseline"]["eval_suite"] = hub.store.put("suite", {**suite, "protocol": protocol})
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        spec[arm]["data_build"] = hub.select(info["canonical"], judge, suite=spec["baseline"]["eval_suite"])
    calls = {"training": [], "evaluation": []}

    def native_training(command, lock, prepared, directory, **options):
        runtime_path = command.argv[command.argv.index("--runtime") + 1]
        observed_runtime = json.loads(Path(runtime_path).read_text())
        stop = int(command.argv[command.argv.index("--stop-after-steps") + 1]) if "--stop-after-steps" in command.argv else None
        parent_dir = Path(command.argv[command.argv.index("--parent-directory") + 1]) if "--parent-directory" in command.argv else None
        attempt = Path(directory) / ("explicit-cpu-fixture-" + uuid4().hex)
        request = _request(lock, prepared, uuid4().hex, options["granularity"], options["parent"],
                           options["continuation"], options["fault"], False)
        result = train(request, observed_runtime, attempt, runner=fake_runner,
                       parent_directory=parent_dir, stop_after_steps=stop)
        site = options["backend"].site if "backend" in options else options["site"]
        result.update(attempt_directory=str(attempt), execution=fake_execution(site, [request["lock_id"], request["preparation_id"]]))
        calls["training"].append({"parent_directory": parent_dir, "result": result, "options": options})
        return result

    def native_evaluation(command, lock, checkpoint, directory, **options):
        checkpoint_dir = Path(command.argv[command.argv.index("--checkpoint-directory") + 1])
        assert checkpoint_dir.is_dir()
        site = options["backend"].site if "backend" in options else options["site"]
        calls["evaluation"].append(checkpoint_dir)
        return captured_bundle(checkpoint, checkpoint_dir, directory, actual_tokenizer, lock,
                               fake_execution(site, [lock["lock_id"], checkpoint["checkpoint_id"]]))

    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandTrainer.run", native_training)
    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandEvaluationAdapter.run", native_evaluation)
    return hub, spec, calls, info


def test_native_handoff_retains_checkpoint_and_resumes_exact_parent(campaign):
    hub, spec, calls, _ = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    partial = hub.run(lock, stop_after_steps=1)
    assert partial["state"] == "incomplete" and not calls["evaluation"]
    retained = retained_checkpoint(hub.store, partial["checkpoint"])
    assert (retained / "optimizer.pt").is_file()
    result = hub.run(lock, parent=partial["checkpoint"], continuation="resume")
    assert result["state"] == "succeeded"
    assert calls["training"][-1]["parent_directory"] == retained
    assert calls["evaluation"] == [retained_checkpoint(hub.store, result["checkpoint"])]
    checkpoint = hub.store.get(result["checkpoint"])["payload"]
    assert checkpoint["total_consumption"]["committed_steps"] == spec["baseline"]["steps"]
    assert checkpoint["checkpoint"]["simulation"] is False
    assert checkpoint["simulation"] is True
    assert hub.store.get(result["evaluation"])["payload"]["simulation"] is True
    assert hub.store.verify(result["run"])


def test_runtime_identity_is_frozen_and_revalidated(campaign):
    hub, spec, _, _ = campaign
    old = deepcopy(hub.trainer.identity)
    hub.trainer.identity["dtype"] = "bfloat16"
    with pytest.raises(HubError, match="GPU_RUNTIME_BINDING"):
        hub.freeze(spec)
    hub.trainer.identity = old
    lock_id = hub.freeze(spec)["locks"]["baseline"]
    lock = deepcopy(hub.store.get(lock_id)["payload"])
    lock["gpu_runtime"] = "different"
    with pytest.raises(HubError, match="GPU_RUNTIME_BINDING"):
        hub.run(hub.store.put("lock", lock))
    assert not hub.store.list("run_request")


def test_real_execution_does_not_erase_diagnostic_ancestry_from_comparison(campaign):
    hub, spec, _, _ = campaign
    frozen = hub.freeze(spec)["locks"]
    runs = [hub.run(frozen[arm]) for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))
    payload = hub.store.get(comparison["comparison"])["payload"]
    assert payload["simulation"] is True
    assert payload["execution_simulation"] is False
    assert all(item["scientific_evidence"] is False for item in payload["qualification"])


@pytest.mark.parametrize("failure", ["missing_attempt", "corrupt_native", "wrong_execution"])
def test_native_failure_is_retained_before_accepting_checkpoint(campaign, monkeypatch, failure):
    hub, spec, _, _ = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    original = hub.trainer.run
    def damaged(*args, **kwargs):
        result = original(*args, **kwargs)
        if failure == "missing_attempt":
            return None
        if failure == "corrupt_native":
            native = Path(result["attempt_directory"]) / result["checkpoint"]["runtime"]["checkpoint_directory"]
            (native / "model.safetensors").write_bytes(b"modified after worker handoff")
        else:
            result["execution"]["simulation"] = True
        return result
    monkeypatch.setattr(hub.trainer, "run", damaged)
    with pytest.raises(HubError):
        hub.run(lock)
    runs = hub.store.list("run")
    assert len(runs) == 1 and hub.store.get(runs[0]["id"])["payload"]["state"] == "failed"
    assert not hub.store.list("checkpoint")


def test_partial_flag_and_allocation_binding_remain_explicit(campaign, monkeypatch):
    hub, spec, calls, info = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    site = Site("explicit-fake-slurm", hub.state / "slurm-work", hub.state, "slurm")
    with pytest.raises(HubError, match="SLURM_ALLOCATION"):
        hub.run(lock, site=site)
    hub.allocation_id = "fixture-allocation"
    with pytest.raises(HubError, match="SLURM_ALLOCATION"):
        hub.run(lock)
    constructed = []
    class FakeOwnedAllocation:
        def __init__(self, site, allocation):
            self.site = site
            constructed.append(allocation)
    monkeypatch.setattr("prelude_hub.execution.SlurmAllocationBackend", FakeOwnedAllocation)
    assert hub.run(lock, site=site)["state"] == "succeeded"
    assert constructed == ["fixture-allocation"]
    assert "backend" in calls["training"][-1]["options"]
    plain = Hub(info["workspace"])
    plain_lock = plain.freeze(load_config(info["experiment"]))["locks"]["baseline"]
    with pytest.raises(HubError, match="GPU_STOP_LIMIT"):
        plain.run(plain_lock, stop_after_steps=1)


def test_wp3_selection_port_retains_build_identity_without_changing_default(tmp_path, monkeypatch):
    info = initialize(tmp_path / "campaign")
    baseline = Hub(info["workspace"])
    suite = load_config(info["experiment"])["baseline"]["eval_suite"]
    ordinary = baseline.select(info["canonical"], "judge-a", suite=suite)
    producer(monkeypatch)
    packager = Wp3PackerAdapter(("explicit-fake-packer",), runtime_identity="fixture-runtime@1", simulation=True)
    packaged_hub = Hub(info["workspace"], packager=packager)
    selected = packaged_hub.select(info["canonical"], "judge-a", suite=suite)
    repeated = packaged_hub.select(info["canonical"], "judge-a", suite=suite)
    assert selected == repeated
    payload = packaged_hub.store.get(selected)["payload"]
    assert payload["records"] == baseline.store.get(ordinary)["payload"]["records"]
    assert payload["preparation"] == baseline.store.get(ordinary)["payload"]["preparation"]
    assert payload["packaging"] in payload["inputs"]
    assert payload["packaging_adapter"] == packager.descriptor()
    assert len(packaged_hub.store.list("wp3_attempt")) == 2
    assert "packaging" not in baseline.store.get(ordinary)["payload"]


def prepare_members(hub, tmp_path, count=2):
    selections = []
    for index in range(count):
        path = tmp_path / f"independent-source-{index}.jsonl"
        path.write_text(json.dumps({"id": str(index), "messages": [
            {"role": "user", "content": f"A first invented question {index}."},
            {"role": "assistant", "content": f"A first invented answer {index}."},
            {"role": "user", "content": f"A second invented question {index}."},
            {"role": "assistant", "content": f"A second invented answer {index}."}]}) + "\n")
        canonical = hub.build(path, "openai")["canonical"]
        selections.append(hub.select(canonical, "judge-a", threshold=1))
    return selections


@pytest.mark.parametrize("kind", ["legacy", "reference", "prelude"])
def test_preparation_port_retains_binding_and_exact_weighted_examples_through_nested_mixes(tmp_path, binding, kind):
    info = initialize(tmp_path / "campaign")
    preparer = {"legacy": None, "reference": ReferenceGpuPreparer(), "prelude": PreludePreparer(*binding)}[kind]
    hub = Hub(info["workspace"], preparer=preparer)
    selections = prepare_members(hub, tmp_path, 3)
    builds = [hub.store.get(ref)["payload"] for ref in selections]
    descriptor = preparer.descriptor() if preparer else None
    for build in builds:
        assert build.get("preparation_adapter") == descriptor
        assert bool(build["preparation"]["examples"])
    members = [{"selection": selections[0], "weight": 2}, {"selection": selections[1], "weight": 1}]
    mixed = hub.mix(members)
    assert hub.mix(members) == mixed
    payload = hub.store.get(mixed)["payload"]
    assert payload.get("preparation_adapter") == descriptor
    assert payload["preparation"]["receipt"]["tokenizer_digest"] == builds[0]["preparation"]["receipt"]["tokenizer_digest"]
    expected = [row for index in range(len(builds[0]["preparation"]["examples"]))
                for build, weight in zip(builds, [2, 1])
                for row in build["preparation"]["examples"][index:index + 1] for _ in range(weight)]
    examples = payload["preparation"]["examples"]
    for actual, source in zip(examples, expected, strict=True):
        assert actual["input_ids"] == source["input_ids"]
        assert actual["labels"] == source["labels"]
        assert actual["unweighted_variant_id"] == source["variant_id"]
    receipt = payload["preparation"]["receipt"]
    assert receipt["examples_digest"] == digest(examples)
    assert receipt["input_tokens"] == sum(row["input_tokens"] for row in expected)
    assert receipt["supervised_tokens"] == sum(row["supervised_tokens"] for row in expected)
    nested = hub.mix([{"selection": mixed, "weight": 2}, {"selection": selections[2], "weight": 1}])
    outer = hub.store.get(nested)["payload"]
    assert outer.get("preparation_adapter") == descriptor
    assert len(outer["preparation"]["examples"]) == len(examples) * 2 + len(builds[2]["preparation"]["examples"])
    assert hub.store.verify(nested)


@pytest.fixture
def prepared_mix(tmp_path):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"], preparer=ReferenceGpuPreparer())
    selections = prepare_members(hub, tmp_path)
    return hub, selections


@pytest.mark.parametrize("change", ["different_member", "missing_member", "different_current", "no_current"])
def test_mix_rejects_preparation_adapter_mismatch_before_publication(prepared_mix, monkeypatch, change):
    hub, selections = prepared_mix
    if change in {"different_member", "missing_member"}:
        payload = hub.store.get(selections[1])["payload"]
        if change == "missing_member":
            del payload["preparation_adapter"]
        else:
            payload["preparation_adapter"]["configuration"]["tokenizer_digest"] = "different-tokenizer"
        selections[1] = hub.store.put("selection", payload)
    elif change == "different_current":
        descriptor = hub.preparer.descriptor()
        descriptor["configuration"]["tokenizer_digest"] = "different-current-tokenizer"
        monkeypatch.setattr(hub.preparer, "descriptor", lambda: descriptor)
    else:
        hub.preparer = None
    before = {item["id"] for item in hub.store.list()}
    with pytest.raises(HubError, match="MIX_PREPARATION"):
        hub.mix([{"selection": ref, "weight": 1} for ref in selections])
    assert {item["id"] for item in hub.store.list()} == before


@pytest.mark.parametrize("field", ["tokenizer", "template", "tokenizer_digest", "template_digest"])
@pytest.mark.parametrize("all_members", [False, True])
def test_mix_rejects_changed_receipt_bindings_even_when_members_agree(prepared_mix, field, all_members):
    hub, selections = prepared_mix
    for index in range(2 if all_members else 1):
        payload = hub.store.get(selections[index])["payload"]
        payload["preparation"]["receipt"][field] = "unbound-modified-value"
        selections[index] = hub.store.put("selection", payload)
    before = {item["id"] for item in hub.store.list()}
    with pytest.raises(HubError, match="MIX_PREPARATION"):
        hub.mix([{"selection": ref, "weight": 1} for ref in selections])
    assert {item["id"] for item in hub.store.list()} == before


def test_mix_cannot_relabel_legacy_examples_using_an_injected_preparer(tmp_path):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    selections = prepare_members(hub, tmp_path)
    hub.preparer = ReferenceGpuPreparer()
    with pytest.raises(HubError, match="MIX_PREPARATION"):
        hub.mix([{"selection": ref, "weight": 1} for ref in selections])
