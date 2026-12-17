"""Dependency stubs exercise native boundary controls, never GPU numerics.

The stub emits no real weights. Actual forward/backward, resume and GPU scoring
are qualified separately on the owned GPU allocation.
"""
from contextlib import nullcontext
from copy import deepcopy
from inspect import signature
import json
from pathlib import Path
import runpy
import struct
import sys
from types import SimpleNamespace

import pytest
from transformers import TrainingArguments

from prelude_hub import gpu_evaluation, gpu_worker
from prelude_hub.errors import HubError
from prelude_hub.gpu_training import STATE_FILES, file_entry, runtime_identity, train
from prelude_hub.identity import canonical_json, digest
from test_gpu_training import fake_runner, request, runtime


class Tensor:
    def __init__(self, value):
        self.value = value
        self.dtype = "float32"
        self.shape = [len(value)] if isinstance(value, list) else []
        self.requires_grad = True

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return self

    def item(self):
        return self.value

    def tolist(self):
        return self.value

    def reshape(self, *shape):
        return self

    def numpy(self):
        return SimpleNamespace(tobytes=lambda: struct.pack("f", self.value[0]))

    def __getitem__(self, index):
        if isinstance(index, tuple):
            return Tensor(self.value[index[0]][index[1]])
        return Tensor(self.value[index])


@pytest.fixture
def native(monkeypatch):
    observations = SimpleNamespace(available=True, devices=1, world_size=1, n_gpu=1, fault=None,
        finite=True, requires_grad=True, resume=None, loaded=[], generated=None, hip="stub-rocm",
        vocabulary=32, input_embeddings=32, output_embeddings=32, context_limit=8192)

    class Config:
        def __init__(self, **kwargs):
            self.options = kwargs
            self.vocab_size = kwargs.get("vocab_size", observations.vocabulary)
            self.max_position_embeddings = kwargs.get("n_positions", observations.context_limit)

        def to_json_string(self, **kwargs):
            return json.dumps({"id2label": {0: "label"}, **self.options})

    class Model:
        def __init__(self, config=None):
            self.config = config or Config()
            self.weight = Tensor([1.0])

        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

        def named_parameters(self):
            return [("explicit-stub-weight", self.weight)]

        def get_input_embeddings(self):
            return SimpleNamespace(num_embeddings=observations.input_embeddings)

        def get_output_embeddings(self):
            return SimpleNamespace(weight=SimpleNamespace(shape=(observations.output_embeddings, 8)))

        def __call__(self, **inputs):
            loss = Tensor(2.0 if observations.finite else float("nan"))
            loss.requires_grad = observations.requires_grad
            return SimpleNamespace(loss=loss)

        def generate(self, *, use_model_defaults=None, **kwargs):
            observations.generated = {**kwargs, "use_model_defaults": use_model_defaults}
            return Tensor([kwargs["input_ids"].value[0] + [3, 2]])

    def from_pretrained(path, **kwargs):
        observations.loaded.append((path, kwargs))
        return Model()

    class Args(SimpleNamespace):
        def __init__(self, **kwargs):
            # Bind every worker argument to the installed upstream signature,
            # including under the locked 5.2 controller. Unknown kwargs fail.
            bound = signature(TrainingArguments).bind(**kwargs)
            bound.apply_defaults()
            assert bound.arguments.get("save_safetensors", True) is True
            super().__init__(**kwargs, world_size=observations.world_size, n_gpu=observations.n_gpu)

        def to_dict(self):
            return vars(self)

    class Trainer:
        def __init__(self, model, args, train_dataset, data_collator, callbacks):
            self.model, self.args, self.train_dataset = model, args, train_dataset
            self.data_collator, self.callbacks = data_collator, callbacks
            self.state = SimpleNamespace(global_step=0)

        def compute_loss(self, model, inputs, **kwargs):
            assert kwargs == {"return_outputs": False}
            return model(**inputs).loss

        def train(self, *, resume_from_checkpoint):
            observations.resume = resume_from_checkpoint
            if resume_from_checkpoint:
                self.state.global_step = json.loads((Path(resume_from_checkpoint) / "trainer_state.json").read_text())["global_step"]
            optimizer = SimpleNamespace(param_groups=[{"lr": self.args.learning_rate}])
            control = SimpleNamespace(should_save=False, should_training_stop=False)
            # These independent assertions guard the scientific framework call.
            assert self.args.optim == "adamw_torch" and self.args.lr_scheduler_type == "constant"
            assert not self.args.push_to_hub and not self.args.fp16 and not self.args.tf32
            assert list(self._get_train_sampler()) == list(range(len(self.train_dataset)))
            assert list(self._get_train_sampler(self.train_dataset)) == list(range(len(self.train_dataset)))
            if observations.fault == "callback":
                self.callbacks[0].on_step_end(self.args, self.state, control, optimizer=optimizer)
            for row in self.train_dataset[self.state.global_step:]:
                batch = [row, row] if observations.fault == "batch" else [row]
                inputs = self.data_collator(batch)
                if observations.fault == "changed_inputs":
                    inputs["input_ids"].value[0][0] = 31
                self.compute_loss(self.model, inputs, num_items_in_batch=Tensor(900))
                if observations.fault == "extra_forward":
                    self.compute_loss(self.model, inputs)
                self.state.global_step += 1
                self.callbacks[0].on_step_end(self.args, self.state, control, optimizer=optimizer)
                self.model.weight.value[0] += 1
                if control.should_training_stop:
                    break
            checkpoint = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            checkpoint.mkdir()
            for name in STATE_FILES | {"model.safetensors"}:
                (checkpoint / name).write_bytes(b"Dependency stub: no real model state or GPU evidence.")
            (checkpoint / "trainer_state.json").write_bytes(canonical_json({"global_step": self.state.global_step}))

    torch = SimpleNamespace(float32="float32", bfloat16="bfloat16", long="long",
        version=SimpleNamespace(hip=observations.hip, cuda=None),
        cuda=SimpleNamespace(is_available=lambda: observations.available, device_count=lambda: observations.devices,
            synchronize=lambda: None, get_device_name=lambda index: "DEPENDENCY STUB, NOT A GPU"),
        utils=SimpleNamespace(data=SimpleNamespace(SequentialSampler=lambda values: range(len(values)))),
        tensor=lambda value, **kwargs: Tensor(deepcopy(value)), isfinite=lambda loss: Tensor(observations.finite),
        no_grad=nullcontext, ones_like=lambda value: Tensor([[1] * len(value.value[0])]))
    transformers = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=from_pretrained),
        AutoConfig=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Config()),
        GPT2Config=Config, GPT2LMHeadModel=Model, Trainer=Trainer, TrainerCallback=object,
        TrainingArguments=Args, set_seed=lambda seed: None, GenerationConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(gpu_worker, "version", lambda name: "dependency-stub")
    return observations, torch


def test_native_observers_preserve_exact_inputs_and_state_control(native, tmp_path):
    first = train(request(), runtime(), tmp_path / "first", runner=gpu_worker.run_transformers, stop_after_steps=1)
    parent = first["checkpoint"]
    parent_dir = tmp_path / "first" / parent["runtime"]["checkpoint_directory"]
    resumed = train(request(parent=parent, continuation="resume"), runtime(), tmp_path / "resume",
                    runner=gpu_worker.run_transformers, parent_directory=parent_dir)
    assert native[0].resume == str(parent_dir)
    assert resumed["checkpoint"]["full_state"]["optimizer"]["steps"] == 3
    assert resumed["consumption"]["committed_occurrences"][0]["record_id"] == "b"
    assert resumed["telemetry"]["series"][0]["loss_denominator"] == 1
    fork = train(request(parent=parent, continuation="fork", steps=1), runtime(), tmp_path / "fork",
                 runner=gpu_worker.run_transformers, parent_directory=parent_dir)
    assert native[0].resume is None and fork["consumption"]["committed_steps"] == 1
    assert native[0].loaded[0][1]["local_files_only"] is True
    assert native[0].loaded[0][1]["trust_remote_code"] is False


@pytest.mark.parametrize("attribute,value,code", [("available", False, "GPU_DEVICE"), ("devices", 2, "GPU_DEVICE"),
    ("world_size", 2, "GPU_DISTRIBUTED"), ("n_gpu", 2, "GPU_DISTRIBUTED"),
    ("finite", False, "GPU_LOSS"), ("requires_grad", False, "GPU_LOSS"),
    ("fault", "batch", "GPU_BATCH"), ("fault", "changed_inputs", "GPU_MODEL_INPUT"),
    ("fault", "extra_forward", "GPU_MODEL_INPUT"), ("fault", "callback", "GPU_OPTIMIZER_STEP")])
def test_native_runtime_rejects_unsupported_or_unobserved_training(native, tmp_path, attribute, value, code):
    setattr(native[0], attribute, value)
    with pytest.raises(HubError, match=code):
        train(request(), runtime(), tmp_path, runner=gpu_worker.run_transformers)


def test_changed_package_versions_cannot_resume(native, tmp_path):
    first = train(request(), runtime(), tmp_path / "first", runner=fake_runner, stop_after_steps=1)
    parent = first["checkpoint"]
    with pytest.raises(HubError, match="GPU_RESUME_RUNTIME"):
        train(request(parent=parent, continuation="resume"), runtime(), tmp_path / "resume", runner=gpu_worker.run_transformers,
              parent_directory=tmp_path / "first" / parent["runtime"]["checkpoint_directory"])


def test_pretrained_loading_verifies_pinned_files_and_cuda_metadata(native, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("config.json", "model.safetensors"):
        (source / name).write_bytes(b"Explicitly pinned dependency stub bytes.")
    config = {"schema_version": 1, "dtype": "bfloat16", "model": {"kind": "local_pretrained", "path": str(source),
        "revision": "a" * 40, "files": {name: file_entry(source / name) for name in ("config.json", "model.safetensors")}}}
    req = request(gpu_runtime=digest(runtime_identity(config)))
    native[1].version.hip, native[1].version.cuda = None, "stub-cuda"
    result = train(req, config, tmp_path / "run", runner=gpu_worker.run_transformers)
    assert result["checkpoint"]["runtime"]["synthetic_model"] is False
    assert result["checkpoint"]["runtime"]["device"]["runtime"] == "cuda"
    assert native[0].loaded[0][0] == str(source)


def checkpoint_fixture(tmp_path):
    req = request()
    result = train(req, runtime(), tmp_path, runner=fake_runner)
    checkpoint = result["checkpoint"]
    return checkpoint, tmp_path / checkpoint["runtime"]["checkpoint_directory"], req["prepared"]


def test_teacher_forced_score_uses_supplied_labels_and_preserves_denominator(native, tmp_path):
    checkpoint, directory, prepared = checkpoint_fixture(tmp_path)
    result = gpu_worker.score_checkpoint(checkpoint, directory, prepared)
    assert result["loss_denominator"] == 3 and result["loss_numerator"] == 6
    assert result["synthetic_model"] is True
    assert result["qualification_scope"] == "workflow" and result["scientific_evidence"] is False
    prepared["examples"][0]["labels"][0] = 1
    prepared["receipt"]["examples_digest"] = digest(prepared["examples"])
    with pytest.raises(HubError, match="GPU_CAUSAL_MASK"):
        gpu_worker.score_checkpoint(checkpoint, directory, prepared)


def test_scoring_requires_gpu_and_finite_observations(native, tmp_path):
    checkpoint, directory, prepared = checkpoint_fixture(tmp_path)
    native[0].available = False
    with pytest.raises(HubError, match="GPU_DEVICE"):
        gpu_worker.score_checkpoint(checkpoint, directory, prepared)
    native[0].available = True
    native[0].devices = 2
    with pytest.raises(HubError, match="GPU_DEVICE"):
        gpu_worker.score_checkpoint(checkpoint, directory, prepared)
    native[0].devices = 1
    native[0].finite = False
    with pytest.raises(HubError, match="INVALID_JSON"):
        gpu_worker.score_checkpoint(checkpoint, directory, prepared)


def test_generation_uses_fresh_greedy_configuration_and_generated_suffix(native, tmp_path):
    checkpoint, directory, _ = checkpoint_fixture(tmp_path)
    generator = gpu_evaluation.CheckpointGenerator(checkpoint, directory)
    assert generator([1, 4], max_new_tokens=2, eos_token_id=2, pad_token_id=0) == [3, 2]
    config = native[0].generated["generation_config"]
    assert vars(config) == {"max_new_tokens": 2, "do_sample": False, "num_beams": 1,
                            "eos_token_id": 2, "pad_token_id": 0, "use_cache": True}
    assert native[0].generated["attention_mask"].tolist() == [[1, 1]]
    assert native[0].generated["use_model_defaults"] is False
    native[0].available = False
    with pytest.raises(HubError, match="GPU_DEVICE"):
        gpu_evaluation.CheckpointGenerator(checkpoint, directory)
    native[0].available = True
    native[0].devices = 0
    with pytest.raises(HubError, match="GPU_DEVICE"):
        gpu_evaluation.CheckpointGenerator(checkpoint, directory)


def test_worker_module_entry_points_preserve_invalid_runtime_failures(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    req = tmp_path / "request.json"
    req.write_bytes(canonical_json(request()))
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["gpu_worker", "--runtime", str(bad), "--request", str(req), "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        runpy.run_module("prelude_hub.gpu_worker", run_name="__main__")
    assert error.value.code == 2
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    monkeypatch.setattr(sys, "argv", ["gpu_evaluation", "--request", str(req), "--output", str(output),
        "--checkpoint", str(bad), "--checkpoint-directory", str(tokenizer), "--tokenizer", str(tokenizer),
        "--tokenizer-manifest", str(bad)])
    with pytest.raises(SystemExit) as error:
        runpy.run_module("prelude_hub.gpu_evaluation", run_name="__main__")
    assert error.value.code == 2


def test_exact_software_pins_checked_before_model_loading(native, tmp_path):
    packages = {name: "dependency-stub" for name in ("torch", "transformers", "accelerate")}
    config = {**runtime(), "packages": packages}
    req = request(gpu_runtime=digest(runtime_identity(config)))
    result = train(req, config, tmp_path / "matching", runner=gpu_worker.run_transformers)
    assert result["checkpoint"]["runtime"]["versions"] == packages
    config["packages"] = {**packages, "transformers": "different"}
    req = request(gpu_runtime=digest(runtime_identity(config)))
    with pytest.raises(HubError, match="GPU_PACKAGES"):
        train(req, config, tmp_path / "mismatched", runner=gpu_worker.run_transformers)
    assert native[0].loaded == []


@pytest.mark.parametrize("config,length,code", [
    (SimpleNamespace(vocab_size=None), 8, "GPU_MODEL_CAPACITY"),
    (SimpleNamespace(vocab_size=True), 8, "GPU_MODEL_CAPACITY"),
    (SimpleNamespace(vocab_size=3), 8, "GPU_VOCABULARY"),
    (SimpleNamespace(vocab_size=32, max_position_embeddings=4, rope_scaling={"factor": 8}), 8, "GPU_CONTEXT"),
    (SimpleNamespace(vocab_size=32, n_positions=4), 8, "GPU_CONTEXT"),
    (SimpleNamespace(vocab_size=32, max_position_embeddings=64), 2, "GPU_CONTEXT"),
])
def test_model_config_capacity_refuses_invalid_tokens_and_inferred_rope_extension(config, length, code):
    with pytest.raises(HubError, match=code):
        gpu_worker.config_preflight(config, [{"input_ids": [1, 2, 3]}], length)


def test_model_capacity_records_unknown_and_conservative_context():
    config = SimpleNamespace(vocab_size=32)
    result = gpu_worker.config_preflight(config, [{"input_ids": [1, 2, 3]}], 8)
    assert result["context_basis"] == "not_declared" and result["declared_context_limit"] is None
    config.max_position_embeddings, config.n_positions = 128, 64
    result = gpu_worker.config_preflight(config, [{"input_ids": [1, 2, 3]}], 64)
    assert result["declared_context_limit"] == 64


@pytest.mark.parametrize("inputs,outputs", [(3, (32, 8)), (32, (3, 8)), (None, (32, 8)), (32, ())])
def test_actual_embedding_capacity_is_independent_of_declared_vocabulary(inputs, outputs):
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=32),
        get_input_embeddings=lambda: SimpleNamespace(num_embeddings=inputs),
        get_output_embeddings=lambda: SimpleNamespace(weight=SimpleNamespace(shape=outputs)))
    with pytest.raises(HubError, match="GPU_MODEL_CAPACITY"):
        gpu_worker.model_preflight(model, [{"input_ids": [1, 2, 3]}], 8)


def test_pretrained_bad_configuration_fails_before_weights_are_loaded(native, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("config.json", "model.safetensors"):
        (source / name).write_bytes(b"Explicit preflight fixture")
    config = {"schema_version": 1, "dtype": "float32", "model": {"kind": "local_pretrained", "path": str(source),
        "revision": "a" * 40, "files": {name: file_entry(source / name) for name in ("config.json", "model.safetensors")}}}
    native[0].context_limit = 2
    with pytest.raises(HubError, match="GPU_CONTEXT"):
        train(request(gpu_runtime=digest(runtime_identity(config))), config, tmp_path / "run", runner=gpu_worker.run_transformers)
    assert native[0].loaded == []


def test_generation_checks_input_eos_pad_ids_and_context_before_tensor_execution(native, tmp_path):
    checkpoint, directory, _ = checkpoint_fixture(tmp_path)
    generator = gpu_evaluation.CheckpointGenerator(checkpoint, directory)
    with pytest.raises(HubError, match="GPU_VOCABULARY"):
        generator([1, 32], max_new_tokens=8, eos_token_id=2, pad_token_id=0)
    with pytest.raises(HubError, match="GPU_VOCABULARY"):
        generator([1], max_new_tokens=8, eos_token_id=32, pad_token_id=0)
    generator.model.config.max_position_embeddings = 4
    with pytest.raises(HubError, match="GPU_CONTEXT"):
        generator([1, 4], max_new_tokens=8, eos_token_id=2, pad_token_id=0)
    assert native[0].generated is None
    assert generator([1], max_new_tokens=1, eos_token_id=2, pad_token_id=0) == [3, 2]
