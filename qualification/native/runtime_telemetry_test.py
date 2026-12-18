"""Native qualification traces: real CPU tensors, explicit GPU observation fakes."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "src/prelude_hub/integration_patches/post-training-native-handoff.patch"


@pytest.fixture(scope="module")
def telemetry(tmp_path_factory):
    source = tmp_path_factory.mktemp("native_telemetry")
    subprocess.run(["git", "apply", "--unsafe-paths", "--directory=" + str(source),
                    "--include=*/qualification_trace.py", str(PATCH)], check=True, capture_output=True)
    spec = importlib.util.spec_from_file_location("native_qualification_trace", source / "src/post_training/utils/qualification_trace.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config():
    return SimpleNamespace(container=SimpleNamespace(image="fixture.sif"),
                           model=SimpleNamespace(dtype="float32", attn_implementation="eager"),
                           training=SimpleNamespace(use_liger_kernel=False))


class ProbeAttention(torch.nn.Linear):
    pass


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = ProbeAttention(2, 1)
        self.config = SimpleNamespace(_attn_implementation="eager")

    def forward(self, input_ids, skip_logits=False):
        return self.attention(input_ids.float())


class Trainer:
    def __init__(self):
        self.model = Model()
        self.accelerator = SimpleNamespace(process_index=3, local_process_index=1,
                                          distributed_type="NO", device="cpu")
        self.callback_handler = SimpleNamespace(on_train_begin=lambda: "started", on_save=lambda: "saved", on_step_end=lambda: "ended")
        self.saved = 0

    def compute_loss(self, model, inputs, **kwargs):
        return model(inputs["input_ids"], skip_logits=True).sum()

    def training_step(self, model, inputs):
        loss = self.compute_loss(model, inputs)
        loss.backward()
        return loss

    def _save_checkpoint(self):
        self.saved += 1


def events(tmp_path):
    paths = list((tmp_path / "qualification-trace").glob("*.jsonl"))
    return [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]


def test_real_tensor_lifecycle_preserves_training_and_exposes_actual_lengths(telemetry, config, tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "1")
    with telemetry.QualificationTrace(config, tmp_path) as trace:
        with trace.phase("trainer_build"):
            trainer = Trainer()
        expected = trainer.compute_loss(trainer.model, {"input_ids": torch.tensor([[1, 2]])}).detach()
        trace.attach(trainer)
        trace.start_training("checkpoint-20")
        assert trainer.callback_handler.on_train_begin() == "started"
        inputs = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, -100]]),
                  "attention_mask": torch.tensor([[1, 1]]), "position_ids": torch.tensor([[0, 1]])}
        assert torch.equal(trainer.training_step(trainer.model, inputs), expected)
        trainer.training_step(trainer.model, inputs)
        trainer._save_checkpoint()
        assert trainer.callback_handler.on_save() == "saved"
        assert trainer.callback_handler.on_step_end() == "ended"
    stream, = events(tmp_path)
    assert stream[0]["rank"] == 3 and stream[0]["local_rank"] == "1"
    assert stream[0]["versions"]["torch"] and stream[0]["versions"]["deepspeed"] is None
    assert stream[0]["configured"]["attention"] == "eager"
    assert stream[-1]["status"] == "completed" and stream[-1]["training_started"] is True
    assert {item["phase"] for item in stream if item["event"] == "phase_end"} == {
        "trainer_build", "startup_or_restore", "training_microstep", "trainer_checkpoint_save", "checkpoint_callbacks", "step_end_callbacks"}
    batch = next(item for item in stream if item["event"] == "loss_batch")
    assert {key: batch[key] for key in ("input_shape", "input_tokens", "nonpadding_tokens", "label_nonignored_tokens", "causal_shift_supervised_tokens", "position_zero_count", "max_position")} == {
        "input_shape": [1, 2], "input_tokens": 2, "nonpadding_tokens": 2,
        "label_nonignored_tokens": 1, "causal_shift_supervised_tokens": 0,
        "position_zero_count": 1, "max_position": 1}
    hooks = [item for item in stream if item["event"] == "forward_hook"]
    assert len(hooks) == 2  # First observation per scope, no per-layer log storm.
    assert hooks[0]["skip_logits"] is True and hooks[0]["parameter_dtype"] == "torch.float32"
    assert all(item["attention_kernel_execution"] == "not_observed" for item in hooks)
    assert trainer.saved == 1 and not trainer.model._forward_pre_hooks
    # Closing restores the exact bound methods and removes observations.
    before = len(stream)
    trainer.training_step(trainer.model, inputs)
    assert len(events(tmp_path)[0]) == before


def test_packed_context_is_distinct_from_padded_tensor_width(telemetry, config, tmp_path):
    with telemetry.QualificationTrace(config, tmp_path) as trace:
        trace.batch({"input_ids": torch.zeros((1, 65536), dtype=torch.long),
                     "position_ids": torch.arange(8192).repeat(8).reshape(1, -1),
                     "labels": torch.ones((1, 65536), dtype=torch.long)})
        trace.batch({})
        trace.batch({"position_ids": torch.empty((1, 0), dtype=torch.long)})
    batches = [item for item in events(tmp_path)[0] if item["event"] == "loss_batch"]
    assert batches[0]["input_tokens"] == 65536 and batches[0]["max_position"] == 8191
    assert batches[0]["position_zero_count"] == 8 and batches[0]["nonpadding_tokens"] is None
    assert batches[1]["input_shape"] is batches[1]["label_nonignored_tokens"] is None
    assert batches[2]["max_position"] is None


def test_real_trl_training_step_crosses_observed_boundaries(telemetry, config, tmp_path):
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from trl import SFTConfig, SFTTrainer

    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({
        "<pad>": 0, "<eos>": 1, "<unk>": 2, "one": 3, "two": 4}, unk_token="<unk>")),
        pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    with telemetry.QualificationTrace(config, tmp_path) as trace:
        with trace.phase("trainer_build"):
            model = Qwen3ForCausalLM(Qwen3Config(vocab_size=5, hidden_size=8,
                intermediate_size=16, num_hidden_layers=1, num_attention_heads=1,
                num_key_value_heads=1, head_dim=8, max_position_embeddings=32))
            trainer = SFTTrainer(model=model, processing_class=tokenizer,
                args=SFTConfig(output_dir=str(tmp_path / "training"), use_cpu=True,
                    bf16=False, fp16=False, max_steps=1, per_device_train_batch_size=1,
                    report_to="none", save_strategy="no", disable_tqdm=True,
                    max_length=8, dataset_kwargs={"skip_prepare_dataset": True}),
                train_dataset=Dataset.from_list([{"input_ids": [3, 4, 3, 4, 1],
                    "attention_mask": [1, 1, 1, 1, 1]}]))
        trace.attach(trainer)
        trace.start_training(None)
        result = trainer.train()
    assert result.global_step == 1
    stream, = events(tmp_path)
    batches = [item for item in stream if item["event"] == "loss_batch"]
    assert len(batches) == 1 and batches[0]["input_shape"] == [1, 5]
    assert batches[0]["label_nonignored_tokens"] == 5
    assert batches[0]["causal_shift_supervised_tokens"] == 4
    assert any(item["event"] == "forward_hook" and item["scope"] == "first_attention_module" for item in stream)
    assert stream[-1]["status"] == "completed"


def test_models_without_attention_or_parameters_remain_observable(telemetry, config, tmp_path):
    with telemetry.QualificationTrace(config, tmp_path) as trace:
        trainer = Trainer()
        trainer.model = torch.nn.Identity()
        trace.attach(trainer)
        assert torch.equal(trainer.model(torch.ones(2)), torch.ones(2))
    hooks = [item for item in events(tmp_path)[0] if item["event"] == "forward_hook"]
    assert len(hooks) == 1 and hooks[0]["parameter_dtype"] is None


@pytest.mark.parametrize("phase", ["trainer_build", "startup_or_restore", "training_microstep", "trainer_checkpoint_save"])
def test_failures_retain_phase_and_terminal_evidence(telemetry, config, tmp_path, phase):
    failure = RuntimeError("synthetic OOM in " + phase)
    with pytest.raises(RuntimeError, match="synthetic OOM") as caught:
        with telemetry.QualificationTrace(config, tmp_path) as trace:
            if phase == "startup_or_restore":
                trainer = Trainer()
                def fail():
                    raise failure
                trainer.callback_handler.on_train_begin = fail
                trace.attach(trainer)
                trace.start_training("checkpoint-20")
                trainer.callback_handler.on_train_begin()
            else:
                with trace.phase(phase):
                    raise failure
    assert caught.value is failure
    stream, = events(tmp_path)
    assert stream[-2]["phase"] == phase and stream[-2]["status"] == "failed"
    assert stream[-1]["status"] == "failed" and stream[-1]["error_type"] == "RuntimeError"


def test_outer_error_closes_active_startup_and_attempts_never_overwrite(telemetry, config, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with telemetry.QualificationTrace(config, tmp_path) as trace:
            trace.start_training(None)
            raise KeyboardInterrupt
    with telemetry.QualificationTrace(config, tmp_path):
        pass
    streams = events(tmp_path)
    assert len(streams) == 2 and len({stream[0]["attempt"] for stream in streams}) == 2
    assert {stream[-1]["status"] for stream in streams} == {"failed", "completed"}


def test_gpu_memory_observations_do_not_select_or_synchronize_devices(telemetry, config, tmp_path, monkeypatch):
    cuda = telemetry.torch.cuda
    monkeypatch.setattr(cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda, "is_initialized", lambda: False)
    with telemetry.QualificationTrace(config, tmp_path) as trace:
        assert trace.memory() == {"status": "not_initialized"}
        monkeypatch.setattr(cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(cuda, "current_device", lambda: 3)
        values = {"mem_get_info": (111, 222), "get_device_name": "synthetic MI250 GCD",
                  "memory_allocated": 21, "memory_reserved": 42, "max_memory_allocated": 25, "max_memory_reserved": 45}
        def query(value):
            def call(device):
                assert device == 3
                return value
            return call
        for key, value in values.items():
            monkeypatch.setattr(cuda, key, query(value))
        resets = []
        monkeypatch.setattr(cuda, "reset_peak_memory_stats", resets.append)
        with trace.phase("trainer_build"):
            assert trace.memory()["total_bytes"] == 222
        assert resets == [3]
        monkeypatch.setattr(cuda, "mem_get_info", lambda device: (_ for _ in ()).throw(RuntimeError("device lost")))
        assert trace.memory()["status"] == "observation_failed"
    stream, = events(tmp_path)
    finished = next(item for item in stream if item["event"] == "phase_end")
    assert finished["memory"]["peak_reserved_bytes"] == 45
    assert finished["memory"]["free_bytes"] == 111


def test_overlapping_phases_fail_instead_of_reassigning_peaks(telemetry, config, tmp_path):
    with pytest.raises(RuntimeError, match="must not overlap"):
        with telemetry.QualificationTrace(config, tmp_path) as trace:
            trace.begin("trainer_build")
            trace.begin("training_microstep")


@pytest.mark.parametrize("enabled,failure", [(False, False), (True, False), (True, True)])
def test_optional_flag_and_callback_replacement_use_real_producer(tmp_path, enabled, failure):
    upstream = Path(os.environ["PRELUDE_NATIVE_CHECKOUT"])
    source = tmp_path / "native"
    source.mkdir()
    archive = subprocess.check_output(["git", "-C", str(upstream), "archive", "dc94ffcd228bf504d74449dfb1d77ea52f2870c2"])
    subprocess.run(["tar", "-x", "-C", str(source)], input=archive, check=True)
    subprocess.run(["git", "apply", "--unsafe-paths", "--directory=" + str(source), str(PATCH)], check=True, capture_output=True)
    program = '''
import importlib.util, json, sys
from pathlib import Path
from types import SimpleNamespace
import torch
from post_training.config import PostTrainingConfig
from post_training.methods.common import build_callbacks
import post_training.methods
from runtime_telemetry_test import Trainer
cfg = PostTrainingConfig()
assert cfg.debug.qualification_trace is False
cfg.checkpointing.inference_checkpoint_steps = None
assert "GpuMemoryCallback" in {type(item).__name__ for item in build_callbacks(cfg, Path(sys.argv[1]))}
cfg.debug.qualification_trace = True
assert "GpuMemoryCallback" not in {type(item).__name__ for item in build_callbacks(cfg, Path(sys.argv[1]))}
assert "post_training.utils.qualification_trace" not in sys.modules
enabled, failure = json.loads(sys.argv[3])
cfg.debug.qualification_trace = enabled
spec = importlib.util.spec_from_file_location("native_entry", Path(sys.argv[2]) / "scripts/train.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
entry._parse_args = lambda: ("unused", [], False)
entry.PostTrainingConfig.load = lambda *args: cfg
entry.setup_run_directory = lambda cfg: Path(sys.argv[1])
entry._print_tokenized_samples = lambda trainer: None
trainer = Trainer()
def train(resume_from_checkpoint):
    trainer.callback_handler.on_train_begin()
    trainer.training_step(trainer.model, {"input_ids": torch.tensor([[1, 2]])})
    if failure:
        raise RuntimeError("entry failure")
    return SimpleNamespace(metrics={})
trainer.train = train
trainer.log_metrics = trainer.save_metrics = lambda *args: None
post_training.methods.build_trainer = lambda *args: trainer
try:
    entry.main()
except RuntimeError as error:
    assert failure and str(error) == "entry failure"
else:
    assert not failure
traces = list((Path(sys.argv[1]) / "qualification-trace").glob("*.jsonl"))
if enabled:
    assert len(traces) == 1
    events = [json.loads(line) for line in traces[0].read_text().splitlines()]
    assert any(event["event"] == "loss_batch" for event in events)
    assert events[-1]["status"] == ("failed" if failure else "completed")
else:
    assert not traces and "post_training.utils.qualification_trace" not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", program, str(tmp_path), str(source), json.dumps([enabled, failure])],
                            env={**os.environ, "PYTHONPATH": os.pathsep.join((str(source / "src"), str(Path(__file__).parent)))},
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
