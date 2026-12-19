"""Native-boundary tests including the actual retained TRL CPU collator."""
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS, ModuleType

import pytest
import torch
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

import comparison_trl as t
from comparison_control import MODEL_SHA
from test_comparison_control import ROWS, Device, recorder


def args(tmp_path):
    return NS(hf_model=tmp_path / "hf", tokenizer=tmp_path / "tokenizer",
              rows=Path(__file__).with_name("common-rows-released.jsonl"),
              cases=Path(__file__).with_name("mask-cases.json"), output=tmp_path / "out",
              diagnostic_steps=2, warmup_steps=0, measured_steps=2)


def model():
    config = NS(vocab_size=262145, rms_norm_eps=1e-6, rope_parameters={"rope_theta": 20000000},
                attention_dropout=0.0, to_dict=lambda: {"model_type": "qwen3"})
    return NS(config=config, named_modules=lambda: [("rms", NS(variance_epsilon=1e-6))],
              parameters=lambda: [torch.ones(2, dtype=torch.bfloat16)])


def test_real_collator_preserves_all16_ids_and_shifted_targets():
    collate = t.identified_collator(DataCollatorForLanguageModeling(pad_token_id=262144,
                                                                  completion_only_loss=False))
    for index, row in enumerate(ROWS):
        batch = collate([dict(input_ids=row["tokens"][:-1], assistant_masks=row["loss_mask"][:-1],
                              hub_row_index=index)])
        assert batch.pop("hub_row_indices") == [index]
        shifted = batch["labels"][0, 1:].tolist() + [-100]
        assert shifted == [token if mask else -100 for token, mask in zip(row["tokens"][1:], row["loss_mask"][1:])]
        assert batch["attention_mask"].tolist() == [[1] * 512]


class Engine:
    def __init__(self):
        self.global_steps = self.skipped_steps = 0
        group = dict(lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                     params=[torch.zeros(1)])
        self.optimizer = Optimizer(group)
        self.skip = False
    def step(self):
        self.global_steps += 1
        self.skipped_steps += int(self.skip)
        return "native-update"


class Optimizer:
    def __init__(self, group):
        self.optimizer = NS(param_groups=[group])
        self.communication_data_type = self.gradient_accumulation_dtype = torch.float32
        self._global_grad_norm = 1.0


class Rotary:
    def forward(self, x, position_ids):
        return x, position_ids


class EngineWrapper:
    def backward(self):
        return None


def sdpa(*args, **kwargs):
    return "attention"


def attention_inputs():
    return (torch.empty(1, 32, 512, 128),) * 3


def test_hooks_real_engine_boundary_and_no_observations_in_measured_window(tmp_path):
    rec = recorder(tmp_path)
    observations, sources = {"rotary": 0, "attention": 0}, {}
    functional = NS(scaled_dot_product_attention=sdpa)
    original = Engine.step
    with t.hooks(rec, Engine, Rotary, functional, observations, sources):
        rec.begin()
        assert Engine().step() == "native-update"
        assert rec.updates == 1
        Rotary().forward(None, torch.arange(512).unsqueeze(0))
        functional.scaled_dot_product_attention(*attention_inputs(), is_causal=True)
        assert observations == {"rotary": 1, "attention": 1}
        assert "deepspeed_optimizer" in sources
        rec.step = 2
        Rotary().forward(None, None)
        functional.scaled_dot_product_attention(None, None, None)
        Engine().step()
        assert observations == {"rotary": 1, "attention": 1}
    assert Engine.step is original and functional.scaled_dot_product_attention is sdpa


def test_hooks_reject_skip_and_wrong_precision(tmp_path):
    rec = recorder(tmp_path)
    rec.begin()
    with t.hooks(rec, Engine, Rotary, NS(scaled_dot_product_attention=sdpa), {"rotary": 0, "attention": 0}, {}):
        engine = Engine()
        engine.skip = True
        with pytest.raises(ValueError, match="non-skipped"):
            engine.step()
        engine.optimizer.gradient_accumulation_dtype = torch.bfloat16
        with pytest.raises(ValueError, match="FP32"):
            engine.step()
        engine = Engine()
        engine.optimizer._global_grad_norm = float("nan")
        with pytest.raises(ValueError, match="norm"):
            engine.step()


def test_attention_positions_and_model_failures(tmp_path):
    rec = recorder(tmp_path)
    with pytest.raises(ValueError, match="positions"):
        t.observe_positions(rec, torch.arange(512).unsqueeze(0) + 1)
    t.observe_attention(rec, (*attention_inputs(), None, 0.0, True), {})
    for kwargs in ({"is_causal": False}, {"is_causal": True, "attn_mask": torch.ones(1)},
                   {"is_causal": True, "dropout_p": 0.1}):
        with pytest.raises(ValueError):
            t.observe_attention(rec, attention_inputs(), kwargs)
    with pytest.raises(ValueError, match="dimensions"):
        t.observe_attention(rec, (torch.ones(1),) * 3, {"is_causal": True})
    subject = model()
    assert t.model_observation(subject)["parameter_dtypes"] == ["torch.bfloat16"]
    subject.config.rope_parameters = None
    subject.config.rope_theta = 20000000
    t.model_observation(subject)
    subject.config.vocab_size = 3
    with pytest.raises(ValueError, match="architecture"):
        t.model_observation(subject)
    subject.config.vocab_size = 262145
    subject.named_modules = lambda: []
    with pytest.raises(ValueError, match="RMSNorm"):
        t.model_observation(subject)
    with pytest.raises(ValueError, match="re-rendered"):
        t.refuse_render()


class Config:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
    def to_dict(self):
        return self.kwargs


class Trainer:
    fail = False
    export = True
    def __init__(self, **kwargs):
        self.model, self.kwargs, self.state = model(), kwargs, NS(global_step=0)
    def get_batch_samples(self, *args, **kwargs):
        index = self.state.global_step * 8 % 16 + int(os.environ["RANK"])
        return [self.kwargs["data_collator"]([self.kwargs["train_dataset"][index]])], sum(
            sum(row["loss_mask"][1:]) for row in ROWS[self.state.global_step % 2 * 8:self.state.global_step % 2 * 8 + 8])
    def _get_num_items_in_batch(self):
        return None
    def training_step(self, engine, inputs, num_items_in_batch):
        assert "hub_row_indices" not in inputs
        Rotary().forward(None, torch.arange(512).unsqueeze(0))
        self.functional.scaled_dot_product_attention(*attention_inputs(), is_causal=True)
        engine.step()  # Engine runs here, before nominal Trainer optimizer callbacks.
        return torch.tensor(0.5)
    def train(self):
        engine = Engine()
        for _ in range(self.kwargs["args"].kwargs["max_steps"]):
            batches, denominator = self.get_batch_samples(None, 1, "cpu")
            if self.fail:
                raise RuntimeError("trainer failed")
            self.training_step(engine, batches[0], denominator)
            self.state.global_step += 1
            self.kwargs["callbacks"][0].on_step_end(None, self.state, None)
        return NS(metrics={"native": True})
    def save_model(self, path):
        if self.export:
            output = Path(path)
            output.mkdir()
            (output / "config.json").write_text("{}")
            (output / "model.safetensors").touch()


def dependencies(monkeypatch):
    functional = NS(scaled_dot_product_attention=sdpa)
    monkeypatch.setattr(Trainer, "functional", functional, raising=False)
    fake_torch = NS(cuda=Device(), nn=NS(functional=functional), distributed=NS(barrier=lambda: None))
    dataset = NS(from_list=lambda values: values)
    tokenizer = NS(from_pretrained=lambda *a, **kw: NS(pad_token_id=262144))
    monkeypatch.setattr(t, "rank_max", lambda torch, elapsed, peak: [elapsed, peak])
    monkeypatch.setattr(t, "file_pin", lambda path: {"sha256": MODEL_SHA})
    return (fake_torch, dataset, tokenizer, object, Config, Trainer, DataCollatorForLanguageModeling,
            Engine, Rotary, EngineWrapper)


@pytest.mark.parametrize("rank", [0, 1])
def test_run_actual_boundaries_save_and_completion(tmp_path, monkeypatch, rank):
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "8")
    selected = args(tmp_path)
    t.run(selected, *dependencies(monkeypatch))
    events = [json.loads(line) for line in (selected.output / f"rank-{rank}.jsonl").read_text().splitlines()]
    steps = [event for event in events if event["kind"] == "step-complete"]
    assert len(steps) == 4 and [s["measured"] for s in steps] == [False, False, True, True]
    assert [s["row_indices"] for s in steps] == [[rank], [8 + rank], [rank], [8 + rank]]
    assert (selected.output / "training-complete.json").exists() is (rank == 0)


@pytest.mark.parametrize("failure", ["train", "export", "world", "weights"])
def test_run_failure_never_emits_completion(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "7" if failure == "world" else "8")
    deps = dependencies(monkeypatch)
    monkeypatch.setattr(Trainer, "fail", failure == "train")
    monkeypatch.setattr(Trainer, "export", failure != "export")
    if failure == "weights":
        monkeypatch.setattr(t, "file_pin", lambda path: {"sha256": "bad"})
    with pytest.raises((RuntimeError, ValueError)):
        t.run(args(tmp_path), *deps)
    assert not (args(tmp_path).output / "training-complete.json").exists()


def test_callback_requires_observations_and_correct_step(tmp_path):
    rec = recorder(tmp_path)
    callback = t.callback_type(object, rec, {"rotary": 0, "attention": 0})()
    with pytest.raises(ValueError, match="did not execute"):
        callback.on_step_end(None, NS(global_step=1), None)
    callback = t.callback_type(object, rec, {"rotary": 1, "attention": 1})()
    with pytest.raises(ValueError, match="step count"):
        callback.on_step_end(None, NS(global_step=2), None)


def test_nonfinite_loss_and_bad_indices(tmp_path):
    rec = recorder(tmp_path)
    class Bad:
        def training_step(self, *args):
            return float("nan")
    trainer = t.trainer_type(Bad, rec)()
    rec.step = 0
    rec.begin()
    collator = t.identified_collator(DataCollatorForLanguageModeling(pad_token_id=262144))
    row = ROWS[0]
    inputs = collator([dict(input_ids=row["tokens"][:-1], assistant_masks=row["loss_mask"][:-1], hub_row_index=0)])
    with pytest.raises(ValueError, match="Nonfinite"):
        trainer.training_step(None, inputs, rec.denominator)


def test_cli_imports_and_help(monkeypatch):
    engine_module = ModuleType("deepspeed.runtime.engine")
    engine_module.DeepSpeedEngine = Engine
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.engine", engine_module)
    called = []
    monkeypatch.setattr(t, "run", lambda *args: called.append(args))
    arguments = [str(Path(t.__file__)), "--hf-model", "/hf", "--tokenizer", "/tok", "--rows", "/rows",
                 "--cases", "/cases", "--output", "/out"]
    monkeypatch.setattr(sys, "argv", arguments)
    t.main()
    assert len(called) == 1 and called[0][0].measured_steps == 2
    monkeypatch.setattr(sys, "argv", [arguments[0], "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(t.__file__, run_name="__main__")
    assert exc.value.code == 0
