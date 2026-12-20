"""Native-entrypoint observation contracts, with actual CPU tensor boundaries."""
import copy
import functools
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS, ModuleType

import pytest
import torch

import comparison_native as n
from comparison_control import MODEL_SHA, file_pin
from test_comparison_control import ROWS, Device, fill_rank_traces, recorder
from test_comparison_trl import args as trl_args


def args(tmp_path):
    values = trl_args(tmp_path)
    values.root = tmp_path / "root"
    values.checkpoint = tmp_path / "converted"
    values.checkpoint_receipt = tmp_path / "conversion.json"
    values.te_mode = "stock"
    return values


def source_files(selected):
    selected.checkpoint.mkdir()
    (selected.checkpoint / "weights").write_bytes(b"weights")
    receipt = dict(passed=True, checkpoint_path=str(selected.checkpoint),
                   source_weight_shards={"model.safetensors": MODEL_SHA},
                   native_checkpoint_files={"weights": file_pin(selected.checkpoint / "weights")})
    selected.checkpoint_receipt.write_text(json.dumps(receipt))
    entry = selected.root / "megatron-native/pretrain_gpt.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("# test entrypoint; never executed as a trainer\n")
    return receipt


def weight_pin(path):
    return {"sha256": MODEL_SHA, "bytes": 1} if Path(path).name == "model.safetensors" else file_pin(path)


def test_arguments_and_checkpoint_identity(tmp_path, monkeypatch):
    selected = args(tmp_path)
    receipt = source_files(selected)
    monkeypatch.setattr(n, "file_pin", weight_pin)
    assert n.checkpoint_source(selected, 0)["sha256"] == file_pin(selected.checkpoint_receipt)["sha256"]
    selected.warmup_steps, selected.measured_steps = 10, 20
    values = n.native_arguments(selected)
    assert values[values.index("--train-iters") + 1] == "32"
    assert values[values.index("--pipeline-model-parallel-size") + 1] == "4"
    assert values[values.index("--save") + 1] == str(selected.output / "native-final")
    assert "TOKENIZER_DIRECTORY" not in values
    for fault in ("receipt", "truthy", "empty", "bytes", "escape", "source"):
        bad = copy.deepcopy(receipt)
        if fault == "receipt":
            bad["passed"] = False
        if fault == "truthy":
            bad["passed"] = "true"
        if fault == "empty":
            bad["native_checkpoint_files"] = {}
        if fault == "bytes":
            bad["native_checkpoint_files"]["weights"]["bytes"] += 1
        if fault == "escape":
            bad["native_checkpoint_files"] = {"../escape": {}}
        if fault == "source":
            monkeypatch.setattr(n, "file_pin", file_pin)
            selected.hf_model.mkdir()
            (selected.hf_model / "model.safetensors").write_bytes(b"wrong")
        selected.checkpoint_receipt.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            n.checkpoint_source(selected, 0)


def loss_function(loss_mask, output=None):
    return torch.tensor(1.0), loss_mask.sum(), {}


def test_partial_requires_bound_native_mask():
    mask = object()
    assert n.bound_loss_mask(functools.partial(loss_function, mask)) is mask
    for value in (loss_function, functools.partial(lambda output: None, 1)):
        with pytest.raises(ValueError):
            n.bound_loss_mask(value)


class GPT:
    def __init__(self):
        self.config = NS(layernorm_epsilon=1e-6)
    def named_modules(self):
        return [("norm", NS(eps=1e-6)), ("linear", object())]
    def forward(self, input_ids=None, position_ids=None, labels=None, attention_mask=None, packed_seq_params=None):
        return torch.tensor(1.0)


class DDP:
    def __init__(self):
        self.ddp_config = NS(grad_reduce_in_fp32=True, average_in_collective=False)
        self.config = NS(calculate_per_token_loss=True)
    def scale_gradients(self, factor):
        return "scaled"


def packed(padded=True):
    return NS(qkv_format="thd", cu_seqlens_q=torch.tensor([0, 512]), cu_seqlens_kv=torch.tensor([0, 512]),
              cu_seqlens_q_padded=torch.tensor([0, 512]) if padded else None,
              cu_seqlens_kv_padded=torch.tensor([0, 512]) if padded else None,
              max_seqlen_q=512, max_seqlen_kv=512)


def bound_inputs(index=0, pp_rank=0):
    row = ROWS[index]
    return dict(input_ids=torch.tensor([row["tokens"][:-1]]) if pp_rank in (0, 3) else None,
                labels=torch.tensor([row["tokens"][1:]]) if pp_rank in (0, 3) else None,
                position_ids=torch.arange(512).unsqueeze(0) if pp_rank in (0, 3) else None,
                attention_mask=None, packed_seq_params=packed(pp_rank in (0, 3)))


@pytest.mark.parametrize("pp_rank", [0, 1, 2, 3])
def test_native_actual_stage_observations(tmp_path, pp_rank):
    rec = recorder(tmp_path, "megatron")
    rec.sample_ids = [0]
    bound = bound_inputs(pp_rank=pp_rank)
    n.observe_model(rec, GPT(), bound, pp_rank)
    assert rec.pending[0]["pipeline_rank"] == pp_rank
    if pp_rank in (0, 3):
        bound["labels"][0, 0] += 1
    else:
        bound["input_ids"] = torch.tensor([1])
    with pytest.raises(ValueError):
        n.observe_model(rec, GPT(), bound, pp_rank)


def test_native_boundaries_normalization_and_scaling_failures(tmp_path):
    rec = recorder(tmp_path, "megatron")
    rec.sample_ids = [0]
    for change in ("mask", "missing", "boundary", "norm"):
        subject, bound = GPT(), bound_inputs()
        if change == "mask":
            bound["attention_mask"] = torch.ones(1)
        if change == "missing":
            bound["packed_seq_params"] = None
        if change == "boundary":
            bound["packed_seq_params"].cu_seqlens_kv = torch.tensor([0, 400])
        if change == "norm":
            subject.config.layernorm_epsilon = 1e-5
        with pytest.raises(ValueError):
            n.observe_model(rec, subject, bound, 0)
    ddp = DDP()
    n.observe_scaling(rec, ddp, torch.tensor(1 / rec.denominator))
    for factor in (1.0, float("nan")):
        with pytest.raises(ValueError):
            n.observe_scaling(rec, ddp, factor)
    ddp.ddp_config.average_in_collective = True
    with pytest.raises(ValueError):
        n.observe_scaling(rec, ddp, 1 / rec.denominator)


class Optimizer:
    def __init__(self):
        self.param_groups = [dict(lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                                  params=[torch.zeros(1)])]
        self.success, self.norm = True, 1.0
    def step(self):
        return self.success, self.norm, 0


class Sampler:
    def __init__(self, start, dp_rank):
        self.start, self.data_parallel_rank = start, dp_rank
    def __iter__(self):
        for micro in range(4):
            yield [self.start + micro * 2 + self.data_parallel_rank]


class LowLevelDataset:
    def __init__(self):
        self.dataset = copy.deepcopy(ROWS)
    def __getitem__(self, index):
        row = self.dataset[index]
        return {key: row[key] for key in ("tokens", "loss_mask", "cu_seqlens", "cu_seqlens_padded")}


def dependencies(pp_rank=3, dp_rank=0):
    state = NS(step=0, steps=4, skip=0, exit=False, norm=True, observations=True, fractional=False, mask=True,
               changed_epoch=False, changed_id=False)
    gpt, ddp, optimizer = GPT(), DDP(), Optimizer()
    low_level = LowLevelDataset()
    parallel = NS(get_data_parallel_world_size=lambda: 2, get_pipeline_model_parallel_world_size=lambda: 4,
                  get_tensor_model_parallel_world_size=lambda: 1, get_context_parallel_world_size=lambda: 1,
                  get_data_parallel_rank=lambda: dp_rank, get_pipeline_model_parallel_rank=lambda: pp_rank,
                  get_data_parallel_group=lambda: [0, 1], get_pipeline_model_parallel_group=lambda: [0, 2, 4, 6])
    fake_torch = NS(cuda=Device(), distributed=NS(barrier=lambda: None, get_process_group_ranks=lambda group: group))

    def actual_forward(iterator, model):
        index = next(iterator)[0] % 16
        if state.changed_epoch and state.step >= 2 and index in (0, 4):
            index = 4 - index
        if state.changed_id:
            low_level.dataset[index]["id"] = "wrong-id"
        low_level[index]
        bound = bound_inputs(index, pp_rank)
        output = model.forward(**bound)
        mask = torch.tensor([ROWS[index]["loss_mask"][1:]], dtype=torch.float32)
        if not state.mask:
            mask[0, 0] = 1
        def native_loss(loss_mask, output):
            value = loss_function(loss_mask, output)
            return (value[0], value[1] + 0.9, value[2]) if state.fractional else value
        return output, functools.partial(native_loss, mask)

    def train_step(forward_step_func, data_iterator, model, optimizer):
        for _ in range(4):
            output, loss = forward_step_func(data_iterator, model)
            if pp_rank == 3:
                loss(output)
        if state.observations:
            ddp.scale_gradients(torch.tensor(1 / sum(sum(row["loss_mask"][1:]) for row in
                ROWS[state.step % 2 * 8:state.step % 2 * 8 + 8])))
        optimizer.step()
        state.step += 1
        return {}, state.skip, False, state.exit, None, 1.0

    training = NS(train_step=train_step)
    def pretrain(*values, **kwargs):
        forward = values[3] if len(values) > 3 else kwargs["forward_step_func"]
        for _ in range(state.steps):
            training.train_step(forward, iter(Sampler(state.step * 8, dp_rank)), gpt, optimizer)
    return NS(training=training, package=NS(pretrain=pretrain), parallel=parallel, torch=fake_torch,
              GPT=GPT, DDP=DDP, Sampler=Sampler, state=state, optimizer=optimizer, actual_forward=actual_forward,
              LowLevelDataset=LowLevelDataset, schedule=train_step, finalize_grads=train_step,
              te_linear=NS(general_gemm=loss_function), te_extension=NS(__file__=__file__))


@pytest.mark.parametrize("pp_rank,keyword", [(0, False), (1, True), (3, False), (3, True)])
def test_hooks_acquisition_update_scheduler_and_observations(tmp_path, pp_rank, keyword):
    rec = recorder(tmp_path, "megatron")
    deps, sources = dependencies(pp_rank), {}
    original = deps.training.train_step
    with n.hooks(rec, deps, sources):
        if keyword:
            deps.package.pretrain(forward_step_func=deps.actual_forward)
        else:
            deps.package.pretrain(None, None, None, deps.actual_forward)
    rec.completed()
    assert deps.training.train_step is original
    assert len([event for event in rec.events if event["kind"] == "step-complete"]) == 4
    assert "native_optimizer" in sources
    assert len([event for event in rec.events if event["kind"] == "actual-applied-loss-mask"]) == (8 if pp_rank == 3 else 0)
    assert len([event for event in rec.events if event["kind"] == "actual-dataset-row"]) == 16
    assert len([event for event in rec.events if event["kind"] == "actual-global-preclip-norm"]) == 4


def test_native_sampler_exhaustion_retains_all_actual_indices(tmp_path):
    rec = recorder(tmp_path, "megatron")
    rec.begin()
    with n.hooks(rec, dependencies(), {}):
        dataset = LowLevelDataset()
        for indices in Sampler(0, 0):
            dataset[indices[0]]
    assert rec.sample_ids == [0, 2, 4, 6]


@pytest.mark.parametrize("fault", ["layout", "sampler", "skip", "exit", "optimizer", "norm", "observation", "fractional", "mask", "epoch-mapping", "row-id"])
def test_native_hook_faults_fail_closed(tmp_path, fault):
    rec = recorder(tmp_path, "megatron")
    deps = dependencies()
    if fault == "layout":
        deps.parallel.get_data_parallel_world_size = lambda: 3
    if fault == "sampler":
        deps.parallel.get_data_parallel_rank = lambda: 1
    if fault == "skip":
        deps.state.skip = 1
    if fault == "exit":
        deps.state.exit = True
    if fault == "optimizer":
        deps.optimizer.success = False
    if fault == "norm":
        deps.optimizer.norm = float("nan")
    if fault == "observation":
        deps.state.observations = False
    if fault == "fractional":
        deps.state.fractional = True
    if fault == "mask":
        deps.state.mask = False
    if fault == "epoch-mapping":
        deps.state.changed_epoch = True
    if fault == "row-id":
        deps.state.changed_id = True
    with pytest.raises(ValueError), n.hooks(rec, deps, {}):
        deps.package.pretrain(forward_step_func=deps.actual_forward)
    assert not (tmp_path / "training-complete.json").exists()


def test_stock_te_never_imports_optional_fallback(tmp_path, monkeypatch):
    rec = recorder(tmp_path)
    monkeypatch.delenv("NVTE_ROCM_BF16_WGRAD", raising=False)
    monkeypatch.setattr(n.importlib, "import_module", lambda name: pytest.fail("stock mode imported optional fallback"))
    with n.te_mode("stock", rec, {}):
        pass
    for mode in ("lumi-bf16-wgrad", "other"):
        with pytest.raises(ValueError), n.te_mode(mode, rec, {}):
            pass
    monkeypatch.setenv("NVTE_ROCM_BF16_WGRAD", "1")
    with pytest.raises(ValueError), n.te_mode("stock", rec, {}):
        pass


@pytest.mark.parametrize("primary,cleanup", [(False, False), (False, True), (True, True)])
def test_explicit_fallback_cleanup_preserves_primary(tmp_path, monkeypatch, primary, cleanup):
    rec, sources, calls = recorder(tmp_path), {}, []
    def close():
        calls.append("close")
        if cleanup:
            raise RuntimeError("cleanup failed")
    fallback = NS(__file__=__file__, bf16_wgrad_state=lambda: {"closed": bool(calls)}, close_bf16_wgrad=close)
    monkeypatch.setenv("NVTE_ROCM_BF16_WGRAD", "1")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(n.importlib, "import_module", lambda name: fallback)
    def execute():
        with n.te_mode("lumi-bf16-wgrad", rec, sources):
            if primary:
                raise ValueError("primary failed")
    if primary or cleanup:
        with pytest.raises(ValueError if primary else RuntimeError) as exc:
            execute()
        if primary:
            assert "cleanup failed" in exc.value.__notes__[0]
    else:
        execute()
        assert [e["kind"] for e in rec.events][-1] == "te-wgrad-cleanup"
    assert calls == ["close"] and "lumi_wgrad" in sources
    initial = next(event for event in rec.events if event["kind"] == "te-wgrad-initial-state")
    assert initial["pid"] == n.os.getpid() and initial["local_rank"] == 3
    assert initial["helper_source"] == sources["lumi_wgrad"]


@pytest.mark.parametrize("rank", [0, 1])
def test_native_run_completion_and_final_checkpoint(tmp_path, monkeypatch, rank):
    selected = args(tmp_path)
    source_files(selected)
    deps = dependencies(dp_rank=rank)
    def execute(path, run_name):
        assert run_name == "__main__" and sys.argv[0] == path
        deps.package.pretrain(forward_step_func=deps.actual_forward)
        final = selected.output / "native-final"
        final.mkdir()
        (final / "latest_checkpointed_iteration.txt").write_text("4")
    deps.run_path = execute
    deps.torch.distributed.barrier = lambda: fill_rank_traces(selected.output)
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.delenv("NVTE_ROCM_BF16_WGRAD", raising=False)
    monkeypatch.setattr(n, "file_pin", weight_pin)
    monkeypatch.setattr(n, "verify_known_sources", lambda sources, group: None)
    monkeypatch.setattr(n, "rank_max", lambda torch, elapsed, peak: [elapsed, peak])
    n.run(selected, deps)
    completed = selected.output / "training-complete.json"
    assert completed.exists() is (rank == 0)
    if rank == 0:
        value = json.loads(completed.read_text())
        assert value["checkpoint"]["iteration"] == value["completed_steps"] == 4
        assert value["kind"] == "megatron_comparison_training" and value["simulation"] is False
        assert value["parent_checkpoint_receipt"]["sha256"] == file_pin(selected.checkpoint_receipt)["sha256"]
        assert value["te_mode"] == "stock" and value["te_runtime_observations"] == []


@pytest.mark.parametrize("fault", ["world", "early", "checkpoint"])
def test_native_run_never_completes_partial_training(tmp_path, monkeypatch, fault):
    selected = args(tmp_path)
    source_files(selected)
    deps = dependencies()
    deps.state.steps = 3 if fault == "early" else 4
    def execute(*a, **kw):
        deps.package.pretrain(forward_step_func=deps.actual_forward)
        final = selected.output / "native-final"
        final.mkdir()
        (final / "latest_checkpointed_iteration.txt").write_text("3")
    deps.run_path = execute
    deps.torch.distributed.barrier = lambda: fill_rank_traces(selected.output)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "7" if fault == "world" else "8")
    monkeypatch.delenv("NVTE_ROCM_BF16_WGRAD", raising=False)
    monkeypatch.setattr(n, "file_pin", weight_pin)
    monkeypatch.setattr(n, "verify_known_sources", lambda sources, group: None)
    monkeypatch.setattr(n, "rank_max", lambda torch, elapsed, peak: [elapsed, peak])
    with pytest.raises(ValueError):
        n.run(selected, deps)
    assert not (selected.output / "training-complete.json").exists()


def test_cli_imports_and_help(monkeypatch):
    imports = {
        "megatron": {}, "megatron.training": {"pretrain": None}, "megatron.training.training": {},
        "megatron.core": {"parallel_state": None}, "megatron.core.models": {},
        "megatron.core.models.gpt": {"GPTModel": GPT}, "megatron.core.distributed": {},
        "megatron.core.distributed.distributed_data_parallel": {"DistributedDataParallel": DDP},
        "megatron.training.datasets": {}, "megatron.training.datasets.data_samplers": {"MegatronPretrainingSampler": Sampler},
        "megatron.training.datasets.packed_sft_dataset": {"PackedSFTLowLevelDataset": LowLevelDataset},
        "megatron.core.pipeline_parallel": {}, "megatron.core.pipeline_parallel.schedules": {"forward_step": loss_function},
        "megatron.core.distributed.finalize_model_grads": {"finalize_model_grads": loss_function},
        "transformer_engine": {}, "transformer_engine.pytorch": {}, "transformer_engine.pytorch.module": {},
        "transformer_engine.pytorch.module.linear": {}, "transformer_engine_torch": {}}
    for name, attributes in imports.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, key = name.rsplit(".", 1)
            monkeypatch.setattr(sys.modules[parent], key, module, raising=False)
    called = []
    monkeypatch.setattr(n, "run", lambda *args: called.append(args))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    argv = [n.__file__]
    for name in ("root", "hf-model", "tokenizer", "rows", "checkpoint", "checkpoint-receipt", "output"):
        argv.extend(["--" + name, "/" + name])
    monkeypatch.setattr(sys, "argv", argv)
    n.main()
    assert len(called) == 1 and called[0][0].te_mode == "stock"
    monkeypatch.setattr(sys, "argv", [n.__file__, "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(n.__file__, run_name="__main__")
    assert exc.value.code == 0
