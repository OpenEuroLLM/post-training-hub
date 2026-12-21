"""Real native hook bodies/exporter on CPU; only vLLM engine/weight loader are shims."""
import ast
import asyncio
import importlib
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest

from qualification.prime_rl.parity.test_collect import activate, params, plan_fixture, worker_fixture


@pytest.fixture
def native(tmp_path, monkeypatch):
    checkout = os.environ.get("PRIME_CHECKOUT")
    if not checkout:
        pytest.fail("Native integration requires PRIME_CHECKOUT pointing to the selected Prime-RL checkout and its CPU environment.", pytrace=False)
    source = Path(checkout).resolve()
    monkeypatch.syspath_prepend(str(source / "packages/prime-rl-configs/src"))
    monkeypatch.syspath_prepend(str(source / "src"))
    capture = importlib.import_module("prime_rl.utils.parity_capture")
    assert Path(capture.__file__).resolve() == source / "src/prime_rl/utils/parity_capture.py"
    monkeypatch.setattr(capture, "_SAMPLER", None)
    plan = plan_fixture(capture, tmp_path)
    _, journals = activate(capture, plan, tmp_path, monkeypatch)
    yield source, capture, plan, journals
    if capture._SAMPLER is not None:
        capture._SAMPLER.file.close()


def native_worker(source, plan, monkeypatch):
    import sys
    import torch

    loader_module = ModuleType("vllm.model_executor.model_loader")
    class Loader:
        class Source:
            def __init__(self, path, **kwargs):
                self.path = path
        def _get_weights_iterator(self, source):
            return iter([("weight", torch.ones((1, 1)))])
    loader_module.DefaultModelLoader = Loader
    loader_module.get_model_loader = lambda config: Loader()
    monkeypatch.setitem(sys.modules, loader_module.__name__, loader_module)
    transfer = ModuleType("prime_rl.inference.vllm.worker.weight_transfer")
    def load(model, iterator, config, vllm_config):
        model.load_state_dict(dict(iterator))
    transfer.load_weights_checkpoint_layerwise = load
    monkeypatch.setitem(sys.modules, transfer.__name__, transfer)
    spec = importlib.util.spec_from_file_location("native_filesystem_hook", source / "src/prime_rl/inference/vllm/worker/filesystem.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == source / "src/prime_rl/inference/vllm/worker/filesystem.py"
    worker = module.FileSystemWeightUpdateWorker()
    worker.__dict__.update(worker_fixture(plan).__dict__)
    worker.load_config = NS(load_format="safetensors")
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    worker.model_runner = NS(model=model, model_config=None)
    return worker, module


def test_actual_filesystem_hook_and_http_endpoint(native, monkeypatch):
    from fastapi import APIRouter, FastAPI, Request
    from fastapi.testclient import TestClient

    source, capture, plan, root = native
    worker, module = native_worker(source, plan, monkeypatch)
    class Engine:
        async def collective_rpc(self, method, args):
            assert method == "update_weights_from_path"
            result = worker.update_weights_from_path(*args)
            assert worker.model_runner.model.weight.item() == 1
            return [result]
        async def reset_prefix_cache(self, **kwargs):
            assert worker.model_runner.model.weight.item() == 1
            return True
    engine = Engine()
    tree = ast.parse((source / "src/prime_rl/inference/vllm/server.py").read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ("engine_client", "update_weights")]
    scope = {"router": APIRouter(), "Request": Request, "EngineClient": object, "reload_sampler": capture.reload_sampler}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "native_server_hook", "exec"), scope)
    app = FastAPI()
    app.state.engine_client = engine
    app.include_router(scope["router"])
    with TestClient(app) as client:
        response = client.post("/update_weights", json={"weight_dir": plan["checkpoints"]["A"]["directory"], "parity_phase": "fixed"})
    assert response.status_code == 200 and response.json() == {"status": "ok"}
    rows = [json.loads(line) for line in (root / "fixed.sampler.sampler-0.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "loaded"
    assert rows[-1]["payload"]["workers"][0]["load_completed"] is True
    def fail(*args):
        raise RuntimeError("loader failed")
    monkeypatch.setattr(module, "load_weights_checkpoint_layerwise", fail)
    with pytest.raises(RuntimeError, match="loader failed"):
        worker.update_weights_from_path(plan["checkpoints"]["B"]["directory"], "reloaded", "sha256:" + "b" * 64)


@pytest.mark.parametrize("generation_failure", [False, True])
def test_actual_serving_boundaries_and_native_token_export(native, tmp_path, generation_failure):
    import torch
    from prime_rl.configs.trainer import DefaultLossConfig
    from prime_rl.trainer.rl.token_export import TokenExporter
    from contextlib import nullcontext
    from prime_rl.utils.rl_observation import request_completed, request_started
    from qualification.prime_rl.parity.test_collect import Engine

    source, capture, plan, root = native
    engine = Engine(capture, plan)
    asyncio.run(capture.reload_sampler(engine, plan["checkpoints"]["A"]["directory"]))
    output = NS(prompt_token_ids=[1, 2, 3], finished=True, outputs=[NS(token_ids=[4], logprobs=[{4: NS(logprob=-.5)}])],
                prompt_logprobs=[None, {2: NS(logprob=-1.)}, {3: NS(logprob=-.5)}])
    class Response(NS):
        pass
    class Upstream:
        async def serve_tokens_full_generator(self, request, generator, *args):
            async for _ in generator:
                pass
            return Response()
    tree = ast.parse((source / "src/prime_rl/inference/vllm/serving_tokens.py").read_text())
    serving = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PrimeRlServingTokens")
    serving.body = [n for n in serving.body if isinstance(n, ast.AsyncFunctionDef) and n.name in ("serve_tokens", "serve_tokens_full_generator")]
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
             next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_FinalOutputCapture"),
             next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_client_set_max_tokens"), serving]
    scope = {"ServingTokens": Upstream, "GenerateResponse": Response, "PrimeRlGenerateResponse": Response,
             "RequestResponseMetadata": NS, "_build_usage": lambda final: {"prompt_tokens": len(final.prompt_token_ids)},
             "nullcontext": nullcontext, "request_started": request_started, "request_completed": request_completed}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "native_serving_hooks", "exec"), scope)
    instance = scope["PrimeRlServingTokens"]()
    async def check_model(request):
        return None
    async def preprocess(*args, **kwargs):
        return ({"prompt_token_ids": [1, 2, 3]},)
    async def headers(value):
        return None
    async def generate(*args, **kwargs):
        assert capture.sampler().active["event"] == "forward_start"
        if generation_failure:
            raise RuntimeError("native decode failed")
        yield output
    instance._check_model = check_model
    instance._maybe_get_adapters = lambda *a, **kw: None
    instance.models = NS(model_name=lambda _: "test")
    instance._base_request_id = lambda *a: "request"
    instance.online_renderer = NS(preprocess_completion=preprocess)
    instance.force_no_detokenize = False
    instance._log_inputs = lambda *a, **kw: None
    instance._get_trace_headers = headers
    instance._get_data_parallel_rank = lambda _: 0
    instance.model_config = NS(enable_return_routed_experts=False)
    instance.engine_client = NS(errored=False, generate=generate, collective_rpc=engine.collective_rpc)
    request = NS(token_ids=[1, 2, 3], request_id="test", features=None, sampling_params=params(), kv_transfer_params=None, stream=False, priority=0)
    async def body():
        return {"sampling_params": {"max_tokens": 1}}
    raw = NS(headers={"x-prime-parity-case": "probe"}, state=NS(), json=body)
    if generation_failure:
        with pytest.raises(RuntimeError, match="native decode failed"):
            asyncio.run(instance.serve_tokens(request, raw))
        journal = capture.sampler()
        assert journal.failed is True
        assert "sampler_record" not in journal.path.read_text()
        return
    response = asyncio.run(instance.serve_tokens(request, raw))
    assert response.usage == {"prompt_tokens": 3}
    rows = [json.loads(line) for line in (root / "fixed.sampler.sampler-0.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "sampler_record"
    assert rows[-1]["payload"]["logprobs"] == [None, -1., -.5]
    trainer = capture.Journal(plan, "fixed", "trainer", "trainer-0")
    trainer.begin("load", {})
    trainer.loaded(capture.digest(plan["checkpoints"]["A"]["files"]), {})
    capture.trainer_forward_start(trainer, 1, 0, [3])
    context = capture.trainer_forward_end(trainer)
    batch = {"input_ids": torch.tensor([[1, 2, 3]]), "position_ids": torch.tensor([[0, 1, 2]]),
             "loss_mask": torch.tensor([[False, True, True]]), "advantages": torch.ones((1, 3)),
             "inference_logprobs": torch.tensor([[0., -1., -.5]]), "env_names": ["probe"] * 3, "temperatures": torch.ones((1, 3))}
    model_output = {"logprobs": torch.tensor([[0., -1., -.5]]), "entropy": torch.ones((1, 3))}
    exporter = TokenExporter(tmp_path / "trainer", rank=0)
    exporter.export(1, 0, batch, model_output, [3], DefaultLossConfig(), parity_journal=trainer, parity_context=context)
    exporter.mark_stable()
    exporter.close()
    trainer.file.close()
    exported = json.loads((tmp_path / "trainer/token_exports/step_1/rank_0.jsonl").read_text())
    rows = [json.loads(line) for line in (root / "fixed.trainer.trainer-0.jsonl").read_text().splitlines()]
    assert rows[-1]["payload"]["export"] == exported
    assert rows[-1]["payload"]["temperatures"] == [1., 1., 1.]
    assert rows[-1]["payload"]["weight_context"] == context
