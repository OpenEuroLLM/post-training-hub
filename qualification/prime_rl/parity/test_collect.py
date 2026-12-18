"""Offline fault tests for journals; fake engine observations remain simulation=true."""
import asyncio
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from qualification.prime_rl.parity import check, collect


@pytest.fixture
def capture(tmp_path_factory, monkeypatch):
    patch = Path(__file__).with_name("native-capture.patch").read_text()
    section = patch.split("+++ b/src/prime_rl/utils/parity_capture.py\n", 1)[1]
    source = "\n".join(line[1:] for line in section.splitlines() if line.startswith("+") and not line.startswith("+++")) + "\n"
    target = tmp_path_factory.getbasetemp() / "parity_capture.py"
    target.write_text(source)
    spec = importlib.util.spec_from_file_location("native_parity_capture", target)
    module = importlib.util.module_from_spec(spec)
    import sys
    monkeypatch.setitem(sys.modules, "native_parity_capture", module)
    spec.loader.exec_module(module)
    monkeypatch.delenv(module.ENV, raising=False)
    return module


def params(**overrides):
    return NS(**{"temperature": 1., "top_k": 0, "top_p": 1., "min_p": 0., "repetition_penalty": 1.,
                 "frequency_penalty": 0., "presence_penalty": 0., "min_tokens": 0, "logit_bias": None,
                 "allowed_token_ids": None, "bad_words": None, "structured_outputs": None, "extra_args": None,
                 "thinking_token_budget": None, "repetition_detection": None, "n": 1, "logprobs": 1,
                 "prompt_logprobs": 1, "max_tokens": 1, "seed": 7, "stop": [], "stop_token_ids": [],
                 "ignore_eos": False, "logprob_token_ids": None, **overrides})


def plan_fixture(capture, tmp_path):
    plan = {"schema_version": 1, "kind": "prime_rl_parity_plan", "simulation": True, "profile": "smoke",
            "sampler_worker_ranks": [0], "trainer_ranks": [0], "checkpoints": {}, "phases": {}, "runtime": {}}
    for name in ("A", "B"):
        root = tmp_path / name
        root.mkdir()
        (root / "config.json").write_text('{}')
        (root / "model.safetensors").write_bytes(name.encode())
        plan["checkpoints"][name] = {"directory": str(root), "files": {p.name: capture.file_digest(p) for p in root.iterdir()}, "read_only": True}
        for member in root.iterdir():
            member.chmod(0o444)
        root.chmod(0o555)
    root = tmp_path / "tokenizer"
    root.mkdir()
    (root / "tokenizer_config.json").write_text('{"chat_template":"fixture"}')
    files = {"tokenizer_config.json": capture.file_digest(root / "tokenizer_config.json")}
    plan.update(tokenizer_asset={"directory": str(root), "files": files}, tokenizer=capture.digest(files), chat_template=capture.digest("fixture"))
    model = {"cp": 1, "lora": None, "optimization_dtype": "float32", "debug": {"random_init": False}}
    for role in ("trainer", "sampler"):
        effective = {"dtype": "float32", "quantization": None, "kv_cache_dtype": "auto", "attention_backend": "fixture",
                     "tp_size": 1, "prefix_caching": True, "chunked_prefill": False, "cuda_graphs": False, "compile": False,
                     "logprob_kernel": "fixture", "hardware": {"kind": "cpu-fixture"}, "distributed_layout": {"processes": 1}}
        if role == "trainer":
            effective["native_model_config"] = model
        plan["runtime"][role] = {"environment_manifest": check.digest("env"), "producer_revision": "a" * 40,
                                 "capture_code": capture.file_digest(capture.__file__), "site": "cpu-fixture", "container": check.digest("container"),
                                 "engine": "fake-" + role, "effective_config": effective, "engine_ids": [role + "-0"]}
    for phase in ("fixed", "reloaded", "rollout"):
        mode = "rollout" if phase == "rollout" else "fixed_score"
        probe = {"case_id": "probe", "prompt_token_ids": [1, 2, 3] if mode == "fixed_score" else [1, 2]}
        probe.update({"loss_mask": [False, True, True], "comparison_mask": [False, True, True]} if mode == "fixed_score" else {"mask_policy": "generated_suffix"})
        plan["phases"][phase] = {"checkpoint": "A" if phase == "fixed" else "B", "policy_version": 0 if phase == "fixed" else 1,
                                 "mode": mode, "probes": [probe],
                                 "tolerance": {"limits": {"mean_abs_delta": .001, "p99_abs_delta": .001, "max_abs_delta": .001, check.k3_name(mode): .001},
                                               "min_cases": 1, "min_tokens_per_case": 1, "logprob_floor": -100.,
                                               "rationale": "Synthetic fixture only.", "review_reference": "synthetic-test"}}
    return plan


def worker_fixture(plan):
    return NS(rank=0, load_config=NS(load_format="safetensors"), vllm_config=NS(
        model_config=NS(dtype="float32", quantization=None, logprobs_mode="raw_logprobs", logits_processors=None,
                        tokenizer=plan["tokenizer_asset"]["directory"], enforce_eager=True),
        parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1),
        cache_config=NS(enable_prefix_caching=True, cache_dtype="auto"), speculative_config=None, lora_config=None, kv_transfer_config=None))


class Engine:
    def __init__(self, capture, plan):
        self.capture, self.plan = capture, plan
        self.worker = worker_fixture(plan)
        self.cleared, self.completed = True, None

    async def collective_rpc(self, method, args):
        if method == "parity_weight_state":
            return [self.capture.worker_state(self.worker)]
        assert method == "update_weights_from_path"
        before = self.capture.worker_load_start(*args)
        self.completed = self.capture.worker_load_complete(self.worker, args[0], before)
        return [self.completed]

    async def reset_prefix_cache(self, **kwargs):
        assert self.completed is not None
        assert kwargs == {"reset_running_requests": False, "reset_connector": True}
        return self.cleared


def activate(capture, plan, tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    root = tmp_path / "journals"
    monkeypatch.setenv(capture.ENV, str(path))
    monkeypatch.setenv("PRIME_RL_PARITY_PHASE", "fixed")
    monkeypatch.setenv("PRIME_RL_PARITY_OUTPUT", str(root))
    return path, root


@pytest.fixture
def completed(capture, tmp_path, monkeypatch):
    plan = plan_fixture(capture, tmp_path)
    path, root = activate(capture, plan, tmp_path, monkeypatch)
    engine = Engine(capture, plan)
    for phase, spec in plan["phases"].items():
        checkpoint = plan["checkpoints"][spec["checkpoint"]]["directory"]
        asyncio.run(capture.reload_sampler(engine, checkpoint, phase))
        probe = spec["probes"][0]
        request = NS(token_ids=probe["prompt_token_ids"], stream=False, features=None, kv_transfer_params=None)
        journal = asyncio.run(capture.sampler_begin(engine, request, NS(headers={"x-prime-parity-case": "probe"}), params(), None))
        logp = -1. if phase == "fixed" else -.5
        scores = [None, {2: NS(logprob=logp)}, {3: NS(logprob=logp)}]
        output = NS(prompt_token_ids=request.token_ids, finished=True, prompt_logprobs=scores,
                    outputs=[NS(token_ids=[3], logprobs=[{3: NS(logprob=logp)}])])
        asyncio.run(capture.sampler_complete(engine, journal, output))
        monkeypatch.setenv("PRIME_RL_PARITY_PHASE", phase)
        native_config = {"model": {"name": checkpoint, **plan["runtime"]["trainer"]["effective_config"]["native_model_config"]},
                         "optim": {"lr": 0}, "weight_broadcast": {"type": "filesystem"}, "max_steps": 1, "max_concurrent_runs": 1, "enable_token_export": True, "ckpt": None}
        config = NS(**{**native_config, "model": NS(**{**native_config["model"], "debug": NS(random_init=False)}), "optim": NS(lr=0),
                       "weight_broadcast": NS(type="filesystem"),
                       "tokenizer": NS(name=plan["tokenizer_asset"]["directory"]), "model_dump": lambda **_: native_config})
        trainer = capture.trainer_start(config, NS(rank=0))
        capture.trainer_loaded(trainer, config, object())
        capture.trainer_forward_start(trainer, 0, 0, [3])
        context = capture.trainer_forward_end(trainer)
        loss_mask = probe.get("loss_mask", [False, False, True])
        capture.trainer_export(trainer, {"step": 0, "micro_step": 0, "env_name": "probe",
                                "token_ids": [1, 2, 3], "position_ids": [0, 1, 2], "loss_mask": loss_mask,
                                "trainer_logprobs": [0., logp, logp], "inference_logprobs": [0., logp, logp]}, context, [1.] * 3)
        capture.trainer_optimizer(trainer, NS(param_groups=[{"lr": 0}]))
        capture.trainer_optimizer_complete(trainer, NS(param_groups=[{"lr": 0}]))
        trainer.file.close()
    capture._SAMPLER.file.close()
    return plan, path, root


def rewrite(path, mutate):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(rows)
    previous = None
    for i, row in enumerate(rows, 1):
        row.update(sequence=i, previous=previous)
        row["receipt"] = check.digest({k: v for k, v in row.items() if k != "receipt"})
        previous = row["receipt"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_native_journals_assemble_and_check(completed, tmp_path):
    plan, path, root = completed
    output = tmp_path / "assembled"
    assert collect.main([str(path), str(root), "--output", str(output)]) == 0
    report = check.bundle_report(output / "bundle.json")
    assert report["status"] == "passed" and report["simulation"] is True
    assert collect.main([str(path), str(root), "--output", str(output)]) == 2
    assert len(collect.assemble(plan, root)) == 13


@pytest.fixture
def observer_journal(tmp_path):
    plan = {"capture_hidden_vectors": True, "simulation": True,
            "phases": {"fixed": {"mode": "fixed_score"}},
            "runtime": {"sampler": {"capture_code": "synthetic-observer"}}}
    workers = [{"rank": rank, "generation": 1} for rank in (0, 1)]
    rows = []

    def append(event, payload):
        row = {"schema_version": 1, "sequence": len(rows) + 1, "previous": rows[-1]["receipt"] if rows else None,
               "event": event, "payload": payload}
        row["receipt"] = check.digest(row)
        rows.append(row)
        return row

    append("opened", {"plan": check.digest(plan), "phase": "fixed", "role": "sampler", "engine_id": "sampler-0",
                      "simulation": True, "capture_code": "synthetic-observer"})
    append("load_start", {})
    append("loaded", {"workers": workers})
    forward = append("forward_start", {"case_id": "probe", "checkpoint": "A", "policy_version": 0, "ack_sequence": 3})
    append("worker_state_start", {"workers": workers})
    binding = {"forward_start_receipt": forward["receipt"], "forward_start_sequence": 4,
               "plan": check.digest(plan), "phase": "fixed", "checkpoint": "A", "policy_version": 0,
               "case_id": "probe", "mode": "fixed_score"}
    append("hidden_context_bound", {"workers": [{**worker, "forward_context": binding} for worker in workers]})
    append("worker_state_end", {"workers": workers})
    append("forward_end", {"start_sequence": 4, "checkpoint": "A", "policy_version": 0})
    append("sampler_record", {})
    append("hidden_context_cleared", {"workers": [{**worker, "forward_context": None} for worker in workers]})
    path = tmp_path / "observer.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return plan, path


def test_observer_events_preserve_raw_journal_and_context(observer_journal):
    plan, path = observer_journal
    before = path.read_bytes()
    rows = collect.read_journal(path, plan, "fixed", "sampler", "sampler-0")
    value = {"sequence_start": 4, "sequence_end": 8, "ack_sequence": 3, "forward_checkpoint": "A",
             "version_start": 0, "version_end": 0}
    assert collect.context(rows, value, "A", 0) == rows[3]
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["missing-bind", "duplicate-bind", "missing-clear", "duplicate-clear", "early-clear",
                                  "partial-bind", "wrong-case", "wrong-phase", "stale-generation", "partial-clear",
                                  "uncleared-forward", "uncleared-phase", "late-bind", "disabled", "nonboolean", "broken-chain"])
def test_observer_binding_faults_reject(observer_journal, fault):
    plan, path = observer_journal

    def mutate(rows):
        if fault == "missing-bind":
            del rows[5]
        elif fault == "duplicate-bind":
            rows.insert(6, copy.deepcopy(rows[5]))
        elif fault == "missing-clear":
            rows.pop()
        elif fault == "duplicate-clear":
            rows.append(copy.deepcopy(rows[-1]))
        elif fault == "early-clear":
            rows.insert(6, rows.pop())
        elif fault == "partial-bind":
            rows[5]["payload"]["workers"].pop()
        elif fault in ("wrong-case", "wrong-phase"):
            key = "case_id" if fault == "wrong-case" else "phase"
            rows[5]["payload"]["workers"][0]["forward_context"][key] = "wrong"
        elif fault == "stale-generation":
            rows[5]["payload"]["workers"][0]["generation"] = 0
        elif fault == "partial-clear":
            rows[-1]["payload"]["workers"].pop()
        elif fault == "uncleared-forward":
            rows[-1] = copy.deepcopy(rows[3])
        elif fault == "uncleared-phase":
            rows[-1] = {**rows[-1], "event": "phase_closed", "payload": {}}
        elif fault == "late-bind":
            rows[5], rows[6] = rows[6], rows[5]
        elif fault in ("disabled", "nonboolean"):
            plan["capture_hidden_vectors"] = False if fault == "disabled" else "true"
            rows[0]["payload"]["plan"] = check.digest(plan)

    rewrite(path, mutate)
    if fault == "broken-chain":
        path.write_text(path.read_text().replace('"case_id": "probe"', '"case_id": "wrong"', 1))
    with pytest.raises(check.ParityError):
        rows = collect.read_journal(path, plan, "fixed", "sampler", "sampler-0")
        collect.context(rows, {"sequence_start": 4, "sequence_end": 8, "ack_sequence": 3, "forward_checkpoint": "A",
                               "version_start": 0, "version_end": 0}, "A", 0)


@pytest.mark.parametrize("role,event,key,value", [
    ("sampler", "opened", "capture_code", "wrong"),
    ("sampler", "loaded", "cache_reset", False),
    ("sampler", "loaded", "checkpoint", "wrong"),
    ("sampler", "forward_end", "policy_version", 2),
    ("sampler", "sampler_record", "request_receipt", "wrong"),
    ("trainer", "trainer_record", "temperatures", [2.] * 3),
    ("trainer", "optimizer_step_completed", "learning_rate", 1),
])
def test_bad_boundary_evidence_fails(completed, role, event, key, value):
    plan, _, root = completed
    journal = root / f"fixed.{role}.{role}-0.jsonl"
    rewrite(journal, lambda rows: next(r for r in rows if r["event"] == event)["payload"].update({key: value}))
    with pytest.raises(check.ParityError):
        collect.assemble(plan, root)


@pytest.mark.parametrize("mutation", ["broken-chain", "empty", "failed", "missing-load", "missing-step", "different-process", "extra-forward"])
def test_incomplete_and_invalid_journals(completed, mutation):
    plan, _, root = completed
    sampler = root / "fixed.sampler.sampler-0.jsonl"
    trainer = root / "fixed.trainer.trainer-0.jsonl"
    if mutation == "broken-chain":
        sampler.write_text(sampler.read_text().replace('"sequence": 1', '"sequence": 9', 1))
    elif mutation == "empty":
        sampler.write_text("")
    elif mutation == "failed":
        rewrite(sampler, lambda rows: rows[-1].update(event="failed"))
    elif mutation == "missing-load":
        rewrite(sampler, lambda rows: rows[2].update(event="not-loaded"))
    elif mutation == "missing-step":
        rewrite(trainer, lambda rows: rows[-1].update(event="not-finished"))
    elif mutation == "different-process":
        rewrite(sampler, lambda rows: rows[0]["payload"].update(pid=-1))
    else:
        rewrite(trainer, lambda rows: rows.append(copy.deepcopy(rows[3])))
    with pytest.raises(check.ParityError):
        collect.assemble(plan, root)


def test_default_native_behavior_is_disabled(capture):
    assert capture.settings() is None
    assert capture.worker_load_start("missing") is None
    assert capture.worker_load_complete(None, "missing", None) is None
    assert capture.sampler() is None
    assert asyncio.run(capture.sampler_begin(None, None, None, None, None)) is None
    assert capture.trainer_start(None, None) is None
    assert capture.trainer_loaded(None, None, None) is None
    assert capture.trainer_forward_start(None, 0, 0, [3]) is None
    assert capture.trainer_forward_end(None) is None
    assert capture.trainer_optimizer(None, None) is None
    assert capture.trainer_optimizer_complete(None, None) is None
    seen = []
    async def rpc(method, args):
        seen.append((method, args))
    asyncio.run(capture.reload_sampler(NS(collective_rpc=rpc), "native-path"))
    assert seen == [("update_weights_from_path", ("native-path",))]


@pytest.mark.parametrize("field,value", [("temperature", .7), ("top_p", .8), ("structured_outputs", {"json": True}), ("n", 2)])
def test_warped_sampling_refuses(capture, field, value):
    with pytest.raises(ValueError, match="Parity capture"):
        capture.sampling_snapshot(params(**{field: value}))


def test_cache_and_concurrent_failures_poison_capture(capture, tmp_path, monkeypatch):
    plan = plan_fixture(capture, tmp_path)
    activate(capture, plan, tmp_path, monkeypatch)
    engine = Engine(capture, plan)
    engine.cleared = False
    with pytest.raises(ValueError, match="cache invalidation"):
        asyncio.run(capture.reload_sampler(engine, plan["checkpoints"]["A"]["directory"]))
    with pytest.raises(ValueError, match="previously failed"):
        asyncio.run(capture.reload_sampler(engine, plan["checkpoints"]["A"]["directory"]))
    capture._SAMPLER.file.close()


@pytest.mark.parametrize("mutate", ["bytes", "missing-member", "additional-weights", "wrong-path", "ambiguous-format"])
def test_checkpoint_manifest_is_verified(capture, tmp_path, mutate):
    plan = plan_fixture(capture, tmp_path)
    root = Path(plan["checkpoints"]["A"]["directory"])
    root.chmod(0o755)
    for member in root.iterdir():
        member.chmod(0o644)
    if mutate == "bytes":
        (root / "model.safetensors").write_bytes(b"changed")
    elif mutate == "missing-member":
        del plan["checkpoints"]["A"]["files"]["config.json"]
    elif mutate == "additional-weights":
        (root / "other.safetensors").write_bytes(b"extra")
    elif mutate == "wrong-path":
        root = tmp_path / "B"
    else:
        (root / "pytorch_model.bin").write_bytes(b"ambiguous")
    with pytest.raises(ValueError, match="Parity capture"):
        capture.verified_checkpoint(plan, "fixed", root)


def test_cli_module_entry_point(completed, tmp_path, monkeypatch):
    import runpy
    import sys

    _, plan, root = completed
    monkeypatch.delitem(sys.modules, "qualification.prime_rl.parity.collect", raising=False)
    monkeypatch.setattr(sys, "argv", ["collect", str(plan), str(root), "--output", str(tmp_path / "cli")])
    with pytest.raises(SystemExit) as error:
        runpy.run_module("qualification.prime_rl.parity.collect", run_name="__main__")
    assert error.value.code == 0


def test_separate_template_asset_is_verified(capture, tmp_path):
    plan = plan_fixture(capture, tmp_path)
    root = Path(plan["tokenizer_asset"]["directory"])
    template = root / "chat_template.jinja"
    template.write_text("fixture")
    with pytest.raises(ValueError, match="unmanifested template"):
        capture.verify_tokenizer(plan, root)
    plan["tokenizer_asset"]["files"][template.name] = capture.file_digest(template)
    plan["tokenizer"] = capture.digest(plan["tokenizer_asset"]["files"])
    capture.verify_tokenizer(plan, root)
    template.write_text("changed")
    with pytest.raises(ValueError, match="bytes differ"):
        capture.verify_tokenizer(plan, root)


def test_concurrent_forward_and_packed_probe_refuse(capture, tmp_path, monkeypatch):
    plan = plan_fixture(capture, tmp_path)
    activate(capture, plan, tmp_path, monkeypatch)
    journal = capture.Journal(plan, "fixed", "trainer", "trainer-0")
    with pytest.raises(ValueError, match="acknowledgment required"):
        journal.start_forward({})
    journal.begin("load", {})
    journal.loaded(check.digest("A"), {})
    with pytest.raises(ValueError, match="packed multi-sequence"):
        capture.trainer_forward_start(journal, 1, 0, [3, 4])
    journal.start_forward({})
    with pytest.raises(ValueError, match="concurrent"):
        journal.start_forward({})
    journal.end_forward()
    journal.fail("explicit failure")
    journal.file.close()


@pytest.mark.parametrize("fault", ["rank", "dtype", "raw_logits", "packed", "transport", "loss-mask", "template", "threshold-review"])
def test_observed_contract_faults(completed, fault):
    plan, path, root = completed
    sampler = root / "fixed.sampler.sampler-0.jsonl"
    trainer = root / "fixed.trainer.trainer-0.jsonl"
    if fault in ("rank", "dtype", "raw_logits"):
        def change(rows):
            worker = next(r for r in rows if r["event"] == "loaded")["payload"]["workers"][0]
            if fault == "rank":
                worker["rank"] = 8
            else:
                worker["native"]["dtype" if fault == "dtype" else "logprobs_mode"] = "float16" if fault == "dtype" else "raw_logits"
        rewrite(sampler, change)
    elif fault == "packed":
        rewrite(trainer, lambda rows: next(r for r in rows if r["event"] == "forward_start")["payload"].update(sequence_lengths=[1, 2]))
    elif fault in ("transport", "loss-mask"):
        def change(rows):
            value = next(r for r in rows if r["event"] == "trainer_record")["payload"]["export"]
            value["inference_logprobs" if fault == "transport" else "loss_mask"][1] = -.2 if fault == "transport" else False
        rewrite(trainer, change)
    elif fault == "template":
        plan["chat_template"] = check.digest("another-template")
    else:
        plan["phases"]["fixed"]["tolerance"]["review_reference"] = ""
    with pytest.raises(check.ParityError):
        collect.assemble(plan, root)


@pytest.mark.parametrize("fault", ["direct-load", "state-change", "state-rpc-failure", "incomplete-output", "stale-nonce", "unsupported-loader"])
def test_worker_observation_and_failure_boundaries(capture, tmp_path, monkeypatch, fault):
    plan = plan_fixture(capture, tmp_path)
    activate(capture, plan, tmp_path, monkeypatch)
    engine = Engine(capture, plan)
    path = plan["checkpoints"]["A"]["directory"]
    if fault == "direct-load":
        with pytest.raises(ValueError, match="unjournaled worker load"):
            capture.worker_load_start(path, "fixed")
        return
    if fault == "unsupported-loader":
        engine.worker.load_config.load_format = "dummy"
        with pytest.raises(ValueError, match="load format"):
            asyncio.run(capture.reload_sampler(engine, path))
        capture._SAMPLER.file.close()
        return
    if fault == "stale-nonce":
        original = engine.collective_rpc
        async def stale(method, args):
            result = await original(method, args)
            result[0]["load_nonce"] = "sha256:" + "0" * 64
            return result
        engine.collective_rpc = stale
        with pytest.raises(ValueError, match="completion does not bind"):
            asyncio.run(capture.reload_sampler(engine, path))
        capture._SAMPLER.file.close()
        return
    asyncio.run(capture.reload_sampler(engine, path))
    request = NS(token_ids=[1, 2, 3], stream=False, features=None, kv_transfer_params=None)
    journal = asyncio.run(capture.sampler_begin(engine, request, NS(headers={"x-prime-parity-case": "probe"}), params(), None))
    output = NS(prompt_token_ids=[1, 2, 3], finished=True, prompt_logprobs=[None, {2: NS(logprob=-1)}, {3: NS(logprob=-1)}], outputs=[NS()])
    if fault == "state-change":
        engine.worker._prime_parity_state["generation"] += 1
    elif fault == "state-rpc-failure":
        async def fail(*args, **kwargs):
            raise RuntimeError("worker unreachable")
        engine.collective_rpc = fail
    else:
        output.finished = False
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(capture.sampler_complete(engine, journal, output))
    if fault != "incomplete-output":
        assert journal.failed is True
    assert not any(json.loads(line)["event"] == "sampler_record" for line in journal.path.read_text().splitlines())
    journal.file.close()


def test_revisiting_phase_does_not_close_current_journal(capture, completed):
    # Test the file-creation failure at transition using the completed, closed fixture.
    plan, _, root = completed
    capture._SAMPLER.file = capture._SAMPLER.path.open("a")
    current = capture._SAMPLER
    with pytest.raises(FileExistsError):
        asyncio.run(capture.reload_sampler(Engine(capture, plan), plan["checkpoints"]["A"]["directory"], "fixed"))
    assert capture._SAMPLER is current and not current.file.closed
    current.file.close()


@pytest.mark.parametrize("change", [{"generation": 1}, {"host": "other"}, {"pid": 99}, {"rank": 1}])
def test_same_worker_reload_is_required(change):
    before = [{"event": "loaded", "payload": {"workers": [{"rank": 0, "host": "host", "pid": 1, "generation": 1}]}}]
    after = [{"event": "loaded", "payload": {"workers": [{"rank": 0, "host": "host", "pid": 1, "generation": 2, **change}]}}]
    with pytest.raises(check.ParityError, match="same workers"):
        collect.worker_continuity(before, after)
