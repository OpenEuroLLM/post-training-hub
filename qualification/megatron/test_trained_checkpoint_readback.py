"""CPU contract tests; native framework/process calls are explicitly shimmed."""

import contextlib
from dataclasses import dataclass
import json
from pathlib import Path
import runpy
import shutil
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import native_hf_export as worker
import trained_checkpoint_readback as probe


def model(root, value=1.0, *, dtype=torch.bfloat16, vocab=4, extra=None):
    root.mkdir(parents=True, exist_ok=True)
    config = {"model_type": "llama", "vocab_size": vocab, "dtype": "bfloat16", "rms_norm_eps": 1e-6,
              "tie_word_embeddings": False}
    probe.write_json(root / "config.json", config)
    weights = {
        name: torch.full((vocab, 2), value, dtype=dtype)
        for name in ("model.embed_tokens.weight", "lm_head.weight")
    }
    weights.update(extra or {})
    save_file(weights, root / "model.safetensors")
    return root


def verify(parent, first, second):
    return probe.verify_exports(parent, first, second, expected_keys=2, expected_vocab=4)


@pytest.fixture
def args(tmp_path):
    parent = model(tmp_path / "parent")
    checkpoint = tmp_path / "native-final"
    (checkpoint / "iter_0000004").mkdir(parents=True)
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("4\n")
    (checkpoint / "iter_0000004/weights.distcp").write_bytes(b"native checkpoint fixture")
    megatron, bridge = tmp_path / "megatron", tmp_path / "bridge"
    for root in (megatron, bridge):
        root.mkdir()
        (root / "source.py").write_text("# synthetic framework source\n")
    producer = tmp_path / "training-complete.json"
    source = megatron / "source.py"
    probe.write_json(
        producer,
        {
            "schema_version": 1,
            "kind": "megatron_comparison_training",
            "status": "completed",
            "completed_steps": 4,
            "simulation": True,
            "checkpoint": {"path": str(checkpoint), "iteration": 4},
            "source_model": {
                "path": str(parent),
                "weight_sha256": probe.file_hash(parent / "model.safetensors"),
            },
            "source_revisions": json.loads(
                Path(probe.__file__).with_name("provenance.json").read_text()
            )["source_repositories"],
            "observed_sources": {
                "native": {
                    "path": str(source),
                    "sha256": probe.file_hash(source),
                    "bytes": source.stat().st_size,
                }
            },
        },
    )
    complete = json.loads(producer.read_text())
    complete.update(
        world_size=8,
        layout={"TP": 1, "PP": 4, "DP": 2, "CP": 1},
        te_mode="stock",
        te_runtime_observations=[],
        rank_traces={},
    )
    for rank in range(8):
        path = tmp_path / f"rank-{rank}.jsonl"
        path.write_text('{"simulation":true}\n')
        complete["rank_traces"][str(rank)] = {
            "path": str(path),
            "sha256": probe.file_hash(path),
            "bytes": path.stat().st_size,
        }
    bind_parent_conversion(producer, complete)
    probe.write_json(producer, complete)
    return SimpleNamespace(
        checkpoint=checkpoint,
        hf_model=parent,
        training_complete=producer,
        megatron=megatron,
        bridge=bridge,
        output=tmp_path / "readback",
        steps=4,
        simulation=True,
    )


def bind_parent_conversion(producer, complete, **changes):
    path = producer.parent / "parent-conversion.json"
    probe.write_json(
        path,
        {
            "passed": True,
            "source_weight_shards": {
                "model.safetensors": complete["source_model"]["weight_sha256"]
            },
            **changes,
        },
    )
    complete["parent_checkpoint_receipt"] = {
        "path": str(path),
        "sha256": probe.file_hash(path),
        "bytes": path.stat().st_size,
    }


def fake_export(argv, directory):
    assert "iter_0000004" in argv[argv.index("--checkpoint") + 1]
    model(Path(argv[-1]), 2.0)
    fake_record(argv)
    return 0


def fake_record(argv):
    def value(name):
        return argv[argv.index("--" + name) + 1]

    record = {
        "schema_version": 1,
        "checkpoint": value("checkpoint"),
        "simulation": "--simulation" in argv,
        "module_origins": {
            "megatron_core": str(Path(value("megatron")) / "core.py"),
            "bridge_loader": str(Path(value("bridge")) / "loader.py"),
        },
        "runtime": {
            "torch_origin": str(Path(torch.__file__).resolve()),
            "torch_version": "fixture",
            "device_name": "simulated GPU",
            "hip": None,
            "cuda": None,
            "source_shadowed_torch": False,
        },
        "tokenizer": {"config": {"type": "synthetic"}, "inputs": {"fixture": "explicit shim"}},
    }
    probe.write_json(Path(value("output")) / "native-export.json", record)


def test_complete_readback(args):
    result = probe.run(args, launcher=fake_export, verifier=verify)
    assert result["passed"] and result["simulation"]
    assert len(result["exports"]) == 2
    assert result["verification"]["changed_from_parent"] == [
        "lm_head.weight",
        "model.embed_tokens.weight",
    ]
    assert result["verification"]["trained_exports"]["passed"]
    assert not result["verification"]["parent_comparison"]["passed"]
    assert "requires separate successful terminal" in result["terminal_execution"]
    assert json.loads((args.output / "result.json").read_text()) == result
    with pytest.raises(FileExistsError):
        probe.run(args, launcher=fake_export)


@pytest.mark.parametrize("declared_simulation", [True, False])
def test_two_fresh_native_workers_with_framework_shims(args, monkeypatch, declared_simulation):
    """Exercise real subprocess workers, shimming only the imported native APIs."""
    extra = {f"layer.{i}": torch.ones(1, dtype=torch.bfloat16) for i in range(397)}
    model(args.hf_model, vocab=262145, extra=extra)
    trained = model(args.output.parent / "trained-fixture", 2.0, vocab=262145, extra=extra)
    completion = json.loads(args.training_complete.read_text())
    completion["simulation"] = declared_simulation
    completion["source_model"]["weight_sha256"] = probe.file_hash(
        args.hf_model / "model.safetensors"
    )
    bind_parent_conversion(args.training_complete, completion)
    probe.write_json(args.training_complete, completion)
    # The worker prepends the native tree; only its fresh process imports this
    # fake Torch. The controller retains actual CPU Torch for tensor validation.
    files = {
        args.megatron
        / "torch.py": "from types import SimpleNamespace\nbfloat16 = 'bfloat16'\n__version__='simulation'\nversion=SimpleNamespace(hip=None,cuda=None)\ncuda = SimpleNamespace(device_count=lambda: 1,get_device_name=lambda _: 'CPU framework shim')\n",
        args.megatron / "megatron/core/__init__.py": "# explicit framework shim\n",
        args.megatron / "megatron/core/utils.py": "def unwrap_model(models): return models\n",
        args.bridge / "src/megatron/bridge/__init__.py": (
            "import json, os, shutil\nfrom pathlib import Path\nfrom types import SimpleNamespace\n"
            "class AutoBridge:\n"
            " hf_pretrained=SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=False))\n"
            " @classmethod\n"
            " def from_hf_pretrained(cls, *a, **kw): return cls()\n"
            " def save_hf_pretrained(self, models, output, strict):\n"
            "  assert strict and models[0].load_record['model_type'] == 'gpt'\n"
            "  assert models[0].config.share_embeddings_and_output_weights is False\n"
            "  shutil.copytree(os.environ['TEST_TRAINED_FIXTURE'], output)\n"
            "  Path(output).parent.joinpath('shim-load.json').write_text(json.dumps(models[0].load_record))\n"
        ),
        args.bridge / "src/megatron/bridge/training/model_load_save.py": (
            "import os\nfrom contextlib import nullcontext\nfrom types import SimpleNamespace\n"
            "def temporary_distributed_context(backend):\n"
            " assert backend == 'nccl'\n return nullcontext()\n"
            "def load_megatron_model(checkpoint, **kwargs):\n"
            " assert kwargs['skip_temp_dist_context']\n"
            " return [SimpleNamespace(config=SimpleNamespace(),share_embeddings_and_output_weights=False,\n"
            "  load_record=dict(kwargs, checkpoint=checkpoint, pid=os.getpid(), simulation=True))]\n"
            "def load_model_config(checkpoint):\n"
            " from types import SimpleNamespace\n"
            " return SimpleNamespace(),SimpleNamespace(tokenizer_model=os.environ['TEST_TRAINED_FIXTURE'],untie_embeddings_and_output_weights=True)\n"
        ),
        args.bridge / "src/megatron/bridge/training/mlm_compat/arguments.py": (
            "from dataclasses import dataclass\n"
            "@dataclass\nclass Config:\n tokenizer_model: str\n tokenizer_type: str='HuggingFaceTokenizer'\n"
            "def _tokenizer_config_from_args(args): return Config(args.tokenizer_model)\n"
        ),
    }
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    monkeypatch.setenv("TEST_TRAINED_FIXTURE", str(trained))
    result = probe.run(args)
    if not declared_simulation:
        assert not result["passed"] and result["exports"][0]["exit_code"] != 0
        assert "Torch is shadowed" in (args.output / "export-1/stderr.log").read_text()
        return
    assert result["passed"] and result["simulation"]
    records = [json.loads((args.output / f"export-{i}/shim-load.json").read_text()) for i in (1, 2)]
    assert records[0]["pid"] != records[1]["pid"]
    assert all(row["checkpoint"].endswith("iter_0000004") for row in records)
    assert all(row["simulation"] for row in records)
    assert all(
        json.loads((args.output / f"export-{i}/hf/native-export.json").read_text())["simulation"]
        for i in (1, 2)
    )


@pytest.mark.parametrize(
    "defect",
    ["stale", "nan", "inf", "different", "dtype", "shape", "config", "missing", "extra", "vocab"],
)
def test_tensor_failures(tmp_path, defect):
    parent = model(tmp_path / "parent")
    first, second = model(tmp_path / "first", 2), model(tmp_path / "second", 2)
    if defect == "stale":
        model(first)
        model(second)
    elif defect in ("nan", "inf"):
        model(first, float(defect))
        model(second, float(defect))
    elif defect == "different":
        model(second, 3)
    elif defect == "dtype":
        model(first, 2, dtype=torch.float32)
        model(second, 2, dtype=torch.float32)
    elif defect == "shape":
        model(first, 2, vocab=3)
        model(second, 2, vocab=3)
    elif defect == "config":
        for root in (first, second):
            config = json.loads((root / "config.json").read_text())
            config["rms_norm_eps"] = 1e-5
            probe.write_json(root / "config.json", config)
    elif defect == "missing":
        for root in (first, second):
            save_file(
                {"lm_head.weight": torch.ones(4, 2, dtype=torch.bfloat16)},
                root / "model.safetensors",
            )
    elif defect == "extra":
        for root in (first, second):
            model(root, 2, extra={"extra": torch.ones(1)})
    else:
        for root in (parent, first, second):
            config = json.loads((root / "config.json").read_text())
            config["vocab_size"] = 5
            probe.write_json(root / "config.json", config)
    assert not verify(parent, first, second)["passed"]


def test_wrong_expected_contract(tmp_path):
    parent, first, second = [
        model(tmp_path / name, value) for name, value in (("p", 1), ("a", 2), ("b", 2))
    ]
    assert not probe.verify_exports(parent, first, second)["passed"]
    for root in (parent, first, second):
        save_file(
            {"lm_head.weight": torch.tensor(1.0), "model.embed_tokens.weight": torch.tensor(1.0)},
            root / "model.safetensors",
        )
    assert not verify(parent, first, second)["passed"]


@pytest.mark.parametrize("artifact", ["config.json", "generation_config.json", "tokenizer.json"])
def test_full_export_artifact_equality(tmp_path, artifact):
    parent, first, second = [
        model(tmp_path / name, value) for name, value in (("p", 1), ("a", 2), ("b", 2))
    ]
    if artifact == "config.json":
        config = json.loads((second / artifact).read_text())
        config["eos_token_id"] = 12
        probe.write_json(second / artifact, config)
    else:
        (second / artifact).write_text('{"fixture": true}')
    result = verify(parent, first, second)
    assert result["trained_exports"]["passed"] and not result["passed"]


def test_parent_operational_config_is_not_export_identity(tmp_path):
    parent, first, second = [
        model(tmp_path / name, value) for name, value in (("p", 1), ("a", 2), ("b", 2))
    ]
    for root in (first, second):
        config = json.loads((root / "config.json").read_text())
        config["_name_or_path"] = "same-export-location"
        probe.write_json(root / "config.json", config)
    assert verify(parent, first, second)["passed"]


@pytest.mark.parametrize(
    "shard", ["../outside.safetensors", "/tmp/outside.safetensors", "model.bin", "link.safetensors"]
)
def test_unsafe_shards(tmp_path, shard):
    root = model(tmp_path / "model")
    (root / "link.safetensors").symlink_to(root / "model.safetensors")
    probe.write_json(root / "model.safetensors.index.json", {"weight_map": {"weight": shard}})
    with pytest.raises(ValueError, match="Unsafe"):
        probe.safe_weights(root)


def test_empty_shards(tmp_path):
    probe.write_json(tmp_path / "model.safetensors.index.json", {"weight_map": {}})
    with pytest.raises(ValueError, match="contain tensors"):
        probe.safe_weights(tmp_path)


def test_sharded_exports_and_wrong_index(tmp_path):
    parent, first, second = [
        model(tmp_path / name, value) for name, value in (("p", 1), ("a", 2), ("b", 2))
    ]
    for root in (first, second):
        mapping = {}
        for i, name in enumerate(("lm_head.weight", "model.embed_tokens.weight")):
            shard = f"model-{i}.safetensors"
            save_file({name: torch.full((4, 2), 2.0, dtype=torch.bfloat16)}, root / shard)
            mapping[name] = shard
        (root / "model.safetensors").unlink()
        probe.write_json(root / "model.safetensors.index.json", {"weight_map": mapping})
    assert verify(parent, first, second)["passed"]
    mapping["extra"] = "model-0.safetensors"
    probe.write_json(first / "model.safetensors.index.json", {"weight_map": mapping})
    with pytest.raises(ValueError, match="does not match"):
        probe.safe_weights(first)


def test_inventory(tmp_path):
    with pytest.raises(ValueError, match="Empty"):
        probe.inventory(tmp_path)
    (tmp_path / "source.py").write_text("actual source")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested/data.bin").write_bytes(b"data")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/ignored.py").write_text("ignored")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__/ignored.py").write_text("ignored")
    (tmp_path / "CLAUDE.md").symlink_to("AGENTS.md")
    (tmp_path / "skills").symlink_to("nonexistent-directory")
    assert list(probe.inventory(tmp_path, source=True)) == ["source.py"]
    with pytest.raises(ValueError, match="Symlink"):
        probe.inventory(tmp_path)
    (tmp_path / "link.py").symlink_to("source.py")
    with pytest.raises(ValueError, match="Symlink"):
        probe.inventory(tmp_path, source=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("kind", "other"),
        ("status", "failed"),
        ("completed_steps", 3),
        ("completed_steps", True),
        ("simulation", "false"),
        ("checkpoint", {"path": "/wrong", "iteration": 4}),
        ("source_model", {"path": "/wrong"}),
        ("source_revisions", {}),
        ("observed_sources", {}),
        ("observed_sources", []),
    ],
)
def test_completion_failures(args, field, value):
    completion = json.loads(args.training_complete.read_text())
    completion[field] = value
    probe.write_json(args.training_complete, completion)
    result = probe.run(args)
    assert not result["passed"] and not result["exports"]


@pytest.mark.parametrize(
    "defect",
    [
        "weight",
        "marker",
        "iteration",
        "symlink",
        "source_hash",
        "source_size",
        "source_relative",
        "source_symlink",
        "steps_zero",
        "steps_bool",
    ],
)
def test_identity_failures(args, defect):
    completion = json.loads(args.training_complete.read_text())
    if defect == "weight":
        completion["source_model"]["weight_sha256"] = "0" * 64
    elif defect == "marker":
        (args.checkpoint / "latest_checkpointed_iteration.txt").write_text("5")
    elif defect in ("iteration", "symlink"):
        iteration = args.checkpoint / "iter_0000004"
        iteration.rename(args.checkpoint / "other")
        if defect == "symlink":
            iteration.symlink_to("other", target_is_directory=True)
    elif defect == "source_hash":
        completion["observed_sources"]["native"]["sha256"] = "f" * 64
    elif defect == "source_size":
        completion["observed_sources"]["native"]["bytes"] += 1
    elif defect == "source_relative":
        completion["observed_sources"]["native"]["path"] = "source.py"
    elif defect == "source_symlink":
        link = args.megatron / "link.py"
        link.symlink_to("source.py")
        completion["observed_sources"]["native"]["path"] = str(link)
    elif defect == "steps_zero":
        args.steps = 0
    else:
        args.steps = True
    probe.write_json(args.training_complete, completion)
    with pytest.raises(ValueError):
        probe.validate_completion(args)


def test_explicit_other_iteration(args):
    args.steps = 7
    (args.checkpoint / "iter_0000004").rename(args.checkpoint / "iter_0000007")
    (args.checkpoint / "latest_checkpointed_iteration.txt").write_text("7")
    completion = json.loads(args.training_complete.read_text())
    completion["completed_steps"] = completion["checkpoint"]["iteration"] = 7
    probe.write_json(args.training_complete, completion)
    assert probe.validate_completion(args)[1].name == "iter_0000007"


@pytest.mark.parametrize(
    "fault",
    [
        "world_type",
        "world",
        "layout",
        "layout_type",
        "mode",
        "fallback_type",
        "stock_fallback",
        "rank_set",
        "rank_path",
        "parent_relative",
        "pin_keys",
        "pin_hash",
        "pin_size",
        "pin_size_type",
        "pin_empty",
        "symlink",
        "parent_failed",
        "parent_model",
        "parent_simulation",
    ],
)
def test_training_lineage_and_trace_contract(args, fault):
    complete = json.loads(args.training_complete.read_text())
    parent = complete["parent_checkpoint_receipt"]
    if fault == "world_type":
        complete["world_size"] = "8"
    elif fault == "world":
        complete["world_size"] = 1
    elif fault == "layout":
        complete["layout"]["PP"] = 2
    elif fault == "layout_type":
        complete["layout"]["TP"] = True
    elif fault == "mode":
        complete["te_mode"] = "unknown"
    elif fault == "fallback_type":
        complete["te_runtime_observations"] = {}
    elif fault == "stock_fallback":
        complete["te_runtime_observations"] = [{"kind": "te-wgrad-initial-state"}]
    elif fault == "rank_set":
        complete["rank_traces"].pop("7")
    elif fault == "rank_path":
        complete["rank_traces"]["0"]["path"] = "/different-attempt/rank-0.jsonl"
    elif fault == "parent_relative":
        parent["path"] = "parent-conversion.json"
    elif fault == "pin_keys":
        parent["extra"] = "unexpected"
    elif fault == "pin_hash":
        parent["sha256"] = "f" * 64
    elif fault == "pin_size":
        parent["bytes"] += 1
    elif fault == "pin_size_type":
        parent["bytes"] = True
    elif fault == "pin_empty":
        parent["bytes"] = 0
    elif fault == "symlink":
        path = Path(parent["path"])
        original = path.with_suffix(".original")
        path.rename(original)
        path.symlink_to(original)
    elif fault == "parent_failed":
        bind_parent_conversion(args.training_complete, complete, passed=False)
    elif fault == "parent_model":
        bind_parent_conversion(args.training_complete, complete, source_weight_shards={})
    else:
        bind_parent_conversion(args.training_complete, complete, simulation="true")
    probe.write_json(args.training_complete, complete)
    result = probe.run(args, launcher=fake_export, verifier=verify)
    assert not result["passed"] and not result["exports"]


def test_parent_simulation_propagates(args, monkeypatch):
    complete = json.loads(args.training_complete.read_text())
    complete["simulation"] = False
    bind_parent_conversion(args.training_complete, complete, simulation=True)
    probe.write_json(args.training_complete, complete)
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    result = probe.run(args)
    assert result["simulation"] and not result["passed"]


@pytest.mark.parametrize("phase", ["before_baseline", "during_export"])
def test_pinned_rank_trace_cannot_change(args, monkeypatch, phase):
    trace = args.training_complete.parent / "rank-0.jsonl"

    def mutate():
        trace.write_text('{"changed":true}\n')

    if phase == "before_baseline":
        original = probe.training_evidence

        def evidence(*a):
            result = original(*a)
            mutate()
            return result

        monkeypatch.setattr(probe, "training_evidence", evidence)

    def launcher(argv, directory):
        fake_export(argv, directory)
        if phase == "during_export":
            mutate()
        return 0

    result = probe.run(args, launcher=launcher, verifier=verify)
    assert not result["passed"] and "changed" in result["failure"]["message"]


def test_readback_retains_fallback_without_qualifying_it(args):
    complete = json.loads(args.training_complete.read_text())
    complete["te_mode"] = "lumi-bf16-wgrad"
    complete["te_runtime_observations"] = [{"kind": "te-wgrad-initial-state", "native_state": {}}]
    probe.write_json(args.training_complete, complete)
    result = probe.run(args, launcher=fake_export, verifier=verify)
    assert result["passed"] and result["simulation"]
    assert (
        result["training_complete"]["te_runtime_observations"]
        == complete["te_runtime_observations"]
    )


@pytest.mark.parametrize("phase", ["export", "verification", "receipt", "observed_source"])
def test_mutation(args, phase):
    if phase == "observed_source":
        external = args.output.parent / "training-control.py"
        external.write_text("external observed producer source")
        completion = json.loads(args.training_complete.read_text())
        completion["observed_sources"]["external"] = {
            "path": str(external),
            "sha256": probe.file_hash(external),
            "bytes": external.stat().st_size,
        }
        probe.write_json(args.training_complete, completion)

    def launch(argv, directory):
        code = fake_export(argv, directory)
        if phase == "export":
            (args.checkpoint / "iter_0000004/weights.distcp").write_bytes(b"mutated")
        return code

    def verifier(*paths):
        if phase == "verification":
            (args.bridge / "source.py").write_text("changed source")
        if phase == "receipt":
            args.training_complete.write_text("{}")
        if phase == "observed_source":
            external.write_text("changed external producer source")
        return verify(*paths)

    result = probe.run(args, launcher=launch, verifier=verifier)
    assert not result["passed"] and "changed" in result["failure"]["message"]


def test_before_export_mutation(args, monkeypatch):
    original = probe.inventory
    calls = 0

    def inventory(root, **kwargs):
        nonlocal calls
        calls += 1
        result = original(root, **kwargs)
        if calls == 5:
            result = {"changed": {}}
        return result

    monkeypatch.setattr(probe, "inventory", inventory)
    result = probe.run(args, launcher=fake_export)
    assert not result["passed"] and "before" in result["failure"]["message"]


@pytest.mark.parametrize("mutation", ["parent", "marker", "observed_source", "receipt"])
def test_baseline_remains_bound_to_validated_inputs(args, monkeypatch, mutation):
    original = probe.validate_completion

    def validate(*pos):
        result = original(*pos)
        if mutation == "parent":
            model(args.hf_model, 3.0)
        elif mutation == "marker":
            (args.checkpoint / "latest_checkpointed_iteration.txt").write_text("5")
        elif mutation == "observed_source":
            (args.megatron / "source.py").write_text("changed before initial inventory")
        else:
            args.training_complete.write_text("{}")
        return result

    monkeypatch.setattr(probe, "validate_completion", validate)
    result = probe.run(args, launcher=fake_export, verifier=verify)
    assert not result["passed"] and not result["exports"]
    assert "changed" in result["failure"]["message"]


def test_invalid_producer_preserves_simulation(args):
    completion = json.loads(args.training_complete.read_text())
    completion["status"] = "failed"
    probe.write_json(args.training_complete, completion)
    result = probe.run(args)
    assert not result["passed"] and result["simulation"]
    assert result["training_complete"] == completion


def test_non_object_producer_fails(args):
    probe.write_json(args.training_complete, [])
    result = probe.run(args)
    assert not result["passed"] and result["training_complete"] == []


def test_real_producer_does_not_set_worker_simulation(args, monkeypatch):
    completion = json.loads(args.training_complete.read_text())
    completion["simulation"] = False
    probe.write_json(args.training_complete, completion)
    # Preserve default adapter identities; intercept only subprocess invocation.
    invoked = []

    def subprocess_run(argv, **kwargs):
        invoked.append(argv)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(probe.subprocess, "run", subprocess_run)
    result = probe.run(args)
    assert not result["passed"] and not result["simulation"]
    assert "--simulation" not in invoked[0]


@pytest.mark.parametrize(
    "fault",
    [
        "schema",
        "checkpoint",
        "simulation",
        "relative_origin",
        "foreign_origin",
        "missing_runtime",
        "relative_torch",
        "torch_version",
        "device_name",
        "shadow_flag",
        "no_tokenizer",
    ],
)
def test_child_evidence_is_consumed(args, fault):
    def launch(argv, directory):
        fake_export(argv, directory)
        path = Path(argv[-1]) / "native-export.json"
        record = json.loads(path.read_text())
        if fault == "schema":
            record["schema_version"] = 2
        elif fault == "checkpoint":
            record["checkpoint"] = str(args.checkpoint / "iter_0000005")
        elif fault == "simulation":
            record["simulation"] = False
        elif fault == "relative_origin":
            record["module_origins"]["megatron_core"] = "core.py"
        elif fault == "foreign_origin":
            record["module_origins"]["bridge_loader"] = "/unrelated/loader.py"
        elif fault == "missing_runtime":
            del record["runtime"]
        elif fault == "relative_torch":
            record["runtime"]["torch_origin"] = "torch.py"
        elif fault == "torch_version":
            record["runtime"]["torch_version"] = ""
        elif fault == "device_name":
            record["runtime"]["device_name"] = ""
        elif fault == "shadow_flag":
            record["runtime"]["source_shadowed_torch"] = True
        else:
            record["tokenizer"]["config"] = {}
        probe.write_json(path, record)
        return 0

    result = probe.run(args, launcher=launch, verifier=verify)
    assert not result["passed"] and len(result["exports"]) == 1


@pytest.mark.parametrize("fault", ["no_gpu", "shadowed"])
def test_real_child_record_requires_actual_gpu_runtime(args, fault):
    args.output.mkdir()
    argv = []
    for name in ("checkpoint", "megatron", "bridge", "output"):
        argv += ["--" + name, str(getattr(args, name))]
    fake_record(argv)
    path = args.output / "native-export.json"
    record = json.loads(path.read_text())
    record["runtime"]["hip"] = "synthetic-test-runtime"
    if fault == "shadowed":
        record["runtime"]["torch_origin"] = str(args.megatron / "torch.py")
        record["runtime"]["source_shadowed_torch"] = True
    else:
        record["runtime"]["hip"] = None
    probe.write_json(path, record)
    with pytest.raises(ValueError, match="runtime"):
        probe.export_record(path, args, args.checkpoint, False)
    record["runtime"].update(
        torch_origin=str(Path(torch.__file__).resolve()),
        source_shadowed_torch=False,
        hip="synthetic-test-runtime",
    )
    probe.write_json(path, record)
    assert probe.export_record(path, args, args.checkpoint, False) == record


def test_tokenizer_differs_between_exports(args):
    def launch(argv, directory):
        fake_export(argv, directory)
        path = Path(argv[-1]) / "native-export.json"
        record = json.loads(path.read_text())
        record["tokenizer"]["config"]["attempt"] = directory.name
        probe.write_json(path, record)
        return 0

    result = probe.run(args, launcher=launch, verifier=verify)
    assert not result["passed"] and "tokenizer inputs differ" in result["failure"]["message"]


@pytest.mark.parametrize(
    "name",
    [
        "native_hf_export.py",
        "provenance.json",
        "verify_hf_roundtrip.py",
        "trained_checkpoint_readback.py",
    ],
)
def test_harness_mutations_are_detected(args, monkeypatch, name):
    original = probe.file_hash

    def launch(argv, directory):
        fake_export(argv, directory)
        monkeypatch.setattr(
            probe,
            "file_hash",
            lambda path: "changed" if Path(path).name == name else original(path),
        )
        return 0

    result = probe.run(args, launcher=launch, verifier=verify)
    assert not result["passed"] and "changed during" in result["failure"]["message"]


@pytest.mark.parametrize("mode", ["directory", "file", "no_args", "no_assets", "missing_assets"])
def test_native_tokenizer_config_and_asset_pins(args, monkeypatch, mode):
    @dataclass
    class Config:
        tokenizer_type: str = "HuggingFaceTokenizer"
        tokenizer_model: object = None
        vocab_file: object = None
        merge_file: object = None

    config = Config(tokenizer_model=args.hf_model)
    if mode == "file":
        config = Config(vocab_file=args.hf_model / "config.json")
    if mode == "no_assets":
        config = Config()
    if mode == "missing_assets":
        config.tokenizer_model = args.hf_model / "missing"
    module = ModuleType("megatron.bridge.training.mlm_compat.arguments")
    module._tokenizer_config_from_args = lambda _: config
    monkeypatch.setitem(sys.modules, module.__name__, module)
    loader = SimpleNamespace(
        load_model_config=lambda _: (None, None if mode == "no_args" else SimpleNamespace())
    )
    if mode in ("directory", "file"):
        record = worker.tokenizer_inputs(loader, args.checkpoint)
        assert record["config"]["tokenizer_type"] == "HuggingFaceTokenizer"
        assert record["inputs"]
    else:
        with pytest.raises((ValueError, FileNotFoundError)):
            worker.tokenizer_inputs(loader, args.checkpoint)


def test_failed_child_preserved(args):
    result = probe.run(args, launcher=lambda *_: 17)
    assert not result["passed"] and result["exports"][0]["exit_code"] == 17
    assert len(result["exports"]) == 1
    assert json.loads((args.output / "export-1/invocation.json").read_text())["exit_code"] == 17


def test_stale_exports_return_failed(args):
    def launch(argv, _):
        shutil.copytree(args.hf_model, Path(argv[-1]))
        fake_record(argv)
        return 0

    result = probe.run(args, launcher=launch, verifier=verify)
    assert not result["passed"] and "failure" not in result


def test_launch_retains_output_and_scrubs_distributed_env(tmp_path, monkeypatch):
    for key in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
    ):
        monkeypatch.setenv(key, "stale")
    code = "import os,sys; print(os.environ.get('RANK')); print('diagnostic',file=sys.stderr); sys.exit(7)"
    assert probe.launch_export([sys.executable, "-c", code], tmp_path) == 7
    assert (tmp_path / "stdout.log").read_text() == "None\n"
    assert (tmp_path / "stderr.log").read_text() == "diagnostic\n"


def test_probe_main(args, monkeypatch, capsys):
    argv = [
        str(item)
        for key in ("checkpoint", "hf_model", "training_complete", "megatron", "bridge", "output")
        for item in ("--" + key.replace("_", "-"), getattr(args, key))
    ]
    monkeypatch.setattr(probe, "run", lambda _: {"passed": True, "simulation": True})
    assert probe.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["simulation"]
    monkeypatch.setattr(probe, "run", lambda _: {"passed": False, "simulation": False})
    assert probe.main(argv) == 1


@pytest.fixture
def native_modules(args, monkeypatch):
    events = []
    monkeypatch.setattr(sys, "path", sys.path.copy())
    m = ModuleType("megatron")
    core = ModuleType("megatron.core")
    core.__file__ = str(args.megatron / "megatron/core/__init__.py")
    utils = ModuleType("megatron.core.utils")
    utils.unwrap_model = lambda models: models
    bridge = ModuleType("megatron.bridge")
    training = ModuleType("megatron.bridge.training")
    loader = ModuleType("megatron.bridge.training.model_load_save")
    loader.__file__ = str(args.bridge / "src/megatron/bridge/training/model_load_save.py")

    @contextlib.contextmanager
    def context(**kwargs):
        events.append(("context", kwargs))
        yield
        events.append(("cleanup", {}))

    def load(*pos, **kwargs):
        events.append(("load", pos, kwargs))
        return [SimpleNamespace(config=SimpleNamespace(), share_embeddings_and_output_weights=False)]

    def save(models, output, **kwargs):
        assert models[0].config.share_embeddings_and_output_weights is False
        events.append(("save", models, kwargs))
        output.mkdir()

    def from_hf(*pos, **kwargs):
        events.append(("from_hf", pos, kwargs))
        return SimpleNamespace(save_hf_pretrained=save,
                               hf_pretrained=SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=False)))

    loader.temporary_distributed_context = context
    loader.load_megatron_model = load
    loader.load_model_config = lambda _: (
        SimpleNamespace(), SimpleNamespace(untie_embeddings_and_output_weights=True)
    )
    bridge.AutoBridge = SimpleNamespace(from_hf_pretrained=from_hf)
    m.core = core
    m.bridge = bridge
    training.model_load_save = loader
    for module in (m, core, utils, bridge, training, loader):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "CPU framework shim")
    monkeypatch.setattr(
        worker,
        "tokenizer_inputs",
        lambda *_: {"config": {"type": "synthetic"}, "inputs": {"fixture": "shim"}},
    )
    return events, core, loader


def test_native_loader_contract(args, native_modules):
    events, _, _ = native_modules
    args.checkpoint = args.checkpoint / "iter_0000004"
    worker.export(args)
    assert [x[0] for x in events] == ["from_hf", "context", "load", "save", "cleanup"]
    assert events[0][2] == {"torch_dtype": torch.bfloat16, "trust_remote_code": False}
    assert events[1][1] == {"backend": "nccl"}
    assert events[2][1] == (str(args.checkpoint),)
    assert events[2][2] == {
        "model_type": "gpt",
        "skip_temp_dist_context": True,
        "mp_overrides": {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1,
            "params_dtype": torch.bfloat16,
            "pipeline_dtype": torch.bfloat16,
        },
    }
    assert events[3][1][0].share_embeddings_and_output_weights is False
    assert events[3][2] == {"strict": True}
    assert json.loads((args.output / "native-export.json").read_text())["checkpoint"] == str(
        args.checkpoint
    )


def embedding_case(args, native_modules, tied=False):
    _, _, loader = native_modules
    saved = SimpleNamespace()
    native_args = SimpleNamespace(untie_embeddings_and_output_weights=not tied)
    loader.load_model_config = lambda _: (saved, native_args)
    config = json.loads((args.hf_model / "config.json").read_text())
    config["tie_word_embeddings"] = tied
    probe.write_json(args.hf_model / "config.json", config)
    bridge = SimpleNamespace(hf_pretrained=SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=tied)))
    models = [SimpleNamespace(config=SimpleNamespace(), share_embeddings_and_output_weights=tied)
              for _ in range(2)]
    return loader, saved, native_args, bridge, models


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("present", [False, True])
def test_embedding_sharing_preserves_explicit_native_hf_agreement(args, native_modules, tied, present):
    loader, saved, _, bridge, models = embedding_case(args, native_modules, tied)
    field = "share_embeddings_and_output_weights"
    if present:
        setattr(saved, field, tied)
        for model in models:
            setattr(model.config, field, tied)
    sentinel_weights = [object(), object()]
    for model, weights in zip(models, sentinel_weights):
        model.weight = weights
    record = worker.bind_embedding_sharing(loader, args.checkpoint, args.hf_model, bridge, models)
    assert record["checkpoint_untie_embeddings_and_output_weights"] is not tied
    assert record["hf_tie_word_embeddings"] is tied
    assert record["bridge_tie_word_embeddings"] is tied
    assert record[field] is tied
    assert [chunk["config_field_was_present"] for chunk in record["chunks"]] == [present, present]
    for model, weights in zip(models, sentinel_weights):
        assert getattr(model, field) is tied and getattr(model.config, field) is tied
        assert model.weight is weights


@pytest.mark.parametrize("fault", [
    "saved_args_missing", "saved_flag_missing", "saved_flag_integer", "saved_flag_conflict",
    "hf_flag_missing", "hf_flag_integer", "bridge_flag_missing", "bridge_flag_integer", "bridge_conflict",
    "saved_config_conflict", "saved_config_integer", "models_empty", "model_not_list",
    "model_flag_missing", "model_flag_integer", "model_conflict", "model_config_missing",
    "model_config_conflict", "model_config_integer",
])
def test_embedding_sharing_rejects_unknowns_and_conflicts_before_mutation(args, native_modules, fault):
    loader, saved, native_args, bridge, models = embedding_case(args, native_modules)
    field = "share_embeddings_and_output_weights"
    if fault == "saved_args_missing":
        loader.load_model_config = lambda _: (saved, None)
    elif fault == "saved_flag_missing":
        del native_args.untie_embeddings_and_output_weights
    elif fault.startswith("saved_flag"):
        native_args.untie_embeddings_and_output_weights = 1 if fault.endswith("integer") else False
    elif fault.startswith("hf_flag"):
        config = {} if fault.endswith("missing") else {"tie_word_embeddings": 0}
        probe.write_json(args.hf_model / "config.json", config)
    elif fault == "bridge_flag_missing":
        del bridge.hf_pretrained.config.tie_word_embeddings
    elif fault.startswith("bridge"):
        bridge.hf_pretrained.config.tie_word_embeddings = 0 if fault.endswith("integer") else True
    elif fault.startswith("saved_config"):
        setattr(saved, field, 0 if fault.endswith("integer") else True)
    elif fault == "models_empty":
        models.clear()
    elif fault == "model_not_list":
        models = models[0]
    elif fault == "model_flag_missing":
        delattr(models[1], field)
    elif fault in ("model_flag_integer", "model_conflict"):
        setattr(models[1], field, 0 if fault.endswith("integer") else True)
    elif fault == "model_config_missing":
        del models[1].config
    else:
        setattr(models[1].config, field, 0 if fault.endswith("integer") else True)
    with pytest.raises(ValueError):
        worker.bind_embedding_sharing(loader, args.checkpoint, args.hf_model, bridge, models)
    if isinstance(models, list) and models:
        assert not hasattr(models[0].config, field)


@pytest.mark.parametrize("fault", ["no_gpu", "two_gpu", "core_origin", "bridge_origin"])
def test_native_worker_refuses_wrong_runtime(args, native_modules, monkeypatch, fault):
    events, core, loader = native_modules
    if fault in ("no_gpu", "two_gpu"):
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 0 if fault == "no_gpu" else 2)
    elif fault == "core_origin":
        core.__file__ = "/unrelated/megatron/core.py"
    else:
        loader.__file__ = "/unrelated/bridge/loader.py"
    with pytest.raises(ValueError):
        worker.export(args)
    assert events == []


@pytest.mark.parametrize("fault", ["shadowed", "cpu_runtime", "tokenizer_mutation"])
def test_native_worker_checks_runtime_and_tokenizer(args, native_modules, monkeypatch, fault):
    if fault == "shadowed":
        args.simulation = False
        monkeypatch.setattr(torch, "__file__", str(args.megatron / "torch.py"))
    elif fault == "cpu_runtime":
        args.simulation = False
    else:
        records = iter(
            [{"config": {"version": 1}, "inputs": {}}, {"config": {"version": 2}, "inputs": {}}]
        )
        monkeypatch.setattr(worker, "tokenizer_inputs", lambda *_: next(records))
    with pytest.raises(ValueError):
        worker.export(args)


def test_native_worker_real_runtime_path_is_distinct(args, native_modules, monkeypatch):
    args.simulation = False
    monkeypatch.setattr(torch.version, "hip", "CPU-test-mocked-runtime")
    worker.export(args)
    record = json.loads((args.output / "native-export.json").read_text())
    assert record["runtime"]["hip"] == "CPU-test-mocked-runtime"


def test_worker_main(args, native_modules):
    argv = [
        str(item)
        for key in ("megatron", "bridge", "hf_model", "checkpoint", "output")
        for item in ("--" + key.replace("_", "-"), getattr(args, key))
    ]
    argv.append("--simulation")
    assert worker.main(argv) == 0
    with pytest.raises(ValueError, match="must be new"):
        worker.main(argv)


@pytest.mark.parametrize("script", [worker, probe])
def test_script_help(script, monkeypatch):
    monkeypatch.setattr(sys, "argv", [script.__file__, "--help"])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(script.__file__, run_name="__main__")
