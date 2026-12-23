"""CPU tests of checkpoint evidence and peak-residency controls; no GPU claims."""

import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import weakref

import pytest

from test_controller import public_trial as public_trial, controller


spec = importlib.util.spec_from_file_location("interface_postflight", Path(__file__).with_name("postflight.py"))
postflight = importlib.util.module_from_spec(spec)
sys.modules.setdefault("controller", controller)
spec.loader.exec_module(postflight)


def reference(tmp_path, version=2, count=2):
    tokens = list(range(100))
    if version == 2:
        sidecar = tmp_path / "preparation-examples.jsonl"
        sidecar.write_text("".join(json.dumps({"input_ids": tokens}) + "\n" for _ in range(count)))
        value = {"schema_version": 2, "kind": "native_preparation_reference",
                 "examples_file": sidecar.name, "examples_pin": controller.pin(sidecar), "example_count": count}
        files = {sidecar.name: controller.pin(sidecar)}
    else:
        value = {"schema_version": 1, "examples": [{"input_ids": tokens}]}
        files = {}
    path = tmp_path / "preparation.json"
    path.write_text(json.dumps(value))
    files[path.name] = controller.pin(path)
    return {"files": files}


@pytest.mark.parametrize("version", [1, 2])
def test_short_reference_checks_complete_pin(tmp_path, version):
    manifest = reference(tmp_path, version)
    tokens, pin = postflight.reference_tokens(tmp_path, manifest, 7)
    assert tokens == list(range(7)) and pin == manifest["files"]["preparation.json"]
    path = tmp_path / ("preparation-examples.jsonl" if version == 2 else "preparation.json")
    with path.open("a") as stream:
        stream.write("\n")
    with pytest.raises(RuntimeError, match="bytes changed"):
        postflight.reference_tokens(tmp_path, manifest, 7)


@pytest.mark.parametrize("change", ["manifest_pin", "count", "escape", "symlink", "empty", "token", "schema"])
def test_reference_rejects_ambiguous_or_changed_inputs(tmp_path, change):
    handoff = tmp_path / "handoff"
    handoff.mkdir()
    manifest = reference(handoff)
    path = handoff / "preparation.json"
    value = controller.read(path)
    sidecar = handoff / "preparation-examples.jsonl"
    if change == "manifest_pin":
        manifest["files"][sidecar.name]["bytes"] += 1
    elif change == "count":
        value["example_count"] += 1
    elif change in ("escape", "symlink"):
        outside = tmp_path / "outside.jsonl"
        outside.write_bytes(sidecar.read_bytes())
        if change == "escape":
            value["examples_file"] = "../outside.jsonl"
        else:
            sidecar.unlink()
            sidecar.symlink_to(outside)
        manifest["files"][value["examples_file"]] = value["examples_pin"]
    elif change in ("empty", "token"):
        sidecar.write_text("" if change == "empty" else '{"input_ids":[true]}\n')
        value["examples_pin"] = manifest["files"][sidecar.name] = controller.pin(sidecar)
        value["example_count"] = 0 if change == "empty" else 1
    else:
        value["schema_version"] = 2.0
    path.write_text(json.dumps(value))
    manifest["files"][path.name] = controller.pin(path)
    with pytest.raises(RuntimeError):
        postflight.reference_tokens(handoff, manifest, 7)


@pytest.fixture
def completed_attempt(public_trial, request):
    nodes, gpus = getattr(request, "param", (2, 1))
    public_trial.evidence.rmdir()
    (public_trial.root / "fixture.json").write_text(json.dumps({"checkpoint_step": 100,
        "nodes": nodes, "gpus_per_node": gpus}))
    public_trial = controller.Trial(public_trial.hub, public_trial.root, "42", public_trial.source, timeout=5)
    result = public_trial.run()
    attempt = Path(result["resumed_attempt"])
    handoff = attempt / "handoff"
    run = public_trial.root / "outputs/native"
    config = {"training": {"max_steps": 200}, "slurm": {"num_nodes": nodes, "gpus_per_node": gpus}}
    (handoff / "config.yaml").write_text(json.dumps(config))
    manifest = {**reference(handoff), "schema_version": 2, "continuation": "resume",
                "parent_handoff_id": "first", "simulation": True, "run_directory": str(run)}
    manifest["files"]["config.yaml"] = controller.pin(handoff / "config.yaml")
    manifest["handoff_id"] = controller.identity(manifest)
    (handoff / "manifest.json").write_text(json.dumps(manifest))
    (run / "preparation-check.json").write_text(json.dumps({"exact_tokens_masks_and_labels": True,
        "reference_sha256": manifest["files"]["preparation.json"]["sha256"].removeprefix("sha256:")}))
    result = controller.read(attempt / "result.json")
    collection = Path(result["collection"])
    (collection / "handoff").mkdir()
    (collection / "handoff/manifest.json").write_bytes((handoff / "manifest.json").read_bytes())
    report = controller.read(collection / "report.json")
    report.update(handoff_id=manifest["handoff_id"], files=controller.inventory(run),
                  retained_files={"handoff/manifest.json": controller.pin(handoff / "manifest.json")})
    report["collection_id"] = controller.identity({key: value for key, value in report.items() if key != "collection_id"})
    (collection / "report.json").write_text(json.dumps(report))
    result["collection_id"] = report["collection_id"]
    (attempt / "result.json").write_text(json.dumps(result))
    return attempt, run


@pytest.mark.parametrize("completed_attempt", [(2, 1), (1, 8), (2, 8)], indirect=True)
def test_postflight_binds_checkpoint_reference_and_new_logs(completed_attempt):
    attempt, run = completed_attempt
    checkpoint, tokens, evidence = postflight.inspect_attempt(attempt, 100, 8)
    assert checkpoint == run / "checkpoints/checkpoint-200"
    assert tokens == list(range(8)) and evidence["probe_token_count"] == 8
    config = controller.read(attempt / "handoff/config.yaml")
    assert evidence["optimizer_fingerprints_ranks"] == config["slurm"]["num_nodes"] * config["slurm"]["gpus_per_node"]
    assert evidence["simulation"] is True and evidence["release_eligible"] is False
    assert "full-context capacity" in evidence["unverified"]


@pytest.mark.parametrize("classification", [None, False])
def test_postflight_preserves_nullable_source_classification(completed_attempt, classification):
    attempt, _ = completed_attempt
    manifest_path = attempt / "handoff/manifest.json"
    manifest = controller.read(manifest_path)
    if classification is None:
        del manifest["simulation"]
    else:
        manifest["simulation"] = classification
    manifest["handoff_id"] = controller.identity({k: v for k, v in manifest.items() if k != "handoff_id"})
    manifest_path.write_text(json.dumps(manifest))
    result = controller.read(attempt / "result.json")
    collection = Path(result["collection"])
    (collection / "handoff/manifest.json").write_bytes(manifest_path.read_bytes())
    report = controller.read(collection / "report.json")
    report.update(handoff_id=manifest["handoff_id"], simulation=classification)
    report["retained_files"]["handoff/manifest.json"] = controller.pin(manifest_path)
    report["collection_id"] = controller.identity({k: v for k, v in report.items() if k != "collection_id"})
    (collection / "report.json").write_text(json.dumps(report))
    result["collection_id"] = report["collection_id"]
    (attempt / "result.json").write_text(json.dumps(result))
    _, _, proof = postflight.inspect_attempt(attempt, 100, 8)
    assert proof["simulation"] is classification and proof["release_eligible"] is False


@pytest.mark.parametrize("change", ["checkpoint", "preparation", "log", "handoff", "missing_rank"])
def test_postflight_refuses_changed_evidence(completed_attempt, change):
    attempt, run = completed_attempt
    paths = {"checkpoint": run / "checkpoints/checkpoint-200/trainer_state.json",
             "missing_rank": run / "checkpoints/checkpoint-200/resume_check/rank1.json",
             "preparation": attempt / "handoff/preparation-examples.jsonl",
             "log": attempt / "training-logs/stdout-a-0.log",
             "handoff": attempt / "handoff/manifest.json"}
    if change == "missing_rank":
        paths[change].unlink()
    elif change == "handoff":
        value = controller.read(paths[change])
        value["simulation"] = False
        paths[change].write_text(json.dumps(value))
    else:
        with paths[change].open("a") as stream:
            stream.write("\n")
    with pytest.raises(RuntimeError):
        postflight.inspect_attempt(attempt, 100, 8)


def fake_runtime(*, finite=True, equal=True, positions=1, tokens=(1, 2, 3), missing=False, dtype="bf16", attention="sdpa"):
    events, living = [], weakref.WeakSet()
    class Tensor:
        shape = (1, positions, 32)
        def detach(self):
            return self
        def cpu(self):
            return self
        def float(self):
            return self
        def numpy(self):
            return self
        def tobytes(self):
            return b"small last-position logits"
    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert not living, "Two models are simultaneously resident"
            assert kwargs == {"local_files_only": True, "dtype": "bf16", "attn_implementation": "sdpa", "output_loading_info": True}
            events.append(("load", path))
            instance = cls()
            living.add(instance)
            instance.config = SimpleNamespace(_attn_implementation=attention)
            return instance, {"missing_keys": ["weights"] if missing else []}
        def parameters(self):
            return [SimpleNamespace(dtype=dtype, is_floating_point=lambda: True)]
        def to(self, device):
            assert device == "cuda"
            return self
        def eval(self):
            return self
        def __call__(self, *, input_ids, logits_to_keep):
            assert logits_to_keep == 1 and input_ids == [list(tokens)]
            events.append(("forward", logits_to_keep))
            return SimpleNamespace(logits=Tensor())
        def save_pretrained(self, destination):
            destination.mkdir()
            (destination / "model.safetensors").write_bytes(b"synthetic weights")
            events.append(("save", str(destination)))
    class NoGrad:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
        reset_peak_memory_stats=lambda: events.append(("reset", None)), max_memory_allocated=lambda: 100,
        empty_cache=lambda: events.append(("free", len(living))), get_device_name=lambda index: "CPU fake"),
        tensor=lambda tokens, device: tokens, bfloat16="bf16", no_grad=NoGrad,
        isfinite=lambda tensor: SimpleNamespace(all=lambda: finite), equal=lambda left, right: equal,
        __version__="fake", version=SimpleNamespace(hip=None))
    return torch, Model, events


def test_roundtrip_releases_first_model_before_loading_second(tmp_path):
    torch, model, events = fake_runtime()
    result = postflight.roundtrip(Path("checkpoint"), [1, 2, 3], tmp_path, torch=torch, model_class=model)
    assert [name for name, _ in events] == ["reset", "load", "forward", "save", "free", "reset", "load", "forward", "free"]
    assert all(value == 0 for name, value in events if name == "free")
    assert result["logits_to_keep"] == 1 and result["checkpoint_roundtrip_logits_exact"] is True


@pytest.mark.parametrize("kwargs,message", [({"finite": False}, "nonfinite"),
    ({"equal": False}, "changed fixed-input"), ({"positions": 3}, "exactly one position"), ({"missing": True}, "did not load cleanly"),
    ({"dtype": "fp32"}, "parameter dtype"), ({"attention": "eager"}, "attention implementation")])
def test_roundtrip_fails_closed(tmp_path, kwargs, message):
    torch, model, _ = fake_runtime(**kwargs)
    with pytest.raises(RuntimeError, match=message):
        postflight.roundtrip(Path("checkpoint"), [1, 2, 3], tmp_path, torch=torch, model_class=model)


def test_postflight_requires_one_visible_device(tmp_path):
    torch, model, _ = fake_runtime()
    torch.cuda.device_count = lambda: 8
    with pytest.raises(RuntimeError, match="exactly one allocated GPU"):
        postflight.roundtrip(Path("checkpoint"), [1, 2, 3], tmp_path, torch=torch, model_class=model)


def test_cli_retains_probe_inputs_and_runtime_result(completed_attempt, tmp_path, monkeypatch, capsys):
    attempt, _ = completed_attempt
    output = tmp_path / "postflight-output"
    torch, model, _ = fake_runtime(tokens=range(8))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=model))
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setattr(sys, "argv", ["postflight.py", "--attempt", str(attempt),
        "--output", str(output), "--resume-step", "100", "--probe-tokens", "8"])
    postflight.main()
    result = controller.read(output / "postflight.json")
    assert result["simulation"] is True and result["scheduler"]["SLURM_JOB_ID"] == "42"
    assert result["worker_pin"] == controller.pin(Path(__file__).with_name("postflight.py"))
    assert result["checkpoint_roundtrip_logits_exact"] is True
    assert controller.read(output / "inputs.json")["probe_token_count"] == 8
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize("destination", ["existing", "run", "attempt"])
def test_cli_never_overwrites_evidence_or_changes_native_run(completed_attempt, tmp_path, monkeypatch, destination):
    attempt, run = completed_attempt
    output = {"existing": tmp_path, "run": run / "probe", "attempt": attempt / "probe"}[destination]
    monkeypatch.setattr(sys, "argv", ["postflight.py", "--attempt", str(attempt),
        "--output", str(output), "--resume-step", "100"])
    with pytest.raises(RuntimeError, match="new postflight|outside the original"):
        postflight.main()


def test_postflight_direct_entrypoint(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["postflight.py", "--help"])
    with pytest.raises(SystemExit) as exit:
        runpy.run_path(str(Path(__file__).with_name("postflight.py")), run_name="__main__")
    assert exit.value.code == 0


@pytest.mark.parametrize("continuation", ["fresh", "resume"])
def test_plain_roundtrip_does_not_claim_optimizer_restoration(completed_attempt, continuation):
    attempt, run = completed_attempt
    handoff = attempt / 'handoff'
    manifest = controller.read(handoff / 'manifest.json')
    manifest['continuation'] = continuation
    manifest['parent_handoff_id'] = 'first' if continuation == 'resume' else None
    manifest['handoff_id'] = controller.identity({k: v for k, v in manifest.items() if k != 'handoff_id'})
    (handoff / 'manifest.json').write_text(json.dumps(manifest))
    for step in (100, 200):
        for path in (run / f'checkpoints/checkpoint-{step}/resume_check').glob('*.json'):
            path.write_text('[]')
    result = controller.read(attempt / 'result.json')
    collection = Path(result['collection'])
    (collection / 'handoff/manifest.json').write_bytes((handoff / 'manifest.json').read_bytes())
    report = controller.read(collection / 'report.json')
    report.update(handoff_id=manifest['handoff_id'], parent_handoff_id=manifest['parent_handoff_id'],
                  files=controller.inventory(run),
                  retained_files={'handoff/manifest.json': controller.pin(handoff / 'manifest.json')})
    report['collection_id'] = controller.identity({k: v for k, v in report.items() if k != 'collection_id'})
    (collection / 'report.json').write_text(json.dumps(report))
    result['collection_id'] = report['collection_id']
    (attempt / 'result.json').write_text(json.dumps(result))
    checkpoint, tokens, evidence = postflight.inspect_attempt(attempt, None, 8)
    assert checkpoint.name == 'checkpoint-200' and tokens == list(range(8))
    assert evidence['native_resume_fingerprints_verified'] is False
    assert evidence['resume_claim'] is None and evidence['native_resume_check'] is None
    assert evidence['optimizer_fingerprints_ranks'] == 0
    assert 'weight/optimizer restoration not requested' in evidence['unverified']
    # Explicit recovery qualification remains strict, even if plain loading is allowed.
    with pytest.raises(RuntimeError, match='fingerprints|resumed handoff'):
        postflight.inspect_attempt(attempt, 100, 8)


def test_plain_roundtrip_requires_saved_trainer_step(completed_attempt):
    attempt, run = completed_attempt
    path = run / 'checkpoints/checkpoint-200/trainer_state.json'
    trainer = controller.read(path)
    trainer['global_step'] = 17
    path.write_text(json.dumps(trainer))
    result = controller.read(attempt / 'result.json')
    report_path = Path(result['collection']) / 'report.json'
    report = controller.read(report_path)
    report['files'] = controller.inventory(run)
    report['collection_id'] = controller.identity({k: v for k, v in report.items() if k != 'collection_id'})
    report_path.write_text(json.dumps(report))
    result['collection_id'] = report['collection_id']
    (attempt / 'result.json').write_text(json.dumps(result))
    with pytest.raises(RuntimeError, match='Saved trainer step'):
        postflight.inspect_attempt(attempt, None, 8)


@pytest.mark.parametrize('change', ['checkpoint_bytes', 'collection_identity', 'worker_source'])
def test_changed_source_during_forward_never_publishes_success(completed_attempt, tmp_path, monkeypatch, change):
    attempt, run = completed_attempt
    output = tmp_path / 'postflight-output'
    torch, model, _ = fake_runtime(tokens=range(8))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoModelForCausalLM=model))
    original = postflight.roundtrip
    worker = tmp_path / 'postflight.py'
    worker.write_text('initial worker source')
    (tmp_path / 'controller.py').write_text('initial controller source')
    monkeypatch.setattr(postflight, '__file__', str(worker))

    def racing_roundtrip(*args, **kwargs):
        result = original(*args, **kwargs)
        if change == 'checkpoint_bytes':
            with (run / 'checkpoints/checkpoint-200/trainer_state.json').open('a') as stream:
                stream.write('\n')
        elif change == 'worker_source':
            worker.write_text('changed worker source')
        else:
            saved = controller.read(attempt / 'result.json')
            path = Path(saved['collection']) / 'report.json'
            report = controller.read(path)
            report['review_note'] = 'Changed after GPU load'
            report['collection_id'] = controller.identity({k: v for k, v in report.items() if k != 'collection_id'})
            path.write_text(json.dumps(report))
            saved['collection_id'] = report['collection_id']
            (attempt / 'result.json').write_text(json.dumps(saved))
        return result

    monkeypatch.setattr(postflight, 'roundtrip', racing_roundtrip)
    monkeypatch.setattr(sys, 'argv', ['postflight.py', '--attempt', str(attempt),
                                    '--output', str(output), '--probe-tokens', '8'])
    with pytest.raises(RuntimeError, match='bytes differ|inputs changed|source changed'):
        postflight.main()
    assert (output / 'inputs.json').exists() and not (output / 'postflight.json').exists()


@pytest.mark.parametrize("classification", [True, False, None])
@pytest.mark.parametrize("change", [None, "tensor", "membership", "reference"])
def test_explicit_export_roundtrip_keeps_reference_separate_and_detects_drift(
        completed_attempt, tmp_path, monkeypatch, capsys, change, classification):
    attempt, run = completed_attempt
    export = tmp_path / "merged"
    export.mkdir()
    (export / "config.json").write_text('{"model_type":"synthetic"}')
    (export / "model.safetensors").write_bytes(b"synthetic merged weights")
    before = controller.inventory(export)
    output = tmp_path / "export-postflight"
    torch, model, events = fake_runtime(tokens=range(8))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=model))
    original = postflight.roundtrip
    inspect = postflight.inspect_attempt

    def classified_reference(*args):
        checkpoint, tokens, evidence = inspect(*args)
        return checkpoint, tokens, {**evidence, "simulation": classification}

    monkeypatch.setattr(postflight, "inspect_attempt", classified_reference)

    def forward(*args, **kwargs):
        result = original(*args, **kwargs)
        if change == "tensor":
            (export / "model.safetensors").write_bytes(b"changed merged weights")
        elif change == "membership":
            (export / "another.safetensors").write_bytes(b"unexpected")
        elif change == "reference":
            with (attempt / "handoff/preparation-examples.jsonl").open("a") as stream:
                stream.write("\n")
        return result

    monkeypatch.setattr(postflight, "roundtrip", forward)
    monkeypatch.setattr(sys, "argv", ["postflight.py", "--attempt", str(attempt),
        "--export", str(export), "--output", str(output), "--probe-tokens", "8"])
    if change:
        with pytest.raises(RuntimeError, match="inputs changed|bytes changed"):
            postflight.main()
        assert (output / "inputs.json").exists() and not (output / "postflight.json").exists()
        return
    postflight.main()
    result = controller.read(output / "postflight.json")
    assert [value for name, value in events if name == "load"] == [str(export), str(output / "roundtrip")]
    assert result["scope"] == "explicit_hf_export_short_forward_roundtrip"
    assert result["checkpoint_files"] == before and result["checkpoint"] == str(export)
    assert result["reference_attempt"]["checkpoint"] == str(run / "checkpoints/checkpoint-200")
    assert result["reference_attempt"]["simulation"] is classification
    assert result["simulation"] is (True if classification is True else None)
    assert result["checkpoint_roundtrip_logits_exact"] is True
    assert "export ancestry" in result["unverified"] and "trainer-logit agreement" in result["unverified"]
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize("selection", ["missing", "no_config", "output_inside"])
def test_explicit_export_rejects_invalid_selection_before_gpu(
        completed_attempt, tmp_path, monkeypatch, selection):
    attempt, _ = completed_attempt
    export = tmp_path / "export"
    output = tmp_path / "output"
    if selection != "missing":
        export.mkdir()
    if selection == "output_inside":
        (export / "config.json").write_text("{}")
        output = export / "readback"
    monkeypatch.setattr(sys, "argv", ["postflight.py", "--attempt", str(attempt),
        "--export", str(export), "--output", str(output)])
    with pytest.raises(RuntimeError, match="existing HF export|outside the export"):
        postflight.main()
    assert not output.exists()


@pytest.mark.parametrize("change", ["escape", "absolute", "missing", "directory_link", "bad_mapping",
                                    "empty_mapping", "adapter", "no_weights"])
def test_export_inventory_covers_all_loader_dependencies(tmp_path, change):
    export = tmp_path / "export"
    export.mkdir()
    (export / "config.json").write_text("{}")
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"outside weights")
    shard = "../outside.safetensors"
    if change == "absolute":
        shard = str(outside)
    elif change == "missing":
        shard = "missing.safetensors"
    elif change == "directory_link":
        (export / "linked").symlink_to(tmp_path, target_is_directory=True)
        shard = "linked/outside.safetensors"
    mapping = {"weight": shard}
    if change == "bad_mapping":
        mapping = [shard]
    elif change == "empty_mapping":
        mapping = {}
    if change == "adapter":
        (export / "adapter_config.json").write_text('{"base_model_name_or_path":"../outside"}')
    if change != "no_weights":
        (export / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(RuntimeError, match="shard|standalone HF|supported weights"):
        postflight.export_inventory(export)


@pytest.mark.parametrize("index", ["model.safetensors.index.json", "pytorch_model.bin.index.json"])
def test_export_inventory_pins_local_and_file_symlink_shards(tmp_path, index):
    export = tmp_path / "export"
    export.mkdir()
    (export / "config.json").write_text("{}")
    (export / "shards").mkdir()
    (export / "shards/one.safetensors").write_bytes(b"first shard")
    blob = tmp_path / "blob"
    blob.write_bytes(b"linked second shard")
    (export / "two.safetensors").symlink_to(blob)
    (export / index).write_text(json.dumps({"weight_map": {
        "first": "shards/one.safetensors", "second": "two.safetensors"}}))
    before = postflight.export_inventory(export)
    assert before["two.safetensors"] == controller.pin(blob)
    assert "shards/one.safetensors" in before
    blob.write_bytes(b"changed linked shard")
    assert postflight.export_inventory(export) != before
