"""Integrity and failure-path tests for native diagnostic export/evaluation."""

import errno
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from test_postflight import postflight, controller

sys.modules.setdefault("postflight", postflight)
spec = importlib.util.spec_from_file_location("interface_evaluate", Path(__file__).with_name("evaluate.py"))
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


def write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def evidence(tmp_path):
    run = tmp_path / "run"
    checkpoint = run / "checkpoints/checkpoint-16"
    checkpoint.mkdir(parents=True)
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (checkpoint / name).write_text(name)
    probe = tmp_path / "postflight"
    export = probe / "roundtrip"
    export.mkdir(parents=True)
    for name in ("config.json", "model.safetensors"):
        (export / name).write_bytes((checkpoint / name).read_bytes())
    collection = tmp_path / "collection"
    collection.mkdir()
    report = {"status": "completed", "native_frozen_source_matches": True,
              "attempt_workers": {"terminal_step_verified": True, "all_nodes_completed": True},
              "handoff_id": "handoff", "simulation": True, "run_directory": str(run),
              "files": controller.inventory(run)}
    report["collection_id"] = controller.identity(report)
    proof = {"schema_version": 1, "scope": "native_checkpoint_short_forward_roundtrip",
             "real_gpu_execution": True, "checkpoint_forward_finite": True,
             "checkpoint_roundtrip_logits_exact": True, "probe_dtype": "bfloat16",
             "collection_id": report["collection_id"], "handoff_id": "handoff", "simulation": True,
             "global_step": 16, "checkpoint": str(checkpoint),
             "checkpoint_files": controller.inventory(checkpoint), "roundtrip_files": controller.inventory(export)}
    write(collection / "report.json", report)
    write(probe / "postflight.json", proof)
    return SimpleNamespace(run=run, checkpoint=checkpoint, export=export, proof=proof, report=report,
                           postflight=probe / "postflight.json", collection=collection / "report.json",
                           output=tmp_path / "evaluation")


def test_export_binds_public_source_without_copying_optimizer_state(evidence):
    model, proof = evaluate.prepare_export(evidence.postflight, evidence.collection, evidence.output)
    assert proof == evidence.proof
    assert set(controller.inventory(model)) == {
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    provenance = controller.read(evidence.output / "export-provenance.json")
    assert provenance["collection_id"] == evidence.report["collection_id"]
    assert set(provenance["methods"].values()) == {"hardlink"}
    assert provenance["resume_claim"] == "No restoration check is performed by this evaluator."


def test_evaluation_export_preserves_unclassified_training(evidence):
    evidence.proof["simulation"] = evidence.report["simulation"] = None
    evidence.report["collection_id"] = controller.identity({k: v for k, v in evidence.report.items() if k != "collection_id"})
    evidence.proof["collection_id"] = evidence.report["collection_id"]
    write(evidence.collection, evidence.report)
    write(evidence.postflight, evidence.proof)
    _, proof = evaluate.prepare_export(evidence.postflight, evidence.collection, evidence.output)
    assert proof["simulation"] is None
    provenance = controller.read(evidence.output / "export-provenance.json")
    assert provenance["training_simulation"] is None


@pytest.mark.parametrize("change", [
    "schema", "scope", "gpu", "finite", "roundtrip", "dtype", "collection_id", "handoff",
    "simulation", "step", "checkpoint", "checkpoint_inventory", "failed_parent", "source_mismatch",
    "terminal_missing", "worker_incomplete", "export_bytes", "export_member", "export_symlink",
    "export_escape", "tokenizer_bytes", "tokenizer_symlink", "tokenizer_missing", "existing_output",
    "nested_output", "unknown_classification",
])
def test_invalid_evidence_never_starts_evaluation(evidence, change, tmp_path):
    p, r = evidence.proof, evidence.report
    if change == "schema":
        p["schema_version"] = True
    elif change == "scope":
        p["scope"] = "some_other_probe"
    elif change in {"gpu", "finite", "roundtrip"}:
        p[{"gpu": "real_gpu_execution", "finite": "checkpoint_forward_finite",
           "roundtrip": "checkpoint_roundtrip_logits_exact"}[change]] = False
    elif change == "dtype":
        p["probe_dtype"] = "float32"
    elif change == "collection_id":
        p["collection_id"] = "wrong"
    elif change == "handoff":
        p["handoff_id"] = "wrong"
    elif change == "simulation":
        p["simulation"] = False
    elif change == "step":
        p["global_step"] = True
    elif change == "checkpoint":
        p["checkpoint"] = str(tmp_path / "other")
    elif change == "checkpoint_inventory":
        p["checkpoint_files"] = {}
    elif change in {"failed_parent", "source_mismatch", "terminal_missing", "worker_incomplete", "unknown_classification"}:
        if change == "failed_parent":
            r["status"] = "failed"
        elif change == "source_mismatch":
            r["native_frozen_source_matches"] = False
        elif change == "unknown_classification":
            del r["simulation"]
        else:
            r["attempt_workers"][{"terminal_missing": "terminal_step_verified",
                                   "worker_incomplete": "all_nodes_completed"}[change]] = False
        r["collection_id"] = p["collection_id"] = controller.identity(
            {key: value for key, value in r.items() if key != "collection_id"})
    elif change == "export_bytes":
        (evidence.export / "model.safetensors").write_text("changed")
    elif change == "export_member":
        (evidence.export / "unexpected").write_text("extra")
    elif change in {"export_symlink", "tokenizer_symlink"}:
        target = tmp_path / "outside"
        target.write_text("outside")
        path = evidence.export / "model.safetensors" if change == "export_symlink" else evidence.checkpoint / "tokenizer.json"
        path.unlink()
        path.symlink_to(target)
    elif change == "export_escape":
        p["roundtrip_files"]["../outside"] = p["roundtrip_files"].pop("model.safetensors")
    elif change == "tokenizer_bytes":
        (evidence.checkpoint / "tokenizer.json").write_text("changed")
    elif change == "tokenizer_missing":
        (evidence.checkpoint / "tokenizer.json").unlink()
    elif change == "existing_output":
        evidence.output.mkdir()
    else:
        evidence.output = evidence.run / "new-output"
    write(evidence.postflight, p)
    write(evidence.collection, r)
    with pytest.raises(RuntimeError):
        evaluate.prepare_export(evidence.postflight, evidence.collection, evidence.output)
    assert not (evidence.output / "inference-export").exists()


def test_export_supports_another_filesystem_but_does_not_hide_permissions(evidence, monkeypatch):
    def cross_device(*args):
        raise OSError(errno.EXDEV, "different filesystem")
    monkeypatch.setattr(evaluate.os, "link", cross_device)
    model, _ = evaluate.prepare_export(evidence.postflight, evidence.collection, evidence.output)
    assert (model / "model.safetensors").read_bytes() == (evidence.export / "model.safetensors").read_bytes()
    assert set(controller.read(evidence.output / "export-provenance.json")["methods"].values()) == {"copy"}
    def denied(*args):
        raise PermissionError("no permission")
    monkeypatch.setattr(evaluate.os, "link", denied)
    with pytest.raises(PermissionError):
        evaluate.link_or_copy(evidence.export / "model.safetensors", evidence.output / "forbidden")


def test_native_case_names_bf16_and_the_explicit_round(tmp_path):
    case = evaluate.author_case(tmp_path, tmp_path / "model", "sha256:model", "20261218-tw-startup")
    assert case["round_id"] == "20261218-tw-startup"
    assert case["model_args"] == {"dtype": "bfloat16", "max_length": 64}
    assert case["simulation"] and case["subset_items"] == 2
    assert len((tmp_path / "inputs/data.jsonl").read_text().splitlines()) == 2
    with pytest.raises(RuntimeError, match="round"):
        evaluate.author_case(tmp_path, tmp_path / "model", "sha256:model", " ")


@pytest.mark.parametrize("change", [None, "process", "missing", "identity", "evidence", "score", "aggregate", "duplicate_results"])
def test_native_scores_keep_missing_items_and_mismatched_identity_visible(tmp_path, change):
    selected = {"identity": "model"}
    models = SimpleNamespace(validate=lambda *args, **kwargs: "model")
    report = {"process_succeeded": True, "model_identity": "model", "model_evidence": {"kind": "local_files"},
              "benchmarks": {"local-fixture": {"infra_loss_rate": 0, "per_problem": {"full": {"a": 1.0, "b": 0.0}}}}}
    result = {"results": {"bounded_checkpoint": {"acc,none": 0.5}}}
    if change == "process":
        report["process_succeeded"] = False
    elif change == "missing":
        report["benchmarks"]["local-fixture"]["infra_loss_rate"] = 0.5
    elif change == "identity":
        report["model_identity"] = "another"
    elif change == "evidence":
        report["model_evidence"]["kind"] = "endpoint"
    elif change == "score":
        report["benchmarks"]["local-fixture"]["per_problem"]["full"]["b"] = True
    elif change == "aggregate":
        result["results"]["bounded_checkpoint"]["acc,none"] = 1.0
    elif change == "duplicate_results":
        write(tmp_path / "results_second.json", result)
    write(tmp_path / "results_first.json", result)
    if change is None:
        assert evaluate.verify_scores(report, tmp_path, selected, models) == [1.0, 0.0]
    else:
        with pytest.raises(RuntimeError):
            evaluate.verify_scores(report, tmp_path, selected, models)


def test_gpu_admission_is_not_inferred_from_config(evidence):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 8))
    with pytest.raises(RuntimeError, match="exactly one allocated GPU"):
        evaluate.qualify(evidence.postflight, evidence.collection, evidence.output, "round",
                         torch=torch, models=None, routes=None)
    assert not evidence.output.exists()


@pytest.mark.parametrize('change', [None, 'postflight', 'collection', 'model', 'routes', 'helper'])
def test_qualification_keeps_receipts_and_executing_sources_fixed(evidence, monkeypatch, tmp_path, change):
    selected = {'identity': 'chosen'}
    native_model, native_routes = tmp_path / 'model.py', tmp_path / 'routes.py'
    native_model.write_text('model source')
    native_routes.write_text('route source')
    models = SimpleNamespace(inventory=lambda p: selected, validate=lambda *a, **kw: 'chosen',
                             __file__=str(native_model))
    original_pin = evaluate.pin
    mutated_helper = False
    def pin(path):
        value = original_pin(path)
        if mutated_helper and path.name == 'controller.py':
            return {**value, 'sha256': 'changed-helper'}
        return value
    monkeypatch.setattr(evaluate, 'pin', pin)
    def run(request, output):
        nonlocal mutated_helper
        output.mkdir()
        write(output / 'results_one.json', {'results': {'bounded_checkpoint': {'acc,none': 0.5}}})
        if change in {'postflight', 'collection'}:
            path = getattr(evidence, change)
            value = controller.read(path)
            value['global_step'] = 999
            write(path, value)
        elif change in {'model', 'routes'}:
            (native_model if change == 'model' else native_routes).write_text('changed')
        elif change == 'helper':
            mutated_helper = True
        return output
    report = {'process_succeeded': True, 'model_identity': 'chosen', 'model_evidence': {'kind': 'local_files'},
              'benchmarks': {'local-fixture': {'infra_loss_rate': 0, 'per_problem': {'full': {'a': 1.0, 'b': 0.0}}}}}
    routes = SimpleNamespace(prepare=lambda case: case, run=run, normalize=lambda path: report,
                             identity=controller.identity, file_identity=lambda path: controller.pin(Path(path)),
                             __file__=str(native_routes))
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                                get_device_name=lambda _: 'CPU double'))
    monkeypatch.setattr(evaluate.importlib.metadata, 'version', lambda _: 'test-double')
    if change is not None:
        with pytest.raises(RuntimeError, match='changed'):
            evaluate.qualify(evidence.postflight, evidence.collection, evidence.output, 'review',
                             torch=torch, models=models, routes=routes)
        assert not (evidence.output / 'qualification.json').exists()
    else:
        result = evaluate.qualify(evidence.postflight, evidence.collection, evidence.output, 'review',
                                  torch=torch, models=models, routes=routes)
        provenance = controller.read(evidence.output / 'export-provenance.json')
        assert result['postflight_pin'] == provenance['postflight_pin']
        assert result['collection_pin'] == provenance['collection_pin']
        assert result['simulation'] and not result['model_quality_claim']
