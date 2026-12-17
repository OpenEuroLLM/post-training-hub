"""CPU contract fixtures deliberately fake generation; real GPU tests are separate."""
from copy import deepcopy
import ast
import copy
import json
from inspect import signature
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings

import pytest

from prelude_hub.errors import HubError
from prelude_hub.evaluation import make_protocol, validate_bundle
from prelude_hub import gpu_evaluation as evaluation
from prelude_hub.gpu_training import train
from prelude_hub.identity import digest
from test_gpu_training import request, runtime, fake_runner


class Tokenizer:
    backend_tokenizer = SimpleNamespace(to_str=lambda: "explicit fake tokenizer fixture")
    chat_template = "fixture template"
    unk_token_id = 0
    pad_token_id = 0

    def convert_tokens_to_ids(self, value):
        return {"<eos>": 2, "unknown": 0}.get(value)

    def __call__(self, value, **kwargs):
        return {"input_ids": [1] * len(value.split())}

    def decode(self, tokens, **kwargs):
        return "".join({2: "<eos>", 3: "2", 4: "wrong", 5: "<think>"}[token] for token in tokens)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        return "user " + messages[0]["content"]


def protocol():
    return make_protocol({"suite_role": "screen", "adapter": evaluation.ADAPTER,
        "code_revision": evaluation.code_revision(), "runtime_revision": "explicit-fake-runtime",
        "tokenizer": digest(Tokenizer.backend_tokenizer.to_str()), "template": "raw-prompt@1",
        "extractor": "literal-final-with-terminal-eos-removed@1", "scorer": "exact-match@1", "judge": "none",
        "sandbox": "no-tools", "uncertainty": "none-bounded-screen", "max_output_tokens": 2,
        "metrics": {"arithmetic": {"name": "exact_match", "units": "fraction"}},
        "items": [{"id": "one", "language": "en", "task": "arithmetic", "prompt": "1 + 1?", "expected": "2"}]})


@pytest.fixture
def inputs(tmp_path):
    result = train(request(), runtime(), tmp_path / "training", runner=fake_runner)
    checkpoint = result["checkpoint"]
    directory = tmp_path / "training" / checkpoint["runtime"]["checkpoint_directory"]
    req = {"checkpoint_id": checkpoint["checkpoint_id"], "lock_id": "lock", "data_build": "build",
           "simulation": False, "fault": None, "protocol": protocol()}
    return req, checkpoint, directory


def evaluate(inputs, generator, **kwargs):
    return evaluation.evaluate(*inputs, Tokenizer(), generator=generator, observed_runtime="explicit-fake-runtime", **kwargs)


def test_generation_receives_no_reference_and_scores_actual_output(inputs, tmp_path):
    def generate(ids, **kwargs):
        assert ids == [1, 1, 1]
        assert kwargs == {"max_new_tokens": 2, "eos_token_id": 2, "pad_token_id": 0}
        return [4, 2]
    result = evaluate(inputs, generate, evidence_path=tmp_path / "generation.json")
    assert result["attempts"][0]["score"] == 0
    assert result["attempts"][0]["raw_output"] == "wrong<eos>"
    assert result["attempts"][0]["channels"]["final"] == "wrong"
    assert validate_bundle(result)["eligible"] is True
    assert result["qualification_scope"] == "workflow"
    assert validate_bundle(result)["scientific_evidence"] is False
    traces = json.loads((tmp_path / "generation.json").read_text())
    assert traces["traces"][0]["output_ids"] == [4, 2]
    assert traces["synthetic_model"] is True
    matched = evaluate(inputs, lambda *args, **kwargs: [3, 2])
    assert matched["attempts"][0]["score"] == 1


def test_chat_template_and_truncation_are_explicit(inputs):
    inputs[0]["protocol"]["template"] = digest(Tokenizer.chat_template)
    result = evaluate(inputs, lambda *args, **kwargs: [3, 3])
    assert result["attempts"][0]["rendered_input"] == "user 1 + 1?"
    assert result["attempts"][0]["finish_reason"] == "length"
    assert result["attempts"][0]["score"] == 0
    inputs[0]["protocol"]["max_input_tokens"] = 1
    with pytest.raises(HubError, match="GPU_EVAL_LENGTH"):
        evaluate(inputs, lambda *args, **kwargs: [3, 2])


def test_unexpected_reasoning_is_retained_as_failure(inputs):
    result = evaluate(inputs, lambda *args, **kwargs: [5, 2])
    attempt = result["attempts"][0]
    assert attempt["raw_output"] == "<think><eos>"
    assert attempt["status"] == "failed" and attempt["score"] is None
    assert validate_bundle(result)["eligible"] is False


@pytest.mark.parametrize("tokens", [[], [3, 2, 3], [2, 3], [True], [3], [-1], "bad"])
def test_unknown_output_semantics_fail(inputs, tokens):
    with pytest.raises(HubError, match="GPU_EVAL_GENERATION"):
        evaluate(inputs, lambda *args, **kwargs: tokens)


@pytest.mark.parametrize("change", [{"simulation": True}, {"fault": "ignored"}, {"checkpoint_id": "wrong"}])
def test_request_binding(inputs, change):
    inputs[0].update(change)
    with pytest.raises(HubError, match="GPU_EVAL_REQUEST"):
        evaluate(inputs, lambda *args, **kwargs: [3, 2])


@pytest.mark.parametrize("change,code", [
    ({"retries_per_sample": 1}, "GPU_EVAL_PROFILE"),
    ({"runtime_revision": "changed"}, "GPU_EVAL_PROFILE"),
    ({"metrics": {"arithmetic": {"name": "faked", "units": "fraction"}}}, "GPU_EVAL_PROFILE"),
    ({"tokenizer": "changed"}, "GPU_EVAL_TOKENIZER"),
    ({"template": "changed"}, "GPU_EVAL_TOKENIZER"),
    ({"stops": []}, "GPU_EVAL_STOPS"),
    ({"stops": ["missing"]}, "GPU_EVAL_STOPS"),
    ({"stops": ["unknown"]}, "GPU_EVAL_STOPS"),
])
def test_unsupported_or_changed_protocol_rejected(inputs, change, code):
    inputs[0]["protocol"].update(deepcopy(change))
    with pytest.raises(HubError, match=code):
        evaluate(inputs, lambda *args, **kwargs: [3, 2])


def test_runtime_revision_is_native_package_pin(monkeypatch):
    monkeypatch.setattr(evaluation, "version", lambda name: "fixture-version:" + name)
    assert evaluation.runtime_revision() == digest({name: "fixture-version:" + name for name in ("torch", "transformers", "accelerate")})


def test_missing_template_and_padding_are_explicit_errors():
    tokenizer = Tokenizer()
    tokenizer.chat_template = None
    value = protocol()
    value["template"] = digest(None)
    with pytest.raises(HubError, match="GPU_EVAL_TOKENIZER"):
        evaluation.validate_profile(value, tokenizer, observed_runtime="explicit-fake-runtime")
    tokenizer.pad_token_id = None
    with pytest.raises(HubError, match="GPU_EVAL_STOPS"):
        evaluation.validate_profile(protocol(), tokenizer, observed_runtime="explicit-fake-runtime")


def test_evaluation_cli_retains_output_and_failure(inputs, tmp_path, monkeypatch, capsys):
    from prelude_hub.gpu_training import file_entry
    from prelude_hub.identity import canonical_json
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_text("explicit fake fixture")
    files = {"tokenizer.json": file_entry(tokenizer_dir / "tokenizer.json")}
    manifest = tmp_path / "files.json"
    manifest.write_bytes(canonical_json(files))
    request_path, checkpoint_path, output = (tmp_path / name for name in ("request.json", "checkpoint.json", "result.json"))
    request_path.write_bytes(canonical_json(inputs[0]))
    checkpoint_path.write_bytes(canonical_json(inputs[1]))
    fake_transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer()))
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(evaluation, "CheckpointGenerator", lambda *args: lambda *args, **kwargs: [3, 2])
    monkeypatch.setattr(evaluation, "runtime_revision", lambda: "explicit-fake-runtime")
    template = tmp_path / "template.jinja"
    template.write_text(Tokenizer.chat_template)
    argv = ["--request", str(request_path), "--output", str(output), "--checkpoint", str(checkpoint_path),
            "--checkpoint-directory", str(inputs[2]), "--tokenizer", str(tokenizer_dir), "--tokenizer-manifest", str(manifest),
            "--template", str(template)]
    assert evaluation.main(argv) == 0
    assert json.loads(output.read_text())["attempts"][0]["score"] == 1
    assert (tmp_path / "generation.json").is_file()
    assert evaluation.main(argv[:-2]) == 0
    output.unlink()
    manifest.write_text("{}")
    assert evaluation.main(argv) == 2
    assert not output.exists()
    assert "GPU_CHECKPOINT_FILES" in capsys.readouterr().out
    assert json.loads((tmp_path / "gpu-evaluation-failure.json").read_text())["code"] == "GPU_CHECKPOINT_FILES"


def test_real_transformers_generation_config_does_not_resurrect_model_defaults():
    """Run the installed upstream resolver itself without importing GPU modules.

    Reading its AST isolates this pure function from generation.utils' mandatory
    torch import. GenerationConfig and all resolver statements are real upstream
    code; the companion native-control test checks our generate() call opts out.
    """
    import transformers
    from packaging import version
    from transformers import GenerationConfig
    source = Path(transformers.__file__).parent / "generation/utils.py"
    tree = ast.parse(source.read_text())
    method = next(node for owner in tree.body if isinstance(owner, ast.ClassDef) and owner.name == "GenerationMixin"
                  for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "_prepare_generation_config")
    isolated = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    namespace = {"GenerationConfig": GenerationConfig, "copy": copy, "version": version, "warnings": warnings,
                 "logger": SimpleNamespace(warning_once=lambda *args, **kwargs: None)}
    exec(compile(ast.fix_missing_locations(isolated), str(source), "exec"), namespace)
    inherited = GenerationConfig(do_sample=True, num_beams=4, repetition_penalty=1.7,
        min_new_tokens=3, stop_strings=["UNDECLARED STOP"], bad_words_ids=[[8]], suppress_tokens=[9],
        forced_bos_token_id=7, forced_eos_token_id=6)
    inherited.transformers_version = "4.57.3"
    def generate_legacy(*, use_model_defaults=None, **kwargs):
        return kwargs
    def generate_current(**kwargs):
        return kwargs
    model = SimpleNamespace(generation_config=inherited)
    requested = GenerationConfig(max_new_tokens=8, do_sample=False, num_beams=1, eos_token_id=2, pad_token_id=0, use_cache=True)
    resolve = namespace["_prepare_generation_config"]
    unsafe, _ = resolve(model, requested)
    assert unsafe.stop_strings == ["UNDECLARED STOP"] and unsafe.repetition_penalty == 1.7
    if "use_model_defaults" in signature(resolve).parameters:
        assert unsafe.do_sample is True and unsafe.num_beams == 4
        model.generate = generate_legacy
    else:
        model.generate = generate_current
    exact, extras = resolve(model, requested, **evaluation.generation_options(model, requested))
    assert "use_model_defaults" not in extras
    expected = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "min_new_tokens": None,
        "stop_strings": None, "bad_words_ids": None, "suppress_tokens": None, "forced_bos_token_id": None,
        "forced_eos_token_id": None, "eos_token_id": 2, "pad_token_id": 0}
    for key, value in expected.items():
        assert getattr(exact, key, None) == value


def test_generation_default_opt_out_adapts_to_current_api_without_forwarding_unused_kwarg():
    model = SimpleNamespace(generate=lambda **kwargs: kwargs, generation_config={"bad_words_ids": [[1]]})
    config = {"do_sample": False}
    assert evaluation.generation_options(model, config) == {}
    assert model.generation_config == config and model.generation_config is not config
