"""CPU-only configuration exercises real tokenizer serialization and bindings."""
import argparse
from importlib import import_module
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest
import yaml

from prelude_hub.composition import load_adapters
from prelude_hub.cli import SCHEMAS
from prelude_hub.consumer import MARKER
from prelude_hub.data import canonicalize
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.pinned_files import file_entry
from prelude_hub.preparation import build_tokenizer


PATH = Path(__file__).parents[1] / "configure.py"
SPEC = importlib.util.spec_from_file_location("gpu_configure", PATH)
configure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(configure)


@pytest.fixture
def inputs(tmp_path):
    runtime = {"schema_version": 1, "dtype": "float32", "model": {"kind": "synthetic_gpt2",
        "vocab_size": 512, "hidden_size": 32, "layers": 1, "heads": 4},
        "packages": {"torch": "2.9.0a0", "transformers": "5.2.0", "accelerate": "1.12.0"}}
    path = tmp_path / "model-runtime.yaml"
    path.write_text(yaml.safe_dump(runtime))
    args = configure.parser().parse_args(["--output", str(tmp_path / "bindings"), "--model-runtime", str(path)])
    return args, runtime


@pytest.fixture
def prelude(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocabulary = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<|im_start|>": 3, "<|im_end|>": 4, "<unk>": 5}
    vocabulary.update({value: index + 6 for index, value in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>",
        unk_token="<unk>", additional_special_tokens=["<|im_start|>", "<|im_end|>"], model_max_length=1_000_000)
    directory = tmp_path / "tokenizer-input"
    tokenizer.save_pretrained(directory)
    template = tmp_path / "upstream.jinja"
    template.write_text("{% set ns=namespace(last_query_index=-1) %}{% for message in messages %}{{ message.role }}"
                        + MARKER + "{{ message.content }}<|im_end|>{% endgeneration %}{% else %}{{ message.content }}{% endif %}{% endfor %}")
    return directory, template


def test_reference_bindings_load_with_natural_worker_commands_and_exact_runtime(inputs):
    from transformers import AutoTokenizer
    args, runtime = inputs
    result = configure.configure(args)
    ports = load_adapters(args.output / "adapters.yaml")
    assert ports["trainer"].argv == tuple(SCHEMAS["gpu-adapters"]["training"]["command"])
    assert ports["evaluator"].argv == tuple(SCHEMAS["gpu-adapters"]["evaluation"]["command"])
    assert result["runtime_revision"] == digest(runtime["packages"])
    assert result["runtime_revision_basis"] == "declared_exact_worker_package_pins"
    assert result["model_files_reverified"] is False
    tokenizer = AutoTokenizer.from_pretrained(args.output / "tokenizer", local_files_only=True)
    assert result["tokenizer"] == digest(tokenizer.backend_tokenizer.to_str())
    assert result["tokenizer"] == digest(build_tokenizer().backend_tokenizer.to_str())
    assert result["template"] == digest((args.output / "effective-template.jinja").read_text())
    assert "site" not in yaml.safe_load((args.output / "adapters.yaml").read_text())
    assert json.loads((args.output / "configured.json").read_text()) == result
    assert (args.output / "runtime-revision.txt").read_text().strip() == result["runtime_revision"]


@pytest.mark.parametrize("port,options", [
    ("trainer", ["runtime", "request", "output"]),
    ("evaluator", ["request", "output", "checkpoint", "checkpoint-directory", "tokenizer", "tokenizer-manifest"]),
])
def test_generated_commands_parse_actual_worker_arguments_without_starting_workers(inputs, monkeypatch, port, options):
    args, _ = inputs
    configure.configure(args)
    command = load_adapters(args.output / "adapters.yaml")[port].argv
    module = import_module(command[2])
    parse = argparse.ArgumentParser.parse_args

    class ParsedSuccessfully(Exception):
        pass

    def stop_after_parse(parser, *values, **kwargs):
        parse(parser, *values, **kwargs)
        raise ParsedSuccessfully

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parse)
    with pytest.raises(ParsedSuccessfully):
        module.main([*command[3:], *[value for option in options for value in ("--" + option, "unused")]])


def test_prelude_preserves_source_files_and_binds_effective_evaluation_template(inputs, prelude):
    args, _ = inputs
    args.tokenizer, args.prelude_template = prelude
    before = {p.name: p.read_bytes() for p in args.tokenizer.iterdir()}
    result = configure.configure(args)
    assert {p.name: p.read_bytes() for p in args.tokenizer.iterdir()} == before
    assert (args.output / "upstream-template.jinja").read_bytes() == args.prelude_template.read_bytes()
    assert (args.output / "effective-template.jinja").read_bytes() != args.prelude_template.read_bytes()
    ports = load_adapters(args.output / "adapters.yaml")
    rows = canonicalize([{"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]}])
    prepared = ports["preparer"].prepare(rows)
    assert prepared["receipt"]["template"] == result["template"]
    assert prepared["receipt"]["tokenizer"] == result["tokenizer"]
    assert digest(ports["evaluator"].template.read_text()) == result["template"]


@pytest.mark.parametrize("verify", [False, True])
def test_local_model_paths_are_bound_without_changing_scientific_identity(inputs, tmp_path, verify):
    args, runtime = inputs
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"fixture":true}')
    (model / "weights.safetensors").write_bytes(b"synthetic test bytes, never model weights")
    runtime["model"] = {"kind": "local_pretrained", "path": "model", "revision": "a" * 40,
                        "files": {p.name: file_entry(p) for p in model.iterdir()}}
    args.model_runtime.write_text(yaml.safe_dump(runtime))
    args.verify_model_files = verify
    result = configure.configure(args)
    saved = yaml.safe_load((args.output / "runtime.yaml").read_text())
    assert saved["model"]["path"] == str(model)
    assert result["runtime_identity"] == digest(configure.runtime_identity(runtime))
    assert result["model_files_reverified"] is verify


@pytest.mark.parametrize("change", ["existing", "output-link", "tokenizer-only", "template-only", "packer-python-only",
                                   "packer-source-only", "interpreter-path", "packages", "vocabulary", "inside-tokenizer"])
def test_invalid_inputs_do_not_publish_partial_bindings(inputs, prelude, change):
    args, runtime = inputs
    if change == "existing":
        args.output.mkdir()
    elif change == "output-link":
        args.output.symlink_to(prelude[0])
    elif change == "tokenizer-only":
        args.tokenizer = prelude[0]
    elif change == "template-only":
        args.prelude_template = prelude[1]
    elif change == "packer-python-only":
        args.packer_python = Path(sys.executable)
    elif change == "packer-source-only":
        args.packer_source = prelude[0]
    elif change == "interpreter-path":
        args.python = "/container-only/python"
    elif change == "packages":
        del runtime["packages"]
        args.model_runtime.write_text(yaml.safe_dump(runtime))
    elif change == "vocabulary":
        runtime["model"]["vocab_size"] = 1
        args.model_runtime.write_text(yaml.safe_dump(runtime))
    else:
        args.tokenizer, args.prelude_template = prelude
        args.output = args.tokenizer / "generated"
    with pytest.raises(HubError, match="GPU_CONFIGURE"):
        configure.configure(args)
    assert not (args.output / "adapters.yaml").exists()
    assert not list(args.output.parent.glob(".gpu-configure-*"))


@pytest.mark.parametrize("kind", ["empty", "empty-file", "link", "nested", "fifo"])
def test_tokenizer_inventory_only_accepts_named_regular_nonempty_files(tmp_path, kind):
    directory = tmp_path / "inventory"
    directory.mkdir()
    if kind == "empty-file":
        (directory / "empty").touch()
    elif kind == "link":
        (directory / "outside").symlink_to(tmp_path / "absent")
    elif kind == "nested":
        (directory / "sub").mkdir()
        (directory / "sub" / "file").write_text("tokenizer fixture")
        assert set(configure._manifest(directory)) == {"sub/file"}
        return
    elif kind == "fifo":
        import os
        os.mkfifo(directory / "pipe")
    with pytest.raises(HubError):
        configure._manifest(directory)


@pytest.fixture
def packer(tmp_path, monkeypatch):
    source = tmp_path / "packer"
    source.mkdir()
    (source / "uv.lock").write_text("synthetic packer lock")
    runtime = {"python": "3.14.0 (synthetic test)", "module_file": str(source / "training_data_packer/__init__.py"),
               "packages": {"training-data-packer": "0.0.0-test"}}
    values = {"commit": configure.UPSTREAM_REVISION, "dirty": "", "runtime": runtime}
    def command(argv, **kwargs):
        if argv[0] == "git":
            return values["commit"] if argv[1] == "rev-parse" else values["dirty"]
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        return json.dumps(values["runtime"])
    monkeypatch.setattr(configure, "_command", command)
    return source, values


def test_optional_packer_binds_clean_source_and_independent_cpu_runtime(inputs, packer):
    args, _ = inputs
    args.packer_python, args.packer_source = Path(sys.executable), packer[0]
    result = configure.configure(args)
    ports = load_adapters(args.output / "adapters.yaml")
    runtime = json.loads((args.output / "packer-runtime.json").read_text())
    assert ports["packager"].runtime_identity == digest(runtime)
    assert runtime["upstream_revision"] == configure.UPSTREAM_REVISION
    assert "module_file" not in runtime
    assert result["preparation"] == "reference-gpu-preparation@1"


@pytest.mark.parametrize("change", ["revision", "dirty", "python", "module", "gpu-package"])
def test_packer_mismatches_reject_without_publication(inputs, packer, change):
    args, _ = inputs
    source, values = packer
    args.packer_python, args.packer_source = Path(sys.executable), source
    if change == "revision":
        values["commit"] = "wrong"
    elif change == "dirty":
        values["dirty"] = " M producer.py"
    elif change == "python":
        values["runtime"]["python"] = "3.12.0"
    elif change == "module":
        values["runtime"]["module_file"] = "/unrelated/producer.py"
    else:
        values["runtime"]["packages"]["torch"] = "1.0"
    with pytest.raises(HubError, match="GPU_CONFIGURE"):
        configure.configure(args)
    assert not args.output.exists()


def test_command_boundary_and_errors(tmp_path, monkeypatch):
    assert configure._command([sys.executable, "-c", "print('local-runtime')"], cwd=tmp_path) == "local-runtime"
    for error in (OSError("missing"), subprocess.TimeoutExpired("probe", 30), subprocess.CalledProcessError(1, "probe")):
        def fail(*args, **kwargs):
            raise error
        monkeypatch.setattr(configure.subprocess, "run", fail)
        with pytest.raises(HubError, match="GPU_CONFIGURE_PACKER"):
            configure._command(["probe"])


def test_main_result_errors_and_entrypoint(inputs, capsys, monkeypatch):
    args, _ = inputs
    argv = ["--output", str(args.output), "--model-runtime", str(args.model_runtime)]
    assert configure.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["adapters"].endswith("adapters.yaml")
    assert configure.main(argv) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "GPU_CONFIGURE"
    args.output = args.output.parent / "malformed"
    args.model_runtime.write_text("[invalid")
    assert configure.main(["--output", str(args.output), "--model-runtime", str(args.model_runtime)]) == 2
    capsys.readouterr()
    def unreadable(args):
        raise OSError("unreadable local bytes")
    monkeypatch.setattr(configure, "configure", unreadable)
    assert configure.main(argv) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "GPU_CONFIGURE_INPUT"
    monkeypatch.setattr(sys, "argv", [str(PATH), *argv])
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(PATH), run_name="__main__")
    assert ended.value.code == 2
