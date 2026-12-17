"""Authored plans and explicit native handoffs, without weights or submission."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from prelude_hub import campaign
from prelude_hub.cli import main
from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec, Site, SlurmShimBackend
from prelude_hub.identity import bytes_digest, digest
from prelude_hub.native_training import collect_training
from test_consumer import TEMPLATE, tokenizer as tokenizer


def write_yaml(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False))


@pytest.fixture
def inputs(tmp_path, tokenizer, monkeypatch):
    source = Path(__file__).parents[1] / "models/prelude/next"
    home = tmp_path / "model-home"
    shutil.copytree(source, home)
    shutil.copyfile(Path(__file__).parent / "fixtures/sft-handoff-v1.yaml", home / "configs/sft.yaml")
    model = yaml.safe_load((home / "model.yaml").read_text())
    model["chat_template"]["sha256"] = bytes_digest(TEMPLATE.encode())[7:]
    write_yaml(home / "model.yaml", model)
    for name in ("native", "model", "tokenizer", "run-output"):
        (tmp_path / name).mkdir()
    native = tmp_path / "native"
    (native / "scripts").mkdir()
    (native / "src/post_training").mkdir(parents=True)
    (native / "scripts/train.py").write_text("pass\n")
    (native / "src/post_training/config.py").write_text("# Fake boundary; no model loading\n")
    (tmp_path / "model/config.json").write_text("{}")
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    (tmp_path / "template.jinja").write_text(TEMPLATE)
    rows = [
        {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                        },
                    },
                }
            ],
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "<think>prior</think>Hei"},
                {"role": "user", "content": "Look up the answer"},
                {
                    "role": "assistant",
                    "content": "Calling",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": {"query": "ä snow"}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "42"},
                {"role": "assistant", "content": "Answer 42"},
            ],
        }
    ]
    (tmp_path / "source.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n")
    binding = {
        "schema_version": 1,
        "post_training_checkout": "native",
        "model_path": "model",
        "tokenizer_path": "tokenizer",
        "train_data": "source.jsonl",
        "chat_template": "template.jinja",
        "output_root": "run-output",
    }
    write_yaml(tmp_path / "bindings.yaml", binding)
    monkeypatch.setattr(
        campaign, "_git", lambda _, *args: campaign.REVISION if args[0] == "rev-parse" else ""
    )
    return home / "campaign.yaml", tmp_path / "bindings.yaml", tmp_path / "handoff"


def test_campaign_check_is_read_only_and_exposes_pending_owner_pins(
    inputs, monkeypatch, capsys, tmp_path
):
    path, _, _ = inputs
    monkeypatch.chdir(tmp_path)
    assert main(["campaign", "check", str(path)]) == 0
    text = capsys.readouterr().out
    assert (
        "OpenEuroLLM/post-training@dc94ffcd228b" in text and "pending" in text and "--json" in text
    )
    assert "{'repository':" not in text and not (tmp_path / ".hub").exists()
    assert main(["campaign", "check", str(path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["status"] == "authored_plan" and not result["ready_for_release"]
    assert len(result["files"]) == 7 and result["components"]["evaluation"]["pending"]
    assert not (tmp_path / ".hub").exists()


def test_workspace_resolves_all_relative_campaign_paths(inputs, capsys, tmp_path):
    path, binding, output = inputs
    assert (
        main(
            [
                "--workspace",
                str(tmp_path),
                "campaign",
                "check",
                str(path.relative_to(tmp_path)),
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)["result"]
    assert "proposals checked only for kind/version" in result["claim"]
    assert (
        main(
            [
                "--workspace",
                str(tmp_path),
                "campaign",
                "prepare",
                str(path.relative_to(tmp_path)),
                "--bindings",
                binding.name,
                "--output",
                output.name,
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["output"] == str(output)
    assert (output / "config.yaml").is_file() and not (tmp_path / ".hub").exists()


def test_prepare_preserves_each_target_tools_and_masks_and_no_runtime_state(
    inputs, capsys, monkeypatch, tmp_path
):
    path, binding, output = inputs
    monkeypatch.chdir(tmp_path)
    assert (
        main(
            ["campaign", "prepare", str(path), "--bindings", str(binding), "--output", str(output)]
        )
        == 0
    )
    assert "No training or submission performed" in capsys.readouterr().out
    config = yaml.safe_load((output / "config.yaml").read_text())
    assert config["offline"] is True and config["prefetch_assets"] is False
    assert config["data"]["datasets"][0]["path"] == str(output / "prepared.jsonl")
    assert config["logging"]["report_to"] == [] and config["deepspeed"] is None
    rows = [json.loads(line) for line in (output / "prepared.jsonl").read_text().splitlines()]
    prepared = json.loads((output / "preparation.json").read_text())
    assert len(rows) == len(prepared["examples"]) == 3
    assert [sum(m["supervise"] for m in row["messages"]) for row in rows] == [1, 1, 1]
    assert rows[-1]["messages"][1]["content"] == "Hei"
    assert rows[-1]["messages"][-2]["tool_call_id"] == "c1"
    assert json.loads(rows[-1]["messages"][3]["tool_calls"][0]["function"]["arguments"]) == {
        "query": "ä snow"
    }
    assert json.loads(rows[-1]["tools"])[0]["function"]["name"] == "lookup"
    assert [example["target_turn"] for example in prepared["examples"]] == [1, 3, 5]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["handoff_id"] == digest(
        {k: v for k, v in manifest.items() if k != "handoff_id"}
    )
    for name, pin in manifest["files"].items():
        raw = (output / name).read_bytes()
        assert pin == {"sha256": bytes_digest(raw), "bytes": len(raw)}
    assert manifest["runtime_qualified"] is manifest["release_eligible"] is False
    assert not Path(manifest["run_directory"]).exists() and not (tmp_path / ".hub").exists()
    before = (output / "manifest.json").read_bytes()
    with pytest.raises(HubError, match="never overwritten"):
        campaign.prepare_campaign(path, binding, output)
    assert (output / "manifest.json").read_bytes() == before


@pytest.mark.parametrize(
    "change",
    ["unknown", "absolute", "escape", "wrong_kind", "boolean_schema", "bad_name", "missing"],
)
def test_check_rejects_incoherent_authored_files(inputs, change):
    path, _, _ = inputs
    value = yaml.safe_load(path.read_text())
    if change == "unknown":
        value["surprise"] = True
    elif change == "absolute":
        value["model"] = str(path.parent / "model.yaml")
    elif change == "escape":
        value["model"] = "../model.yaml"
    elif change == "wrong_kind":
        value["kind"] = "experiment"
    elif change == "boolean_schema":
        value["schema_version"] = True
    elif change == "bad_name":
        value["name"] = "not a path/../name"
    else:
        value["model"] = "absent.yaml"
    write_yaml(path, value)
    with pytest.raises(HubError):
        campaign.check_campaign(path)


@pytest.mark.parametrize(
    "route,value",
    [
        (("owner", "revision"), "a" * 40),
        (("config", "backend"), "other"),
        (("config", "offline"), False),
        (("config", "prefetch_assets"), True),
        (("config", "logging", "report_to"), ["wandb"]),
        (("config", "model", "dtype"), "float32"),
        (("config", "training", "bf16"), False),
        (("config", "training", "max_steps"), True),
        (("config", "training", "learning_rate"), float("nan")),
        (("config", "training", "learning_rate"), 10**1000),
        (("config", "training", "learning_rate"), "0.1"),
        (("config", "training", "seed"), True),
        (("config", "training", "seed"), -1),
        (("config", "data", "seed"), 2**32),
        (("config", "training", "gradient_checkpointing"), "true"),
        (("config", "training", "use_liger_kernel"), 1),
        (("config", "model", "attn_implementation"), "unknown"),
        (("config", "sft", "truncated_span_action"), "ignore"),
        (("config", "checkpointing", "inference_checkpoint_steps"), False),
        (("config", "checkpointing", "inference_checkpoint_steps"), 0),
        (("config", "sft", "max_seq_length"), 0),
        (("config", "training", "effective_batch_size"), 2),
        (("config", "sft", "packing"), True),
        (("config", "accelerate", "use_deepspeed"), True),
        (("config", "sft", "assistant_only_loss"), True),
    ],
)
def test_check_rejects_unsupported_or_silently_overridden_science(inputs, route, value):
    path, _, _ = inputs
    training_path = path.parent / "configs/sft.yaml"
    training = yaml.safe_load(training_path.read_text())
    target = training
    for name in route[:-1]:
        target = target[name]
    target[route[-1]] = value
    write_yaml(training_path, training)
    with pytest.raises(HubError):
        campaign.check_campaign(path)


@pytest.mark.parametrize(
    "route,value",
    [
        (("revision",), "main"),
        (("tokenizer", "revision"), "main"),
        (("chat_template", "sha256"), "bad"),
        (("tokenizer", "extra"), 1),
    ],
)
def test_check_rejects_unpinned_assets(inputs, route, value):
    path, _, _ = inputs
    location = path.parent / "model.yaml"
    model = yaml.safe_load(location.read_text())
    target = model
    for name in route[:-1]:
        target = target[name]
    target[route[-1]] = value
    write_yaml(location, model)
    with pytest.raises(HubError):
        campaign.check_campaign(path)


def test_native_profile_accepts_explicit_data_seed_and_inference_checkpoints(inputs):
    path, _, _ = inputs
    training_path = path.parent / "configs/sft.yaml"
    training = yaml.safe_load(training_path.read_text())
    training["config"]["data"]["seed"] = 0
    training["config"]["checkpointing"]["inference_checkpoint_steps"] = 1
    write_yaml(training_path, training)
    assert campaign.check_campaign(path)["status"] == "authored_plan"


@pytest.mark.parametrize("change", ["schema", "empty", "missing", "format", "extra"])
def test_prepare_rejects_invalid_binding_without_output(inputs, change):
    path, binding, output = inputs
    value = yaml.safe_load(binding.read_text())
    if change == "schema":
        value["schema_version"] = True
    elif change == "empty":
        value["model_path"] = ""
    elif change == "missing":
        value["model_path"] = "absent"
    elif change == "format":
        target = binding.parent / "source.csv"
        target.write_text("a,b\n")
        value["train_data"] = target.name
    else:
        value["extra"] = 1
    write_yaml(binding, value)
    with pytest.raises(HubError):
        campaign.prepare_campaign(path, binding, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "change",
    [
        "dirty",
        "revision",
        "checkout",
        "model_empty",
        "large",
        "encoding",
        "json",
        "empty",
        "rows",
        "template",
    ],
)
def test_prepare_rejects_unqualified_local_inputs(inputs, monkeypatch, change):
    path, binding, output = inputs
    if change in {"dirty", "revision"}:
        monkeypatch.setattr(
            campaign,
            "_git",
            lambda _, *args: (
                "bad"
                if args[0] == ("status" if change == "dirty" else "rev-parse")
                else campaign.REVISION
                if args[0] == "rev-parse"
                else ""
            ),
        )
    elif change == "checkout":
        (binding.parent / "native/scripts/train.py").unlink()
    elif change == "model_empty":
        (binding.parent / "model/config.json").unlink()
    elif change == "template":
        (binding.parent / "template.jinja").write_text("changed")
    else:
        source = binding.parent / "source.jsonl"
        content = {
            "large": b"x" * (campaign.MAX_DATA_BYTES + 1),
            "encoding": b"\xff",
            "json": b"{broken",
            "empty": b"\n",
            "rows": b"{}\n" * 101,
        }[change]
        source.write_bytes(content)
    with pytest.raises(HubError):
        campaign.prepare_campaign(path, binding, output)
    assert not output.exists()


def test_jsonl_growth_is_bounded_after_stat(inputs, monkeypatch):
    path, binding, output = inputs
    source = binding.parent / "source.jsonl"
    original = Path.open
    monkeypatch.setattr(
        Path,
        "open",
        lambda p, *args, **kw: (
            BytesIO(b"x" * (campaign.MAX_DATA_BYTES + 1))
            if p == source and args == ("rb",)
            else original(p, *args, **kw)
        ),
    )
    with pytest.raises(HubError, match="grew beyond"):
        campaign.prepare_campaign(path, binding, output)


def test_export_checks_masks_against_qualified_preparation(inputs, monkeypatch):
    path, binding, output = inputs
    original = campaign.prepare_prelude

    def changed(*args, **kwargs):
        value = deepcopy(original(*args, **kwargs))
        value["examples"][0]["assistant_masks"][0] = 1
        return value

    monkeypatch.setattr(campaign, "prepare_prelude", changed)
    with pytest.raises(HubError, match="exact tokens and masks"):
        campaign.prepare_campaign(path, binding, output)


def test_atomic_handoff_publication_preserves_racing_output(inputs, monkeypatch):
    path, binding, output = inputs

    @contextmanager
    def racing(_):
        output.mkdir()
        (output / "other-user").write_text("preserved")
        yield

    monkeypatch.setattr(campaign, "_publication_lock", racing)
    with pytest.raises(HubError, match="Another publisher"):
        campaign.prepare_campaign(path, binding, output)
    assert (output / "other-user").read_text() == "preserved"
    assert not list(output.parent.glob(".pending-campaign-*"))


@pytest.mark.parametrize("collision", ["directory", "symlink"])
def test_execution_directory_collision_is_preserved(inputs, monkeypatch, collision):
    path, binding, output = inputs
    monkeypatch.setattr(campaign, "uuid4", lambda: type("Fixed", (), {"hex": "a" * 32})())
    name = yaml.safe_load(path.read_text())["name"] + "-" + "a" * 12 + ".execution"
    execution = binding.parent / "run-output" / name
    if collision == "directory":
        execution.mkdir()
        (execution / "keep").write_text("another writer")
    else:
        execution.symlink_to(binding.parent / "absent", target_is_directory=True)
    with pytest.raises(HubError, match="Execution directory already exists"):
        campaign.prepare_campaign(path, binding, output)
    assert (
        execution.is_symlink()
        if collision == "symlink"
        else (execution / "keep").read_text() == "another writer"
    )
    assert not output.exists() and not list(output.parent.glob(".pending-campaign-*"))


@pytest.mark.parametrize("external_writer", [False, True])
def test_failed_publication_removes_only_its_empty_execution_directory(
    inputs, monkeypatch, external_writer
):
    path, binding, output = inputs

    def fail_publication(stage, destination):
        command = json.loads((stage / "command.json").read_text())
        if external_writer:
            (Path(command["cwd"]) / "keep").write_text("another writer")
        raise OSError("publication failed")

    monkeypatch.setattr(campaign.os, "rename", fail_publication)
    with pytest.raises(OSError, match="publication failed"):
        campaign.prepare_campaign(path, binding, output)
    remaining = list((binding.parent / "run-output").iterdir())
    if external_writer:
        assert len(remaining) == 1 and (remaining[0] / "keep").read_text() == "another writer"
    else:
        assert not remaining
    assert not output.exists() and not list(output.parent.glob(".pending-campaign-*"))


def test_execution_output_cannot_be_inside_native_checkout(inputs):
    path, binding, output = inputs
    value = yaml.safe_load(binding.read_text())
    value["output_root"] = value["post_training_checkout"]
    write_yaml(binding, value)
    with pytest.raises(HubError, match="output_root outside"):
        campaign.prepare_campaign(path, binding, output)
    assert not output.exists()


def test_git_boundary_success_and_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kw: " expected\n")
    assert campaign._git(tmp_path, "rev-parse", "HEAD") == "expected"

    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "check_output", failed)
    with pytest.raises(HubError, match="CAMPAIGN_CHECKOUT"):
        campaign._git(tmp_path, "rev-parse", "HEAD")


@pytest.mark.parametrize("flag", ["--state", "--adapters", "--allocation"])
def test_campaign_rejects_execution_flags_without_creating_store(inputs, capsys, tmp_path, flag):
    path, _, _ = inputs
    assert (
        main(
            [
                "campaign",
                "check",
                str(path),
                "--workspace",
                str(tmp_path),
                flag,
                "irrelevant",
                "--json",
            ]
        )
        == 2
    )
    response = json.loads(capsys.readouterr().out)
    assert response["ok"] is False and response["error"]["code"] == "USAGE"
    assert not (tmp_path / ".hub").exists()


@pytest.fixture
def native_launcher(inputs, tmp_path):
    path, binding, output = inputs
    campaign.prepare_campaign(path, binding, output)
    native = tmp_path / "native"
    registry = native / "src/post_training/chat_templates"
    registry.mkdir()
    (registry / "registry.py").write_text(
        "def register_chat_template(name, filename):\n import pathlib\n pathlib.Path(filename).read_text()\n assert name == 'hub-prelude-prefix'\n"
    )
    (native / "scripts/train.py").write_text("print('fake native boundary reached')\n")
    commands = tmp_path / "commands"
    commands.mkdir()
    git = commands / "git"
    git.write_text(
        f"#!{sys.executable}\nimport sys\nif 'rev-parse' in sys.argv: print({campaign.REVISION!r})\n"
    )
    git.chmod(0o755)
    env = {**os.environ, "PATH": str(commands) + os.pathsep + os.environ["PATH"]}
    # Shim only the launcher's direct torch import. Transformers continues to
    # use the real CPU tokenizer stack; this test suite does not require torch.
    runner = (
        "import builtins, os, runpy, sys, types\n"
        "count = int(os.environ.get('TEST_CUDA_COUNT', '1'))\n"
        "gpu = types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: count, is_available=lambda: count > 0))\n"
        "original_import = builtins.__import__\n"
        "def worker_import(name, globals=None, locals=None, fromlist=(), level=0):\n"
        " if name == 'torch' and globals and globals.get('__name__') == '__main__': return gpu\n"
        " return original_import(name, globals, locals, fromlist, level)\n"
        "builtins.__import__ = worker_import\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    args = [
        sys.executable,
        "-c",
        runner,
        str(output / "launch.py"),
        "--config",
        str(output / "config.yaml"),
    ]
    return args, env, output, git


def test_launcher_registers_template_and_refuses_existing_run(native_launcher):
    args, env, output, _ = native_launcher
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    assert result.returncode == 0 and "fake native boundary reached" in result.stdout
    manifest = json.loads((output / "manifest.json").read_text())
    Path(manifest["run_directory"]).mkdir()
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "does not authorize implicit resume" in result.stderr


def test_scheduler_files_use_separate_execution_directory_and_handoff_still_collects(
    native_launcher,
):
    args, env, output, _ = native_launcher
    command = json.loads((output / "command.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    execution = Path(command["cwd"])
    assert execution == Path(manifest["execution_directory"])
    run = Path(manifest["run_directory"])
    assert execution.parent == run.parent and execution.name == run.name + ".execution"
    assert execution.is_dir() and not list(execution.iterdir()) and not run.exists()
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    runner = execution / "test-worker.py"
    runner.write_text(args[2])
    site = Site.from_dict(
        {
            "schema_version": 1,
            "name": "native-test",
            "scheduler": "slurm-shim",
            "work_root": str(execution.parent),
            "storage_root": str(execution.parent),
            "environment": {"PATH": env["PATH"]},
        }
    )
    backend = SlurmShimBackend(site)
    receipt = backend.run(JobSpec(tuple([args[0], str(runner), *args[3:]]), execution))
    assert receipt["state"] == "completed" and "fake native boundary reached" in receipt["stdout"]
    assert len(list(execution.glob("submission-*.sh"))) == 1
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
    assert not list(Path(manifest["local_paths"]["post_training_checkout"]).glob("submission-*.sh"))
    result = collect_training(output, output.parent / "native-evidence")
    assert result["status"] == "missing" and result["handoff_id"] == manifest["handoff_id"]


@pytest.mark.parametrize(
    "changed",
    [
        "config.yaml",
        "prepared.jsonl",
        "preparation.json",
        "effective-template.jinja",
        "accelerate.yaml",
    ],
)
def test_launcher_rejects_changed_prepared_inputs(native_launcher, changed):
    args, env, output, _ = native_launcher
    with (output / changed).open("ab") as stream:
        stream.write(b"\n")
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "Prepared input changed: " + changed in result.stderr
    assert "native boundary reached" not in result.stdout


@pytest.mark.parametrize(
    "change",
    [
        "extra",
        "alternate_config",
        "revision",
        "dirty",
        "owned",
        "tokenizer_changed",
        "tokenizer_added",
    ],
)
def test_launcher_rejects_override_dirty_or_owned_execution(native_launcher, change):
    args, env, output, git = native_launcher
    manifest = json.loads((output / "manifest.json").read_text())
    lock = None
    if change == "extra":
        args += ["training.max_steps=999"]
    elif change == "alternate_config":
        args[-1] = str(output / "other.yaml")
    elif change in {"revision", "dirty"}:
        condition = "True" if change == "revision" else "'status' in sys.argv"
        git.write_text(
            f"#!{sys.executable}\nimport sys\nprint('bad' if {condition} else {campaign.REVISION!r})\n"
        )
    elif change == "owned":
        run_directory = Path(manifest["run_directory"])
        lock = (run_directory.parent / ("." + run_directory.name + ".handoff.lock")).open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        tokenizer_root = Path(manifest["local_paths"]["tokenizer_path"])
        name = "added.json" if change == "tokenizer_added" else "tokenizer_config.json"
        (tokenizer_root / name).write_text("{}")
    try:
        result = subprocess.run(args, env=env, capture_output=True, text=True)
    finally:
        if lock is not None:
            lock.close()
    assert result.returncode != 0 and "native boundary reached" not in result.stdout
    expected = {
        "extra": "exact command.json",
        "alternate_config": "exact command.json",
        "revision": "clean pinned",
        "dirty": "clean pinned",
        "owned": "already owned",
        "tokenizer_changed": "Tokenizer input changed",
        "tokenizer_added": "Tokenizer inventory changed",
    }
    assert expected[change] in result.stderr


def test_launcher_import_does_not_execute_spawn_child(native_launcher):
    _, env, output, _ = native_launcher
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1], run_name='__mp_main__'); print('child import safe')",
            str(output / "launch.py"),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout == "child import safe\n"


def test_launcher_refuses_worker_tokenizer_semantics_drift(native_launcher, tmp_path):
    args, env, _, _ = native_launcher
    worker = tmp_path / "worker"
    worker.mkdir()
    (worker / "transformers.py").write_text(
        "class AutoTokenizer:\n"
        " @classmethod\n"
        " def from_pretrained(cls, *args, **kwargs): return cls()\n"
        " def apply_chat_template(self, *args, **kwargs):\n"
        "  return {'input_ids': [-999], 'assistant_masks': []}\n"
    )
    result = subprocess.run(
        args, env={**env, "PYTHONPATH": str(worker)}, capture_output=True, text=True
    )
    assert result.returncode != 0 and "Worker tokenizer differs" in result.stderr
    assert "native boundary reached" not in result.stdout


def test_launcher_sets_offline_flags_before_transformers_import(native_launcher):
    args, env, output, _ = native_launcher
    manifest = json.loads((output / "manifest.json").read_text())
    native = Path(manifest["local_paths"]["post_training_checkout"])
    (native / "scripts/train.py").write_text(
        "import json, os\n"
        "from huggingface_hub.constants import HF_HUB_OFFLINE\n"
        "print(json.dumps({'cached_hf_offline': HF_HUB_OFFLINE, 'flags': {name: os.environ.get(name) "
        "for name in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE', 'WANDB_MODE')}}))\n"
    )
    inherited = {
        key: value
        for key, value in env.items()
        if key
        not in {"HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE", "WANDB_MODE"}
    }
    result = subprocess.run(args, env=inherited, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "cached_hf_offline": True,
        "flags": {
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "WANDB_MODE": "disabled",
        },
    }


@pytest.mark.parametrize("count", [0, 1, 8])
def test_launcher_requires_one_site_allocated_visible_gpu(native_launcher, count):
    args, env, _, _ = native_launcher
    result = subprocess.run(
        args, env={**env, "TEST_CUDA_COUNT": str(count)}, capture_output=True, text=True
    )
    if count == 1:
        assert result.returncode == 0 and "native boundary reached" in result.stdout
    else:
        assert result.returncode != 0 and "native boundary reached" not in result.stdout
        assert "requires exactly one available GPU" in result.stderr
        assert f"found {count} visible devices" in result.stderr
        assert "execution site to expose exactly one allocated device" in result.stderr


def test_launch_command_pins_accelerate_defaults(inputs):
    path, binding, output = inputs
    result = campaign.prepare_campaign(path, binding, output)
    argv = json.loads((output / "command.json").read_text())["argv"]
    assert argv == result["argv"]
    assert argv[argv.index("--config_file") + 1] == str(output / "accelerate.yaml")
    accelerate = yaml.safe_load((output / "accelerate.yaml").read_text())
    assert accelerate["distributed_type"] == "NO"
    assert accelerate["num_processes"] == accelerate["num_machines"] == 1
    assert accelerate["mixed_precision"] == "bf16" and accelerate["use_cpu"] is False


def test_prepare_preserves_unicode_line_separator_inside_json_string(inputs):
    path, binding, output = inputs
    source = binding.parent / "source.jsonl"
    row = {
        "messages": [
            {"role": "user", "content": "Hello\u2028world\u2029again\u0085end"},
            {"role": "assistant", "content": "Hello"},
        ]
    }
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n")
    result = campaign.prepare_campaign(path, binding, output)
    assert result["source_rows"] == result["prepared_examples"] == 1
    exported = json.loads((output / "prepared.jsonl").read_text())
    assert exported["messages"][0]["content"] == row["messages"][0]["content"]


@pytest.fixture
def indexed_checkout(inputs, monkeypatch):
    _, binding, _ = inputs
    native = binding.parent / "native"
    subprocess.run(["git", "init", "-q", str(native)], check=True)
    (native / ".gitignore").write_text("*.pyc\n__pycache__/\nignored.py\n*.so\n*.txt\n")
    subprocess.run(["git", "-C", str(native), "add", "."], check=True)
    monkeypatch.setattr(
        campaign,
        "_git",
        lambda root, *args: subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip(),
    )
    return native


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_checkout_rejects_hidden_index_flags(indexed_checkout, flag):
    subprocess.run(
        ["git", "-C", str(indexed_checkout), "update-index", flag, "src/post_training/config.py"],
        check=True,
    )
    with pytest.raises(HubError, match="assume-unchanged/skip-worktree"):
        campaign._visible_checkout(indexed_checkout)


@pytest.mark.parametrize("name", ["src/trl.pyc", "src/ignored.py", "scripts/extension.so"])
def test_checkout_rejects_ignored_import_shadow_code(indexed_checkout, name):
    (indexed_checkout / name).write_bytes(b"shadow")
    with pytest.raises(HubError, match="ignored importable code"):
        campaign._visible_checkout(indexed_checkout)


def test_checkout_allows_normal_interpreter_caches_and_ignored_notes(indexed_checkout):
    cache = indexed_checkout / "src/post_training/__pycache__"
    cache.mkdir()
    (cache / "config.cpython-312.pyc").write_bytes(b"normal cache")
    (indexed_checkout / "src/notes.txt").write_text("not importable")
    campaign._visible_checkout(indexed_checkout)


@pytest.mark.parametrize("mode", ["assume", "skip", "shadow", "normal_cache"])
def test_launcher_enforces_checkout_visibility(native_launcher, mode):
    args, env, _, git = native_launcher
    tracked = {
        "assume": "h src/post_training/config.py\0",
        "skip": "S src/post_training/config.py\0",
    }.get(mode, "H src/post_training/config.py\0")
    ignored = (
        "src/trl.pyc\0"
        if mode == "shadow"
        else "src/post_training/__pycache__/config.cpython-312.pyc\0"
    )
    git.write_text(
        f"#!{sys.executable}\nimport sys\n"
        f"if 'rev-parse' in sys.argv: print({campaign.REVISION!r})\n"
        f"elif '-v' in sys.argv: print({tracked!r}, end='')\n"
        f"elif '--ignored' in sys.argv: print({ignored!r}, end='')\n"
    )
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    if mode == "normal_cache":
        assert result.returncode == 0 and "native boundary reached" in result.stdout
    else:
        assert result.returncode != 0 and "native boundary reached" not in result.stdout
        assert (
            "ignored importable code" if mode == "shadow" else "assume-unchanged/skip-worktree"
        ) in result.stderr
