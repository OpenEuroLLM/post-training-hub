"""The thin native route preserves common rows and explicit site ownership."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from prelude_hub import sft_megatron as mg, sft_run, sft_execution as execution
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from prelude_hub.native_handoff import _verify_handoff
from test_campaign import inputs as inputs, tokenizer as tokenizer, write_yaml
from test_native_handoff import native as native
from test_sft_run import standalone as standalone
from test_sft_implementation import recipe, select
from test_sft_sources import add_source


def write(path, value):
    path.write_bytes(canonical_json(value))


def rows(path, values):
    path.write_bytes(b"".join(canonical_json(value) + b"\n" for value in values))


@pytest.fixture
def megatron(standalone, tmp_path, monkeypatch):
    path, binding, output = standalone
    select(path, "megatron-prelude", mg.MEGATRON_OWNER)
    config = recipe()
    write_yaml(path.parent / "train.yaml", config)
    values = yaml.safe_load(binding.read_text())
    del values["post_training_checkout"]
    for key in ("megatron_checkout", "bridge_checkout", "megatron_checkpoint"):
        target = tmp_path / key
        target.mkdir()
        (target / "retained.txt").write_text("synthetic fixture")
        values[key] = str(target)
    for key in ("megatron_source_archive", "megatron_checkpoint_receipt"):
        target = tmp_path / key
        target.write_text("synthetic fixture")
        values[key] = str(target)
    values.update(master_port=19877, simulation=True)
    write_yaml(binding, values)
    site_path = tmp_path / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["slurm"].update(cpus_per_task=1, mem="64M", wall_time="00:01:00")
    write_yaml(site_path, site)
    state = {"commands": [], "bad_preparation": False, "bad_collection": False, "status": "completed"}

    def source(checkout, revision, members, target, patches):
        target.mkdir()
        (target / "source.txt").write_text(revision)
        for patch in patches:
            assert patch.is_file()

    def invoke(argv, cwd, log, **kwargs):
        state["commands"].append(argv)
        log.write_text("synthetic native boundary")
        if "prepare" in argv:
            target = Path(argv[argv.index("--output") + 1])
            target.mkdir()
            (target / "run").mkdir()
            reference = [json.loads(line) for line in (cwd / "preparation-examples.jsonl").read_bytes().splitlines()]
            native_recipe = json.loads((cwd / "recipe.json").read_text())["megatron_args"]
            length = int(native_recipe[native_recipe.index("--seq-length") + 1])
            native_rows = [{"tokens": row["input_ids"] + [262144] * (length + 1 - len(row["input_ids"])),
                "loss_mask": row["assistant_masks"] + [0] * (length + 1 - len(row["assistant_masks"])),
                "cu_seqlens": [0, length], "cu_seqlens_padded": [0, length]} for row in reference]
            rows(target / "rows.jsonl", native_rows)
            body = {"kind": "prelude_native_sft_preparation", "prepared": str(target), "simulation": True}
            write(target / "preparation.json", {**body, "preparation_id": "wrong" if state["bad_preparation"] else digest(body)[7:]})
        else:
            assert kwargs == {"allowed": (0, 1)}
            receipt = json.loads((cwd / "execution.json").read_text())
            target = Path(argv[argv.index("--output") + 1])
            target.mkdir()
            body = {"preparation_id": receipt["preparation_id"], "status": state["status"],
                "execution": {"receipt": receipt}, "simulation": True}
            write(target / "report.json", {**body, "collection_id": "wrong" if state["bad_collection"] else digest(body)[7:]})
    monkeypatch.setattr(mg, "_source", source)
    monkeypatch.setattr(mg, "_invoke", invoke)
    return path, binding, output, state


def prepare(fixture):
    path, bindings, output, _ = fixture
    return mg.prepare_megatron(sft_run._run(path), bindings, output)


def receipt(output, target):
    manifest = _verify_handoff(output)
    write(target, {"schema_version": 3, "kind": "native_process_result", "handoff_id": manifest["handoff_id"],
        "run_directory": manifest["run_directory"], "exit_code": 0, "simulation": True, "scheduler": {"fixture": True}})
    return target


@pytest.mark.parametrize("source", [False, True])
@pytest.mark.parametrize("status", ["completed", "failed"])
def test_preparation_collection_preserve_common_evidence_and_native_ownership(megatron, tmp_path, source, status):
    path, binding, output, state = megatron
    if source:
        add_source(path, binding)
    result = prepare(megatron)
    manifest = _verify_handoff(output)
    state["status"] = status
    report = sft_run.collect_sft(output, tmp_path / "collected", execution_receipt=receipt(output, tmp_path / "process.json"))
    assert report["status"] == status and report["simulation"] is True
    assert report["resume_supported"] is report["runtime_qualified"] is report["release_eligible"] is False
    assert result["argv"][0] == "/bin/bash" and "torchrun" not in result["argv"]
    assert manifest["training_owner"] == mg.MEGATRON_OWNER and manifest["continuation"] == "fresh"
    assert (output / "source-provenance.json").exists() is source
    assert (output / "tokenizer/chat_template.jinja").read_bytes() == (output / "effective-template.jinja").read_bytes()
    compare = json.loads((output / "canonical-comparison.json").read_text())
    assert compare["examples"] == result["prepared_examples"] and compare["exact_tokens_shifted_labels_masks_padding_boundaries"]
    assert json.loads((output / "recipe.json").read_text()) == yaml.safe_load((path.parent / "train.yaml").read_text())


def test_preparation_dispatch_is_still_capability_gated(megatron, monkeypatch):
    path, bindings, output, _ = megatron
    with pytest.raises(HubError, match="dispatch is disabled"):
        sft_run.prepare_sft_run(path, bindings, output)
    assert not output.exists()
    monkeypatch.setattr(sft_run, "require_preparation", lambda value: None)
    result = sft_run.prepare_sft_run(path, bindings, output)
    assert result["kind"] == "sft_run"


@pytest.mark.parametrize("failure", ["missing-asset", "port-missing", "port-bool", "port-small", "port-large", "node", "gpu", "python", "existing", "checkout", "named-template", "producer", "context-missing", "context-trailing", "context-zero", "context-text"])
def test_preparation_refuses_invalid_bindings_and_native_results(megatron, failure):
    path, binding, output, state = megatron
    values = yaml.safe_load(binding.read_text())
    if failure.startswith("port"):
        values.pop("master_port")
        if failure != "port-missing":
            values["master_port"] = {"port-bool": True, "port-small": 1, "port-large": 65536}[failure]
    elif failure in {"node", "gpu"}:
        site_path = binding.parent / values["site_config"]
        site = yaml.safe_load(site_path.read_text())
        site["slurm"]["num_nodes" if failure == "node" else "gpus_per_node"] = 2
        write_yaml(site_path, site)
    elif failure == "missing-asset":
        Path(values["megatron_source_archive"]).unlink()
    elif failure == "python":
        values["native_python"] = "python"
    elif failure == "existing":
        output.mkdir()
    elif failure == "checkout":
        values["output_root"] = values["megatron_checkout"]
    elif failure == "named-template":
        token_path = binding.parent / values["tokenizer_path"]
        (token_path / "chat_templates").mkdir()
        (token_path / "chat_templates/named.jinja").write_text("named")
    elif failure == "producer":
        state["bad_preparation"] = True
    else:
        config = yaml.safe_load((path.parent / "train.yaml").read_text())
        args = config["megatron_args"]
        index = args.index("--seq-length")
        del args[index:index + 2]
        if failure != "context-missing":
            args.append("--seq-length")
            if failure != "context-trailing":
                args.append("0" if failure == "context-zero" else "bad")
        write_yaml(path.parent / "train.yaml", config)
    write_yaml(binding, values)
    with pytest.raises(HubError):
        prepare(megatron)
    if failure in {"named-template", "producer"}:
        assert (output / "preparation-failed.json").is_file()


@pytest.mark.parametrize("failure", ["missing-receipt", "receipt-identity", "existing", "reference-drift", "native-identity", "native-status", "other-adapter"])
def test_collection_cannot_borrow_success_from_unbound_evidence(megatron, tmp_path, failure):
    _, _, output, state = megatron
    prepare(megatron)
    incoming = receipt(output, tmp_path / "process.json")
    collected = tmp_path / "collected"
    if failure == "missing-receipt":
        incoming = None
    elif failure == "receipt-identity":
        write(incoming, {})
    elif failure == "existing":
        collected.mkdir()
    elif failure == "reference-drift":
        manifest = _verify_handoff(output)
        (Path(manifest["local_paths"]["model_path"]) / "new.txt").write_text("changed")
    elif failure == "native-identity":
        state["bad_collection"] = True
    elif failure == "native-status":
        state["status"] = "unknown"
    else:
        manifest = json.loads((output / "manifest.json").read_text())
        manifest["implementation"] = "another"
        manifest["handoff_id"] = digest({k: v for k, v in manifest.items() if k != "handoff_id"})
        write(output / "manifest.json", manifest)
    with pytest.raises(HubError):
        mg.collect_megatron(output, collected, execution_receipt=incoming)


@pytest.mark.parametrize("failure", ["extra", "missing", "empty", "overlong", "masks", "token", "mask", "boundary", "padded-boundary"])
def test_every_native_row_must_match_canonical_shift_and_boundary(tmp_path, failure):
    reference, native = tmp_path / "reference", tmp_path / "native"
    common = [{"input_ids": [1, 2, 4], "assistant_masks": [0, 1, 1]}]
    actual = [{"tokens": [1, 2, 4, 262144, 262144], "loss_mask": [0, 1, 1, 0, 0],
               "cu_seqlens": [0, 4], "cu_seqlens_padded": [0, 4]}]
    if failure == "extra":
        actual *= 2
    elif failure == "missing":
        common *= 2
    elif failure == "empty":
        common, actual = [], []
    elif failure == "overlong":
        common[0]["input_ids"] *= 2
    elif failure == "masks":
        common[0]["assistant_masks"].pop()
    else:
        field = {"token": "tokens", "mask": "loss_mask", "boundary": "cu_seqlens", "padded-boundary": "cu_seqlens_padded"}[failure]
        actual[0][field][0] = 99
    rows(reference, common)
    rows(native, actual)
    with pytest.raises(HubError):
        mg.compare_rows(reference, native, 4)


@pytest.mark.parametrize("tools", [[], "{}"])
def test_tools_transport_refuses_noncanonical_values(tmp_path, tools):
    source, output = tmp_path / "source", tmp_path / "output"
    rows(source, [{"messages": [], "tools": tools}])
    with pytest.raises(HubError):
        mg._common_rows(source, output)


def test_tools_transport_preserves_all_other_fields(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    value = {"messages": [{"role": "assistant", "reasoning_content": "reason", "tool_calls": []}], "tools": '[{"type":"function","function":{"name":"a","description":"b","parameters":{}}}]', "id": "x"}
    rows(source, [value, {"messages": []}])
    mg._common_rows(source, output)
    result = [json.loads(line) for line in output.read_bytes().splitlines()]
    assert result == [{**value, "tools": json.loads(value["tools"])}, {"messages": []}]
    assert list(result[0]["tools"][0]) == ["type", "function"]
    assert list(result[0]["tools"][0]["function"]) == ["name", "description", "parameters"]


def test_native_invocation_retains_command_log_and_exit_failures(tmp_path):
    good, failed = tmp_path / "good.log", tmp_path / "failed.log"
    mg._invoke([sys.executable, "-c", "print('native output')"], tmp_path, good)
    assert good.read_text() == "native output\n"
    assert json.loads(Path(str(good) + ".command.json").read_text())["cwd"] == str(tmp_path)
    with pytest.raises(HubError, match="retained command and log"):
        mg._invoke([sys.executable, "-c", "raise SystemExit(2)"], tmp_path, failed)


def test_pinned_source_archive_and_patch_application(tmp_path):
    checkout = tmp_path / "repo"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    (checkout / "source").write_text("original\n")
    subprocess.run(["git", "-C", str(checkout), "add", "source"], check=True)
    subprocess.run(["git", "-C", str(checkout), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture"], check=True)
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    (checkout / "source").write_text("native correction\n")
    patch = tmp_path / "change.patch"
    patch.write_bytes(subprocess.check_output(["git", "-C", str(checkout), "diff"]))
    target = tmp_path / "frozen"
    mg._source(checkout, revision, ["source"], target, [patch])
    assert (target / "source").read_text() == "native correction\n"
    patch.write_text("malformed patch")
    with pytest.raises(HubError, match="Cannot reconstruct"):
        mg._source(checkout, revision, ["source"], tmp_path / "invalid-patch", [patch])
    with pytest.raises(HubError, match="Cannot reconstruct"):
        mg._source(checkout, "missing", ["source"], tmp_path / "invalid-revision", [])


def test_site_wraps_native_once_and_resume_is_visibly_unsupported(megatron):
    path, bindings, _, _ = megatron
    values, site = execution._configuration(bindings, None, implementation="megatron-prelude")
    attempt = execution._new(values, site, path, "42", implementation="megatron-prelude")
    meta = execution._metadata(attempt)
    outer, worker, _ = execution._sites(attempt, meta)
    assert outer.container == worker.container and outer.resources["gpus"] == 8 and worker.resources["gpus"] == 1
    assert 'PYTHONPATH="$3${PYTHONPATH:+:$PYTHONPATH}"' in (attempt / "worker.sh").read_text()
    with pytest.raises(HubError, match="Megatron resume is unsupported"):
        execution.resume_sft(attempt, "42")
    assert execution._worker_shell({}) == execution._WORKER_SHELL


@pytest.mark.parametrize("status", ["completed", "failed"])
@pytest.mark.parametrize("classified", [False, True])
def test_one_command_uses_shared_container_boundary_for_all_three_phases(megatron, monkeypatch, status, classified):
    from prelude_hub import sft_implementation, sft_worker

    path, bindings, _, state = megatron
    if not classified:
        values = yaml.safe_load(bindings.read_text())
        values.pop("simulation")
        write_yaml(bindings, values)
    state["status"] = status
    calls = []
    monkeypatch.setattr(sft_implementation, "require_preparation", lambda _: None)
    monkeypatch.setattr(sft_run, "require_preparation", lambda _: None)

    class Backend:
        def __init__(self, site, allocation):
            self.site, self.allocation = site, allocation

        def submit(self, job):
            self.train = Path(job.argv[1]).name == "train.sh"
            calls.append((self.site, job, self.train))
            if not self.train:
                sft_worker.execute(json.loads(Path(job.argv[-1]).read_text()))
            return "fixture"

        def submission(self, identifier):
            return {"job_id": identifier}

        def wait(self, identifier):
            code = int(self.train and status == "failed")
            return {"state": "failed" if code else "completed", "exit_code": code,
                    "scheduler": {"allocation_id": self.allocation, "step": {"step_id": "3"},
                                  "allocation": {"restart_count": 0}}}

        def terminal_from_receipt(self, receipt, output):
            return {"job_id": self.allocation, "step_id": "3", "restart_count": 0,
                    "exit_code": {"status": receipt["exit_code"], "signal": 0},
                    "state": "COMPLETED" if receipt["exit_code"] == 0 else "FAILED"}

    monkeypatch.setattr(execution, "SlurmAllocationBackend", Backend)
    result = execution.run_sft(path, bindings, "42")
    assert result["status"] == status and result["simulation"] is True
    assert [site.resources["gpus"] for site, _, _ in calls] == [1, 8, 1]
    assert all(site.container is not None for site, _, _ in calls)
    assert [train for _, _, train in calls] == [False, True, False]
    assert len({site.container for site, _, _ in calls}) == 1
    if status == "failed":
        assert "resume is unsupported" in result["next"]
    assert execution.status_sft(result["attempt"]) == {**result, "controller_active": False}


def test_megatron_collection_has_a_human_cli_result(megatron, tmp_path, capsys):
    from prelude_hub.cli import main

    _, _, output, _ = megatron
    prepare(megatron)
    incoming = receipt(output, tmp_path / "process.json")
    assert main(["sft", "collect", str(output), "--output", str(tmp_path / "collection"),
                 "--execution-receipt", str(incoming)]) == 0
    rendered = capsys.readouterr().out
    assert "Native SFT (megatron-prelude): completed" in rendered
    assert "resume is unsupported" in rendered and "Simulation: True" in rendered


@pytest.mark.parametrize("overlay", ["", "/explicit/site/overlay"])
def test_native_shell_preserves_explicit_site_pythonpath(tmp_path, overlay):
    environment = tmp_path / "site.env"
    environment.write_text('export PYTHONPATH="' + overlay + '"\n')
    worker = tmp_path / "worker.sh"
    worker.write_text(execution._MEGATRON_WORKER_SHELL)
    interpreter = tmp_path / "python-fixture"
    interpreter.write_text('#!/bin/bash\nprintf "%s" "$PYTHONPATH"\n')
    interpreter.chmod(0o755)
    result = subprocess.run(["/bin/bash", str(worker), str(environment), "/bin:/usr/bin", "/frozen/hub",
                            str(interpreter), "/request.json"], check=True, capture_output=True, text=True)
    assert result.stdout == "/frozen/hub" + (":" + overlay if overlay else "")


@pytest.mark.parametrize("field", ["image", "env_file"])
def test_selected_native_image_and_environment_cannot_drift(megatron, field):
    _, binding, output, _ = megatron
    prepare(megatron)
    _, site = execution._configuration(binding, None, implementation="megatron-prelude")
    meta = {"implementation": "megatron-prelude", "site": site}
    manifest = _verify_handoff(output)
    execution._verify_native_site(meta, manifest)
    Path(site["container"][field]).write_text("changed after preparation")
    with pytest.raises(HubError, match="changed after preparation"):
        execution._verify_native_site(meta, manifest)
