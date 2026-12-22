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
from prelude_hub.pinned_files import file_entry
from test_campaign import inputs as inputs, tokenizer as tokenizer, write_yaml
from test_native_handoff import native as native
from test_sft_run import standalone as standalone
from test_sft_implementation import recipe, select
from test_sft_sources import add_source
from test_execution_gpu_slurm import cluster as cluster, job as execution_job
from test_execution_multinode import multi as multi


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
    model = binding.parent / values["model_path"]
    (model / "model.safetensors").write_bytes(b"synthetic fixture weights; no model load")
    write_yaml(binding, values)
    site_path = tmp_path / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["slurm"].update(cpus_per_task=1, mem="64M", wall_time="00:01:00")
    write_yaml(site_path, site)
    state = {"commands": [], "bad_preparation": False, "bad_collection": False, "status": "completed",
             "native_simulation": True,
             "parent_shards": {"model.safetensors": file_entry(model / "model.safetensors")["sha256"][7:]}}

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
            body = {"kind": "prelude_native_sft_preparation", "prepared": str(target),
                    "simulation": state["native_simulation"], "parent": {"source_weight_shards": state["parent_shards"],
                    "simulation": state["native_simulation"]}}
            write(target / "preparation.json", {**body, "preparation_id": "wrong" if state["bad_preparation"] else digest(body)[7:]})
        else:
            assert kwargs == {"allowed": (0, 1)}
            if state.get("missing_report"):
                return state["collection_exit"]
            receipt = json.loads((cwd / "execution.json").read_text())
            target = Path(argv[argv.index("--output") + 1])
            target.mkdir()
            body = {"preparation_id": receipt["preparation_id"], "status": state["status"],
                "execution": {"receipt": receipt}, "simulation": state["native_simulation"]}
            write(target / "report.json", {**body, "collection_id": "wrong" if state["bad_collection"] else digest(body)[7:]})
            return int(state["status"] == "failed")
    monkeypatch.setattr(mg, "_source", source)
    monkeypatch.setattr(mg, "_invoke", invoke)
    return path, binding, output, state


def prepare(fixture):
    path, bindings, output, _ = fixture
    return mg.prepare_megatron(sft_run._run(path), bindings, output)


def receipt(output, target):
    manifest = _verify_handoff(output)
    write(target, {"schema_version": 3, "kind": "native_process_result", "handoff_id": manifest["handoff_id"],
        "run_directory": manifest["run_directory"], "exit_code": 0, "simulation": manifest["simulation"],
        "scheduler": terminal()})
    return target


def terminal():
    return {"schema_version": 1, "job_id": "42", "step_id": "3", "restart_count": 0, "state": "COMPLETED",
            "exit_code": {"status": 0, "signal": 0}, "ended_at": "2026-12-20T00:00:00Z",
            "node_names": ["synthetic-node"], "proctrack": "proctrack/cgroup",
            "observation_sha256": "sha256:" + "0" * 64}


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


def test_public_preparation_dispatch_preserves_unqualified_status(megatron, capsys):
    from prelude_hub.cli import main

    path, bindings, output, _ = megatron
    assert main(["sft", "prepare", str(path), "--bindings", str(bindings),
                 "--output", str(output), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["kind"] == "sft_run"
    assert result["runtime_qualified"] is result["release_eligible"] is False
    manifest = _verify_handoff(output)
    assert manifest["implementation"] == "megatron-prelude"
    assert manifest["runtime_qualified"] is manifest["release_eligible"] is False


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
        site["slurm"]["num_nodes" if failure == "node" else "gpus_per_node"] = 0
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
    good, failed, collected = tmp_path / "good.log", tmp_path / "failed.log", tmp_path / "collected.log"
    assert mg._invoke([sys.executable, "-c", "print('native output')"], tmp_path, good) == 0
    assert good.read_text() == "native output\n"
    assert json.loads(Path(str(good) + ".command.json").read_text())["cwd"] == str(tmp_path)
    with pytest.raises(HubError, match="retained command and log"):
        mg._invoke([sys.executable, "-c", "raise SystemExit(2)"], tmp_path, failed)
    assert mg._invoke([sys.executable, "-c", "print('native failure'); raise SystemExit(1)"],
                      tmp_path, collected, allowed=(0, 1)) == 1
    assert collected.read_text() == "native failure\n"
    assert json.loads(Path(str(collected) + ".command.json").read_text())["argv"][-1].endswith("SystemExit(1)")


@pytest.mark.parametrize("code", [0, 1])
def test_native_collection_without_report_points_to_retained_log(megatron, tmp_path, capsys, code):
    from prelude_hub.cli import main

    _, _, output, state = megatron
    prepare(megatron)
    state.update(missing_report=True, collection_exit=code)
    target = tmp_path / "collected"
    incoming = receipt(output, tmp_path / "process.json")
    assert main(["sft", "collect", str(output), "--output", str(target),
                 "--execution-receipt", str(incoming), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "SFT_MEGATRON"
    assert f"exited with code {code} without a report" in error["message"]
    assert "retained command and log" in error["message"]
    assert error["location"] == str(target / "collect.log")
    assert (target / "collect.log").read_text() == "synthetic native boundary"
    assert (target / "execution.json").exists() and (target / "handoff/manifest.json").exists()
    assert not (target / "report.json").exists()


def test_native_subprocess_removes_only_hub_transport_path_in_site_order(tmp_path, monkeypatch):
    import os
    source_root = Path(mg.__file__).resolve().parents[1]
    before, after = tmp_path / "before", tmp_path / "after"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(before), str(source_root), str(after))))
    log = tmp_path / "environment.log"
    mg._invoke([sys.executable, "-c", "import os; print(os.environ['PYTHONPATH'])"], tmp_path, log)
    assert log.read_text().strip() == os.pathsep.join((str(before), str(after)))
    assert os.environ["PYTHONPATH"] == os.pathsep.join((str(before), str(source_root), str(after)))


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


def test_multinode_handoff_uses_shared_site_budget_and_native_launch(megatron, tmp_path):
    _, binding, output, _ = megatron
    values = yaml.safe_load(binding.read_text())
    site_path = binding.parent / values["site_config"]
    site = yaml.safe_load(site_path.read_text())
    site["slurm"]["num_nodes"] = 2
    write_yaml(site_path, site)
    prepare(megatron)
    bound = json.loads((output / "native-bindings.json").read_text())
    assert bound["launch"] == {"nodes": 2, "gpus_per_node": 8, "master_port": 19877, "rendezvous_timeout_seconds": 60}
    command = json.loads((output / "command.json").read_text())
    assert command["nodes"] == 2 and command["gpus_per_node"] == 8
    assert command["argv"][0] == "/bin/bash" and "srun" not in command["argv"]
    observed = receipt(output, tmp_path / "process.json")
    value = json.loads(observed.read_text())
    value["worker_step"] = {"synthetic": True, "nodes": [{"node_id": 0}, {"node_id": 1}]}
    write(observed, value)
    mg.collect_megatron(output, tmp_path / "collected", execution_receipt=observed)
    retained = json.loads((tmp_path / "collected/execution.json").read_text())
    assert retained["worker_step"] == value["worker_step"]


@pytest.mark.parametrize("corrupt", [False, True])
def test_public_multinode_flow_retains_validated_actual_worker_mapping(megatron, multi, monkeypatch, corrupt):
    from dataclasses import replace
    from prelude_hub import sft_worker

    multi.site = replace(multi.site, resources={"nodes": 2, "gpus": 8, "cpus": 1, "memory_mb": 64})
    actual = multi.run(execution_job(multi, simulation=True))
    assert actual["state"] == "completed" and len(actual["scheduler"]["step"]["nodes"]) == 2
    if corrupt:
        actual["scheduler"]["step"]["nodes"][1]["node_id"] = 0
    path, bindings, _, _ = megatron
    values = yaml.safe_load(bindings.read_text())
    site_path = bindings.parent / values["site_config"]
    site = yaml.safe_load(site_path.read_text())
    site["slurm"]["num_nodes"] = 2
    write_yaml(site_path, site)
    phases = []

    class Backend:
        def __init__(self, site, allocation):
            self.site = site

        def submit(self, job):
            self.train = Path(job.argv[1]).name == "train.sh"
            phases.append((self.train, self.site.resources))
            if not self.train:
                sft_worker.execute(json.loads(Path(job.argv[-1]).read_text()))
            return "synthetic"

        def submission(self, identifier):
            return {"job_id": identifier}

        def wait(self, identifier):
            return actual if self.train else {"state": "completed", "exit_code": 0}

        def terminal_from_receipt(self, receipt, output):
            return {**terminal(), "node_names": ["nodeA", "nodeB"]}

    monkeypatch.setattr(execution, "SlurmAllocationBackend", Backend)
    if corrupt:
        with pytest.raises(HubError, match="node|rank|worker"):
            execution.run_sft(path, bindings, "42")
        assert len(phases) == 2
    else:
        result = execution.run_sft(path, bindings, "42")
        retained = json.loads((Path(result["attempt"]) / "process-result.json").read_text())
        assert retained["worker_step"] == actual["scheduler"]["step"]
        native = json.loads((Path(result["collection"]) / "execution.json").read_text())
        assert native["worker_step"] == retained["worker_step"]
        assert [resources["nodes"] for _, resources in phases] == [1, 2, 1]
        assert [resources["gpus"] for _, resources in phases] == [1, 8, 1]
        assert result["release_eligible"] is False and result["simulation"] is True


@pytest.mark.parametrize("status", ["completed", "failed"])
@pytest.mark.parametrize("classification,native_simulation", [(True, True), (None, True), (False, False), (False, True), (False, None), (None, None)])
def test_one_command_uses_shared_container_boundary_for_all_three_phases(megatron, monkeypatch, status, classification, native_simulation):
    from prelude_hub import sft_worker

    path, bindings, _, state = megatron
    values = yaml.safe_load(bindings.read_text())
    if classification is None:
        values.pop("simulation")
    else:
        values["simulation"] = classification
    write_yaml(bindings, values)
    state["native_simulation"] = native_simulation
    state["status"] = status
    calls = []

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
            return {**terminal(), "job_id": self.allocation, "step_id": "3", "restart_count": 0,
                    "exit_code": {"status": receipt["exit_code"], "signal": 0},
                    "state": "COMPLETED" if receipt["exit_code"] == 0 else "FAILED"}

    monkeypatch.setattr(execution, "SlurmAllocationBackend", Backend)
    result = execution.run_sft(path, bindings, "42")
    assert result["status"] == status and result["simulation"] is native_simulation
    assert result["release_eligible"] is False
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


@pytest.mark.parametrize("binding_value,native_value", [(False, False), (False, True), (False, None), (True, True), ("omitted", None)])
def test_simulation_classification_reaches_native_and_collected_lineage(megatron, tmp_path, binding_value, native_value):
    _, binding, output, state = megatron
    values = yaml.safe_load(binding.read_text())
    if binding_value == "omitted":
        values.pop("simulation")
    else:
        values["simulation"] = binding_value
    write_yaml(binding, values)
    state["native_simulation"] = native_value
    prepare(megatron)
    sent = json.loads((output / "native-bindings.json").read_text())
    assert sent["bridge"] == str(output / "bridge")
    assert sent["simulation"] is (None if binding_value == "omitted" else binding_value)
    assert _verify_handoff(output)["simulation"] is native_value
    result = sft_run.collect_sft(output, tmp_path / "collected", execution_receipt=receipt(output, tmp_path / "process.json"))
    assert result["simulation"] is native_value
    assert result["native_collection"]["execution"]["receipt"]["simulation"] is native_value


@pytest.mark.parametrize("value", [False, None, 0, "true"])
def test_native_preparation_cannot_drop_or_misstate_simulation(megatron, value):
    _, _, output, state = megatron
    state["native_simulation"] = value
    with pytest.raises(HubError, match="[Ss]imulat"):
        prepare(megatron)
    assert not (output / "manifest.json").exists()
    assert (output / "preparation-failed.json").exists()


@pytest.mark.parametrize("value", [False, None, 1])
def test_native_collection_cannot_drop_simulated_handoff(megatron, tmp_path, value):
    _, _, output, state = megatron
    prepare(megatron)
    state["native_simulation"] = value
    target = tmp_path / "collected"
    with pytest.raises(HubError, match="[Ss]imulat"):
        sft_run.collect_sft(output, target, execution_receipt=receipt(output, tmp_path / "process.json"))
    assert (target / "native/report.json").exists()
    assert not (target / "report.json").exists()


@pytest.mark.parametrize("source", ["parent", "process"])
def test_native_output_must_preserve_other_simulated_lineage(megatron, tmp_path, monkeypatch, source):
    _, binding, output, state = megatron
    values = yaml.safe_load(binding.read_text())
    values["simulation"] = False
    write_yaml(binding, values)
    state["native_simulation"] = False
    invoke = mg._invoke

    def changed(argv, cwd, log, **kwargs):
        invoke(argv, cwd, log, **kwargs)
        if "prepare" in argv and source == "parent":
            target = Path(argv[argv.index("--output") + 1]) / "preparation.json"
            body = json.loads(target.read_text())
            body["parent"]["simulation"] = True
            body["preparation_id"] = digest({k: v for k, v in body.items() if k != "preparation_id"})[7:]
            write(target, body)

    monkeypatch.setattr(mg, "_invoke", changed)
    if source == "parent":
        with pytest.raises(HubError, match="cannot drop"):
            prepare(megatron)
    else:
        prepare(megatron)
        incoming = receipt(output, tmp_path / "process.json")
        body = json.loads(incoming.read_text())
        body["simulation"] = True
        write(incoming, body)
        with pytest.raises(HubError, match="cannot drop"):
            sft_run.collect_sft(output, tmp_path / "collected", execution_receipt=incoming)


@pytest.mark.parametrize("change", ["missing-exit", "bool-exit", "missing-scheduler", "empty-scheduler",
    "job", "unicode-job", "step", "state", "ended", "pin-type", "pin", "code", "code-keys", "code-bool",
    "failed-process", "failed-step", "step-code", "signal"])
def test_completed_native_report_cannot_override_missing_or_failed_execution(megatron, tmp_path, change):
    _, _, output, _ = megatron
    prepare(megatron)
    incoming = receipt(output, tmp_path / "process.json")
    body = json.loads(incoming.read_text())
    scheduler = body["scheduler"]
    if change == "missing-exit":
        body.pop("exit_code")
    elif change == "bool-exit":
        body["exit_code"] = False
    elif change == "missing-scheduler":
        body.pop("scheduler")
    elif change == "empty-scheduler":
        body["scheduler"] = {}
    elif change in {"job", "unicode-job", "step", "state", "ended", "pin-type", "pin", "code", "code-keys", "code-bool"}:
        key, value = {"job": ("job_id", 42), "unicode-job": ("job_id", "４２"), "step": ("step_id", "batch"),
            "state": ("state", "RUNNING"), "ended": ("ended_at", ""), "pin-type": ("observation_sha256", None),
            "pin": ("observation_sha256", "missing"), "code": ("exit_code", None),
            "code-keys": ("exit_code", {"status": 0}), "code-bool": ("exit_code", {"status": False, "signal": 0})}[change]
        scheduler[key] = value
    elif change == "failed-process":
        body["exit_code"] = 1
    elif change == "failed-step":
        scheduler["state"] = "FAILED"
    else:
        scheduler["exit_code"]["status" if change == "step-code" else "signal"] = 1
    write(incoming, body)
    target = tmp_path / "collected"
    with pytest.raises(HubError):
        sft_run.collect_sft(output, target, execution_receipt=incoming)
    assert not (target / "report.json").exists()


@pytest.mark.parametrize("source", ["model_path", "tokenizer_path", "megatron_checkpoint"])
@pytest.mark.parametrize("output_kind", ["handoff", "runtime"])
def test_preparation_rejects_output_inside_readonly_assets_before_writing(megatron, source, output_kind):
    path, binding, output, state = megatron
    values = yaml.safe_load(binding.read_text())
    asset = (binding.parent / values[source]).resolve()
    before = {str(p.relative_to(asset)): p.read_bytes() for p in asset.rglob("*") if p.is_file()}
    if output_kind == "handoff":
        output = asset / "new-handoff"
    else:
        values["output_root"] = str(asset)
        write_yaml(binding, values)
    with pytest.raises(HubError, match="outside bound model"):
        mg.prepare_megatron(sft_run._run(path), binding, output)
    assert not state["commands"] and not output.exists()
    assert before == {str(p.relative_to(asset)): p.read_bytes() for p in asset.rglob("*") if p.is_file()}


def test_training_and_collection_entrypoints_are_pinned_handoff_workers(megatron, tmp_path):
    _, _, output, state = megatron
    result = prepare(megatron)
    workers = output / "producer/workflows/components/workers"
    assert result["argv"][-2] == str(workers / "prelude_sft_prepare.py")
    sft_run.collect_sft(output, tmp_path / "collected", execution_receipt=receipt(output, tmp_path / "process.json"))
    assert state["commands"][-1][1] == str(workers / "prelude_sft_collect.py")


@pytest.mark.parametrize("mutation", ["missing-execution", "different-receipt", "bool-alias"])
def test_native_collection_must_retain_the_submitted_execution(megatron, tmp_path, monkeypatch, mutation):
    _, _, output, _ = megatron
    prepare(megatron)
    invoke = mg._invoke

    def changed(argv, cwd, log, **kwargs):
        invoke(argv, cwd, log, **kwargs)
        report = Path(argv[argv.index("--output") + 1]) / "report.json"
        body = json.loads(report.read_text())
        if mutation == "missing-execution":
            body.pop("execution")
        else:
            body["execution"]["receipt"]["exit_code"] = False if mutation == "bool-alias" else 1
        body["collection_id"] = digest({k: v for k, v in body.items() if k != "collection_id"})[7:]
        write(report, body)

    monkeypatch.setattr(mg, "_invoke", changed)
    target = tmp_path / "collected"
    with pytest.raises(HubError, match="exact submitted process"):
        sft_run.collect_sft(output, target, execution_receipt=receipt(output, tmp_path / "process.json"))
    assert (target / "native/report.json").exists() and not (target / "report.json").exists()


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true", [], {}])
def test_megatron_simulation_aliases_and_explicit_null_fail(megatron, value):
    _, binding, _, _ = megatron
    values = yaml.safe_load(binding.read_text())
    values["simulation"] = value
    write_yaml(binding, values)
    with pytest.raises(HubError, match="explicit simulation"):
        execution._configuration(binding, None, implementation="megatron-prelude")


def test_trl_explicit_false_remains_unsupported(standalone):
    _, binding, _ = standalone
    values = yaml.safe_load(binding.read_text())
    values["simulation"] = False
    write_yaml(binding, values)
    with pytest.raises(HubError, match="Fixtures use simulation: true"):
        execution._configuration(binding, None)


@pytest.mark.parametrize("change", ["hash", "missing", "extra", "empty-weights", "changed-weights", "extra-weights"])
def test_actual_native_parent_must_join_all_bound_hf_weights(megatron, change):
    _, binding, output, state = megatron
    values = yaml.safe_load(binding.read_text())
    model = binding.parent / values["model_path"]
    if change == "hash":
        state["parent_shards"]["model.safetensors"] = "f" * 64
    elif change == "missing":
        state["parent_shards"].clear()
    elif change == "extra":
        state["parent_shards"]["other.safetensors"] = "f" * 64
    elif change == "empty-weights":
        (model / "model.safetensors").unlink()
    elif change == "changed-weights":
        (model / "model.safetensors").write_bytes(b"a different parent")
    else:
        (model / "other.safetensors").write_bytes(b"an extra parent shard")
    with pytest.raises(HubError, match="source_weight_shards must exactly match"):
        prepare(megatron)
    assert not (output / "manifest.json").exists()
    assert (output / "preparation-failed.json").is_file()


@pytest.mark.parametrize("change", ["none", "multiple-shards"])
def test_joined_native_parent_is_retained_in_manifest_and_collection(megatron, tmp_path, change):
    _, binding, output, state = megatron
    if change == "multiple-shards":
        values = yaml.safe_load(binding.read_text())
        other = binding.parent / values["model_path"] / "model-00002.safetensors"
        other.write_bytes(b"second synthetic shard")
        state["parent_shards"][other.name] = file_entry(other)["sha256"][7:]
    prepare(megatron)
    manifest = _verify_handoff(output)
    parent = manifest["model_parent"]
    native = json.loads((output / "native-preparation.json").read_text())
    assert parent["source_weight_shards"] == state["parent_shards"]
    assert parent["native_preparation_id"] == native["preparation_id"]
    assert parent["native_parent_identity"] == digest(native["parent"])
    report = sft_run.collect_sft(output, tmp_path / "collection", execution_receipt=receipt(output, tmp_path / "process.json"))
    assert report["handoff"]["model_parent"] == parent


@pytest.mark.parametrize("source", [False, True])
def test_collection_keeps_common_evidence_readable_without_original_handoff(megatron, tmp_path, source):
    path, binding, output, _ = megatron
    if source:
        add_source(path, binding)
    prepare(megatron)
    manifest = _verify_handoff(output)
    collected = tmp_path / "collection"
    report = sft_run.collect_sft(output, collected, execution_receipt=receipt(output, tmp_path / "process.json"))
    original = output.with_name("original-moved-away")
    output.rename(original)
    retained = collected / "handoff"
    assert json.loads((retained / "manifest.json").read_text()) == manifest
    assert report["handoff"]["handoff_id"] == manifest["handoff_id"]
    for name, pin in report["handoff"]["retained_files"].items():
        assert file_entry(retained / name) == pin
    required = {"preparation.json", "preparation-examples.jsonl", "canonical-comparison.json", "effective-template.jinja",
                "upstream-template.jinja", "recipe.json", "command.json", "source.jsonl", "prepared.jsonl",
                "native-input.jsonl", "native-preparation.json", "native-bindings.json"}
    assert required <= set(report["handoff"]["retained_files"])
    source_names = {"source-policy.json", "source-records.jsonl", "source-provenance.json"}
    assert source_names.intersection(report["handoff"]["retained_files"]) == (source_names if source else set())
    if source:
        provenance = json.loads((retained / "source-provenance.json").read_text())
        assert provenance["policy_pin"] == file_entry(retained / provenance["policy_file"])
        assert provenance["records_pin"] == file_entry(retained / provenance["records_file"])
        assert provenance["raw_source_pin"] == file_entry(retained / "source.jsonl")
        assert provenance["admission"] == "not_assessed"


@pytest.mark.parametrize("destination", ["handoff", "native", "parent", "model", "tokenizer", "symlink", "lexical-parent"])
def test_collection_rejects_overlapping_output_before_writing(megatron, tmp_path, destination):
    _, _, output, _ = megatron
    prepare(megatron)
    manifest = _verify_handoff(output)
    roots = {"handoff": output, "native": Path(manifest["native_prepared"]),
             **{name: Path(manifest["local_paths"][key]) for name, key in
                (("parent", "megatron_checkpoint"), ("model", "model_path"), ("tokenizer", "tokenizer_path"))}}
    if destination == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(output, target_is_directory=True)
        target = alias / "collection"
    elif destination == "lexical-parent":
        target = output / "unused/../collection"
    else:
        target = roots[destination] / "collection"
    with pytest.raises(HubError, match="Keep collection output separate"):
        sft_run.collect_sft(output, target, execution_receipt=receipt(output, tmp_path / "process.json"))
    assert not target.exists()
    assert _verify_handoff(output) == manifest


@pytest.mark.parametrize("fault", ["missing-common", "missing-policy", "example-pin", "records-pin", "source-pin", "admission", "comparison-pin"])
def test_collection_rejects_broken_common_source_relationships(megatron, tmp_path, fault):
    path, binding, output, _ = megatron
    add_source(path, binding)
    prepare(megatron)
    manifest = _verify_handoff(output)
    if fault in {"missing-common", "missing-policy"}:
        name = "recipe.json" if fault == "missing-common" else "source-policy.json"
        (output / name).unlink()
        manifest["files"].pop(name)
    else:
        name = "preparation.json" if fault == "example-pin" else "canonical-comparison.json" if fault == "comparison-pin" else "source-provenance.json"
        value = json.loads((output / name).read_text())
        key = {"example-pin": "examples_pin", "records-pin": "records_pin", "source-pin": "raw_source_pin",
               "admission": "admission", "comparison-pin": "reference"}[fault]
        value[key] = "admitted" if fault == "admission" else {"sha256": "sha256:" + "f" * 64, "bytes": 7}
        write(output / name, value)
        manifest["files"][name] = file_entry(output / name)
    manifest["handoff_id"] = digest({key: value for key, value in manifest.items() if key != "handoff_id"})
    write(output / "manifest.json", manifest)
    # Content hashes alone do not make inconsistent cross-record claims valid.
    assert _verify_handoff(output) == manifest
    collected = tmp_path / "collected"
    with pytest.raises(HubError):
        sft_run.collect_sft(output, collected, execution_receipt=receipt(output, tmp_path / "process.json"))
    assert not (collected / "report.json").exists()


@pytest.mark.parametrize("where", ["original", "retained"])
def test_common_source_cannot_change_during_native_collection(megatron, tmp_path, monkeypatch, where):
    _, _, output, _ = megatron
    prepare(megatron)
    original = mg._invoke

    def invoke(argv, cwd, log, **kwargs):
        original(argv, cwd, log, **kwargs)
        target = output if where == "original" else cwd / "handoff"
        (target / "source.jsonl").write_bytes(b"changed during native export")

    monkeypatch.setattr(mg, "_invoke", invoke)
    collected = tmp_path / "collected"
    with pytest.raises(HubError):
        sft_run.collect_sft(output, collected, execution_receipt=receipt(output, tmp_path / "process.json"))
    assert not (collected / "report.json").exists()


@pytest.mark.parametrize("changed", [False, True])
def test_megatron_preparation_checks_local_parent_inventory(megatron, tmp_path, changed):
    from prelude_hub.campaign import _inventory

    path, _, output, _ = megatron
    model_path = path.parent / "model.yaml"
    model = yaml.safe_load(model_path.read_text())
    model.pop("repository")
    model.pop("revision")
    inventory = _inventory(tmp_path / "model")
    model.update(schema_version=2, checkpoint={"inventory_sha256": digest(inventory)})
    write_yaml(model_path, model)
    if changed:
        (tmp_path / "model/config.json").write_text('{"changed":true}')
        with pytest.raises(HubError, match="checkpoint inventory"):
            prepare(megatron)
        assert not output.exists()
    else:
        prepare(megatron)
        assert _verify_handoff(output)["declared_model"] == model
