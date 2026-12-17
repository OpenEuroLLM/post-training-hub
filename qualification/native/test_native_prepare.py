"""Real upstream preparation and trainer/collator construction on bounded CPU data."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from prelude_hub.campaign import prepare_campaign
from prelude_hub.errors import HubError
from prelude_hub.native_handoff import _verify_handoff
from prelude_hub.native_training import _run_lock, collect_training
from test_campaign_native import ROOT, inputs as inputs, source_rows, upstream as upstream


@pytest.mark.parametrize("packing", [False, True])
@pytest.mark.parametrize("entrypoint", ["campaign", "sft"])
def test_upstream_prepares_frozen_code_then_checks_actual_trainer(tmp_path, upstream, inputs, packing, entrypoint, monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    home = tmp_path / "campaign"
    shutil.copytree(ROOT / "models/prelude/next", home)
    training_path = home / "configs/sft.yaml"
    training = yaml.safe_load(training_path.read_text())
    shipped_run = ROOT / "models/prelude/next/sft/baseline"
    config_path = shipped_run / "train.yaml" if entrypoint == "sft" else training_path.parent / training["native_config"]
    config = yaml.safe_load(config_path.read_text())
    config["model"].update(dtype="float32", attn_implementation="eager")
    config["training"].update(bf16=False, effective_batch_size=1)
    config["accelerate"]["mixed_precision"] = "no"
    config["sft"].update(max_seq_length=2048, packing=packing)
    config["deepspeed"] = None
    training.update(schema_version=2, native_config="sft-native.yaml")
    training_path.write_text(yaml.safe_dump(training))
    (training_path.parent / "sft-native.yaml").write_text(yaml.safe_dump(config))
    prepare = prepare_campaign
    authored = home / "campaign.yaml"
    if entrypoint == "sft":
        from prelude_hub.sft_run import prepare_sft_run

        standalone = tmp_path / "sft/baseline"
        shutil.copytree(shipped_run, standalone)
        (standalone / "train.yaml").write_text(yaml.safe_dump(config))
        authored = standalone / "run.yaml"
        shutil.rmtree(home)
        prepare = prepare_sft_run
    source = tmp_path / "conversations.jsonl"
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in source_rows()))
    model = tmp_path / "model"
    Qwen3ForCausalLM(Qwen3Config(vocab_size=262145, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, head_dim=8, max_position_embeddings=2048)).save_pretrained(model)
    output_root = tmp_path / "runs"
    output_root.mkdir()
    image = tmp_path / "fixture.sif"
    image.write_bytes(b"Not executed: CPU producer preparation only")
    env = tmp_path / "site.env"
    env.write_text("export HF_HOME=/tmp/hf\nexport HF_HUB_CACHE=/tmp/hf/hub\nexport HUGGINGFACE_HUB_CACHE=/tmp/hf/hub\n")
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({"container": {"image": str(image), "runtime": "singularity", "gpu_flag": "--rocm", "bind_mounts": [str(tmp_path)], "env_file": str(env)}, "slurm": {"num_nodes": 1, "gpus_per_node": 1}}))
    bindings = tmp_path / "bindings.yaml"
    bindings.write_text(yaml.safe_dump({"schema_version": 2, "post_training_checkout": str(upstream), "model_path": str(model), "tokenizer_path": str(inputs["qwen/tokenizer.json"].parent), "train_data": str(source), "chat_template": str(inputs["qwen3.jinja"]), "output_root": str(output_root), "site_config": str(site), "native_python": sys.executable}))
    handoff = tmp_path / "handoff"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shadow = tmp_path / "shadow"
    (shadow / "post_training").mkdir(parents=True)
    (shadow / "post_training/__init__.py").write_text("raise RuntimeError('Wrong source imported')\n")
    monkeypatch.setenv("PYTHONPATH", str(shadow))
    if entrypoint == "sft" and not packing:
        native_path = authored.parent / "train.yaml"
        valid_bytes = native_path.read_bytes()
        invalid = yaml.safe_load(valid_bytes)
        invalid["training"]["not_a_native_setting"] = True
        native_path.write_text(yaml.safe_dump(invalid))
        failed = tmp_path / "rejected-native-config"
        with pytest.raises(HubError, match="not_a_native_setting"):
            prepare(authored, bindings, failed)
        assert (failed / "preparation-failed.json").is_file()
        failed_run = Path(json.loads((failed / "preparation-failed.json").read_text())["run_directory"])
        # The ownership lock persists deliberately; no run or active attempt does.
        assert [path.name for path in output_root.iterdir()] == ["." + failed_run.name + ".handoff.lock"]
        with _run_lock(failed_run):
            assert not failed_run.exists()
        native_path.write_bytes(valid_bytes)
    result = prepare(authored, bindings, handoff)
    manifest = _verify_handoff(handoff)
    assert result["prepared_examples"] == 5
    run = Path(manifest["run_directory"])
    assert (run / "src/post_training/methods/sft.py").is_file()
    assert "singularity exec --rocm" in (handoff / "native-launch/launch.sh").read_text()
    assert not (handoff / "launch.py").exists()
    assert not (run / "slurm/launch.sh").exists()
    assert manifest["native_frozen_files"]["src/post_training/methods/sft.py"]
    program = """
import sys
from pathlib import Path
from post_training.config import PostTrainingConfig
from post_training.methods.sft import build_sft_trainer
cfg=PostTrainingConfig.load(sys.argv[1])
trainer=build_sft_trainer(cfg,Path(sys.argv[2]))
assert len(trainer.train_dataset)>0
"""
    completed = subprocess.run([sys.executable, "-c", program, str(run / "config.yaml"), str(run)], env={**os.environ, "PYTHONPATH": str(run / "src"), "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "WANDB_MODE": "disabled"}, capture_output=True, text=True, timeout=180)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    evidence = json.loads((run / "preparation-check.json").read_text())
    assert evidence["examples"] == 5 and evidence["exact_tokens_masks_and_labels"]
    assert not list((run / "checkpoints").glob("checkpoint-*"))
    # Synthetic process evidence tests the native continuation interface only;
    # this CPU check has not launched the generated GPU command.
    receipt = Path(manifest["execution_directory"]) / "process-result.json"
    terminal = {"schema_version": 1, "job_id": "42", "step_id": "3", "restart_count": 0, "state": "FAILED", "exit_code": {"status": 75, "signal": 0}, "ended_at": "2026-12-17T15:00:00+00:00", "node_names": ["node0"], "observation_sha256": "sha256:" + "a" * 64, "proctrack": "proctrack/cgroup"}
    receipt.write_text(json.dumps({"schema_version": 3, "kind": "native_process_result", "handoff_id": manifest["handoff_id"], "run_directory": str(run), "exit_code": 75, "simulation": True, "scheduler": terminal}))
    collected = collect_training(handoff, tmp_path / "collection", execution_receipt=receipt)
    assert collected["native_frozen_source_matches"] is True
    values = yaml.safe_load(bindings.read_text())
    values.update(simulation=True, continuation="resume", resume_handoff=str(handoff))
    bindings.write_text(yaml.safe_dump(values))
    if entrypoint == "sft":
        assert set(manifest["authored_files"]) == {"run.yaml", "model.yaml", "train.yaml"}
        campaigns = tmp_path / "campaigns"
        campaigns.mkdir()
        (campaigns / "iteration.md").write_text("Reconsider the later RL checkpoint after an evaluation repair.\n")
    resumed = tmp_path / "resumed"
    prepare(authored, bindings, resumed)
    next_manifest = _verify_handoff(resumed)
    assert next_manifest["native_frozen_files"] == manifest["native_frozen_files"]
    assert next_manifest["files"]["config.yaml"] == manifest["files"]["config.yaml"]
    assert next_manifest["simulation"] is True
