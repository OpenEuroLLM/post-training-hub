# Two-node qualification

These bounded fixtures exercise the native SFT workflow on two physical Slurm nodes: collective preflight, interruption, collection, continuation, checkpoint loading and evaluation. They use a tiny random model and synthetic conversations. GPU execution is real; `simulation: true` remains on the scientific inputs and evidence.

The caller supplies one owned allocation and releases it afterward. These controllers only launch and observe steps. They require two nodes with one GPU, seven CPUs and 64 GiB per node. Run the login controller with Python 3.11 or newer and the hub source on `PYTHONPATH`; worker dependencies come from the pinned training/evaluation images.

Keep the filled-in site files and outputs outside Git. `native-site.yaml` uses JSON syntax, a valid YAML subset, so the login controller needs no YAML package. Its contents follow `clusters/lumi-native.yaml.example`, with `num_nodes: 2`, `gpus_per_node: 1`, `cpus_per_task: 7`, and `mem: 64G`. The caller prepares the cache directories and a short writable `/hub-tmp` bind. Allocation ownership, image pins and source archives must be checked before launch.

```bash
PYTHONPATH=src python3.11 qualification/lumi/two_node/preflight_controller.py \
  --root "$WORK" --site "$WORK/native-site.yaml" --allocation "$ALLOCATION"

PYTHONPATH=src python3.11 qualification/lumi/two_node/two_node_controller.py \
  --root "$WORK" --hub "$HUB_SOURCE" --retained "$FIXTURES" \
  --site "$WORK/native-site.yaml" --allocation "$ALLOCATION" \
  --attempt trial-01 --checkpoint-step 1000 \
  --postflight "$HUB_SOURCE/qualification/lumi/two_node/native_postflight_v3.py"
```

The retained fixture directory contains a clean pinned trainer at `work/native-upstream`, the tiny model and two conversations under `work/native-smoke-final/{model,synthetic.jsonl}`, its `fixture.json` with `source_commit`, and `tokenizer-inputs/{qwen,qwen3.jinja}`. These are outputs of the earlier single-device fixture preparation. They are inputs here, never downloaded or rebuilt implicitly.

Training stops after all rank fingerprints are readable at step 1000 and resumes toward step 2000. Terminal scheduler evidence and successful collection gate continuation. A failed attempt remains failed; reuse a fresh attempt name after correcting its cause. The native resume check compares aggregate weight/optimizer fingerprints with native tolerances. It does not establish byte-identical tensors or scheduler, RNG and sampler restoration. The postflight separately checks changed model parameters, finite output and exact checkpoint save/load logits.

Evaluation runs after successful training with a separate one-GPU evaluation Site and runtime pin file:

```bash
PYTHONPATH=src python3.11 qualification/lumi/two_node/eval_controller.py \
  --root "$WORK" --hub "$HUB_SOURCE" --allocation "$ALLOCATION" \
  --handoff "$WORK/trial-01/resume-handoff" --attempt eval-01 \
  --site "$WORK/eval-site.json" --runtime-pins "$WORK/eval-runtime-pins.json" \
  --eval-source "$EVAL_SOURCE"
```

The runtime pin file names the image and read-only overlay with their SHA256 digests. The pinned evaluator tree must match `eval-source-files.json`; its path belongs in the evaluation Site's `PYTHONPATH`. The evaluation controller verifies those bytes and the checkpoint identity before accepting two native inference items. This exercises the inference handoff; it is not a benchmark-quality, full evaluation-matrix or cross-environment parity claim.

The optional `guard_ownership_controller.py` accepts the same `--root`, `--site`, and `--allocation` arguments and a fresh `--attempt`. It tests the actual two-host shared filesystem with a bounded shell shim in place of native training: duplicate worker rejection, a shared lease surviving its test parent's death, and release after the last worker exits. All fixture state is separate from the scientific run.

`checkpoint_state_audit.py --handoff HANDOFF --output NEW_DIRECTORY` reads retained scheduler progression and per-rank RNG file inventories. It loads scheduler state with Torch's restricted loader and never deserializes the RNG payload. It does not prove in-memory RNG or sampler restoration.

Run the CPU helper regressions with `PYTHONPATH=src uv run --project qualification --locked python -m pytest qualification/lumi/two_node -q --no-cov`. They cover missing rank evidence, delayed accounting, the successful flow, failure gates that prevent continuation, actual local guard/parent process behavior, and scheduler/RNG artifact checks. Actual cluster evidence remains separate from those tests.
