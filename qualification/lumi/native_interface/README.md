# Public SFT interface qualification

This trial exercises `./hub sft run`, `status`, `finish`, and `resume` in a caller-owned allocation. The default fixture uses two nodes, a tiny random Qwen3 model and synthetic conversations. Existing recipes can use their declared topology, including one or two nodes with eight GCDs each. The controller needs only Python 3.11's standard library; workers use the native training image. It never creates or releases an allocation.

First commit the complete candidate. On the development host, retain its exact source inventory outside the checkout, then transfer that Git archive and inventory to the dedicated cluster workspace:

```bash
python3 qualification/lumi/native_interface/prepare.py source \
  --hub "$HUB" --output "$SOURCE_PINS"
```

Use the existing private native site and retained fixture layout described in [the two-node guide](../two_node/README.md). Set the site to two nodes, one GPU per node, seven CPUs, `64G` memory and a bounded step limit. Its environment file must supply the existing offline/cache/runtime settings and its binds must include this fresh workspace. Keep the source archive immutable and separate from output files.

On LUMI, create a fresh trial directory and execute within the caller's owned allocation:

```bash
python3.11 "$HUB/qualification/lumi/native_interface/prepare.py" inputs \
  --root "$TRIAL" --retained "$FIXTURES" --site "$NATIVE_SITE" \
  --checkpoint-step 100

python3.11 "$HUB/qualification/lumi/native_interface/controller.py" \
  --hub "$HUB" --root "$TRIAL" --source-pins "$SOURCE_PINS" \
  --allocation "$ALLOCATION"
```

The native target is step 200. Once both rank fingerprints at step 100 are readable, the harness checks public status and live logs, then sends SIGINT to its own foreground CLI process. It requires the failed attempt's terminal collection before invoking explicit resume. `finish` is also exercised as a no-op on that retained collection; delayed accounting, if observed, is retried through `finish` alone. The harness retains every CLI command, stdout, stderr and exit code under `interface-evidence/`.

Acceptance requires two distinct observed training hosts, a successful child collection, unchanged parent checkpoint/evidence, complete finalized worker logs, and the native weight/optimizer restoration marker in the **new child's log files**. Historical receipt stdout cannot satisfy this check. Source bytes are checked before and after the trial. Missed checkpoint timing or any unexpected failure leaves the trial unqualified; use a fresh trial after investigation. The allocation owner remains responsible for cleanup if the controller or scheduler stalls.

This verifies the interface and native aggregate weight/optimizer fingerprints within their existing tolerances. It does not establish exact tensor-byte, in-memory scheduler/RNG/sampler restoration, model quality, evaluation, cross-cluster parity or release readiness. Synthetic lineage remains explicit. The earlier two-node model-forward/roundtrip and evaluation qualification remains separate.

Run local harness tests with:

```bash
uv run --locked pytest -q qualification/lumi/native_interface --no-cov
```

These tests use a fake public CLI with real local subprocesses and SIGINT, including inherited ignored signals, missing rank files, edited source/evidence, duplicate hosts and delayed accounting. They do not qualify LUMI.

## Qualify an existing recipe

Use a fresh output root in private bindings. This setup only writes the trial description; it leaves the authored run and bindings unchanged. Declare the recipe's actual first checkpoint, final target and site topology:

```bash
python3.11 "$HUB/qualification/lumi/native_interface/prepare.py" configured \
  --root "$TRIAL" \
  --run "$HUB/models/prelude/next/sft/prelude-v01-scale/capacity.run.yaml" \
  --bindings "$BINDINGS" \
  --checkpoint-step 3 --final-step 6 --nodes 1 --gpus-per-node 8 \
  --timeout-seconds 3600 --drain-timeout-seconds 600
```

Then run the same controller command above. For `distributed.run.yaml`, use a separate trial, fresh output root and two-node bindings, with `--nodes 2`. The controller waits for all 8 or 16 rank fingerprints, requires all requested physical hosts and finalized node logs, and keeps the original failed attempt. Missed interruption timing remains a failed qualification. Choose command and drain budgets that fit within the owned allocation; CLI `--timeout` and `--drain-timeout` override trial defaults.

The setup helper needs PyYAML and checks that the checkpoint interval, final target, retention and resume-check setting match this trial before writing its descriptor. The running controller remains standard-library only. Synthetic lineage comes from bindings and is preserved in the result. Scheduler resource requests alone do not establish GPU execution; the controller explicitly leaves that verification open. None of these fixtures establishes a 64K memory result unless native runtime observations show actual 65,536-token batches.

## Check that the trained checkpoint loads

After a completed attempt, run this worker in the native image with **one GPU visible**:

```bash
python3 "$HUB/qualification/lumi/native_interface/postflight.py" \
  --attempt "$ATTEMPT" \
  --probe-tokens 64 --output "$POSTFLIGHT_OUTPUT"
```

The postflight checks collection and checkpoint identities, the complete preparation-sidecar pin, and finalized worker logs. It rejects missing or unexpected checkpoint keys and verifies the loaded dtype and attention setting. It probes only the chosen short prefix with `logits_to_keep=1`, saves the model, frees it, then reloads and compares logits exactly. A backend that ignores the one-position request fails. The output directory must be new, outside the original run/attempt, and needs enough space for another model export.

For a resumed attempt, add `--resume-step 3` with its actual parent checkpoint step to also verify native restoration evidence. This requires nonempty optimizer fingerprints on every rank at both checkpoints and the restoration marker in the new attempt's logs. Without this option the report explicitly makes no optimizer-restoration claim, even when the attempt was resumed. A successful weight roundtrip cannot substitute for recovery qualification.

This short probe has its own recorded BF16/SDPA settings. It verifies load/save compatibility; it does not measure training memory or 64K attention. A ZeRO checkpoint without independently loadable HF weights fails here and requires a native export step. Use the identified export and a frozen native evaluation case for the next evaluation stage. See [scale qualification notes](SCALE_NOTES.md) for the remaining runtime measurements and native export gap.

For a short native evaluation of that verified export, use a pinned `oellm-eval`
installation with `lm_eval` in a one-GPU evaluation runtime:

```bash
python3 "$HUB/qualification/lumi/native_interface/evaluate.py" \
  --postflight "$POSTFLIGHT_OUTPUT/postflight.json" \
  --collection "$COLLECTION/report.json" \
  --round-id "$ROUND_ID" --output "$EVALUATION_OUTPUT"
```

The worker binds checkpoint weights and tokenizer files to the collected evidence,
then runs two explicit local multiple-choice items through the native evaluator.
It checks per-item scores against the native aggregate and retains source and
model identities. Receipt or source changes during evaluation fail the check.
The result remains a synthetic diagnostic even when training used real data;
use the campaign's actual evaluation cases to measure quality.
