# Public SFT interface qualification

This bounded trial exercises `./hub sft run`, `status`, `finish`, and `resume` on two physical LUMI nodes. It uses the retained tiny random Qwen3 model and two synthetic conversations. The controller needs only Python 3.11's standard library; workers use the native training image. It never creates or releases an allocation.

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
