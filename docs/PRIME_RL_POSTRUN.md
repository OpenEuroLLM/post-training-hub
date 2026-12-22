# Running Native Prime-RL

Edit your native recipe inputs, prepare a single-use bundle in the pinned Prime-RL environment, run training in an existing cluster allocation, and audit and evaluate the final export into a fresh evidence directory (`edit -> prepare -> run -> inspect/postrun`).

Prelude RL training targets at least **32,768 tokens**. The seven-update recipe below uses 2K for a short integration check; its results do not qualify 32K training. [Current 32K results](PROGRESS.md#tensorwave-32k-rl-target-22-december) distinguish configured context limits from sequence lengths actually exercised.

> **Status:** Ordinary seven-update BF16 training (`run`) and `postrun` (checkpoint/export audit and `oellm-eval` evaluation, skipping FP32 readback) have completed on both LUMI (executed Hub `a10f010`, native `8c510506`; [LUMI ledger](reviews/bf16-three-node-postrun-20261221.json)) and TensorWave (executed Hub `724f267`, native `e53f624e`; [TensorWave ledger](reviews/tensorwave-bf16-postrun-20261221.json)). These templates have focused CPU checks; their GPU evidence belongs to the executed commits above. Source support and these unbound examples do **not** qualify a new parent model, runtime, or cluster layout, and do **not** establish learning quality, 64K context, efficient serving, or release/descendant reuse (see [detailed status](PROGRESS.md)).

## What you need

- **Pinned native Prime-RL environment:** built from the chosen native BF16 source ([native source setup](../integrations/prime-rl/ORDINARY_BF16.md)).
- **Recipe templates:** start from [`models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval/`](../models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval/README.md) (combined single-node or split three-node templates).
- **Asset and native-hash bindings (`paths.json`):** supplied by your operator for native preparation. It points to your immutable local HF parent model, the reviewed four-row IFEval `save_to_disk` dataset, fastText (`lid.176.bin`) and NLTK (`punkt_tab`) resources, site network interfaces, and the four native BF16 hashes produced by native validation on your target workers. Private placeholders are mandatory to replace locally; this repository never downloads assets silently.
- **Hub runtime profile (`runtime.json`):** a separate operator-supplied file for `./hub prime-rl run` and `postrun` that pins the cluster container/image, immutable source exports, and resource budgets. `paths.json` (native prep inputs) and `runtime.json` (Hub execution profile) have different roles and are not interchangeable ([operator handoff](../integrations/prime-rl/OPERATOR_BF16.md)).
- **Evaluation options (`retention.args.json`):** your JSON list selecting the evaluation cohort (start from `retention.args.example.json` in the recipe directory).
- **Existing Slurm allocation (`JOB_ID`):** required on clusters for both Hub commands—neither reserves or releases nodes. Omit `--allocation` for local CPU fixtures.

## 1. Prepare the bundle (Prime-RL checkout)

Work from an edited copy of the recipe directory in the operator-provided native environment/container, with the parent and shared paths mounted. Set `RUNTIME_PYTHON` to its absolute Python path. Choose the preparation command that matches your deployment; both produce a `/abs/PREP` bundle for the same Hub `run` and `postrun` commands.

**Combined single-node (schema 1):**

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.prepare_rl \
  --config rl.template.toml \
  --site site.single-node.toml \
  --bindings paths.json \
  --pin-parent \
  --output /abs/PREP
```

**Split components / multi-node (schema 2):**

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.prepare_components \
  --trainer trainer.template.toml \
  --orchestrator orchestrator.template.toml \
  --inference inference.template.toml \
  --deployment deployment.three-node.toml \
  --bindings paths.json \
  --pin-parent \
  --output /abs/PREP
```

`--pin-parent` locks the recipe to one immutable local parent directory across trainer, inference, and orchestrator. Use a **brand-new, absolute shared path** for `/abs/PREP` under the profile's `site.work_root`, outside source/parent directories and reachable at the same path from every worker node. Prepared bundles are non-relocatable and single-use—do not move or reuse them.

With the native managed-service extension, schema 2 can prepare several policy
replicas and an optional frozen rubric judge. Set the native deployment's
`num_infer_replicas` and `policy_replicas_per_node`, and author one policy URL per
replica plus the matching `orchestrator.model.client.request_drain_replicas`.
Each policy is TP1/DP1 on one assigned GPU; replicas may share a policy node.
Add `--judge judge.template.toml` to the preparation command for a separately
pinned judge model on an additional node. Native preparation validates that its
endpoint and model match the rubric-judge environment inputs. Keep placement and resource budgets in
the native deployment and Hub runtime profile.

This extension requires a newer native producer than the executed commits cited
above. Its [review record](reviews/prime-rl-services-20261222.json) identifies the
tested producer and CPU compatibility scope; managed replicas/judge have no new
GPU or cluster qualification from this change. The existing IFEval recipe is a
singleton starting point, so these settings must be authored explicitly:

- Keep `num_infer_nodes = 1` and `orchestrator_on_inference = true`. Total nodes are
  trainer nodes + policy nodes + one optional judge node, where policy nodes are
  `ceil(num_infer_replicas / policy_replicas_per_node)`. Match this total in the
  Hub runtime resources.
- List unique policy `http://host:port/v1` URLs in replica order in
  `orchestrator.model.client.base_url`. Services on other nodes need reachable
  node addresses; each replica's port and task must match native preparation.
- The judge occupies its own final node with `tp * dp <= gpus_per_node`. Author
  its dtype and context limit explicitly. It uses frozen inference, without the
  policy's `native_bf16` instrumentation, and `--pin-parent` retains its separate
  immutable model inventory.

The same Hub `run`, `status` and `postrun` commands consume these bundles. Hub
checks each replica's pinned config, task/device placement, startup engine and
owned process, native-reported closure/acknowledgement for every startup engine,
and cleanup; it also checks the judge's separate parent and configured server
port. Native Prime-RL owns service startup, request draining and event
verification. These metadata checks preserve `qualification: unassessed`; a new
model, replica layout or judge runtime still needs its own execution validation.

## 2. Run training (Hub checkout)

```bash
./hub prime-rl run /abs/PREP \
  --bindings runtime.json \
  --allocation JOB_ID
```

For FP32 trainer configs, run preflight derives and validates `PREP/final-readback.toml` immediately before launching training, failing early if readback settings are unsupported. BF16 runs do not require a readback config.

`PREP/execution/result.json` is written only after all Hub checks pass; native training details live in `PREP/run-completion.json`. Passing `run` confirms training execution completed, not audited checkpoint tensors or model quality.

Wait for `run` to return successfully before starting `postrun`. A native `status: incomplete` snapshot does not establish whether the run is still active. Older producers write provisional `status: failed` with both `failure` and `lifecycle` null; that snapshot does not establish a terminal failure either. Inspect the owning process, native lifecycle, and exact scheduler step before deciding recovery. Keep confirmed failed attempts; confirm that the owning process and scheduler step have stopped, then resolve the failure and prepare a fresh directory.

To inspect an existing preparation, including while its `run` command is still busy:

```bash
./hub prime-rl status /abs/PREP
./hub prime-rl status /abs/PREP --json
```

Status needs no bindings, allocation, native installation or site access. It shows
retained Hub acceptance, native completion, failure details and log locations.
`prepared` means no execution markers were found; `incomplete` means acceptance is
missing or inconsistent, and can include active workers. `failed` reports retained
failure evidence and does not prove that workers stopped. `completed` requires a
Hub result whose completion, input and receipt metadata still match their pins;
it does not recheck model/data payloads, runtime proofs or scientific qualification.

Current liveness always remains `unknown`. When retained records identify one
unambiguous Slurm step, status prints a copyable `sacct` query to run on the
original cluster. Inspect its exact step and restart history; an old receipt or
accounting row is not a fresh observation of worker ownership. Missing or
conflicting records leave the query unavailable. Status never runs that command,
changes evidence, cancels workers or relaunches training. Recovery-enabled native
component preparations can continue from an explicit saved step using the command
below. Older preparations without recovery capture remain unsupported.

### Resume a stopped recovery-enabled run

```bash
./hub prime-rl resume /abs/PREP --step 3 --output /abs/NEW_PREP \
  --bindings /abs/runtime.json --allocation JOB_ID
```

This prepares native recovery in a bounded runtime stage, then runs the new
preparation. Choose a saved interval explicitly; there is no automatic latest
checkpoint. Keep the original directory and select a fresh `NEW_PREP` each time.
Inspect shutdown first: native validation requires the stopped-task lifecycle and
cleanup records for every task, as well as full checkpoint state. A hard node loss
without those records cannot use this recovery route.

Single-node component deployments use this same workflow with the
[single-node native candidate](../integrations/prime-rl/ORDINARY_BF16.md).
Choose the trainer, policy and optional judge GPU counts in the native deployment;
preparation resolves their device slices. Keep that layout fixed for recovery.
This support has CPU validation; real GPU stop-and-resume remains to be qualified.

Before the first run, enable capture from the reconstructed native checkout/export
in its selected runtime, with `RUNTIME_PYTHON` set as in Section 1. Copy and fill
`configs/recovery/prelude-services/recovery-inputs.example.json` and
`bindings.example.json`, then prepare the separate recovery recipe:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.prepare_components \
  --trainer configs/recovery/prelude-services/trainer.toml \
  --orchestrator configs/recovery/prelude-services/orchestrator.toml \
  --inference configs/recovery/prelude-services/inference.toml \
  --deployment configs/recovery/prelude-services/deployment.toml \
  --judge configs/recovery/prelude-services/judge.toml \
  --bindings /abs/native-bindings.json --recovery /abs/recovery-inputs.json \
  --pin-parent --output /abs/PREP
```

The input document declares each environment's local source/data paths, data
identity and coverage attestation. Include exclusions and reward resources;
coverage association remains caller declared even when native checks verify the
listed bytes. Run this prepared bundle through the ordinary Hub `run` command.
The source must enable capture before training; an older run cannot add it later.

For a stopped capture-enabled source:

1. Confirm all owning processes and the exact scheduler step have stopped.
2. Pick a saved interval with **at least three updates remaining** in the original
   horizon. For the eight-update, interval-three example, **only step 3 qualifies**;
   step 6 is refused because it leaves two updates.
3. If hosts changed, supply the explicit placement file described below. Select
   matching training hosts and one recovery host in the existing runtime profile.
4. Run the resume command with a fresh output under `site.work_root`, then inspect
   `NEW_PREP` with status. Preserve the source and `NEW_PREP.recovery` evidence.

The separate native
`configs/recovery/prelude-services/` example authors eight total updates and saves
every three, so selecting step 3 leaves five updates. The original five-update
services recipe and its running attempts are unchanged and are not retroactively
recoverable. Source, runtime, science, parent, trainer ranks, policy/judge roster
and the original total horizon stay frozen. Recovery discards in-flight work; it
does not promise bitwise replay of asynchronous requests.

For a successor allocation with different hosts or ports, copy the source's native
`PREP/bindings.json`, edit the authored `TRAINER_ZERO_HOST`, `ROLLOUT_URL_01`,
`ROLLOUT_URL_02` and `JUDGE_URL` values, and add
`--placement /abs/new-placement.json`. This is the native placeholder binding file;
`--bindings` is the Hub runtime/site profile. Network interface changes use the
native `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` bindings where authored. Keep
model/data paths and all scientific/runtime identity hashes unchanged. Omitting
`--placement` retains old endpoints; if those hosts changed, subsequent training
can fail after claiming the new attempt. Update the profile's selected site
nodes to match the intended allocation. When `site.node_names` selects the training
hosts, also author `stages.recovery.node_names` with exactly one of those hosts for
the preparation stage. Without a fixed Site selection, recovery may omit its host
selection and let Slurm choose one node in the owned allocation. Hub does not guess role placement, and the
native owner rejects changes outside its permitted placement fields.

The operator profile needs both `recovery` and `training` stages. Start from
[`recovery.runtime.profile.example.json`](../integrations/prime-rl/recovery.runtime.profile.example.json),
edit explicit paths/resources, then use the [profile pinning helper](../integrations/prime-rl/OPERATOR_BF16.md). The
recovery stage performs CPU state validation inside the native runtime. It authors
one GPU for images that require GPU visibility to import their native stack;
operators may explicitly select zero if their runtime supports it. Site memory,
CPU and timeout budgets must cover reading full retained checkpoint/input bytes.
The Hub controller does not import Torch or DCP.

Allocation preflight budgets recovery plus training before claiming preparation;
each stage rechecks its remaining allocation time when it starts.

Preparation evidence lives in `/abs/NEW_PREP.recovery/`, including the frozen
request, native manifest, job, receipt, runtime proofs and any failure. Use
`./hub prime-rl status /abs/NEW_PREP` if preparation fails before creating its
handoff; status reads this adjacent evidence and remains offline. Once preparation
succeeds, run evidence lives in `NEW_PREP/execution/` as usual. A refusal before
claim leaves the requested output unused; after claim, preserve all evidence and
choose a fresh output. If training preflight refuses after preparation succeeded,
status can identify the still-fresh preparation for the ordinary run command.
A Hub-rejected recovery preparation cannot be run, even if native already wrote
a handoff. Independently prepared native recovery bundles without an adjacent Hub
operation remain supported by the ordinary run entrypoint.

The recovery source and CPU handoff checks do not qualify GPU FSDP, provider state,
CUDA/ROCm RNG, NCCL, actual model fit or a full successful composed training run.
The successful run still needs the usual final optimizer audit and evaluation.

## 3. Audit and evaluate (Hub checkout)

```bash
./hub prime-rl postrun /abs/PREP \
  --bindings runtime.json \
  --evaluation-options retention.args.json \
  --allocation JOB_ID \
  --output NEW_DIRECTORY
```

`postrun` reads the final checkpoint, HF export, config, and step count directly from the completed `PREP` bundle, then runs checkpoint/export audit and `oellm-eval`.

- **Readback:** BF16 runs skip FP32 sampler readback automatically without dtype edits. FP32 runs use `PREP/final-readback.toml` derived during run preflight. (`--inference` is only for historical diagnostic attempts.)
- **Output:** pass a path beside `PREP` that does not exist yet (do not pre-create it), outside source, checkpoint, and export trees. It is created only after input checks pass; `NEW_DIRECTORY/result.json` is written only after every stage passes.
- **Progress:** both `run` and `postrun` stream stage progress to `stderr`, print a concise summary to `stdout`, and accept `--json`.

## Authoring `retention.args.json`

Write a flat JSON argv array containing `--source`, `--candidate`, `--round-id`, `--subset-items`, and `--seed` once each. Relative `--source` paths resolve from the directory containing `retention.args.json`; model, output, and timeout flags are added automatically.

```json
[
  "--source", "./retained-eval-sources",
  "--candidate", "prelude-bf16-2026-12-21-dev",
  "--round-id", "2026-12-21-dev-screen",
  "--subset-items", "16",
  "--seed", "464"
]
```

The evaluator runs in BF16/8192 and leaves `runtime_model_verified: false` by default. A passing postrun leaves qualification unassessed, with release and descendant reuse set to `false`.

To verify which checkpoint weights the evaluator actually loaded, add the optional pair `"--runtime-verification", "hf-resident-v1"` to `retention.args.json` (requires the operator `oellm-eval` source setup in [resident-weights setup](../integrations/oellm-eval/RESIDENT_WEIGHTS.md)). Hub forwards the option, records `runtime_evidence` and `evaluation_files` in `result.json`, and fails the postrun—preserving the output directory—if the native proof is missing, altered, or unsupported. Enabling this check adds I/O and metadata overhead and changes the evaluation protocol (disabling the logits cache), so compare candidates under the same protocol. Synthetic runs remain `simulation: true` and `runtime_model_verified: false` even when weight checks pass, and verified real weights still do not establish numerical, tokenizer/config, or cluster qualification.

## Retrying after a failure

- **If training fails (`run`):** each `PREP` bundle is single-use. Keep the failed `PREP` intact for diagnosis, fix your inputs, prepare a **new `PREP`**, and run it.
- **If postrun fails (`postrun`):** keep `PREP` and any created output directory, fix the issue, pick a **new `--output`**, and rerun `postrun`. It never retrains and always reruns all postrun stages from scratch.

If a failed `postrun` already created its `--output` directory, inspect `failure.json` inside it for the recorded reason; if the prepared bundle or export itself is stale or invalid, preserve the failed directory and prepare a fresh `PREP` from your intended parent before running again.

For review, link your local parent directory, `PREP`, and `NEW_DIRECTORY/result.json`.

## Historical diagnostic attempts

`./hub prime-rl postrun` still supports the older reference diagnostic layout (`ROOT/attempts/NAME` with `ROOT/execution/NAME`), defaulting to retained `configs/final-readback.toml` (or an explicit `--inference PATH`).

## Further reading

- **Ordinary BF16 recipe:** [2026-12-21-ordinary-bf16-ifeval](../models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval/README.md)
- **Pinned native BF16 source:** [Ordinary BF16 native source](../integrations/prime-rl/ORDINARY_BF16.md)
- **Operator setup (`paths.json` and `runtime.json`):** [Operator handoff for ordinary BF16](../integrations/prime-rl/OPERATOR_BF16.md)
- **Stage contracts and native boundaries:** [Prime-RL integration reference](../integrations/prime-rl/POSTRUN.md)
- **PR summaries, durable storage, and review workflow:** [Collaboration guide](COLLABORATION.md)
