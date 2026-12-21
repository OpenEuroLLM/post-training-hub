# From native shutdown to an evaluated checkpoint

Start with the [Prime-RL workflow guide](../../docs/PRIME_RL_POSTRUN.md) for
the everyday interface. The public CLI supports both executing fresh
`--pin-parent` prepared bundles (`./hub prime-rl run`) and running postrun
(`./hub prime-rl postrun`) against either a completed prepared bundle or a
retained historical reference diagnostic attempt. The prepared-bundle route now has [bounded connected TensorWave evidence](../../docs/reviews/connected-sft-rl-postrun-20261220.json):
FP32/2048 training from the retained SFT export, checkpoint/optimizer audit,
fresh FP32 sampler readback, and 64-item BF16 development evaluation through
the public CLI. Qualification remains unassessed; BF16/64K RL and LUMI RL
remain unqualified, and LUMI testing resumed on 20 December. Its runtime adapter has focused CPU coverage. Four fresh,
simulated CLI workflow trials of the older diagnostic route passed independent
review. Against that
diagnostic layout, an [earlier compute-node
attempt](../../qualification/prime_rl/tensorwave/public-cli-readback-failure-20261219.json)
passed audit but failed its readback source check before evaluation, and a
later [TensorWave public-CLI run](../../qualification/prime_rl/tensorwave/public-cli-completion-20261219.json)
(Hub `2acc9ec`, invoked as `python -B -m prelude_hub prime-rl postrun`; the
`./hub` shell launcher was not executed) completed checkpoint audit, explicit
FP32 final sampler reload/readback, and 64-item development evaluation on the
existing seven-update checkpoint with no new training. That historical
diagnostic run remains `UNQUALIFIED_DIAGNOSTIC` with release and reuse false,
BF16/8192 evaluation, and `runtime_model_verified: false` (see the scope limits
below).

`prelude_hub.prime_rl_postrun.run_postrun` joins Prime-RL's terminal completion
evidence, checkpoint audit, final sampler readback, and `oellm-eval` retention
evaluation. It is a small integration API supporting both completed prepared
runs (via `completion_path`, assembled in the public assembly section below) and
retained reference diagnostic attempts (via `decision_path` and retained
diagnostic inputs). There is no new run descriptor or scheduler. It uses
existing `JobSpec` objects and local or allocation-bound Slurm execution
backends.

The service reports the selected checkpoint/output, stage starts, elapsed time,
validated outcomes and log or receipt locations on stderr. Progress is separate
from returned evidence and leaves stdout available for JSON; unavailable stderr
does not change the result. See the [CPU review](../../docs/reviews/postrun-stage-progress-20261219.json).

The current implementation has CPU subprocess and fake-Slurm coverage. A local
seven-update AdamW checkpoint has also passed the real native DCP auditor through
this service, followed by a simulated evaluator. Ordinary RL terminal evidence
and evaluation in that check were fixtures. No site workflow is qualified by it.
The [independent review](../../docs/reviews/prime-rl-postrun.json) records the
corrected missing-identity and incomplete-evidence cases, with 63 repository tests
and 15 independent checks passing for the original audit/evaluation handoff.
The [final sampler stage review](../../docs/reviews/final-sampler-readback.md)
includes CPU subprocess, fake-Slurm and native-producer integration checks.
Its [pinned native command](FINAL_SAMPLER_READBACK_PIN.json) owns the engine and
cleanup. The subsequent [TensorWave FP32 diagnostic](../../qualification/prime_rl/tensorwave/fp32-end-to-end-20261219.json)
completed the actual audit, sampler reload and evaluation chain with independent
review. Its bounded diagnostic scope and evaluator runtime-identity limitation
remain explicit; this does not qualify the BF16 recipe or a release.

For the retained **diagnostic layout**, the training inputs are the retained
decision, native TOML, supervisor report, execution receipt and exact Slurm
terminal observation. The execution receipt's `argv` identifies the authored
command; `executed_argv` retains the execution wrapper. Its input IDs must
include the SHA256 identities of the decision and native configuration. The
command explicitly names `--decision`, `--config` and `--report`. The
supervisor binds those input hashes and the observation ID. For completed
**prepared bundles**, the public assembly route passes `completion_path`
(`PREP/run-completion.json` in `completed` status) alongside the Hub execution
receipt and Slurm terminal observation (see Public assembly contract below).

Before starting postrun processes, the handoff requires:

- Native and wrapper exit code 0, stopped owned processes and successful final
  collection, with the existing diagnostic classification preserved for
  diagnostic attempts.
- Native `request_drain` closure and acknowledgement receipts. Token exports
  alone do not establish completion of the final optimizer update.
- Exact scheduler job, step, restart and host identities for real execution.
  CPU fixtures remain simulated.
- The selected final checkpoint and HF export belonging to the executed run's
  configured update horizon. Separate checkpoint roots are explicitly unsupported.

The native commands remain owned by their respective repositories:

```bash
uv run python "$PRIME_RL/scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py" \
  --checkpoint "$RUN/checkpoints/step_7/trainer" \
  --export "$RUN/weights/step_7" --config "$CONFIG" --output "$POSTRUN/audit"

uv run python "$PRIME_RL/scripts/parity_diagnostics/sampler_readback.py" \
  --config "$INFERENCE_CONFIG" --export "$RUN/weights/step_7" \
  --step 7 --output "$POSTRUN/readback" --timeout-seconds 900

uv run python -m oellm.posttrain_retention evaluate \
  --source "$RETAINED_SOURCES" --model "$RUN/weights/step_7" \
  --candidate "$CANDIDATE" --round-id "$ROUND" \
  --subset-items 16 --seed 464 --output "$POSTRUN/evaluation"
```

Use the pinned owner environments for these commands. Site images, resources,
timeouts and the existing allocation belong in the execution backends and jobs.
`step_7` is an example: the service derives the final step from native
completion for prepared runs, or from the retained decision and configuration
for the diagnostic layout. All native output directories must be new.

The sampler stage is required when the training configuration declares
`trainer.model.compute_dtype="float32"`. Supply the native FP32 TP1
`request_drain` inference configuration. The producer starts a fresh engine,
explicitly reloads the audited final export, compares all resident weights,
and closes the engine. Initial loading alone does not pass this check.
Its `JobSpec.input_ids` must include the inference file's byte SHA256 and
`digest({"format": "hf", "files": export_inventory})`, using the native
auditor's complete export inventory. BF16 workflows may omit this stage.

Diagnostic-layout API example (the prepared-bundle `completion_path` route is
assembled in the public assembly section below):

```python
from prelude_hub.prime_rl_postrun import run_postrun

result = run_postrun(
    decision_path=decision_path,
    config_path=native_config,
    supervisor_path=supervisor_report,
    training_receipt_path=training_receipt,
    terminal_path=training_terminal,
    output=new_postrun_directory,
    audit_job=audit_job,
    readback_job=readback_job,
    evaluation_job=retention_job,
    audit_backend=cpu_backend,
    readback_backend=gpu_backend,
    evaluation_backend=gpu_backend,
)
```

An unsuccessful audit or readback stops before evaluation. A passing audit must bind the same
configuration, final optimizer counters, tensor-record stream and complete model
and checkpoint inventories. The evaluator must then return the exact audited
model inventory and all requested benchmarks and items. Its candidate receipt
binds the retained native request, declared protocol and population; scoring and
normalization remain native evaluator responsibilities. The effective protocol
is computed by native normalization, not independently reconstructed by the
hub. Its explicit SHA256 identity is retained for comparison with predeclared
controls; the prepared population ID must match the candidate. Missing IDs or
null/nonfinite per-item scores block completion.

The Hub independently joins the sampler's generation-1 `post_update_fp32`
report to that export, the full tensor-record hashes and physical worker
observations. Retained journal chains must establish initialization, reload,
cache reset, closure and acknowledgement within the observed execution interval.
Real Slurm execution also binds journal hosts to the exact completed step.
Missing, changed, replayed or incomplete evidence blocks the handoff. The
report and supporting files are rechecked after evaluation.

Plain evaluation retains `runtime_model_verified: false`. Optional
[`hf-resident-v1`](../oellm-eval/RESIDENT_WEIGHTS.md) observations bind the actual
scoring model's weights to the selected export; Hub joins the native proof and
retains its scoped claims and file inventory. Synthetic ancestry always keeps
the boolean false. The current retention protocol explicitly requests BF16 evaluation and
an 8192-token maximum, including for an FP32 training export. The resulting request
and `evaluation_model_args` preserve that choice; this is not FP32 evaluation or a
same-weight numerical parity test.

Each stage retains its own process receipt and, on Slurm, terminal observation.
`result.json` exists only after the complete handoff passes. On failure, keep the
original attempt and any stage receipts; absence of `result.json` is not a
successful handoff. For historical reference diagnostic attempts, a complete
result remains `UNQUALIFIED_DIAGNOSTIC`; for ordinary prepared runs,
qualification remains unassessed. In both cases, release eligibility and
descendant reuse remain false, and runtime acceptance or any policy decision to
reuse an artifact requires its own reviewed evidence.

## Public assembly contract

The lightweight `./hub prime-rl` commands (`run` and `postrun`) run on Python
3.11+ without controller-side training dependencies, stream stage progress to
`stderr`, and support `--json` output on `stdout`. On clusters, both require an
existing owned Slurm allocation (`--allocation JOB_ID`); neither allocates nor
releases nodes. Local CPU fixtures omit `--allocation` and remain simulated,
with no simulation override for real runs.

### Native preparation and `./hub prime-rl run`

In the Prime-RL checkout's own environment, native preparation runs as:

```bash
uv run python -m prime_rl.utils.prepare_rl \
  --config recipe.toml --site site.toml --bindings paths.json \
  --pin-parent --output PREP
```

Default `prepare_rl` without `--pin-parent` remains offline configuration-only.
`--pin-parent` creates and pins the executable parent/config bundle: it locks one
exact local parent directory across trainer, inference, and orchestrator and
automatically inventories parent bytes without hand-authored hashes. `paths.json`
supplies native asset substitutions only—it is distinct from Hub's operator
runtime profile (`runtime.json`). `PREP` must be a new, non-relocatable directory
addressed by one absolute path across native and Hub checkouts. `prepare_rl`
does not generate `final-readback.toml`.

The combined schema-1 route supports one fresh managed single-node full-model
trainer with finite authored `max_steps`, filesystem `request_drain`, full DCP
checkpoint and safetensors HF export. The current [ordinary BF16 source](ORDINARY_BF16.md)
also supports an executable schema-2 component bundle:

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer trainer.template.toml --orchestrator orchestrator.template.toml \
  --inference inference.template.toml --deployment deployment.three-node.toml \
  --bindings paths.json --pin-parent --output /absolute/new/PREP
```

Its native deployment supplies the trainer/policy task plan; Hub validates that
the operational profile's node/GPU resources match it, then invokes the same
native `run_prepared` on each owned task. Per-task runtime paths and scheduler
receipts are joined before accepting completion. Use the [dated recipe](../../models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval/README.md)
for the separately scoped actual single-node and three-node layouts. Source
support is not runtime/numerical qualification. Resume, LoRA and NCCL broadcast
remain outside these executable prepared routes.

`./hub prime-rl run PREP --bindings runtime.json [--allocation JOB_ID]`
atomically claims `PREP/execution`, making each prepared bundle single-use. Hub
owns execution receipts, logs, and Slurm terminal records under `PREP/execution`;
native `run_prepared` owns preflight, RL launch, process shutdown, pinned parent
and source checks, observed per-rank `optimizer.step` completion events, and
final-save completion. For FP32 trainer configs, `run_prepared` preflight creates
and validates `PREP/final-readback.toml` immediately before launching training,
failing early on unsupported readback settings. Native source inventory covers
`src/`, `packages/`, `pyproject.toml`, `uv.lock`, and optional Git identity;
installed dependencies, container layers, and runtime source origins are retained
and checked separately, and source inventory alone is not loaded-model or
numerical proof.

Native `PREP/run-completion.json` starts as a failed reservation and therefore
exists for failed runs as well; its existence alone does not confirm completion.
On a successful native run its status becomes `completed`, and Hub writes
`PREP/execution/result.json` only after all Hub checks pass. These files attest
run and lifecycle completion only—not audited optimizer tensor counters, export
correspondence, or model quality. Failures after claiming `PREP/execution` retain
`PREP/execution/failure.json` alongside raw logs, receipts, and any native
`run-completion.json` reservation or failure record. To retry training, preserve
the failed `PREP`, fix inputs, prepare a fresh `PREP`, and run it.

### Postrun inputs and `./hub prime-rl postrun`

`run_native_postrun(attempt, bindings=..., evaluation_options=..., output=...,
allocation=..., inference=...)` in `prime_rl_postrun_entrypoint` and
`./hub prime-rl postrun` assemble `run_postrun` for either:

- A **completed prepared bundle (`PREP`)** containing Hub's accepted
  `PREP/execution/result.json`, its bound inputs, receipt and runtime evidence,
  Slurm terminal evidence where required, plus native `PREP/run-completion.json` with
  `status == "completed"` (passed via `completion_path`). A bare checkpoint
  folder or failed/incomplete bundle is rejected; native completion cannot
  override a failed Hub acceptance check. Final update count (the
  recipe's actual configured `max_steps`, never a fixed seven), final DCP
  checkpoint, HF export, config, and pinned parent-to-child-to-evaluation
  identity derive directly from native completion. Prepared FP32 runs use
  `PREP/final-readback.toml` created and validated by `run_prepared` preflight,
  and reject `--inference`. BF16 completions currently omit readback without
  dtype or precision edits.
- A **retained historical diagnostic attempt**: an explicit `ROOT/attempts/NAME`
  retaining `configs/rl.toml`, `ordinary-bound/decision.AUTHORIZED.json`, and
  `ordinary-supervisor.json`, paired with `ROOT/execution/NAME` retaining
  training `receipt.json` and (on Slurm) `terminal.json`. FP32 defaults to
  retained `configs/final-readback.toml`; `--inference` selects another retained
  native TOML only for this diagnostic layout.

Neither mode searches for a latest run or selects an incomplete attempt.
Observed training update events confirm per-rank `optimizer.step` completion,
while tensor counters and export correspondence still require the native
checkpoint audit in `postrun`. The ordinary summary preserves
`training_observation_status`, including `inconclusive_no_observed_trainer_reload`
when no sampled batch consumed an observed trainer reload. Operational completion
does not promote that observation to successful reload evidence.

### Operator operational profile (`runtime.json`)

Operators author and supply `runtime.json`. The [ordinary BF16 operator guide](OPERATOR_BF16.md)
provides an unbound example and a thin inventory helper using the existing
Hub validators; it does not choose runtimes or fabricate observations. The
schema-1 operational profile has `site` (the existing `Site`
mapping), `controller_environment`, `pinned_files`, `source_roots`, and `stages`,
alongside `schema_version`. A single profile may declare `training` alongside
`audit`, `readback`, and `evaluation`. Each stage supplies `argv_prefix`,
`resources`, and `timeout_seconds`; `training`, `readback`, and `evaluation`
additionally supply `native_timeout_seconds`. For `training`,
`native_timeout_seconds` budgets native launch and supervision; size
`timeout_seconds` with extra headroom for evidence drain/cleanup (~30s) and
streamed checkpoint collection. Prefixes accept `{stage_directory}` and,
for training only, `{task_directory}` substitution, with no shell commands or
native scientific selectors. Schema-2 workers require separate task runtime
paths and an explicit `site.environment.PRIME_RL_TRAINER_RDZV_PORT`. File pins
contain SHA256 and byte counts; source roots contain complete relative
inventories, including symlink targets confined to fully inventoried roots.
Conflicting input pins are rejected.

`controller_environment` configures the Slurm client and accepts only the
execution backend's scheduler-related settings. Python startup and offline
settings belong in the CLI process environment or explicit worker prefix.

### Evaluation options and postrun output

Evaluation choices remain a JSON argv list of existing native flags:
`--source`, `--candidate`, `--round-id`, `--subset-items` and `--seed`, each once.
The optional pair `--runtime-verification hf-resident-v1` requests native
resident-weight proof; duplicate, unknown or unsupported options fail before launch.
The source resolves relative to that options file. The service supplies model,
output and timeout arguments; it does not create another scientific schema or
change native scoring. The current evaluator still fixes BF16/8192 explicitly.

`postrun` reserves a fresh output directory containing frozen `inputs.json`,
`jobs.json`, per-stage `execution/` evidence and the service's `postrun/` results.
Errors before acceptance, including artifact validation or an interrupted result
save, retain `failure.json` with the error and retry instructions. If it exists,
the attempt failed even if `result.json` also exists.
Inputs and source inventories are checked before and after execution; raw
receipts survive a failed post-execution check. Slurm's live allocation end time
must leave the full stage budget available before launch. Retrying uses the same
successful `PREP` (or diagnostic attempt), preserves the failed output, chooses
a new `--output`, and reruns audit, readback, and evaluation from scratch;
`postrun` never retrains and cannot resume only evaluation. The authoritative
`NEW_DIRECTORY/result.json` binds the unchanged native `postrun/result.json` and
the runtime-proof files. It is written only after all checks pass; a native-only
result does not establish combined completion.

## Runtime adapter

Real stages use the shipped `prime_rl_postrun_runtime.py` through their operational
argv prefix. Start with an absolute host Python executable, optionally `-B`,
then the shipped adapter; host environment wrappers are unsupported. The adapter
receives `--stage`, `--stage-directory
{stage_directory}`, `--interpreter` and `--interpreter-sha256`, then `--` and the
container/runtime argv ending at that inner interpreter (optionally `-B`). Use
the full adapter option names; abbreviations are rejected. Hub
appends the native owner command. Images, read-only overlays, host executables
and source trees need retained pins. The inner interpreter is checked inside its
own namespace; a host binary at the same path is not a substitute.

Login and compute nodes can also have different container-launcher builds at the
same path. Use `--worker-launcher-sha256 SHA256` to declare the exact top-level
Apptainer/Singularity binary expected on the worker. Keep that declaration
separate from shared file pins; the worker verifies it before and after the
runtime process, and the collected launch/exit proofs bind it to the authored
stage. Retain login-host observations separately when preparing the profile.
Profiles without this flag keep the shared-binary verification contract.

Singularity/Apptainer prefixes must include exactly one explicit fresh home bind:
`--home {stage_directory}/runtime/home:/CONTAINER_HOME`. Its source must be the
stage's fresh home. Container bind, home and working-directory destinations must
be canonical absolute paths: one leading slash, with no `.` or `..` segments or
repeated/trailing separators. Apptainer/Singularity must be the first executable
after the adapter's `--`; nested container launchers are unsupported. The bootstrap
checks actual HOME/cache/tmp values against the resolved bindings and requires
user site-packages to be disabled before Python startup.

The adapter creates fresh `runtime/home`, `runtime/cache` and `runtime/tmp` below
each stage directory. Container binds and explicit cache settings must preserve
that separation. A short container bind such as
`{stage_directory}/runtime/tmp:/hub-tmp` supports long host output paths; set
`TMPDIR` and `VLLM_RPC_BASE_PATH` to `/hub-tmp` in the explicit runtime argv.
Explicit fresh home/cache/tmp values use the same canonical path rule before
bind mapping; `..` must not cross a container mount boundary.
An explicitly declared shared UV dependency cache requires offline operation.
The adapter does not install dependencies or change native TOML.

Bindings must also preserve fresh paths under parent and child mounts, including
short aliases. Conflicting mappings reject; parent aliases that map to the same
fresh host paths remain supported. Declare supported container settings in the
profile instead of inheriting them from a shell. The only inherited
`APPTAINER_`/`SINGULARITY_` controls allowed are absolute `CACHEDIR` and `TMPDIR`
paths for the host image tool. These do not qualify an inner training cache.
Inherited `APPTAINERENV_`/`SINGULARITYENV_` fields are accepted only when the
adapter overwrites them with its controlled cache, temporary-directory or Python
settings; inherited home, scheduler and device overrides reject. Actual site
mount defaults and container-internal symlinks still need runtime qualification.

The inner bootstrap checks the interpreter and native import origins, including
parent packages and the checkpoint auditor's sibling helper. It compares each
Prime-RL origin with the selected native source; the evaluator must resolve
to one unambiguous retained owner tree. A different pinned checkout is not an
interchangeable owner. Native exceptions retain their original traceback and
exit behavior. The bootstrap compares each
forwarded scheduler/device variable with its own original value. It does not
equate physical ROCr indices with logical HIP indices: `ROCR_VISIBLE_DEVICES=5`
and `HIP_VISIBLE_DEVICES=0` can be a valid pair. Device UUID identity remains
unverified. Failed processes retain their original exit and scheduler terminal
evidence as well as logs. Failure reports distinguish the outer adapter's exit
from the launched runtime's exit and any launcher verification error. A runtime
exit alone cannot establish that the native owner started: container startup or
the inner bootstrap can fail first.

The combined result retains `native_result`, per-stage `runtime_proofs`,
`runtime_provenance_verified` and `device_identity_verified`. Runtime provenance
here means interpreter, native source origins and pinned runtime inputs; it is
not a claim of loaded model weights, full dependency equivalence or numerical
agreement. The evaluator's `runtime_model_verified` remains unchanged. Direct
CPU fixture prefixes remain supported with simulation visible, empty runtime
proofs and `runtime_provenance_verified: false`.
