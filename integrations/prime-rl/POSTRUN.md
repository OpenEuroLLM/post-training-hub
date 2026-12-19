# From native shutdown to an evaluated checkpoint

Start with the [postrun command guide](../../docs/PRIME_RL_POSTRUN.md) for the
everyday interface. The public command assembles this service from a completed
reference diagnostic attempt; arbitrary native preparation bundles are not yet
supported. Its runtime adapter has focused CPU coverage; four fresh, simulated
CLI workflow trials passed independent review. An [earlier compute-node
attempt](../../qualification/prime_rl/tensorwave/public-cli-readback-failure-20261219.json)
passed audit but failed its readback source check before evaluation. A later
[TensorWave public-CLI run](../../qualification/prime_rl/tensorwave/public-cli-completion-20261219.json)
(Hub `2acc9ec`, invoked as `python -B -m prelude_hub prime-rl postrun`; the
`./hub` shell launcher was not executed) completed checkpoint audit, explicit
FP32 final sampler reload/readback, and 64-item development evaluation on the
existing seven-update checkpoint with no new training. It remains
`UNQUALIFIED_DIAGNOSTIC` with release and reuse false, BF16/8192 evaluation,
and `runtime_model_verified: false` (see the scope limits below).

`prelude_hub.prime_rl_postrun.run_postrun` joins Prime-RL's terminal report,
checkpoint audit, final sampler readback, and `oellm-eval` retention evaluation.
It is a small integration API for a prepared diagnostic.
There is no new run descriptor or scheduler. It uses existing `JobSpec` objects
and local or allocation-bound Slurm execution backends.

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

The training inputs are the retained decision, native TOML, supervisor report,
execution receipt and exact Slurm terminal observation. The execution receipt's
`argv` identifies the authored command; `executed_argv` retains the execution
wrapper. Its input IDs must include the SHA256 identities of the decision and
native configuration. The command explicitly names `--decision`, `--config` and
`--report`. The supervisor binds those input hashes and the observation ID.

Before starting postrun processes, the handoff requires:

- Native and wrapper exit code 0, stopped owned processes and successful final
  collection, with the existing diagnostic classification preserved.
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
`step_7` is an example: the service derives the final step from the existing
decision and configuration. All native output directories must be new.

The sampler stage is required when the training configuration declares
`trainer.model.compute_dtype="float32"`. Supply the native FP32 TP1
`request_drain` inference configuration. The producer starts a fresh engine,
explicitly reloads the audited final export, compares all resident weights,
and closes the engine. Initial loading alone does not pass this check.
Its `JobSpec.input_ids` must include the inference file's byte SHA256 and
`digest({"format": "hf", "files": export_inventory})`, using the native
auditor's complete export inventory. BF16 workflows may omit this stage.

Pass those prepared jobs to the service:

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

`runtime_model_verified: false` is retained as the evaluator's distinction between
artifact identity and proof of loaded runtime weights. It is not renamed or
promoted. The current retention protocol explicitly requests BF16 evaluation and
an 8192-token maximum, including for an FP32 training export. The resulting request
and `evaluation_model_args` preserve that choice; this is not FP32 evaluation or a
same-weight numerical parity test.

Each stage retains its own process receipt and, on Slurm, terminal observation.
`result.json` exists only after the complete handoff passes. On failure, keep the
original diagnostic and any stage receipts; absence of `result.json` is not a
successful handoff. Even a complete result remains `UNQUALIFIED_DIAGNOSTIC`, with
release eligibility and descendant reuse false. Runtime acceptance and any policy
decision to reuse an artifact require their own reviewed evidence.

## Public assembly contract

`run_native_postrun(attempt, bindings=..., evaluation_options=..., output=...,
allocation=..., inference=...)` in `prime_rl_postrun_entrypoint` assembles the
existing jobs and backends. The lightweight `./hub prime-rl postrun` command
exposes it on Python 3.11+ without controller-side training dependencies.

An explicit `ROOT/attempts/NAME` retains `configs/rl.toml`,
`ordinary-bound/decision.AUTHORIZED.json` and `ordinary-supervisor.json`.
`ROOT/execution/NAME` retains the training `receipt.json` and, for Slurm,
`terminal.json`. FP32 defaults to the attempt's `configs/final-readback.toml`;
an explicit `--inference` selects another retained native TOML. There is no
search for a latest run or automatic selection of an incomplete attempt.

The schema-1 operational profile has `site` (the existing `Site` mapping),
`controller_environment`, `pinned_files`, `source_roots` and `stages`, alongside
`schema_version`. Each stage supplies an argv prefix, resources and total
timeout; readback and evaluation additionally supply a shorter native timeout.
Prefixes accept only `{stage_directory}` substitution, with no shell commands
or native scientific selectors. File pins contain SHA256 and byte counts;
source roots contain complete relative inventories, including symlink targets
confined to fully inventoried roots. Conflicting input pins are rejected.

`controller_environment` configures the Slurm client and accepts only the
execution backend's scheduler-related settings. Python startup and offline
settings belong in the CLI process environment or explicit worker prefix.

Evaluation choices remain a JSON argv list of existing native flags:
`--source`, `--candidate`, `--round-id`, `--subset-items` and `--seed`, each once.
The source resolves relative to that options file. The service supplies model,
output and timeout arguments; it does not create another scientific schema or
change native scoring. The current evaluator still fixes BF16/8192 explicitly.

The command reserves a fresh output directory containing frozen `inputs.json`,
`jobs.json`, per-stage `execution/` evidence and the service's `postrun/` results.
Inputs and source inventories are checked before and after execution; raw
receipts survive a failed post-execution check. Slurm's live allocation end time
must leave the full stage budget available before launch. Retrying requires a
new output and reruns the postrun stages; training is never submitted by this
command. The authoritative `NEW_DIRECTORY/result.json` binds the unchanged
native `postrun/result.json` and the runtime-proof files. It is written only after
all checks pass; a native-only result does not establish combined completion.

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
Prime-RL origin with the decision's selected source; the evaluator must resolve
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
