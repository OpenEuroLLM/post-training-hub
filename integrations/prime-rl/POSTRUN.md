# From native shutdown to an evaluated checkpoint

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
