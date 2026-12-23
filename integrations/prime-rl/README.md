# Native Prime-RL integration

For new engineering work, start with the [native TOML recipe](../../models/prelude/next/rl/2026-12-23-merged-sft-engineering/README.md)
and [validation scope](../../docs/VALIDATION_SCOPE.md). Use native Prime-RL
commands and configuration; the Hub owns experiment tooling and qualification.
The optional [narrow numerical fixes](numerical-fixes/README.md) package two
local backports for the historical Prelude base (`bd555379`). Their source and
validation remain separate from the engineering recipe's unchanged stock
`499fb3d` evidence.

## Historical overlays and diagnostics

The [ordinary BF16 source installation](ORDINARY_BF16.md) reconstructs the
broader LUMI `8c51050` and TensorWave `e53f624` sources. Its
[seven-update recipe](../../models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval/README.md),
[operator handoff](OPERATOR_BF16.md) and
[prepare → run → postrun guide](../../docs/PRIME_RL_POSTRUN.md) remain available
for those retained attempts. They are not prerequisites for the native TOML
engineering workflow above.

The integrations below retain earlier source and evidence. In particular,
`PREPARED_RUN_PIN.json` (`e17d962`) predates native BF16 and schema-2 execution;
do not stack it on the consolidated ordinary source patch. Historical numerical
failures remain evidence for their original configurations and runtimes.

Prime-RL owns RL configuration, rewards, sampling and execution. The hub keeps
the [Prelude recipes](../../models/prelude/v0.1/rlvr/README.md), their history and
review evidence. This local patch adds a small CPU component preparer to the
native config package and two bounded input/reward reliability fixes. It has not
been submitted upstream.

Apply `component-preparation.patch` to the exact base revision in `upstream.json`.
Keep the recorded submodule commits. Their version metadata also needs Git tags;
a shallow checkout without tags can incorrectly appear older than the package's
declared requirements.

After installing the native config package, prepare one recipe directly:

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer /path/to/run/train_config.toml \
  --orchestrator /path/to/run/orch_config.toml \
  --bindings /private/run-bindings.json \
  --output /private/new-preparation
```

The JSON maps `${NAME}` leaves to strings. The output retains original templates,
bound configs, effective defaults and file hashes. Nothing launches or downloads.
The trainer uses `run/`; the orchestrator uses its native `run/run_default/`
subdirectory. Native shared validators and a TOML reload check protect the handoff.

Inspect `handoff.json` for the configuration check and pending input/runtime work.
It is not a launch approval. The historical `resume_step = -1` remains unchanged:
reusing an output containing checkpoints makes native code select its latest
checkpoint. Verify the intended state before any later launch or resume.

For a combined native `RLConfig`, use the separate
[combined-run preparer](COMBINED_PREPARATION.md). It retains native site settings
and rejects explicit values changed by native auto-setup. The component path
above preserves independently launched historical configurations. [CPU qualification](../../qualification/prime_rl/README.md)
exercises actual native behavior; no GPU run is claimed by this patch.

The separate [FP32 trainer-head extension](FP32_HEAD.md) retains the exact code
used in the earlier BF16 numerical investigation. Its CPU and synthetic GPU
checks pass; BF16 full Prelude trainer/sampler parity remains failed (see the
later scoped full-model FP32 diagnostic below). Keep its source and
qualification separate from configuration preparation and historical recipes.

The optional [ordinary RL observer](ORDINARY_RL_OBSERVATION.md) checks whether
samples from a reloaded trainer broadcast reach the trainer. Its 56 CPU tests
pass. On TensorWave, a separate bounded [seven-update FP32 end-to-end RL
diagnostic](../../qualification/prime_rl/tensorwave/fp32-end-to-end-20261219.json)
completed native optimizer updates, checkpoint audit, explicit 399-tensor FP32
sampler readback, and a 64-item BF16 development retention evaluation. It
remains `UNQUALIFIED_DIAGNOSTIC` (release and reuse false), does not qualify
BF16 or full-schedule RL, and its FP32 sampler readback does not verify the
separate evaluator's loaded runtime weights (`runtime_model_verified: false`).

After training stops, the native [CPU checkpoint audit](CHECKPOINT_AUDIT.md)
checks supported saved optimizer state and HF exports. Its 64 CPU tests include
missing-state failures and distributed checkpoint reconstruction. Artifact
checks remain separate from successful training and numerical qualification.

For BF16 numerical failures, the [attention diagnostic](ATTENTION_DIAGNOSTIC.md)
captures actual operands and requires exact native replay before comparing
kernels. [TensorWave capture and replay passed](../../qualification/prime_rl/tensorwave/ATTENTION_DIAGNOSTIC_20261218.md);
BF16 full-model numerical parity remains failed. The separate
[matched-attention driver](MATCHED_ATTENTION_DRIVER.md) prepares a controlled
layer-zero intervention. Its corrected GPU diagnostic completed on TensorWave
with independently verified evidence; the [result](../../qualification/prime_rl/tensorwave/MATCHED_ATTENTION_RESULT_20261218.md)
isolates a contributing difference but does not repair BF16 full-model parity.
A later opt-in full 9B [FP32 parity diagnostic](../../qualification/prime_rl/tensorwave/fp32-parity-20261219.json)
on TensorWave (context 2048, four trainer devices, one sampler device, retained
runtime settings) passed the scoped fixed-score, changed-checkpoint reload, and
sampled-rollout token parity gates. It remains `UNQUALIFIED_DIAGNOSTIC`
(release and reuse false) and does not repair earlier BF16 failures or qualify
64K or production training.

The [prepared runtime candidate](PREPARED_RUNTIME.md) combines preparation and
both diagnostics in one reproducible patch against a pinned upstream checkout.

The opt-in [request-consistent reload mode](REQUEST_CONSISTENCY.md) adds a whole-request
barrier and verified reload evidence. Its CPU checks and portable reconstruction
pass, and its GPU reload and cache-reset path ran in the bounded TensorWave
FP32 diagnostics above; broader and BF16 GPU behavior remains unqualified and
the async default is unchanged.

The English IFEval loader recognizes Hugging Face `save_to_disk` directories as
well as dataset repositories. All four English/Finnish single- and multi-turn
IFEval loaders check their NLTK tokenizer assets before sampling. Missing or
corrupt assets stop construction; they cannot silently become initial zero
rewards. Provision pinned Punkt assets in the runtime image or `NLTK_DATA`;
the loaders never download them. Finnish sentence counting retains its inherited
English tokenizer; changing that is a separate scoring-protocol decision.

The packaged patch was applied to a clean upstream tree and its installed
packages passed the [CPU checks](../../qualification/prime_rl/README.md).
[Review findings and dispositions](../../docs/reviews/prime-resources.md) retain
the tokenizer review and the limits of this correction.
The [source-equivalence record](configuration-source-equivalence.json) confirms
that the original Terra/Luna authoring trial's 14 native configuration files are
unchanged. Those retained trials do not qualify reward-model inference or GPU RL.

## Distillation extension

The [Nibbling-inspired Prelude experiment](../../models/prelude/next/rl/2026-12-18-nibble-rl/README.md)
uses an additional native patch, `distillation.patch`. Apply it **after**
`component-preparation.patch`. Its exact base, resulting tree and checksum are in
[distillation-upstream.json](distillation-upstream.json); the original patch and
its historical qualification remain unchanged.

This extension selects the requested token's teacher score and rejects malformed
responses. It also adds independent `[ref_kl]` settings to the standalone trainer
config (`[trainer.ref_kl]` in a combined config): signal scale `beta`, optional
importance-weight cap, probability-drop mask and mismatch penalty. Defaults
preserve the existing objective. The `distill/` recipe retains those defaults;
`distill-beta02/` explicitly selects beta 0.2 with no cap, mask or extra penalty.

The same native preparer above works with either variant. CPU algebra, gradients,
real-client/local-HTTP requests and historical recipe/reward checks passed;
[distillation-results.json](../../qualification/prime_rl/distillation-results.json)
records the exact evidence and [review dispositions](../../docs/reviews/prime-distillation.md).
Actual teacher services, trained teacher exports and GPU trainer/sampler agreement
still need qualification. This remains a local integration patch, not an upstream
release or an exact reproduction of the article.
