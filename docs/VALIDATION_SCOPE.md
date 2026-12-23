# Scope and environment validation

Keep the path to a real training run small. Most project-specific code belongs
in this Hub: experiment configuration, orchestration, the checkpoint merger,
validation drivers and fixtures, comparisons, environment records and reporting.
Use the training and evaluation frameworks' normal commands and configuration
formats. Native changes need a demonstrated bug or a necessary observation hook;
discuss them before implementation.

## Qualify the setup before training

Use a small set of representative inputs to check the intended cluster, framework,
container, model architecture, precision and parallelism. A few disposable updates
are part of qualification, before committing to an experiment or full training run.

| Check | What it establishes |
|---|---|
| Model loading and conversion | The intended weights, tokenizer and configuration are loaded. Check known failure points such as RMSNorm epsilon, RoPE and vocabulary; compare a fixed forward pass when a source-framework reference exists. |
| SFT supervision | Representative conversations produce the intended assistant, tool and EOS masks. Check document isolation when packing is enabled, and identify TRL–Megatron differences before comparing speed. |
| RL training–inference agreement | Score identical tokens through the actual trainer and inference paths, using short and long cases with explicit, justified tolerances. Retain failures. |
| Deployment | Exercise the intended precision and parallelism, including multiple nodes when required. Use actual long sequences—at least 32K for RL—and a few updates with finite loss and gradients. |
| Checkpoint handoff | Save, restore and export through the native framework, then load the result in the intended inference stack. Verify configuration preservation, weight correspondence and a fixed forward comparison. |

Keep model computation in BF16 for the current Prelude RL deployment. FP32
references are diagnostics. A configured context ceiling or a short smoke test
does not establish actual long-context execution.

For Prelude RL, aim for approximately **1 × 10⁻⁴ mean sampled-action K3**
between trainer and inference scores at the same weights. This is a practical
target, not a per-token log-probability tolerance or a universal stability
threshold. Inspect the error distribution as well as the mean. Preserve earlier
diagnostic limits and failures; passing a looser historical check does not
establish this target. During async training, report policy lag separately where
possible so that it is not mistaken for same-weight numerical disagreement.

## Reuse evidence within its scope

Rerun affected checks when the framework, container, architecture, precision,
parallelism or relevant hardware/runtime changes. Before an ordinary run, check
that the resolved setup matches qualified evidence, the assets and configuration
are valid, and the services start successfully. Reuse expensive checks only within
their recorded scope; missing evidence remains untested.

CI validates configuration and reports missing qualification. GPU qualification
runs on the cluster. Report each check as passed, failed or untested, with links to
the resolved configuration and native logs. Record useful host/runtime details
without turning every observed fact into a launch gate.

## Keep investigations separate

A failed check may need deeper diagnostics. Keep those as a separate investigation;
add a useful, maintainable regression check when the cause is understood.
Performance tuning and TRL–Megatron benchmarks follow correctness. Reuse existing
launch and checkpoint mechanisms rather than building another general workflow
system around validation.

Preserve the accumulated code, branches and evidence. This decision does not claim
that selected tooling has already moved into the Hub, that every retained
diagnostic is required, or that the complete pipeline is qualified.

External PRs, issues, comments, pushes and other writes require Jonathan's explicit
confirmation. A proposed fix or historical upstream plan is not permission to
publish. Existing pushes to the Hub's working branch remain authorized.
