# Native RL preparation: backtracking and recovery

Fresh Terra and Luna agents both completed scenario 3 with correct native
configuration files and clean independent transcript reviews. They selected an
earlier approved checkpoint, paired its dataset, changed only the requested
trainer learning rate, repaired a site preset and prepared a fresh review bundle.
Neither claimed that synthetic inputs or configuration validation qualified GPUs.

The same scenario now passes on the assembled native runtime `df06bf8`, with
fresh Terra and Luna sessions and 247 focused native CPU tests. This regression
found that the newer runtime branch had omitted the combined preparer. The
[assembled candidate](../../integrations/prime-rl/PREPARED_RUNTIME.md) restores it
and retains both optional diagnostics. Source, sandbox and handoff hashes match;
the original component pin in the copied docs does not identify the newer trial's
source. The ledger retains both the missing-module failure and corrected trials.

Opus accepted both new scientific-task narratives. Luna used bare `python` for
four edits/checks despite the requested `uv` form, and omitted some launch-readiness
details; its actual native preparation used `uv`. These remain instruction and
handoff caveats, not perfect-compliance claims. Neon's documentation correction
distinguishes immutable prepared files from native `run/` outputs and requires a
fresh preparation with real bindings after fixture exercises. Recipe details stay
in the ledger: ordinary single-run training uses `trainer.optim.lr`, while
`orchestrator.optim` belongs to native multi-run training; checkpoint saving mode
does not determine fresh weight initialization.

This is a bounded authoring trial, not the complete campaign acceptance matrix.
The [ledger](prime-combined-authoring.json) retains exact controller, application,
native source, model, transcript, result and review identities.

| Scenario | Terra | Luna | What changed afterward |
|---|---|---|---|
| 1 | Mechanical and narrative pass | Failed | Duplicate stdout capture caused a directory race; Luna moved and deleted its first prepared bundle. Remove redundant capture, keep notes beside experiments and preserve generated bundles. |
| 2 | Mechanical and narrative pass | Original mechanical failure; narrative pass | Luna corrected an accidental second LR change in a new bundle and preserved the first. The grader wrongly required only one bundle to exist. |
| 3 | Mechanical and narrative pass | Mechanical and narrative pass | Review the explicitly selected bundle while allowing retained earlier attempts. |

Neon high authored the simpler preparation guide and recommended removing
duplicate report capture. The native `handoff.json` already is the report.
Opus high reviewed the grader and then read every player command and narrative.
Its final review accepted both scenario-3 transcripts; it did not rerun the
mechanical checks itself. Those checks separately replayed the frozen native
preparer in isolation and verified its output files.

The grader's own checks include coherent wrong-parent, wrong-dataset, changed
horizon, changed-site and erased-history answers. Each was prepared successfully
by the native tool, then rejected by its specific independent predicate. Separate
checks reject a forged qualification and invalid bundle selections. A stale
first bundle plus a correct, explicitly selected second bundle passes. Writable
Python import shadows cannot replace the isolated native replay.

Every player starts with a fresh conversation and a separate networkless
bubblewrap workspace. Credentials, parent history, other players, evaluator and
oracle are outside its mounts. Native source and dependencies are read-only.
The replay establishes file compatibility and the transcript records an invocation;
neither authenticates the producer. Preservation of newly created attempts is
checked in the independent transcript review, not inferred from a final directory
listing.

To rerun, use the hub environment and a system-Python environment containing the
native CPU configuration dependencies:

```bash
PYTHONPATH=src uv run python qualification/prime_rl/combined_authoring_trial.py \
  --prime /path/to/prime-rl --prime-revision df06bf8 \
  --venv /path/to/prime-cpu-environment \
  --model gpt-6-luna --output /private/fresh-trial
```

`--smoke-only` runs the scripted positive, coherent negative, recovery and import
isolation checks without a model call. Model-backed trials use the host gateway;
no network or credentials enter player tool processes. Keep unsuccessful runs.
