# Checkpoint verification review, 17 December 2026

Opus 5.5 high **accepted the revised cache implementation** at
`ef505c923cca9f2abb8efef26ef2aaffab538b65`, finding all four earlier concerns
resolved and no remaining blocker or material regression. The integrated
candidate `801d5e92f457f65810ba568cca1311684b92423b` has identical reviewed cache
implementation and regression-test files. This is a source-review result;
full candidate qualification and live agent acceptance remain separate.

The change avoids repeatedly hashing the same retained checkpoint files during
one comparison, report or decision/query operation. Each lookup still opens the
path safely and checks current file identity. Manifest, directory membership,
lineage and semantic checks still run, and the next operation hashes again.
Streaming copies always read and hash their source bytes.

## Independent review evidence

Both passes used the native Claude client with model `claude-opus-5-5`, effort
`high`, supplied immutable source and tools disabled. No reviewer executed GPU
work or reproduced tests. Original prompts, outputs and provider metadata remain
in private retained evidence.

| Pass | Source | Source-manifest SHA256 | Recommendation |
|---|---|---|---|
| First | Working snapshot on `2603f71349c137f52a76b62f3213d898b04575ea` | `9e172c25f7435dd8c683a699efb2968ae0b9659a0b966a0f42188f086fe920b7` | Request changes |
| Second | Exact `ef505c923cca9f2abb8efef26ef2aaffab538b65` | `bff1e4f4bdfae7711bfa775f5a8cc527cf4d6acf00e912cc96d51c43cda5fda4` | Accept |

## Findings and disposition

| First-review concern | Correction accepted in the second review |
|---|---|
| A same-size rewrite within one coarse timestamp interval can keep a stat signature unchanged. | Cache insertion excludes files modified or changed within two seconds before hashing starts. A deterministic test freezes the observed stat signature across a rewrite and verifies a full reread catches corruption. |
| Resetting a ContextVar alone leaves its dictionary reachable through copied contexts. | The outer exit deactivates and clears the shared scope. PID and Thread-object ownership exclude forked children and other threads; saved contexts cannot repopulate an ended scope. Tests cover success, failure, copied contexts and a real fork. |
| Safe descriptor opens changed support for symlinked site ancestors and legacy checkpoint errors. | Site ancestors resolve before verification; the retained root and its interior still reject links. Failures translate to `GPU_CHECKPOINT_DIGEST` with their original cause. Regression cases include aliases, corruption, unsafe interior links and a parent swapped after inventory. |
| A cache scope around training or evaluation can span external mutation. | Removed scopes from `run`, `retry`, `merge` and `evaluate`. A regression proves native-parent bytes are read again after the adapter returns. |

The coordinator additionally checked the integrated source: only
`comparison_payload`, `compare`, `recommend`, `remaining` and `build_report`
establish scopes. CLI and qualification/agent harnesses add none; validators
reached from these operations inspect retained evidence without launching a
trainer, evaluator or merge worker.

`file_entry` callers pin generated native files and qualification inputs; no
in-repository caller intentionally pins files through a model-cache link farm.
Final-component symlinks are rejected, including qualification site/adapter input
aliases; callers must supply the actual regular file. Site ancestors may be links.

## Validation and limits

Retained logs record **111 focused tests passed** and **26 final scope tests
passed**. The verification module and pinned-file module each reached 100%
statement and branch coverage in the focused run; the changed file-metadata
function was covered. These counts describe the focused implementation checks,
not the complete candidate suite.

On actual retained tiny-model GPU evidence, the revised CPU comparison preserved
the exact comparison payload and ID, and report generation preserved every table.
Each operation hashed all 24 native files once, totaling 2,054,679 bytes. This
bounded result establishes unchanged output and reduced repeated reads for that
retained case; it is not a general throughput or large-model completion claim.

The accepted cache assumes synchronous operations, coherent filesystem metadata,
and timestamp granularity plus clock skew below the two-second guard. Accepted
artifacts remain immutable: shared writable mappings, forged timestamps or
incoherent remote metadata are outside this guarantee. A fresh top-level operation
always performs byte verification again. The review does not qualify an untested
filesystem, another execution site, model quality or release eligibility.
