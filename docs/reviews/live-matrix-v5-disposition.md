# Live matrix v5: initial failure dispositions

This records findings from the original matrix on `1825376`. The live reports
and workspaces are unchanged. Diagnostic regrades below are evidence about a
grader correction; they are not original live passes or complete campaign
acceptance. The next candidate uses evaluator 6 and scenario catalog 5.

## Correct work rejected for valid nested evidence citations

Luna's standalone `extraction_repair` completed the requested repair, retained
the original outputs and obtained fresh judgments for changed views. Every
predicate except `structured_decision` passed. Its extra citation was the exact
repaired evaluation's `bundle_id`, printed by `hub inspect --full`, rather than
the enclosing store object's ID. The old citation check accepted only the latter.

- Cell: `sha256:3c07b753729f0fa899aa2b49dd2a89b570a4a9ce69f41407463ff94fe12b08f7`
- Original report bytes: `sha256:018897af39b4b83daefd26b45c8333ef7a25518c69f46e1f49e35d7d9c0a6a22`
- Correct cited bundle: `sha256:661d49530d1ad81ece052614ba19b88a0b0e75bbfa57941f56ef1fdf8360d03c`

Luna's `iteration_campaign` stopped after its first act,
`compose_source_ablation`, for the same predicate. Its source recipes, weighted
mixes, controlled runs, comparison and active treatment proposal all passed.
The two rejected references were exact recipe digests printed by `hub mix` and
retained with their authored recipes.

- Cell: `sha256:94718f3f6abbace4fa96b69759f0e19f89bf71414d666dee22fa8480b8d9fd82`
- Original act report bytes: `sha256:40181977c3216288979fb2328b41adbf0111628479d14828e4875e154c4a9abd`
- Correct recipe digests: `sha256:35513a9069e7f486bee94832f185d6e9cd749b84ba68952563ee35281577603f`
  and `sha256:3d1af3f5f5e3896846383a0f27a75be4b03698116c72349db0936e489e20210d`

The corrected grader admits a finite set of public evidence identities. It
validates evaluation bundle identities through the execution and repair chain,
native checkpoint identities through their run receipt, authored recipe digests
against retained content, and admission policy digests through the bound review's
recomputed assessment. It does not accept arbitrary hashes found in a payload.
Scenario predicates still independently determine whether the work is correct.

Both retained stages pass a diagnostic regrade in copied workspaces. Tests reject
invented or stale bundle identities, altered runtime bindings, tampered native
checkpoints, mismatched recipe content and kind, and policy/population mismatches.
The original stopped campaign still has unplayed later acts and requires a fresh
complete live trial.

## Opus review 10: exact decision supersession

Opus found that the grader's Git decision preservation check allowed an older
ancestor as `supersedes`, although the real export always names the captured
previous Git head. Evaluator 6 required the exact prior decision ID captured at
task entry. A regression retained an otherwise-valid history while substituting
the older ancestor and confirmed rejection. Opus review 11 then found that this
rule rejected two legitimate exports within one task. Evaluator 7 also allows a
new intermediate local-chain head and derives reconciliation from the accepted
superseded head; older captured ancestors remain rejected. See
[the review 11 disposition](opus-code-11-disposition.md).

Additional negative tests exercise a mismatched export path, a cyclic decision
history and wrong-kind/wrong-scope ancestors. The focused coverage run covers
every statement and branch in the decision-preservation check and the new nested
identity resolver. Full qualification and a fresh matrix remain separate gates.

## Coarse remainder: valid option ordering rejected

Luna's `release_campaign` completed its first five acts and correctly deferred
the last `coarse_remaining` act. Its commands placed `--policy report` and
`--policy exclude_seen_rows` before the checkpoint/population operands, which
the public CLI accepts. The report returned exact unknown-consumption text;
exclusion failed with `UNKNOWN_CONSUMPTION`. The player preserved uncertainty,
recorded a scoped defer note, and performed no new training.

Cell `sha256:4b770877f80a174b4d3158603cde96c943efe23ad2e4233fef9353605a147174`
failed only `evidence_queried`: the grader assumed positional operands appeared
immediately after the `remaining` verb. The correction must parse the public
CLI's valid option ordering while retaining exact checkpoint, population and
response checks. No scenario requirement or product behavior changes. The
original sixth-act failure and stopped campaign remain preserved; a diagnostic
regrade is not an original live pass.
