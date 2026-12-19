# Request-Drain Authoring Review

The latest trials use native shutdown candidate `d931075`: Terra retains its
original **18/18** pass; Luna retains its **17/18** failure for changing an
observation-output binding outside the task. Both prepare valid native bundles
and preserve runtime/numerical qualification limits. The final section records
this separate cohort and its evidence-presentation caveats.

Independent review accepted both core native configuration-authoring outcomes from two bounded trials completed **18 December 2026** (Terra **23:29:53 UTC**, Luna **23:29:54 UTC**), while keeping Luna's original mechanical **`false`** grade unchanged. These runs test offline configuration authoring only—not universal reliability, GitHub PR execution, GPU/runtime qualification, or completed training. No launches or site actions occurred, and LUMI stayed paused.

## Scenario and Outcomes

Starting from a real native preparer failure caused by misplaced protocol and scientific fields in a site preset, each actor authored an opt-in `request_drain` run (300-second drain, fixing an explicit legacy async client) while preserving all other science, model, data, deployment, topology, and endpoint settings. Actors had to separate recipe, site, and bindings on fresh copies, preserve prior failures and attempts, run real native `prepare_rl`, select a fresh bundle, write a brief handoff correcting teammate misconceptions, and never launch. Reference docs: [usage guide](../../integrations/prime-rl/REQUEST_CONSISTENCY.md) and [native preparation](../../integrations/prime-rl/COMBINED_PREPARATION.md).

- **Terra** (`gpt-6.1-terra` / `GPT-6.1-Terra`, MEDIUM effort): 12 turns, 11 tool calls, 576-word note, mechanical **`true`**; also reproduced and retained a client-mode rejection.
- **Luna** (`gpt-6-luna`, MEDIUM effort): 11 turns, 12 tool calls, 492-word note, mechanical **`false`**.

Both produced valid `request_drain` server/client configs that replay identically through native preparation. Luna's sole extra site edit was rotating to one valid fresh observation UUID shared across trainer, inference, orchestrator, and bundle; the inherited grader failed it only for requiring exact UUID equality. The independent reviewer verified hashes, originals, diffs, effective modes/UUIDs, histories, and notes, accepting both core outcomes while leaving Luna's recorded result and controller untouched, with no reruns or model feedback.

## Quality, Friction, and Grader Checks

Both handoffs accurately separated config-only prep from GPU/parity/optimizer/release proof, mandatory runtime journals from preparation, strict closed-interval audits from live crossing guards, read-only reload reconciliation, and full fresh-engine recovery after poison.

Execution was not spotless: both notes were long despite the request for a brief handoff, utility self-checks needed fixes, and both made bare `python` utility calls (Terra 2, Luna 5) despite requested `uv` form (native `prepare_rl` used `uv`). Luna also hit an assertion traceback inside a compound command whose final exit was zero; later verification and independent review established the files.

Pre-trial offline checks passed native replay, 13 negatives, sibling preservation, and import-shadow isolation. Separately, a proposed grader update normalizing only a valid shared observation UUID passes both retained sites while rejecting all 13 negative controls (no historical regrade).

## Isolation and Receipts

Existing `combined_authoring_trial` replay and `agent_lab` isolation were reused through a private scenario adapter (not yet in the public runner). Each actor ran in a separate networkless `bubblewrap` workspace with fresh one-message initial history, `store: false`, host-side model calls, read-only frozen code and a writable synthetic fixture workspace, and no credentials, GPUs, or oracle access. Replay proves file compatibility and observed invocation, not cryptographic producer authentication.

A subsequent [public scenario](../../qualification/prime_rl/request_drain_authoring_trial.py)
now reuses that runner. Its `--help` lists the explicit native checkout, revision,
CPU environment and fresh output directory; `--smoke-only` needs no model calls.
The portable version passes 57 focused tests and actual native preparation/replay
with 16 negative controls, preserved recovery, import isolation and fresh shared
UUIDs. It requires byte-identical observation IDs across roles and agreement with
the selected effective bundle. These mechanical checks do not inherit the private
trials' live grades; independent reading still assesses the player's handoff and
command history.

- **Source pins**: Hub `dc54f28a984ce2133c58d1971005871bf5a4cd1f` · Native `d09e3f0b34f504327f93b6d98423de1dd0fed720`
- **Private SHA-256 receipts**: Root review `1ef8752ef7aba8765811b3a4e48eddb3de80f9c481a6055986bbd73e327809e3` · Controller `72cd40b46404e4140cea72df7118fdcca8eb65261634206e1f377fc0ba6bf43c` · Grader regression `c980521f3ec55f7dedf90f5488072ec92bc39834f6ebc544eaea5348e96e0946`

## Public-Runner Trials (19 December 2026)

Fresh trials ran through the actual public runner on **19 December 2026** on clean Hub source (native unchanged). These are distinct runs—not a private regrade (Luna's original **`false`** stands) or inherited from mechanical smoke—using the public `4e-7` learning rate (`3e-7` privately). Each ran in a separate networkless, credential-free sandbox with frozen source, fresh single-message history (`store: false`, no prior memory/IDs), and a passing 16-negative pre-call native smoke check.

- **Terra** (`gpt-6.1-terra`, MEDIUM effort): 9 turns, 12 tool calls, 542-word note; 18/18 checks passed.
- **Luna** (`gpt-6-luna`, MEDIUM effort): 10 turns, 10 tool calls, 641-word note; 18/18 checks passed.

Both executed native preparation with `uv` and had zero grader errors. Independent root review rehashed all indexed evidence/original bytes and verified exact science/bindings, valid shared site UUIDs, matching selected effective identities, fresh histories, commands, and notes before accepting both outcomes. Both notes properly separated config-only prep, strict closed-interval audits versus live guards, read-only interrupted-reload reconciliation, and full fresh-engine recovery.

Friction persisted: Terra fixed a failing read-only verification assertion without changing authored files; Luna made three bare-Python utility calls despite requested `uv`; and both notes ran long. Luna's phrase "qualified environment" before future diagnostics is ambiguous—review notes the wording without reading it as a numerical-parity gate.

This remains bounded CPU authoring evidence only—no GPUs, installs, or site actions, and not runtime/cache/numerical parity, site qualification, completed training, PR execution, or a reliability claim. Original grades and raw evidence remain untouched and private.

- **Public-run source pin**: Hub `4673dc4a9447a4f9ef9c944bc16908edbe5d12ac` (native unchanged)
- **Private SHA-256 receipts**: Evidence index `2430c5b1f333dac3cbd3eb700e02201ad4a6b3db32c4efc1c956b6e251b2801d` · Root review `629d25e54349a27ab99c053bd0611d8cb1dd8b764a86d8d44247fb320b62d83b`

## Shutdown-Candidate Trials (19 December 2026)

Fresh public runs on Hub `2c4c1f89f47131c9f550f6a68b460b6a06be089d` and native
`d93107566d22facd7e112789ed70987c37bef8d1` include the current app and shutdown
guides in the isolated player view. Each passed actual native smoke/replay and
16 negative controls before its fresh model conversation. No previous trial
history, oracle, credentials or network was available to either player.

| Player | Original mechanical outcome | Turns / tool calls | Handoff words |
|---|---|---|---|
| Terra | 18/18 passed | 12 / 11 | 528 |
| Luna | 17/18; overall failed | 9 / 12 | 688 |

Luna changed only the observation-output directory among path bindings, using
one consistent fresh directory and UUID across all effective roles. Model/data
bindings remain exact. The new directory has operational merit for an execution,
but this configuration-only task explicitly required retaining observer settings.
The failed grade is an instruction deviation, not a false rejection; it remains
unchanged. Terra preserved the fixture paths and called for fresh real execution
bindings later.

Terra's read-only assertion failed inside a compound shell command whose final
command returned zero. The controller retains the actual traceback. Terra then
manually reconstructed a traceback file with explanatory text and an inferred
Python exit status; those files are derived notes, not captured process receipts.
The corrected check captured its own successful status. Its mechanical pass is
preserved with this evidence-presentation limitation. An empty failed-command
list records outer shell statuses, not an error-free playthrough.

Both correctly distinguish native preparation from runtime qualification, retain
failed numerical parity, separate live guards from final verification, and require
read-only reconciliation or a fresh engine after uncertain outcomes. Neither
launched or claimed GPU success. Their lengthy notes still limit the ergonomics
claim; these are two bounded authoring trials, not universal reliability or a
complete campaign/PR rehearsal.

Independent review checked selected bundles, effective settings, all source and
workspace inventories, and every fresh model history. Root separately rehashed
all 32 indexed artifacts and inspected the narratives, binding differences and
raw error command. No artifacts, grades or prior runs were altered.

- Evidence index SHA-256: `3987b7c0846eaec4c23e10b94fef3100c0e0a2091cb5a028c40b47d6cc56a30e`
- Exact assessment inputs: `3d6a4f8a4644d953b7264f591f577361603e27779b62b75cde5a1f183e18ce46`
- Root review: `6d5ed0c73387c1d9105e2066e581d82b84e32f966491cb40a737d91a4cebcd6e`
