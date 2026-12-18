# Request-Drain Authoring Review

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
