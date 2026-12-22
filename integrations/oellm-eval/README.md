# Pinned evaluation integration

The benchmark runners, graders, subset preparation and checkpoint scoring live
in `oellm-eval`. This directory carries a reproducible integration patch until
those changes are accepted upstream. Nothing here publishes an upstream branch.

[`upstream.json`](upstream.json) records the upstream base, local integration
commit, complete tree and patch checksum. To reproduce it in a separate checkout:

```sh
git clone https://github.com/OpenEuroLLM/oellm-eval.git
cd oellm-eval
git checkout 70a81d6a023750974c416aab27895b1ff89012ce
git apply --check /path/to/hub/integrations/oellm-eval/taskboard.patch
git apply /path/to/hub/integrations/oellm-eval/taskboard.patch
```

Install the CPU dependencies with `python -m pip install -e '.[posttrain]'` in
your development environment. Native harness tasks additionally need the
`eval-base` extra and the site's supported model backend. GPU generation uses
the site's pinned vLLM/container setup; avoid installing CUDA wheels into LUMI's
ROCm environment.

Start with [the evaluation walkthrough](../../docs/TASKBOARD_EVALUATION.md).
The patched checkout includes detailed native-route/selection guides, focused
tests and qualification scripts. The retained source patch includes Niclas's
original `posttrain_eval` feature, integrated onto current main, followed by the
bounded native routes and selection work.

The full 13-slot matrix is tracked but not completely integrated. The original
and amended selection policies remain calibration proposals. Qualification
receipts distinguish real CPU/native execution, simulated inference, actual
bounded LUMI inference, and the work still outstanding.

The bounded mAIME route adds Danish/Finnish 2025/2026 inputs, native avg@16
Math-Verify scoring and an explicit content-bound source quarantine. See
`docs/posttrain-maime.md` and `qualification/maime-20261217.json` after applying
the integration patch.

Multilingual instruction screens now run Multi-IF Turn-3 strict and single-turn
M-IFEval separately, with pinned official CPU graders. Their site maintainer
setup and everyday three-step workflow are in `docs/posttrain-instructions.md`
after applying the patch. `docs/posttrain-language-id.md` covers a separate
final-answer diagnostic; it is uncalibrated and cannot be a selection floor.

Independent base/SFT/RL evaluation uses a complete HF inference export. The
integration's `docs/posttrain-model-identity.md` explains pinning that artifact
across routes, reuse of Prime-RL's native HF export, and the separate status of
endpoint declarations. Composition refuses missing or inconsistent checkpoint
identities, even when candidate labels match.

An optional [retention timeout update](RETENTION_TIMEOUT.md) exposes the existing
per-task process limit as `--timeout-seconds` on native `bind` and `evaluate`.
Apply its small patch after `taskboard.patch`; the default and scientific controls
are unchanged. Its CPU review does not add GPU qualification.

An optional [resident-weight check](RESIDENT_WEIGHTS.md) verifies the actual native
HF scoring model against its export and retains matching request/response
evidence. Its CPU qualification does not qualify an execution site.

Two optional local patches (`judgearena.patch`, `composition-labels.patch`) add offline m-ArenaHard v2 artifact export and `--name`/`--family` route-composition overrides; see [JudgeArena export and composition labels](JUDGEARENA.md) for patch order, pins, and local native doc paths. Both remain unpushed upstream, and their CPU tests do not qualify GPU runtime, real generation, or remote judging.

The optional [native BFCL integration](BFCL.md) covers seven non-live categories with explicit native preprocessing and category weights. Its guide records patch order, the development selection policy, and current CPU/synthetic validation limits.

The [IFBench parity update](IFBENCH_PARITY.md) rejects zero-work checks and lets
users select retained input/response files explicitly. Apply it after `bfcl.patch`;
it preserves native grading behavior.

The optional [LiveCodeBench development pipeline](LCB.md) freezes retained inputs,
generates four completions per question, and retains isolated official grading
and reports. Apply `lcb-pipeline.patch` after `lcb-prepare.patch`, then
`lcb-subsets.patch` for any explicit nonempty question subset with four completions
per question. The optional `lcb-docker.patch` follows it and supplies a local
Linux Docker/systemd runner, with pinned deployment and authored containment
evidence. Apply `lcb-stages.patch` last for CPU decoding, GPU-cluster generation
and return to the CPU host for grading; its complete stack is pinned in
[LCB_STAGES_PIN.json](LCB_STAGES_PIN.json).
The route still requires actual isolated-runtime admission; authored
qualification does not qualify a real model run or adopt a Taskboard score.
