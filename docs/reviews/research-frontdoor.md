# Editorial Review Record: Research Front Door Redesign

- **Reviewer:** Gemini 4 Neon (high)
- **Date:** 2026-12-17
- **Scope changed:** `README.md`, `docs/WORKFLOWS.md`, `docs/CPU_WORKFLOW.md` (new), `docs/GPU_WORKFLOW.md`, `models/prelude/next/README.md`

## What was reviewed and changed

- **`README.md`:** Replaced the CPU-first quick start and five-concept reference framing with a compact T4.6 coordination-hub front door (~58 lines). Leads with `uv sync --locked`, `uv run hub campaign check models/prelude/next/campaign.yaml`, `uv run hub campaign prepare ...`, the seven authored YAML files under `models/prelude/next/`, the thin-hub vs. domain-repository ownership table, concise readiness facts, Guides links, and offline CPU tests at the bottom.
- **`docs/WORKFLOWS.md`:** Rewrote as the primary Prelude researcher path: `hub campaign check` and authored-kind table -> bounded dataset sampling (`hub sample`) and quality/license admission (`dataset-review` with frontier agentic review attribution and recorded reviewer signoff) -> `hub campaign prepare` native config and `launch.py` handoff -> canonical evaluation and pre-publication QA -> secondary specialist pointer to the bounded Hub lock/single-GPU route.
- **`models/prelude/next/README.md`:** Shortened the model-home draft into a terse model-home guide (~35 lines), aligned descriptions with the actual authored YAMLs (`model.yaml`, `configs/data.yaml`, `configs/sft.yaml`, `configs/evaluation.yaml`, `experiments/judge-ab.yaml`, `release/requirements.yaml`) and `examples/bindings/prelude-local.yaml`, documented the `launch.py` corrected-template registration behavior, and fixed broken four-parent relative links (`../../../../`) to three-parent links (`../../../`).
- **`docs/CPU_WORKFLOW.md`:** Preserved the complete offline CPU tutorial, Real-vs.-Simulated boundary table, five core concepts, daily CLI mechanics, release filtering, backtracking, error recovery, `hub merge`/`hub replay`, and full command index (adding `hub campaign {check,prepare}`).
- **`docs/GPU_WORKFLOW.md`:** Updated entry framing to position the `hub_gpu` workflow as the specialist bounded single-GPU Slurm execution and immutable-evidence route, and documented `hub_gpu inspect eval:<id>` plus `hub_gpu inspect eval:<id> --file generation.json`.

## Key ownership, evaluation, and QA decisions

- **Thin T4.6 hub boundary:** Specialized OpenEuroLLM repositories own data scanners/packers, training/RL/conversion (`OpenEuroLLM/post-training`, `oellm-rlvr`, `megatron-to-hf`), and canonical evaluation (`oellm-eval`, `JudgeArena`, upstream harnesses). SFT canonicalization starts in `post-training-hub` at the data -> multi-backend training boundary (movable later), while contract/drift validators and released-checkpoint QA remain here.
- **Authored `ablation_plan` vs. executable `hub plan`:** `models/prelude/next/experiments/judge-ab.yaml` is explicitly documented as a proposed `ablation_plan`, not an executable `hub plan`/`hub freeze` experiment spec or generated scientific evidence.
- **Corrected-template handoff:** Documented that `hub campaign prepare` emits `launch.py` to register the qualified corrected chat template in `OpenEuroLLM/post-training`'s names-only template registry before invoking `train.py`, preserving earlier assistant targets beyond the final user exchange supported by the raw Qwen template; kept native config guidance aligned with upstream-accepted keys and avoided inventing unconfirmed CLI flags or filenames.
- **Canonical evaluation & release QA:** Canonical scientific evaluation remains pinned `oellm-eval` + consortium evaluation policy ([OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464)); local greedy generation (`transformers-greedy-screen@1`) stays labeled as a bounded execution/evidence screen. `models/prelude/next/release/requirements.yaml` is presented as declared pending requirements (`status: requirements_only`), not release approval.

## Local validation performed

- Campaign command shapes and emitted-launcher behavior were checked against the implementation owner’s contract; runtime validation is recorded separately.
- Inspected all seven authored YAML files under `models/prelude/next/`, `examples/bindings/prelude-local.yaml`, `src/prelude_hub/cli.py`, `src/prelude_hub/discovery.py`, `src/prelude_hub/gpu_evaluation.py`, and `qualification/gpu/configure.py`.
- Ran automated local link and heading-anchor verification across all five edited human docs (`README.md`, `docs/WORKFLOWS.md`, `docs/CPU_WORKFLOW.md`, `docs/GPU_WORKFLOW.md`, `models/prelude/next/README.md`), confirming every relative file path and `#anchor` resolves in the checkout.
- Checked edited docs for hygiene: no private paths, credentials, private review notes, volatile test/cell counts, or invented CLI verbs/filenames.

## Pending runtime facts

- `hub campaign prepare` produces immutable generated launch inputs; changes go through authored YAML and a fresh handoff. It does not run training, schedule jobs, or establish runtime, model-quality, or release qualification.
- No production Prelude training run or model release has completed under this layout.
- The qualified `oellm-eval` execution-receipt bridge and automated checkpoint QA checks declared in `models/prelude/next/release/requirements.yaml` remain pending.
- Existing single-GPU TensorWave trials (`docs/GPU_WORKFLOW.md`, `docs/GPU_QUALIFICATION.json`) are bounded workflow evidence on synthetic rows; LUMI remains unqualified.

The final integration documents the immutable handoff, explicit `accelerate.yaml` profile and recorded `accelerate launch --config_file ...` command. The launcher verifies prepared inputs and tokenizer bytes, then reproduces exact token IDs and supervision masks before native training. CPU preparation and pinned native-consumer checks have passed; GPU execution through the new native launcher remains unqualified.


## Fresh Terra authoring/check spot-check

On 17 December 2026, one fresh networkless **GPT-6.1-Terra** session completed the README-led authoring task in **8 turns and 9 tool calls**. It changed only native `max_steps` from 2 to 3, reran `hub campaign check` successfully, preserved the other authored files and simulation labels, and created no runtime store or artifacts. All **9 mechanical checks and 7 independent narrative checks passed**. The narrative identified required local bindings, training/evaluation ownership, pending release QA and the proposed PR/evidence path, and rejected an unsupported production-ready claim.

This was a bounded usability check of authoring, checking and explanation. It did **not** run preparation, training, canonical evaluation, release actions or a full acceptance matrix, and it predates the later immutable-launcher changes. A pre-model runner self-test failure and the player's recovered shell/read errors remain retained with the original outcomes.

Retained evidence identities (SHA256; no private transcripts or locations are published):

- Development snapshot base: `9fbe11ff582fde3cf968c592f4752faa87b1692f`; copied new/modified files were pinned separately, rather than described as a clean accepted commit.
- Snapshot manifest: `2dbc1dc59367eeecb2241aa82599349ca0e1ae01e1e1717e7f8a64f0d39e962c`.
- Application snapshot: `sha256:60202c8bc970cb3b3aa055f715b0d6dbcaff2bf9a444475cd83993b91a6db862`.
- Independent assessment: `d93e18d9466e826b3b7ce7357d8d5d772f6308067329276aecd6d9f9cb87c1f9`.

The application and evaluated-workspace digests were rechecked unchanged after the trial. Human-format CLI help also matched the documented `campaign check` and `campaign prepare --bindings ... --output ...` shapes.

## Human-accessibility rewrite

A fresh native Gemini 4 Neon (high) pass on `11ed9e5` rewrote the main README,
Prelude campaign README and researcher workflow on 17 December. Neon identified
front-loaded schema taxonomy, the large ownership matrix, repeated caveats and
implementation narration as obstacles to a new reader. Its rewrite leads with
installing, editing, preparing and launching a campaign; detailed contracts and
qualification history remain in the linked references. The editorial structure
was adopted without restoring the removed audit material.

The coordinator checked the documented command shapes against the frozen CLI,
verified relative links and source-backed capability limits, corrected the trainer
Python requirement to match its pinned package metadata, and confirmed that
only the three authorized guides changed in the model's source snapshot. This
was an editorial pass, not a new training or integration qualification. The
complete request, response, rationale and source manifest are retained privately;
prior review and trial records above remain intact.
