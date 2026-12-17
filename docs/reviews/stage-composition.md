# Stage composition review

Jonathan asked us to test independent `sft/` and `rl/` runs with optional higher
level composition, using all Prelude RL iterations as the concrete example.
[The working design](../STAGE_COMPOSITION.md) now has a standalone SFT entry point
and native Prime-RL authoring trials. Existing paths and commands remain available.

Opus 5.5 high recommended separate native configurations and a small descriptive
campaign manifest. It identified weights-only forks versus full-state resumes,
schedule horizons versus selected steps, and substituted historical inputs as the
main correctness risks. We accepted that division. Its suggested large manifest
and new command vocabulary are not implemented requirements: native configs and
existing evidence interfaces should first show what additional fields are needed.

Gemini 4 Neon agreed, then rewrote the human design note. We accepted its shorter
version, with factual edits to distinguish the retained active line from a
scientific winner and to include the recovered Run 3 branches. The requested
Neon `high` variant was rejected by the gateway as unavailable. The subsequent
editorial reviews succeeded on Gemini 4 Neon with its available default setting;
they are not reported as high-effort runs.

Those initial reviews were bounded, read-only prompts with no tools or repository edits.
They are design/editorial reviews, not evidence that the proposed layout or the
native implementation passed agent-user acceptance. Native implementation review
and isolated Terra/Luna trials are retained separately.

## Concrete standalone interface

The next bounded reviews by Opus 5.5 high and Gemini 4 Neon independently
recommended the same small interface: `hub sft check/prepare/collect`, a run
descriptor, a model-pin document and the producer's native YAML. Both rejected
requiring a separate training-plan wrapper for this path. The descriptor feeds
the existing preparation service; it does not introduce a training language.

Both also recommended starting optional campaigns as Markdown links to runs,
explicit checkpoint artifacts, evidence and decisions. We accepted this. There
is no executable campaign graph, override layer or implicit latest-checkpoint
selection. The existing Prelude RL history is already a useful retrospective
composition note. Historical files stay at their retained paths.

The implementation keeps strict authored-byte resume checks and existing
handoff formats. We did not adopt a new normalized recipe identity in this
slice: that would change recovery compatibility unnecessarily. Standalone runs
pin only their three authored inputs, so unrelated campaign notes cannot block
recovery. A copied run still needs an explicit fresh/resume binding; a filesystem
copy is not an instruction to resume.

Neon rewrote the main README, Prelude model-home guide, stage-composition note
and native-integration guide in an isolated documentation copy. We accepted its
structure and brevity, correcting the copied-run command path, explicit run
name, SFT-specific recovery wording and the complete list of retained resume
inputs. Relative links and the available commands were checked. This editorial
pass used the available default Neon setting, not the unavailable high variant.

The [RL authoring results](prime-authoring.md) retain the two fresh Terra/Luna
passes. They demonstrate one guided native fork task; they do not establish
full-state recovery, automatic composition or a complete SFT → RL → evaluation
campaign. Further standalone SFT and composed journeys retain their own evidence.
