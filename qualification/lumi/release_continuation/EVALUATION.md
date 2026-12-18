# Released Prelude → SFT → native evaluation

The completed four-update continuation of released Prelude v0.1 was evaluated
against its released parent on LUMI. Both checkpoints completed the same 64
native likelihood questions and four generation probes. The development
selection rules kept the incumbent; this run is execution evidence, not a
recommended model improvement.

| Native task | Released parent | SFT step 4 |
|---|---:|---:|
| Belebele English | 15 / 16 | 15 / 16 |
| Belebele Finnish | 14 / 16 | 13 / 16 |
| Global-MMLU-Lite English | 10 / 16 | 10 / 16 |
| Global-MMLU-Lite German | 10 / 16 | 10 / 16 |

All 128 requested likelihood items completed with finite retained scores and
zero infrastructure loss. Both candidates used identical rendered prompt and
choice groups. The original tournament found no decisive winner, and the
incumbent policy retained the released model. Both reports reproduced exactly
on the CPU development host.

The four short generation probes also produced identical token sequences
before and after SFT. Three translations ended naturally at token 4 after
11, 8 and 11 tokens. The Finnish translation mixes Finnish and English words;
the unchanged German and French outputs are translations. The math probe
produced meaningful reasoning but reached its 128-token cap without an answer,
and remains graded incorrect. None of the eight completions triggered empty,
whitespace-only or single-token-repetition diagnostics.

These probes reuse the earlier released-checkpoint sanity inputs, selected
after the failing base-model walkthrough. Their translation chrF++ scores and
math grade are retained for debugging; this small, selected cohort cannot
establish benchmark performance or justify promotion. The earlier newline-loop
failure remains separate evidence.

The SFT training wrapper changes the saved template's source hash. We retained
both template identities, verified equal vocabularies and special-token maps,
and checked exact rendered token IDs for these generation inputs. Neither
artifact was edited. This is agreement on the measured inputs, not blanket
equivalence of every possible template call.

The evaluation consumed the explicit collected `inference_checkpoints/step-4`
export. Parent collection and model bytes remained unchanged. Native evaluation
source `3c319bb` ran in the recorded LUMI container; the step completed in 778
seconds. [`evaluation.json`](evaluation.json) contains artifact and process
identities, package versions, input audits and private evidence checksums.
The [tournament](evaluation-original.json) and
[incumbent](evaluation-incumbent.json) reports retain the scoring arithmetic.
This result does not qualify Prime-RL trainer/sampler agreement or a release.
