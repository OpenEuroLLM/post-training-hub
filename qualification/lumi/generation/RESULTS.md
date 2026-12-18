# Generation checks on LUMI

The four-update SFT walkthrough produced repetitive output in both Transformers
and vLLM. It remains useful execution evidence, but its checkpoint is not a
quality candidate or a suitable RL parent. A separate probe of released Prelude
v0.1 produced matching, meaningful continuations in both backends and natural
translation stops. That released checkpoint is the starting point for the next
bounded integration experiment.

The original sampled screen completed 192 AIME generations and 36 English-to-
German/Finnish/French translations. All AIME answers were incorrect; all WMT
sentence chrF++ scores were zero. The native report already flagged the zero
scores. New diagnostics found **70/192 AIME and 33/36 WMT completions consisting
entirely of a repeated whitespace token**. These facts are now visible in native
reports without changing benchmark grades, infrastructure classification or
selection thresholds. Failed output is retained rather than removed from scores.

We then fed the exact same retained prompt token IDs to Transformers and vLLM,
with greedy decoding and explicit stop IDs `[4, 2]`. Both produced exactly the
same 64 output IDs on all four SFT probes, including the newline loops. The
original base model also agreed between backends: its two translation probes
stopped immediately at token 2. Full Transformers first-step logits and returned
vLLM log probabilities were finite. This rules out a vLLM-only explanation for
these examples; it does not identify the complete cause of poor generation.

The independently prepared base and SFT tokenizers have identical vocabularies,
templates and special-token mappings, and reproduce the retained prompt IDs.
Their chat-tokenizer EOS is 4, while the original base model configuration uses
EOS 2. The original embedded tokenizer uses different names for several control
tokens and has no chat template. Those differences are retained explicitly;
neither the tokenizer audit nor the paired probes establish that a four-update
base-model training smoke should learn instruction following.

The released checkpoint at revision `facb28df6367b7b60da08343903be29f6905f744`
was checked separately with its unchanged native template and EOS 4:

| Diagnostic prompt | Matching greedy output IDs | Observed stop |
|---|---:|---|
| One retained AIME problem | 128 / 128 | Token budget, during reasoning |
| German translation | 11 / 11 | EOS 4 |
| Finnish translation | 8 / 8 | EOS 4 |
| French translation | 11 / 11 | EOS 4 |

German and French outputs are translations; the Finnish output mixes Finnish
and English words. The math continuation is unfinished. These deliberately
selected, short development probes demonstrate useful generation and stopping,
not benchmark quality. The entire released-checkpoint probe completed in 217
seconds. Model files remained unchanged throughout both investigations.

Greedy agreement is also separate from numerical parity: released-model
first-step top-20 log-probability differences reached 0.244 nats. No acceptance
tolerance was declared for this diagnostic, so it makes no trainer/sampler
parity claim. The dedicated Prime-RL parity checks remain the authority for
their own runtime and thresholds.

[`backend-diagnostics.json`](backend-diagnostics.json) records settings, package
versions, per-prompt IDs/counts, source hashes and private archive checksums.
Raw benchmark prompts, continuations, logits and full model inventories remain
in the private archives. The native diagnostic change passes 368 post-training
tests; its new module has 100% statement and branch coverage. The unchanged
original generation receipts predate that CPU reporting change.
