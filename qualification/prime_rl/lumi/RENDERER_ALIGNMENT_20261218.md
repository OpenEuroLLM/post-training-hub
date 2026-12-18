# Prelude SFT → Prime-RL: token and supervision alignment

The 64 retained training sequences from the quarantined LUMI diagnostic follow
the released Prelude SFT format for this **single-turn, nonthinking** workload.
Their prompts match the released template exactly when reconstructed on CPU.
The numerical trainer/sampler parity failure is still open; this audit does not
qualify the RL run.

The original release, corrected SFT continuation and RL export have identical
`tokenizer.json` bytes. The corrected SFT template changes the condition for
assistant supervision to explicit `message.supervise`; its rendered tokens match
the released template on this cohort. Loading the original release's tokenizer
configuration independently gives the same prompts.

| Check | Observed result |
|---|---|
| Effective training data | 64 sequences, covering 3 unique prompts from the 4-row reviewed input subset |
| Prompt reconstruction | All 64 match released Prelude SFT and the corrected SFT continuation |
| Trainer inputs | Exact one-to-one match to retained trace token IDs and masks; positions start at zero and advance consecutively |
| RL supervision | Generated answer tokens and EOS are supervised; the prompt and empty thinking prefix are masked |
| EOS and padding | Every completion ends in one supervised `<\|im_end\|>` (ID 4); no BOS, base EOS or dedicated padding token appears |
| Length limits | Completion lengths 20–669 under the 768 limit; total lengths 143–765 under the 2,048 context limit; all report `stop` |

The SFT and RL masks serve different objectives. SFT can supervise the complete
authored assistant body, including the six-token empty thinking block. In this
RL mode that block is supplied in the generation prompt, so it is correctly
excluded from the policy-gradient loss. With explicit assistant supervision,
the original and corrected SFT templates produce identical masks on all 64
conversations.

Four completions use alternate BPE segmentations: converting their text back to
tokens changes token IDs while preserving the text exactly. The differences
occur only in ordinary completion tokens. Prime-RL's trainer preserves the
retained trace IDs, which matters because those IDs carry the behavior
log-probabilities. Re-tokenizing generated text would break that correspondence.
This proves trace-to-trainer preservation; a separate inference-server token
journal was not captured.

One exported metadata change remains explicit: native Prime-RL aliases the
tokenizer's padding token to EOS, changing `<pad>` (262144) to `<|im_end|>` (4).
The observed completion spans, masks, call usage and stop reasons distinguish
the terminal generated EOS from padding in this cohort. The export's metadata
change still requires an explicit compatibility decision, as recorded in the
separate evaluation evidence.

A follow-up audit read the eight original packed microbatch files. Their 16
microbatches contain exactly the same 21,592 tokens as the 64 exported sequences,
with no tail padding or dummy microbatches. All 64 real EOS tokens remain
supervised. The native packer uses ID 1 with an explicit false loss mask when it
does add padding; it does not consult the tokenizer's padding alias. Applying
that native padding function to every retained sequence on CPU preserved its
real EOS and masked the added tokens. This run used context parallelism 1 and
did not exercise padding on GPUs.

Enabled thinking, tools, multiple turns and truncation are **not exercised by
these traces**. Matching this format also does not establish the internal model
math, optimizer equivalence or live policy reload. The
[machine-readable audit](renderer-alignment-20261218.json) separates retained GPU
artifacts from CPU reconstruction and pins the original controls, audit helper
and private evidence. Four injected token, mask and position corruptions were
rejected. Opus 5.5 high reviewed the scope; its requested provenance and evidence
clarifications are included.
