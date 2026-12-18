# Preserve the parent tokenizer in RL exports

Prime-RL overwrote an existing PAD token with EOS during tokenizer setup. For
Prelude, that changed `<pad>` to `<|im_end|>` and caused evaluation to reject the
export. This native repair preserves an existing PAD, falls back to EOS only
when PAD is absent, and fails when both are missing. Explicit template overrides
remain supported.

Apply [tokenizer-preservation.patch](tokenizer-preservation.patch) to `0eab9a2`.
It reconstructs `ad8fc4f`; [the pin](TOKENIZER_PRESERVATION_PIN.json) records the
verified tree, nine passing CPU tests, CI collection and Opus review disposition.
The norm experiment remains off by default and is independent of this repair.

Native RL/SFT batch padding and model-generation configuration do not read this
tokenizer PAD field. The fallback renderer does strip registered special tokens
from parsed responses, however. Restoring PAD membership also restores that
parent behavior and can change reward-visible text when a PAD token is emitted.
This is a tokenizer behavior correction, not merely an export-file edit.

CPU tests cover actual setup, save/reload and added-special-token serialization.
The next native RL run must still pass the original export validation and
reevaluation checks. Earlier quarantined exports remain excluded from ancestry;
this repair does not resolve trainer/sampler numerical differences.
