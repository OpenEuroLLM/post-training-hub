# Bounded continuation from released Prelude SFT

This separate four-update run starts from the released Prelude SFT v0.1
checkpoint and its tokenizer. It uses the same two reviewed Phase 1 rows as the
export walkthrough, with learning rate `1e-7` and minimum `2e-8`. Inference exports
are written at steps 2 and 4. Site settings remain in private bindings.

The original base-model walkthrough verified execution and export consistency,
but its sampled outputs often repeated newlines. Four updates on two rows do not
make a pretrained base model a usable instruction model. This run tests the
continuation path from an existing SFT model; it does not repair or replace the
original result, reproduce historical SFT, or establish model improvement.

Check the released parent’s generation behavior before launch. Evaluate the new
export and rerun trainer/sampler agreement before RL. The source rows retain
their experiment-only license disposition. No release eligibility is implied.
