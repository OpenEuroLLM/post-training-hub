# Poro eight-environment Prelude RL reference (32K)

A full eight-environment Poro RL schedule adapted as a Prelude reference. **Authored, not run or qualified.** The full corpora have not been read or admitted; model fit, long-context behavior, numerical agreement, recovery and site execution remain unverified.

- `full/`: all eight English/Finnish math, IFEval, MTIFEval and rubric-judge environments; batch 512, group 8, 2,000 steps, 32,768-token context; completion cap 32,768 (shared with the prompt).
- `rehearsal/`: the same environments and token limits; deliberately reduced batch 128 and three steps, with a checkpoint each step and three kept, for a bounded check. Its result cannot qualify the full schedule.

To use either set: (1) inventory and sample the checkpoint, datasets, judge and runtime; (2) copy [bindings.example.json](bindings.example.json) outside Git, fill it and render into a fresh output directory; (3) launch the four native roles and retain their checkpoints and evidence. [OPERATOR.md](OPERATOR.md) gives the rendering command and native entrypoints. [PROVENANCE.json](PROVENANCE.json) records the exact Poro source and Prelude changes.

The source launcher **claims** IFEval opts out of the CoT length penalty, but its generated TOML applies the global 0.05 penalty to every environment. This reference preserves the generated behavior. Confirm any scientific change before a training run.
