# Prelude's actual CPU consumer

Run `scripts/qualify_prelude.sh --download` once, then
`scripts/qualify_prelude.sh` to repeat from retained files. Both commands fail on
missing or mismatched evidence. There are no optional skips. The first command
installs a separate locked CPU environment and fetches about 76 MB of explicitly
named tokenizer and template files; it never fetches model weights or datasets.

The ordinary offline suite keeps its small byte tokenizer. This additional CI
job tests the actual Prelude training tokenizer, historical Qwen template, and
TRL collator with multilingual, multi-turn, reasoning, parallel-tool-call and
truncation controls. It does not load a model or invoke a training loop.

## Exact identities and historical limits

The source is OpenEuroLLM/post-training commit
`491f3a402f610a92889f396e8c5dac6115e4a5ce`. Its `uv.lock` records TRL 0.29.0,
transformers 5.2.0, tokenizers 0.22.2, datasets 5.0.0 and accelerate 1.12.0. Its
training config names `openeurollm/tokenizer-256k` at `qwen3-tokens`. We resolved
that branch to `94bae05cf351c4feb435d6a73c2aa8edfd88ae04` and pin every acquired
file's SHA256 and byte count in [the input manifest](../qualification/inputs.json).

The CPU qualification uses PyTorch 2.10.0+cpu and has its own complete
[environment lock](../qualification/uv.lock). The historical repository lock
used CUDA PyTorch 2.9.1+cu126, while the executed ROCm container has no retained
image digest or verified package inventory. This new CPU test therefore does
not claim exact historical environment reconstruction.

The published `openeurollm/prelude-base` tokenizer at
`d179f87eaad5cb96ac74d94fb9ef1ce40de5cee6` is a negative control. It does not have
the training tokenizer's `<|im_start|>`/`<|im_end|>` mapping and is rejected for
this adapter. The qualified mapping is BOS=1, base EOS=2, start-of-turn=3,
end-of-turn=4, end-think=17, start-think=18 and padding=262144. Preparation binds
SFT EOS to 4 while preserving the padding token.

## What the corrected adapter changes

`prepare_prelude(records, tokenizer, upstream_template)` in
[`consumer.py`](../src/prelude_hub/consumer.py) accepts the same canonical records
as the reference preparer. It returns prepared examples and an immutable
identity receipt, including the source and derived template identities,
tokenizer identity, policy, example IDs and counts. Its `tokenizer` and `template`
identities are actual content digests of the supplied objects; use those exact
receipt identities when registering an advanced model for these prepared rows.
The source manifest separately records the human-readable Hugging Face and
upstream revisions. The controller refuses to relabel already-prepared rows as
a different tokenizer or template.

The original Qwen template masks assistant turns before the last user exchange.
The qualification reproduces that behavior: earlier Finnish and Norwegian
answers receive no labels in the unsplit conversation. The adapter then:

1. Creates one prefix for each assistant target, retaining that target's original
   reasoning and clearing reasoning from earlier assistant context.
2. Changes only the generation-marker condition to select that target. Rendering
   behavior remains the upstream Qwen behavior. A tool exchange's earlier
   assistant calls therefore do not receive duplicate loss in later prefixes.
3. Verifies the actual tokenizer's assistant mask against independently rendered
   character spans and all token offsets. It rejects shifted/empty masks,
   reserved source control tokens and token-budget overflow.
4. Emits both labels and TRL's `assistant_masks`. The integration test removes the
   precomputed labels and asks the actual TRL collator to construct them, then
   checks every input, label, padding position and attention-mask position.

The tool test requires both function names and their JSON arguments, every
intended final answer, and the end-of-turn token to receive loss. Tool results,
system prompts, user text and padding must receive no loss. Removing tool calls
as the historical broken transform did produces an empty-target failure.
The original Qwen template also omits tool-result IDs. This adapter rejects
parallel results returned out of call order: rendering them would erase their
associations. Canonical records retain those IDs, so a different adapter can
support them without guessing or silently reordering the source.

Use the adapter in another Python workflow after acquiring the pinned files:

```python
import json
from pathlib import Path
from transformers import AutoTokenizer
from prelude_hub.consumer import acquire_files, prepare_prelude

files = acquire_files(
    json.loads(Path("qualification/inputs.json").read_text()),
    Path(".hub/consumer-inputs"),
)
tokenizer = AutoTokenizer.from_pretrained(
    files["qwen/tokenizer.json"].parent, local_files_only=True
)
prepared = prepare_prelude(records, tokenizer, files["qwen3.jinja"].read_text())
```

`records` must already have passed canonicalization. This API performs actual
CPU preparation; calling it does not select an execution cluster or authorize
GPU work. The default hub demo continues to use its offline reference adapter.

## Evidence and remaining qualification

The command writes `.hub/prelude-consumer-qualification.json` with pass/fail
outcomes, exact package versions, input hashes and consumer/environment-lock
digests. Failures remain failures even if all other cases pass. CI retains this
report and repeats the test without input acquisition. Its `artifact` identifies
an immutable copy in `.hub/consumer-evidence`; earlier passing and failing
reports survive subsequent runs. These are CPU workflow artifacts and cannot
promote a real model release.

The independent ordinary tests exercise bounded acquisition, hash corruption,
interrupted publication, tokenizer/template mismatch, immutable prefix inputs,
loss-mask drift and empty/truncated targets. The production consumer adapter has
100% statement and branch coverage in the offline suite.

This qualifies preparation and a real CPU collator without packing. GPU kernels,
packed attention boundaries, full SFTTrainer model loading, optimizer commitment,
distributed execution, exported weights, convergence and model quality still
require their own real execution evidence. The CPU shim remains the integration
boundary for those workflows here.
