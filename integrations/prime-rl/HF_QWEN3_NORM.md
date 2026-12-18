# HF Qwen3 sampler norm experiment

This opt-in native patch tests whether matching Hugging Face's Qwen3 norm
arithmetic improves trainer/sampler agreement. It changes every sampler RMSNorm,
including Q/K norms. Checkpoint epsilon, weights, trainer settings and parity
tolerances remain unchanged. The isolated LUMI norm probe passed; **the full-model
trial failed the original parity limits.** See the
[actual result](../../qualification/prime_rl/lumi/HF_NORM_VARIANT_20261218.md).

Apply [hf-qwen3-norm.patch](hf-qwen3-norm.patch) to native `0289f72`, after the
[hidden-observer extension](HIDDEN_OBSERVER.md). It recreates `0eab9a2` exactly.
[The pin and validation record](HF_QWEN3_NORM_PIN.json) identifies the source tree,
dependency closure, patch and retained test/review evidence.

In a native combined config, enable:

```toml
[inference]
enable_hf_qwen3_rms_norm = true

[inference.model]
enforce_eager = true
```

For a standalone inference config, omit the `inference` prefix. The default is
off. Use unquantized BF16 dense `Qwen3ForCausalLM`, compilation mode NONE and a
standard model loader (`auto`, `safetensors`, `pt`, or `dummy`). Tensor parallelism
is supported; pipeline parallelism, LoRA and speculative decoding are rejected.
Loading verifies that all `4 × layers + 1` norms use the new arithmetic.

The operation adds the residual in BF16, computes normalization in FP32, then
casts the normalized value to BF16 **before** multiplying gamma, matching HF
Qwen3. This tests a specific rounding difference found in the
[native hidden-state diagnosis](../../qualification/prime_rl/lumi/HIDDEN_SHARED_HEAD_20261218.md).
It does not restore a presumed pretraining convention or establish that norm
arithmetic explains the whole model discrepancy.

Run the focused CPU checks in the prepared native environment:

```bash
uv run --no-sync pytest \
  --confcutdir=scripts/parity_diagnostics/tests \
  scripts/parity_diagnostics/tests/test_hf_qwen3_norm.py
```

The 34 passing CPU cases compare with actual HF `Qwen3RMSNorm`, including Q/K and
final-norm shapes, residuals, strided inputs, epsilon preservation and unsupported
configurations. They do not qualify worker startup or GPU kernels. Within an
owned GPU allocation, the separate native probe is:

```bash
uv run --no-sync python scripts/parity_diagnostics/hf_qwen3_norm_probe.py \
  --model /local/identified-qwen3-checkpoint --output /private/norm-probe.json
```

The retained LUMI MI250X probe completed successfully: all eight enabled
shape/layout/residual cases exactly matched HF, including the returned residual.
The four default-arithmetic controls retained two residual cases that differed
from HF (maximum absolute element difference 0.03125). These synthetic operands
test the norm dispatch, not model quality. Source hashes, runtime composition,
case coverage and the completed scheduler step were independently checked.

Follow the isolated probe with the unchanged full-model parity cohort and its checkpoint
reload. A passing isolated norm probe cannot approve RL training.
The hub's ordinary parity collector accepts observer-enabled journals while
checking their original chains and exact request/worker bindings. Its 166
focused checks pass; replaying the prior 356-token native capture preserves the
failed numerical result. Hidden tensors still require the separate exact join.

Opus 5.5 high confirmed the arithmetic and gave conditional acceptance. Its
required compilation guard, loader restriction and probe-order fixes are
included. All four actual sampler workers confirmed 145 patched norms each.
Full-model numerical qualification still fails; all prior evidence is preserved.
