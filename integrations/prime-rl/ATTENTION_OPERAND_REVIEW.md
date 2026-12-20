# Attention diagnostic review and disposition

Opus 5.5 high found no source-supported blocker for a bounded GPU diagnostic.
This is a static code review; the new diagnostic has not executed on a GPU.
Jonathan resumed LUMI on 20 December; execution is coordinated by the root agent under the current [north star](../../NORTH_STAR.md).

The native candidate is `b54dc46`, based on `b277914`. Native execution and
observation code live in Prime-RL. The hub retains this patch, its pins and the
review evidence. Existing Prelude TP1 parity failures and limits are unchanged.

## Disposition

- Runtime attribution: alternative calls are explicitly same-runtime kernel
  counterfactuals, never an opposite-native dispatch/layout qualification. Paired
  observations retain both runtime pins and report whether they match.
- Cached-prefix operands: comparisons cover all consumed cached K/V against the
  trainer, with prefix and current-chunk metrics separate. Prefix provenance is
  explicitly unjoined. No prefix-cache setting was changed to pass a proxy check.
- Token snapshots: the underlying HiddenObserver already supplied CPU snapshots;
  the attention observer now uses its explicit snapshot helper too.
- Byte preservation: reconstruction compares logical bytes, retaining unused-tail
  NaN payloads and signed zero. Actual outputs separately must be finite.
- The three optional follow-ups below were implemented: alternate failures retain
  native replay evidence and return a nonzero CLI status; capture explicitly
  requires `KVQuantMode.NONE`; trainer counterfactuals supply expanded default-one
  scale pointers. Failure-path tests cover API errors and nonfinite output.

The review's case-ID check is handled by `load_observation`, which assigns
`verified_case_id` before pairing. It is not a capture-hook field. The existing
capture requires eager execution with compilation NONE. For BF16 inputs, the
frozen HF helper reads only the supplied module fields; its FP32 recast branch
is rejected at capture. Actual instance binding, strided GPU APIs and repeated
native replay still require the prepared GPU control.

All 116 focused CPU tests pass, including real tiny HF Qwen3 hook output,
gradient and RNG preservation with a CPU attention fixture. Earlier truncated
review attempts were retained as incomplete, not counted as approval. The final
focused review below is complete. Its optional fixes received the subsequent
focused checks described above.

## Opus 5.5 high review

# Static review: no blocking API or numeric defects found

I found **no source-supported blocker** in the code shown. This is **ready for the bounded GPU diagnostic**, subject to the GPU checks below.

## What checks out against the frozen sources

- **Triton native replay** matches the frozen `forward`:
  - The cache goes through `transpose(1,2).split(hs)` in the same way.
  - `k_descale` and `v_descale` use the same expand shape: `len(seq_lens) == qsl-1` (enforced), and `kv_cache.shape[1]` is `key_cache.shape[2]` after the transpose.
  - The segmentation buffers, the 3D threshold and `use_td` are passed through.
  - Every unsupported argument is either required to be None or default at capture.
- **Compaction is consistent across the layout chain:**
  - `compact_blocks` remapping, `restore_layout` with the original block stride and the remapped table dtype all agree.
  - `dense_cache` uses `[count,H,N,2D]` → `transpose(1,2)` → `[count*N,H,2D][:L]`, which is the correct logical order and excludes tail slots.
- **Sampler binding works:** `validate_sampler_rows` ties positions, slot mapping and the current K/V to the compacted cache.
- **Operand comparisons line up:**
  - `compare_operands` indexes trainer `[1,H,T,D]` → `[T,H,D]` at sampler positions.
  - The prefix and current-chunk split is consistent with the validated `positions == arange(L-size, L)`.
  - If the trainer sequence is too short, the comparison fails closed through the shape gate.
- **Byte-level checks behave correctly:**
  - `same_bytes` distinguishes signed zeros and NaN payloads.
  - The finite gate in `metrics` prevents NaN from being silently counted as a zero delta.
  - Stride-0 scales restore and verify correctly.
- **The alternate paths are shaped correctly:**
  - The FA2 alternate uses bottom-right causal alignment, which matches vLLM's query offset into the cache.
  - The window convention `(w-1, 0)` is shared.
  - The per-head and per-token reductions match the `[T,H,D]` layout for both directions.

## Non-blocking issues worth fixing if cheap

1. **An alternate failure discards the qualified native result.**
   - `gated_comparison` calls `alternate()` without a guard.
   - A `require` failure inside the trainer alternate raises an exception and loses the exact native-replay record. This contradicts the in-code note "native replay is still valid".
   - Fix: catch the failure and record `alternate_comparison = {"skipped": reason}`.
   - This should not trigger in the unpadded B1 scope.
2. **`_kv_quant_mode` is not asserted at capture.**
   - Replay relies on `unified_attention` defaulting `kv_quant_mode` to NONE.
   - Asserting `impl._kv_quant_mode == KVQuantMode.NONE` makes this explicit instead of inferring it from `kv_cache_dtype`.
3. **The trainer alternate passes `k_descale`/`v_descale = None`, whereas the native path passes expanded scale tensors.**
   - This is harmless only if the installed kernel never touches the scale pointers for BF16 caches.
   - Passing `torch.ones(1, H_kv, float32)` would mirror the native path.

## Remaining GPU checks (not provable by CPU tests)

- **Wrapper binding:** the installer is not shown. Confirm that the wrapper's `(layer, query, …)` argument order binds correctly, whether it is installed on the instance or on the class.
- **CUDA graphs:** confirm that full-CUDA-graph mode is not active, either by running eager or piecewise. Otherwise the Python hook is silently bypassed.
- **Module stand-in:** confirm that HF 5.6.2 `flash_attention_forward` reads nothing from `module` beyond what the `SimpleNamespace` provides. The native exact gate will catch any divergence.
- **Strided operands:** confirm that `unified_attention` accepts the strided `q` and `out` views:
  - the restored padded-buffer strides for the sampler;
  - the transposed `empty_like` view for the trainer alternate.
- **Case ID field:** confirm that `verified_case_id` is present in the pending linear-hook `record`. It is not set in `_base`, so a missing field would surface as a `KeyError` in `compare_operands`.
- **Determinism:** confirm that native replay is byte-exact for both layers 0 and 1 across repeated runs. This rules out autotune or config drift before any alternate result is read.
- **FA2 overestimate:** confirm that FA2 accepts `max_seqlen_k = max_seq_len` when it exceeds the actual length. This is expected to be safe, but should be verified.