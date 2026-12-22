# Trio merge: explicit inputs

Merge the three accepted final cooldown exports with the historical 55/25/20
weights. All inputs are currently unbound; no merged checkpoint exists.

| Input | Required ancestry | Weight | Existing native CLI slot beneath `--base-fs` |
|---|---|---:|---|
| [Safety](../safety/run.yaml) final export | New accepted Stage 1 final export | 0.55 | `prelude-sft-v3-s2-2s-safe/final_clean` |
| [Short-think](../short-think/run.yaml) final export | The same Stage 1 export | 0.25 | `prelude-sft-v3-s2-4-short-think/final_clean` |
| [Long-context](../long-context/run.yaml) final export | The same Stage 1 export | 0.20 | `prelude-sft-v3-s2-lc-specialist/final_clean` |

Each input needs its explicit stage collection, exact final export inventory,
parent identity and saved-configuration/tokenizer audit. The slot names are the
existing merge tool's fixed CLI convention; create an operator-owned staging root
with verified copies of those particular exports. They are not an instruction to
discover old directories or select the latest checkpoint. Keep the three source
exports immutable.

The historical merge owner remains
[`OpenEuroLLM/post-training-hub@34f5717`](https://github.com/OpenEuroLLM/post-training-hub/blob/34f57176b7bb82cb1e7292ae066870ab6a6e8a4e/scripts/stage2/merge_bf16_linear.py),
file `scripts/stage2/merge_bf16_linear.py`, SHA-256
`283037a652d028772cd204fbbfad7a1c39af3dee8794ee1208ef3da88d0ff96a`.
It accumulates the weighted tensors in FP32 and emits BF16, checking tensor keys,
shapes, finite outputs, listed semantic configuration fields and tokenizer/template
sidecars. Its listed configuration fields are not a complete architecture audit
(for example, they omit RMSNorm epsilon). Require the full saved-config comparison
for the three parents separately; matching tensor shapes alone is insufficient.

After pinning the native tool, runtime and all three staging inventories, its
existing command is:

```bash
python -B /path/to/pinned/post-training-hub/scripts/stage2/merge_bf16_linear.py \
  --base-fs /private/exact-three-export-staging \
  --out-dir /private/new-v3-repeat-trio-export
```

Use a fresh output and retain the native merge manifest, parent shard hashes,
weights and output inventory. Independent finite readback, configuration and
tokenizer checks, downstream evaluation and any RL-parent admission remain
separate. The historical label `S2-Merge-Trio-Safe` does not identify this future
artifact or grant it the historical release's status.
