# Shared-digest candidate

Native `57b5f04` is an **inactive, CPU/source-validated candidate**. The active
runtime remains `2198155`, identified by the
[final-readback pin](FINAL_SAMPLER_READBACK_PIN.json).

After comparing every expected/resident chunk byte for byte, `compare_weights`
uses one SHA-256 stream for those equal bytes. Source hashes, raw reads, temporal
checks, padding checks and the independent second resident pass stay intact.

All **92 native tests and 29 additional independent CPU cases pass**. Complete
baseline/new reports and raw-read sequences match. The change removes one FP32
weight population of SHA input per readback; it removes no GPU copies. **No
runtime speedup has been measured.** Fresh GPU validation remains necessary.

To reconstruct it, start a separate Prime-RL checkout at the base identified in
the [candidate pin](SHARED_DIGEST_CANDIDATE_PIN.json), then apply the retained patch:

```sh
git apply --index /path/to/hub/integrations/prime-rl/shared-digest-candidate.patch
git write-tree
```

The resulting tree must be `bbcb39f673cabc17775ac1aaedd9658a921311f3`.
The [review record](../../docs/reviews/shared-digest-candidate-20261219.json)
retains validation scope and receipt hashes. This bundle changes no active pin.
