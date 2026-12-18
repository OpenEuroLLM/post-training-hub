# Parity contract review, 18 December 2026

Opus 5.5 at high reasoning reviewed the bounded checker plan. Its material
findings changed the implementation:

| Finding | Disposition |
| --- | --- |
| A weight-load acknowledgment does not bind an asynchronous sample or trainer forward to those weights. | Require each record's forward checkpoint, start/end policy versions and ordered load/capture events on both sides. Ordinary asynchronous training exports alone are insufficient. |
| Inference may return processed probabilities while Prime trains against temperature-scaled full-vocabulary scores. | Require resolved processor settings; reject truncation, penalties, EOS suppression and other warps. Restrict fixed prompt scores to temperature 1. |
| Sampler masks should not be copied from the trainer. | An independent probe spec owns comparison masks; trainer loss and sampler scored masks are checked separately. |
| Native exports already permit a separate transport check. | Compare their inference-logprob stream with independent sampler capture after an explicit float32/float64 cast. Real CPU exporter tests caught and confirmed its float32 conversion. |
| Fixed-token k3 is not an on-policy KL estimate; fp64 recomputation differs from native fp32 cancellation. | Separate mode-specific names and thresholds; document pointwise versus empirical sampled-action diagnostics and the arithmetic difference. Neither is exact KL. |
| Pooled averages can hide a broken case or rank. | Apply scoped thresholds to pooled, per-case and per-engine statistics. Report signed bias, nearest-rank tails and population ratio standard deviation. |
| Small or narrowed comparisons can pass vacuously. | Require exact case sets, minimum case/token coverage, explicit probe masks, finite probabilities and a scoped sentinel floor. |
| Identity strings and calibrated tolerances can overstate trust. | Recompute content hashes that are available; distinguish producer assertions from verified consistency and report tolerance preregistration as unverified. |

The reviewer suggested preregistration enforcement and deeper live-engine
attestation. Those remain outside this offline checker and are visible report
limitations. A second full-code Opus review reached its 180-second bound without
returning findings; it is not counted as approval.

Gemini 4 Neon wrote the human [README](README.md). Its emphasis on one bundle
command, a short environment developer loop, and keeping schema detail in the
separate contract was retained. The gateway used Neon's available default effort;
no high-effort result is claimed.

Validation: 97 stdlib fault/CLI cases, 100% checker statement and branch coverage,
and three CPU tests against Prime's actual metric and token exporter. The native
tests use local integration `a77e8bf36b8ffc0e3b55849eb1fbea8f03ab902c`, whose
Prelude base is `bd555379e81a793870e87e2dfaff4bba43da90fc`. The shipped synthetic
bundle passes and retains `simulation: true`. No GPU trainer/sampler or
cross-cluster parity has been established by these tests.

## Native capture adapter, 18 December

Opus 5.5 high completed two concrete-hook reviews. A preceding larger review
request timed out at 180 seconds without output and is not counted as approval.
The second completed review considered the first findings mostly closed and
raised the additional conditions below. The final targeted fixes were tested;
there is no claim that Opus approved a GPU runtime or an unreviewed site runner.

| Finding | Disposition |
| --- | --- |
| Journal versions only agree with themselves. | Workers now retain actual load generation, checkpoint and nonce; state RPCs bracket decode and must match every acknowledged worker. Non-journaled filesystem loads refuse while capture is enabled. |
| Load receipt could be replayed; filesystem hashing has a mutation window. | Every load binds a unique server receipt. Config/index/weight manifests are checked before and after loading, with read-only permission bits required. This is explicitly an immutable-snapshot convention, not a read-only mount or proof against root/mutate-and-revert attacks. |
| Resolved sampler runtime could differ from the plan. | Workers and collector require raw/processed **logprobs**, temperature 1, reviewed dtype/quantization/KV-cache/TP settings, and agreement across all ranks. |
| Generation failures or invalid outputs could leave a clean-looking journal. | Native serving exceptions poison the journal. Output validation precedes forward completion; collector state validation refuses any unfinished operation. Abrupt trainer failures also remain incomplete. |
| Phase-file creation could close the current journal first; phases were linked only by API PID. | Open the successor before closing the predecessor; fsync events; hash-link phases. The collector also requires identical worker rank/host/PID sets and consecutive load generations. |
| Trainer completion/records absent from the helper shown to the reviewer. | These were already emitted by the actual `train.py` and `TokenExporter` hooks, not invented by the collector. Final helpers additionally recheck lr=0 after the native optimizer returns and bind exports to the latest completed forward. |
| Duplicate/missing cases could use different first/last matches. | Existing strict `check.validate` rejects duplicate capture cases; `check.compare` requires exact planned/captured case sets before probing masks. The native collector runs both. |
| Packed positions do not prove packed attention. | Initial native capture refuses CP and packed multi-sequence microbatches. The broader checker schema does not imply this adapter supports them. |

Loaded tensor identity and the absence of arbitrary out-of-band mutation remain
producer assertions. Use a dedicated server, no other clients or alternate
weight-update entrypoints, and the pinned native source/container. Capture code
hashes identify the helper; the separately retained exact native commit/tree and
additive patch identify the other hooks. This is not producer authentication.

Gemini 4 Neon wrote [NATIVE_CAPTURE.md](NATIVE_CAPTURE.md). Its main editorial
recommendation was accepted: present this as a capture adapter and offline
collector until a site smoke runner and plan builder exist. Do not burden
researchers with hand-authored observations or call `collect.py` a GPU runner.
The gateway supplied Neon's default effort; no selectable high effort is claimed.

Final focused evidence and source pins are retained in
[NATIVE_CAPTURE_PIN.json](NATIVE_CAPTURE_PIN.json). Native HTTP and serving tests
execute the exact hook bodies with an explicitly fake engine/upstream response;
worker and TokenExporter tests use actual native source with CPU tensors. They
do not start vLLM or a GPU trainer.
