# Independent review of the CPU gradient check

Claude Opus 5.5, high effort, accepted the corrected normalization check on
19 December. Its [complete review](cpu-gradient-conformance-20261219/opus-review.md)
and [model receipt](cpu-gradient-conformance-20261219/opus-receipt.json) are retained.
The review assessed supplied code and reported execution; it did not independently
run the test or qualify any GPU/framework integration.

The first review exhausted its output budget and remains **incomplete**, not an
acceptance. It nevertheless identified three useful issues:

| Finding | Correction |
| --- | --- |
| Native toy CE already ignored masked labels, bypassing the native mask's purpose. | CE now sees real next-token targets at every position. Only native `loss_mask` excludes prompt/padding targets. An all-token fault detects missing masking. |
| Any sufficiently different negative gradient could pass. | Each fault must also match its independently derived full analytic gradient and update; recorded native scaling factors are checked. |
| The TRL flag fault could be mistaken for a real configuration. | It is named `trl_injected_compensation_omission`; documentation states that the global count is gathered before the fault is injected. |

The corrected source passed 31 harness regressions and eight actual two-process
Gloo modes. Statement and branch coverage are 100% on the corrected harness.
The original draft, incomplete review and superseded CPU receipts remain retained
locally; existing LUMI controls and their failed outcome were never changed.

The completed review covered probe SHA-256
`d49d000ee881380457fd43f581639529bda1c4c142e1aa3025b96c3dd3c67056`
and test SHA-256
`74b76bc1842e0a903ac5bfab46a50cc54cb4d65ad50828c76651373de887e8f8`.
A subsequent documentation sentence clarifies that an empty microbatch still
counts in the mean-of-means divisor, as the reviewer suggested. No executable
code changed after the completed review.
