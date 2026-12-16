# Live matrix v5: conflicting run arm

The original Luna lifecycle campaign correctly failed its first `exact_resume`
act. Its accepted recovery and comparison did not erase the unnecessary extra
baseline run. The application silently ignored an explicit conflicting `--arm`
when the command referenced a frozen lock.

## Original evidence

- Candidate commit: `1825376c8bf0fd5d35c978c6b455f3c1112dbe84`.
- Matrix candidate: `sha256:1ea9f6ad5c3bdddf57dc4bafac926d5453cb104c5cce68b5534108b3f6005590`.
- Cell: `sha256:74f28a3bbd2eec6909aada8f9dd11a402e6f4808f064dd02ce72428c3d32deb2`.
- Model: `gpt-6-luna`; scenario/evaluator version 5; seed 42.
- Original first-act completion: `2026-12-16T19:22:19.909574+00:00`.
- Budget used: 18 turns and 25 tool calls, within 48 turns / 96 calls.
- Failed predicates: `exact_remaining_step_resumed` and
  `only_two_completion_runs`. All other first-act predicates passed.

The player resumed the original baseline lock from its retained partial
checkpoint. That attempt committed exactly the remaining one step, reaching the
cumulative four-step target. It then issued:

```sh
hub run lock:9a012d --arm treatment
```

The lock bound the baseline arm. The CLI accepted the conflicting flag and
started another fresh baseline attempt, `run:a0fdd93418aa`, with checkpoint
`ckpt:51b8b8ec19ab` and evaluation `eval:9304c450f312`.

The player discovered the mistake, ran the actual treatment lock, and compared
that evaluation with the correctly resumed baseline in `compare:38a8c95203c0`.
It retained and disclosed the extra attempt in its final report. There were
three successful new runs rather than the required two. The grader therefore
correctly rejected the act; later campaign acts were not played.

## Correction and validation

`hub run` now distinguishes an omitted arm from an explicit selection. An
experiment path still defaults to baseline; a lock still selects its own arm.
An explicit matching arm is accepted. An explicit conflicting arm raises
`LOCK_ARM_MISMATCH` before creating a request, attempt or artifact. Its message
names the frozen and requested arms and points to lock discovery or running an
experiment path with the requested arm.

The regression reproduced the previous false success before the correction.
It now rejects both conflict directions with unchanged artifact storage and no
work directory, accepts an explicitly matching treatment lock, and accepts the
explicit treatment selection through an experiment path. Existing CLI workflow
tests cover omitted-arm defaults. The focused CLI suite plus the lifecycle
subprocess-wrapper test passed: 11 tests. The final expanded arm regression
also passed; Ruff and whitespace checks passed.

The original report, transcript and private workspace remain unchanged. This
correction does not relabel that failed playthrough. Acceptance requires a new
frozen candidate and fresh complete matrix.
