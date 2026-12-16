# Review 09 dispositions

The original review remains unchanged in `opus-code-09.md`. It found no blocker
but did not execute tests or qualify the live matrix. All four findings were
addressed before the next freeze:

- Schema-2 locks rederive their adapter binding from the registered framework at
  launch and retained-run review. A legacy-controller test produces the old
  invalid run and confirms current validation rejects it without losing evidence.
- Paired schema-2 locks must share `population_control`. Independently valid runs
  with different declarations cannot become one controlled comparison. Schema-1
  compatibility remains under its original contract.
- Status includes training, evaluation and merge attempts and unresolved requests.
  Scope follows unambiguous retained training ancestry; missing, cyclic or mixed
  scope stays visibly unscoped. Execution time takes precedence, with request time
  as fallback. Human output exposes inspectable IDs for every attempt kind.
- Selection inspection reads the retained population and threshold fields.

An independent final diff review found no additional correctness issue in these
changes. Focused tests and full frozen-checkout qualification are separate
evidence; completion still requires all 44 live cells and 74 graded stages.

The previous full run at `0cdf136` collected 1,786 tests: 1,785 passed and one
historical-producer fixture failed before producing its intentionally invalid
packet. Combined statement and branch coverage was 100%. That fixture now
bypasses the new plan validator only within its test-only legacy-producer context;
the current consumer must still reject the retained invalid evidence. This
correction does not relabel the previous run as passing.
