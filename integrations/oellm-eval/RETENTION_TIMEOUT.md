# Retention task timeouts

The native `oellm.posttrain_retention bind` and `evaluate` commands accept
`--timeout-seconds`. It sets the wall-clock limit for each native task process;
the default remains 3600 seconds. For example, add `--timeout-seconds 300` to an
existing evaluation command when its execution budget calls for five minutes
per task. The whole evaluation phase keeps its separate execution-layer deadline.

Apply [`retention-timeout.patch`](retention-timeout.patch) after the existing
[`taskboard.patch`](taskboard.patch). The additive
[`RETENTION_TIMEOUT_PIN.json`](RETENTION_TIMEOUT_PIN.json) identifies native
commit `a9ddeeb`, its exact tree and both changed files. The original integration
pin and its historical qualification records remain available.

```sh
# In the evaluator checkout, after applying taskboard.patch:
git apply --check /path/to/hub/integrations/oellm-eval/retention-timeout.patch
git apply /path/to/hub/integrations/oellm-eval/retention-timeout.patch
```

Independent review passed 134 native repository tests and 12 additional CPU
checks, including actual CLI binding, subprocess timeout propagation, partial
results and nonzero exits. Timeout or missing work remains incomplete; complete
scores cannot hide a failed process. The setting is retained in request evidence
without changing scientific protocol, population, selected samples or native
arguments. `runtime_model_verified` remains false.

The author's installed-harness check matched the historical 64-item retention
population, protocol and likelihood arguments; the reviewer subsequently replayed
that check offline with `lm_eval` 0.4.12 and reproduced its result. These are CPU
checks on bounded retained inputs, not new model execution. Source reconstruction
matches the pinned native tree. Runtime/container checks and GPU qualification of
this successor remain separate; no site qualification is added by this patch.
