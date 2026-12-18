# Quarantined RL export: evaluation completed

The two-update native Prime-RL `step_2` export loaded and completed **64 likelihood
items and four greedy generation probes**, with no missing grades. LUMI step
`24599976.38` finished successfully in 370.81 seconds. Vocabulary, EOS 4, all
likelihood prompt/choice groups and the four rendered generation inputs matched
the retained SFT parent inputs. Native source, full export bytes and authoritative
training evidence were pinned before and after execution.

This closes the bounded export → evaluation → artifact-collection check. The
export remains **UNQUALIFIED_DIAGNOSTIC**: trainer/sampler numerical parity failed,
in-loop sampler reload is unproven, and training simulation ancestry is unknown.
No selection policy ran. The export cannot be promoted or reused as a parent,
and these grades cannot support a claim of scientific improvement.

The first evaluation attempt (`.37`) stopped before inference because native
Prime-RL changed the padding token from `<pad>` to `<|im_end|>`. Its failed check
is retained. A separate attempt explicitly accepted that one export difference
for diagnostic execution; the model files were unchanged. The exported tokenizer
produced right-padded token IDs and attention masks, recorded in the ledger.
Internal harness masks were not captured, so this is not numerical-equivalence
qualification. Generation requested greedy controls explicitly.

The [ledger](unqualified-rl-eval-20261218.json) records exact source/model/input
identities, both private archive hashes, the padding observation and eligibility
restrictions. Full native samples, token IDs, process logs and evidence bindings
remain in the private archives. The [training diagnostic](UNQUALIFIED_RL_20261218.md)
retains its separate update, reward, export and missing-reload conclusions.
