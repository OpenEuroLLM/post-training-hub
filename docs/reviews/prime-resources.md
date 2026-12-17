# Prime-RL input and tokenizer repairs

The [native patch](../../integrations/prime-rl/README.md) contains two observed
repairs: the English IFEval loader recognizes `save_to_disk`'s `state.json`, and
all four EN/FI single- and multi-turn loaders check tokenizer resources before
sampling. Previously, missing Punkt assets could become zero rewards inside the
multi-turn checker. The original failure evidence is retained; the startup fix
does not claim to eliminate every possible later checker failure.

Opus 5.5 high reviewed the tokenizer correction twice. Its first review suspected
a pickle/tab resource mismatch, a different checker path, and eager dataset
loading. The pinned NLTK source maps the pickle URL to `PunktTokenizer` and tab
assets; native checkers use that same URL; environment constructors receive lazy
dataset builders. Real-parser tests demonstrated those behaviors. The tests were
strengthened to verify damage-specific causes, and the follow-up withdrew those
findings and reported no remaining correctness issues.

The Finnish sentence checker currently inherits the English tokenizer. A
misleading native docstring was corrected; changing the language protocol was
deliberately left to its scientific owner and recorded as upstream gap RL-06.

The shipped patch reproduces the recorded native tree on a clean upstream base.
A fresh CPU environment installed its packages and passed 66 native tests and
21 Hub checks. The [qualification ledger](../../qualification/prime_rl/reward-results.json)
records exact source, patch, test, installation and review hashes. Synthetic
Punkt tables, LID predictions and judge replies remain explicit test fixtures.
These checks do not qualify real model accuracy or GPU RL execution.
