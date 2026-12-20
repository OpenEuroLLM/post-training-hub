# Check IFBench parity on retained subsets

Apply [`ifbench-parity.patch`](ifbench-parity.patch) after `bfcl.patch`;
[`IFBENCH_PARITY_PIN.json`](IFBENCH_PARITY_PIN.json) records the exact source.
The native parity helper accepts `--inputs` and `--responses` paths and rejects
checks where no prompts match. Native grading behavior is unchanged.

Use `docs/posttrain-eval.md` in the patched evaluator checkout for the command
and runtime setup. A passing check covers its matched samples. The
[review](../../docs/reviews/ifbench-native-parity-20261220.json) records agreement
with the official scorer on eight retained rows across two instruction types;
broader checker and runtime qualification remain pending.
