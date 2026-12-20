# Optional JudgeArena export and composition labels

Two optional local patches extend the pinned `oellm-eval` integration without pushing upstream commits. The Hub retains only these patches, their pins ([`JUDGEARENA_PIN.json`](JUDGEARENA_PIN.json), [`COMPOSITION_PIN.json`](COMPOSITION_PIN.json)), and review evidence; `oellm-eval` owns the implementations.

## Patch order

Apply patches in order on top of the base recorded in [`upstream.json`](upstream.json):

1. `taskboard.patch`
2. `retention-timeout.patch`
3. `resident-weights.patch`
4. `judgearena.patch`
5. `composition-labels.patch`

## JudgeArena artifact export

`oellm.posttrain_judgearena` is an offline reader for completed ordinary m-ArenaHard v2 `pairwise_win_rate` runs. It verifies retained artifacts and exports per-question scores using the native renderer, parser, and scorer; it does not generate answers or call a judge. For installation, execution bindings, and supported controls, see `docs/posttrain-judgearena.md` in the locally patched `oellm-eval` checkout.

## Composition label overrides

`oellm.posttrain_combine` adds optional `--name` and `--family` flags to combine existing valid route exports without GPU reruns or regrading:

```sh
python -m oellm.posttrain_combine \
  --candidate sampled.json --candidate native.json \
  --name prelude-checkpoint-7 --family prelude --output combined.json
```

These flags override label agreement only. Input files stay unchanged, original component labels and export identities remain in evidence, model identity/round/simulation must still agree, failed results stay failed, and labels do not establish ancestry. See `docs/posttrain-selection.md` in the locally patched checkout.

## Scope limits

Focused CPU checks do not qualify GPU runtime, real generation, remote judging, full-matrix scoring, or release eligibility.
