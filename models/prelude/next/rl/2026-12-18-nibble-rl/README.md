# Nibbling-inspired Prelude RL Draft (`2026-12-18-nibble-rl`)

A text-only Prelude RL and on-policy distillation (OPD) draft authored on 18 December 2026. It adapts ideas from Baseten's Nibbling post-training recipe to Prime-RL, and is neither an exact Nibbling reproduction nor a continuation of historical Run 3d.

**Status:** Draft and CPU-prepared only. All four config pairs validate and prepare through Prime-RL's native CPU preparer, **but no GPU training has run**: there are no trained teachers, no final metrics, and real teacher services and GPU execution remain unqualified. The [chained native patch](../../../../../integrations/prime-rl/README.md#distillation-extension) repairs teacher parsing and adds tested loss controls.

## Stages and lineage

The stages and distillation variants are independent configs initialized from the released SFT model (`openeurollm/prelude-sft-v0.1@facb28df6367b7b60da08343903be29f6905f744`). Every stage directory contains a native Prime pair (`train_config.toml`, `orch_config.toml`) and a `bindings.example.json` template.

| Stage | Role | Initial policy |
|---|---|---|
| `math-teacher/` | English symbolic math GRPO teacher | Released SFT v0.1 |
| `if-teacher/` | English IFEval GRPO teacher | Released SFT v0.1 |
| `distill/` | OPD control using native default loss settings | Released SFT v0.1 |
| `distill-beta02/` | OPD variant with β = 0.2 and no extra mismatch penalty or probability-drop mask | Released SFT v0.1 |

- **Explicit lineage:** Teacher exports passed into `distill/` must be explicitly chosen exports, never an implicit latest checkpoint.
- **Separate cluster config:** Accounts, partitions and GPU layouts belong to separate site configuration; stage bindings only locate assets and endpoints.

## Next action

Copy a stage's `bindings.example.json` to a private file with your local model/data paths and endpoint URLs, then validate and prepare that stage on CPU into a fresh output directory:

```bash
python -m prime_rl.utils.prepare_components \
  --trainer <path>/train_config.toml \
  --orchestrator <path>/orch_config.toml \
  --bindings <private-bindings.json> \
  --output <fresh-output-dir>
```

This prepares and validates the native configs only; it does not launch training. Use the chained native patch for `distill-beta02/`. Before GPU execution, qualify the actual frozen teacher endpoints and the trainer/inference token and weight agreement described in [PRODUCER_GAPS.md](PRODUCER_GAPS.md).

## Documentation

- [METHOD.md](METHOD.md) — Recipe details, Nibbling article vs. Prime-RL differences, and environment audit plan
- [PRODUCER_GAPS.md](PRODUCER_GAPS.md) — Native fixes and remaining runtime qualification
- [COMPARISON.md](COMPARISON.md) — Held-out evaluation protocol and historical Prelude baselines
- [provenance.json](provenance.json) — Pinned model, code, and experiment provenance
- [Prime-RL integration setup](../../../../../integrations/prime-rl/README.md) — Hub integration patch and setup
- [Prime-RL CPU qualification](../../../../../qualification/prime_rl/README.md) — Native CPU qualification workflow
- [Experiment naming guide](../../NAMING.md) — Naming and directory rules under `models/prelude/next`
