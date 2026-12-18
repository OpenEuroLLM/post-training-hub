# Prelude Stage 1: scale candidate

This is a proposed Stage 1 recipe derived from [Prelude v0.1](../../../v0.1/README.md), retaining the historical 5,572-step budget, 64K context, and effective batch 64. **It has not been GPU-qualified at this scale and does not authorize an 8-node production launch.** See the [LUMI qualification runbook](../../../../../docs/MORNING_LUMI.md) for the required gates, hardware checks, and session rules.

## Choose a run

| Run file | Purpose | Steps / save interval | Context | Effective batch | Intended topology |
|---|---|---|---|---|---|
| `startup.run.yaml` | Load real 9B model, train, and collect | 16 / 8 | 2,048 | 8 | 1 node × 8 GCDs |
| `capacity.run.yaml` | Test 64K memory, save, and resume | 6 / 3 | 65,536 | 8 | 1 node × 8 GCDs |
| `distributed.run.yaml` | Test 64K cross-node training and resume | 6 / 3 | 65,536 | 16 | 2 nodes × 8 GCDs |
| `run.yaml` | Proposed Stage 1 historical-budget derivative | 5,572 / 50 | 65,536 | 64 | 8 nodes × 8 GCDs |

Each probe is an independent run starting from the same base model—probe weights do not become the starting point for the full run. Resume only an interrupted attempt of that same run and topology.

With private [model/site bindings](../../../../../docs/CLUSTER_SETUP.md) and an active allocation, run a selected file directly:

```bash
./hub sft run models/prelude/next/sft/prelude-v01-scale/startup.run.yaml \
  --bindings /private/prelude-capacity.json \
  --data /private/reviewed-startup.jsonl \
  --allocation "$SLURM_JOB_ID"
```

Site examples live in [one-node capacity](../../../../../clusters/lumi-prelude-capacity.json.example) and [eight-node segment](../../../../../clusters/lumi-prelude-scale.json.example) (placeholder paths, not installed assets). For `distributed.run.yaml`, use a separate private 2-node copy of the capacity site.

## Preserved vs. proposed changes

Derived from [`s1-23b-fp5.yaml`](../../../v0.1/configs/s1-23b-fp5.yaml) and [`stage1-accounting.yaml`](../../../v0.1/reports/stage1-accounting.yaml):

- **Preserved:** BF16, FlashAttention 2, Liger, microbatch 1, packing, nonreentrant gradient checkpointing, AdamW (0.9/0.95, epsilon 1e-8, no weight decay), LR 2e-5, cosine floor 4e-6, 3% warmup, and seed 42.
- **ZeRO-3 replaces FSDP2:** A memory-driven candidate (communication overlap disabled, no CPU offload) that still requires LUMI qualification.
- **Checkpoint recomputation:** `early_stop: true` matches the native DeepSpeed path. Carrying over FSDP's `false` setting caused first-backward failures on both sites; the corrected TensorWave startup trained through step 16. [Diagnosis and regression](../../../../../qualification/native/ZERO3_CHECKPOINTING.md). Save/resume, 64K and larger topologies remain separate gates.
- **Thinking conditioning disabled:** The native probabilistic transform would alter the hub's prepared token/mask reference. This differs from the historical `.5` default-mode omission policy and needs a scientific decision.
- **5,572-step budget, not an exact epoch:** Prefix expansion, conditioning, and data selection change the effective token population; an exact epoch requires a finalized dataset and native packing accounting.
- **Checkpoint cadence:** Proposed full checkpoints every 50 steps (retaining 2) and inference exports every 1,000 steps; measure save time, disk use, and step time before freezing for a full run.

## Open scientific and data decisions

- **Base model equivalence:** `model.yaml` pins `openeurollm/prelude-base@d179f87`, tokenizer `94bae05`, and Qwen3 template `491f3a4`. Equivalence to the historical `prelude-anneal300b-256k-rope20m-cont` weights is unproven.
- **Corpus revision and FinePDFs:** Published `OpenEuroLLM/prelude-v0.1-phase-1` has 8,089,478 SFT rows and omits the 378,875 FinePDFs prose rows included historically. Pin the corpus revision, complete quality/license admission, and decide whether to exclude FinePDFs or define its loss semantics (do not relabel prose as assistant answers).
- **Over-context assistant prefixes:** The hub rejects assistant prefixes longer than the configured context rather than silently truncating them. Settle a cleaning/export policy that preserves source identities and rejected-row accounting.
