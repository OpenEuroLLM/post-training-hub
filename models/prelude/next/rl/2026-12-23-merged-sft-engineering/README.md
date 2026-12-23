# Three native RL updates from the engineering SFT merge

Use this recipe after the [v3 SFT engineering workflow](../../sft/2026-12-23-v3-engineering/README.md)
to run three disposable RL updates with stock Prime-RL `499fb3d`: English math
and the original `judge-eu31-think` arm, two policy replicas, and a frozen judge.
The native TOMLs own the training settings. Site paths and placement belong to
your copy of [bindings.example.json](bindings.example.json).

**Observed result:** three trainer updates completed on TensorWave, including
actual 32K training signal, but the overall worker failed during shutdown.
First-batch mean sampled-action K3 was `0.000312238`, above the practical
`~0.0001` aim; maximum log-probability error was `2.12937`, failing the
original `0.2` limit. This is an
engineering repeat, with no numerical, learning-quality or full-pipeline pass
([receipt](../../../../../qualification/prime_rl/tensorwave/native-merged-sft-updates-20261223.json)).
The [initial packaging checks and model reviews](VALIDATION.json) retain the
original configuration and instruction snapshot; they do not qualify another
training run. The recovery receipt records the later documentation review.

A later [checkpoint-3 → step-4 recovery](RECOVERY.md) completed one update and
clean shutdown, followed by export readback and the same 64-item evaluation.
That update included three actual 32K English-math sequences. Its K3 was
`0.000428306`, still above the `~0.0001` aim; numerical qualification remains
failed. The original shutdown failure stays unchanged.

## What you need

- A newly audited SFT merge, its complete inventory pin, and the completed
  Stage 1 attempt retained as a later readback token reference.
- An owned single-node allocation with eight GPUs. The recorded layout is four
  trainer GPUs, one per policy replica, and two for the judge.
- The exact native source/submodules in [PROVENANCE.json](PROVENANCE.json) and
  the operator-supplied [runtime and judge assets](runtime-pins.json). The RL
  runtime differs from the SFT/readback runtime; see [OPERATOR.md](OPERATOR.md).
- The two authorized 64-row subsets in [input-pins.json](input-pins.json).
  **Acquisition is not bundled:** obtain the retained bytes from the data
  custodian. Public source revisions/download locations were not retained;
  another download with the same name is not an exact repeat.

## Repeat the engineering run

1. Follow [OPERATOR.md](OPERATOR.md) to stage the runtime, fill the worksheet,
   bind the native TOMLs and check the real inputs.
2. Run the five native roles in the documented phases within one owned,
   bounded eight-GPU step. Keep every role's logs, effective configs, pins,
   scheduler step and exit status.
3. Inspect steps 1–3, finite loss/gradients, actual sample lengths and
   reward/advantage signal. Preserve a failed shutdown as a failed run; trainer
   completion alone is insufficient. Inspect the export separately below.

Stock `499fb3d` can wait for an extra unshipped batch before final drain. The
recorded trial needed an operator stop and retained a cleanup syscall failure.
The [3+1 recovery configs and observed outcome](RECOVERY.md) describe the later,
separate continuation and its limits.

## Inspect the export separately

After all training processes have stopped, use a fresh one-GPU step and the
SFT/readback runtime from the [SFT engineering guide](../../sft/2026-12-23-v3-engineering/README.md#merge-and-evaluate).
Set the explicit paths below inside that runtime; `WORK` is the original RL
work directory and `STAGE1_ATTEMPT` is the completed SFT Stage 1 attempt used
as the token reference. Choose a `READBACK_OUTPUT` directory that does not exist.
The operator owns this separate bounded step; it uses the existing public probe:

```bash
HUB_CHECKOUT=/absolute/path/to/post-training-hub
READBACK_PYTHON=/absolute/path/to/sft-readback-runtime/bin/python
STAGE1_ATTEMPT=/absolute/path/to/completed-sft-stage1-attempt
WORK=/absolute/path/to/new-rl-work
READBACK_OUTPUT=/absolute/path/to/new-standalone-readback
"$READBACK_PYTHON" -B "$HUB_CHECKOUT/qualification/lumi/native_interface/postflight.py" \
  --attempt "$STAGE1_ATTEMPT" --export "$WORK/native/trainer/weights/step_3" \
  --output "$READBACK_OUTPUT" --probe-tokens 64
```

The existing postflight command checks 64 BF16/SDPA tokens and one logit
position, and leaves export ancestry unclassified. It does not verify RL
trainer correspondence or restoration. Keep a failed training result unchanged;
the ordinary Hub Prime-RL `postrun` still requires successful cleanup.
The existing [four-task lm_eval recipe](../../sft/2026-12-23-v3-engineering/evaluation/README.md)
can screen this explicit export with a fresh output and unchanged before/after
inventory. Record these as separate observations, with no release claim.

The recorded step-3 export has a tokenizer metadata discrepancy: its model
config retains pad ID `262144`, while the exported tokenizer uses EOS
(`<|im_end|>`, ID `4`) as pad; the SFT parent's tokenizer used `<pad>` (`262144`).
Stock trainer code changes and saves that tokenizer setting. The tokenizer
vocabulary and chat-template bytes are unchanged. This is an explicit handoff
limitation, not an established batch-size-1 evaluation correctness failure;
no metadata repair is applied by this recipe.
The export also declares `float32` in its model config while its serialized
tensor headers identify BF16; the standalone checks use explicit BF16 loaders.
Neither observation establishes trainer/export tensor correspondence.
See the separate [step-3 readback and evaluation receipt](../../../../../qualification/prime_rl/tensorwave/native-step3-export-readback-eval-20261223.json)
for the retained export observations and their limits.
