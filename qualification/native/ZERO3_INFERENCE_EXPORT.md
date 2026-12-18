# Native ZeRO-3 inference exports

The native periodic export callback gathered FSDP state on every rank, but saved
the callback model directly on rank zero for DeepSpeed. ZeRO-3 partitions that
model's parameters. The integration patch now asks Accelerate to consolidate the
actual DeepSpeed engine on all ranks, then saves the resulting state dictionary
through the unwrapped model on rank zero. A missing engine or empty rank-zero
state fails before creating the export directory.

This preserves native periodic and final-step scheduling. It exports BF16
compute weights, independently of optimizer checkpoints and their FP32 masters.
The current Prelude recipe explicitly enables
`stage3_gather_16bit_weights_on_model_save` and uses resident ZeRO-3.

The shipped patch passes 21 native CPU tests, including existing FSDP behavior,
collective participation at periodic/final steps, missing state, and actual
Qwen3 save/load with consolidated values while the model's own values differ.
`qualification/native/test_zero3_inference_patch.py` reconstructs and tests the
exact shipped production/test patches. CPU engine doubles do not qualify a
DeepSpeed GPU collective or a cluster.

Opus 5.5 high reviewed the change and found no blocking issue for the declared
resident ZeRO-3/BF16/Qwen3 case. It requested actual rank participation, complete
reload, timing, and weight-value checks. The [LUMI run](../lumi/sft_export/RESULTS.md) now completes eight-rank
periodic/final exports and checks every tensor against reconstructed same-step
FP32 masters cast to BF16. The trainer checkpoint passes a short GPU readback;
the final inference export completes a likelihood screen. Dedicated gather-rank
instrumentation and training/inference logit agreement remain unverified.
The first review response exhausted its output budget without a verdict; the
separate completed review is retained privately. Atomic live publication,
unbound non-Accelerate use, other ZeRO stages and PEFT remain separate scope;
hub consumers wait for completed collection before reading exports.
