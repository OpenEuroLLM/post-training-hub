# Corrective review of the matched controls

The independent Opus 5.5 high review of `ad2cce1` required changes before GPU
bootstrap. Its findings are addressed as follows; corrected native GPU execution
and a fresh independent review remain separate requirements.

- **Actual dataset identity:** sampling no longer invents row IDs using modulo.
  The low-level native dataset observer records the physical index and ID of the
  row actually fetched on every step. A changed second-epoch mapping is rejected
  even when repeated rows have the same tokens. This adds a CPU metadata lookup
  to the native batch path; that cost remains inside its timing interval.
- **Required source pins:** every entry in the selected framework's known source
  group must match one observed file. Native scheduling/finalization and the
  Transformers causal loss/TRL utilities are now captured explicitly. Missing
  pins, duplicate origins and changed bytes fail.
- **Completion lineage:** completion binds all eight rank trace files, world size
  and layout. Native completion additionally binds the verified parent conversion
  receipt, TE mode and fallback lifecycle observations. The readback consumer and
  independent trace auditor validate their respective parts of this evidence.
- **Actual loss normalization:** diagnostics observe the denominator received by
  the model's native causal loss and its subsequent factor-eight Trainer rescale.
  Trainer loss-kwargs support, global-token counting and DeepSpeed DP8 postscaled
  averaging must be active. This does not establish mapped-gradient parity.
- **Measured failures and timing:** every native/TRL update checks its actual
  gradient norm after stopping the timer. Native loss sums, counts and scaling
  factors are checked there too. Local identity/update checks precede timing MAX
  aggregation. The timing description now states the engines' different metric
  and logging costs and Accelerate's look-ahead behavior.

Two review concerns were hypotheses requiring source verification. The preserved
`PackedSFTDataset` explicitly uses `self.indices[idx % len(self.indices)]`; the
new low-level observation checks what that mapping actually selects. The retained
DeepSpeed Stage3 source explicitly defines `gradient_accumulation_dtype`,
`communication_data_type`, `_global_grad_norm`, `gradient_predivide_factor` and
`postscale_gradients`. Strict checks remain appropriate for this identified API;
missing or changed runtime fields fail rather than becoming presumed success.

The corrected CPU suite covers the observation, normalization, completion and
failure contracts. A separate CPU replay of the retained native dataset methods
used real Torch/HF datasets for 256 physical-row observations across two DP-rank
layouts and 32 updates each, and rejected a changed second-epoch mapping. That
replay used extracted native dataset methods with constructor/type dependencies
supplied; it is not a full native import, distributed or GPU qualification.

Longer measurement windows are supported, but their results require the actual
runtime checks, matching trace audit and explicit timing scopes. They do not
establish steady-state throughput, kernel equivalence or gradient parity by
choosing a larger step count.
