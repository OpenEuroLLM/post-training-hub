# Matched RPC correction review

The metadata correction is accepted for a fresh frozen-runtime check. It repairs
the strict serialization failure observed before the sampler intervention could
run. The [additive pin](../../integrations/prime-rl/MATCHED_RPC_FIX_PIN.json)
retains source and review hashes; its patch applies to c878 and independently
reproduces the exact 9cbb source tree.

Opus 5.5 high reviewed the change, and an independent source review checked all
four RPC boundaries. The underlying worker methods are unchanged apart from
their return decorators and import. All eight mathematical source files and
the ordinary observation code remain byte-identical.

| Review point | Resolution |
|---|---|
| String subclasses can override their displayed value. | Use their underlying string content; actual TorchVersion, string-enum and custom `__str__` cases are tested. |
| Metadata transport must preserve model-label keys and internal state. | Copy supported metadata recursively, preserving integer keys and worker state. Unsupported objects, tensors and nonfinite floats fail without pickle fallback. |
| An RPC rejection may leave a worker partway through its state transition. | Retain the failure and use a fresh engine and attempt; the patch does not claim transactional recovery. |
| Local msgspec success does not establish frozen-vLLM compatibility. | Require an actual frozen `MsgpackEncoder`/`MsgpackDecoder` roundtrip before the corrected GPU diagnostic. |

The retained test run has **195 passing CPU tests**, including eight serialization
cases, with no failures or skips. Packaging independently verifies four changed
files, 21 unchanged source files and the exact reconstructed tree.

Reuse of the completed c878 baseline retains its original producer and runtime
identities. The corrected driver is recorded separately, and fresh diagnostic
controls must still establish exact original context. The actual frozen-vLLM
[CPU codec check](../../qualification/prime_rl/tensorwave/matched-rpc-cpu-20261218.json)
now passes independent audit. Complete raw-tensor review, live worker execution
and intervention interpretation remain separate checks. None of this changes the failed ordinary numerical parity results or
qualifies optimizer updates, exported models or downstream training. LUMI was
not accessed for this correction or packaging.
