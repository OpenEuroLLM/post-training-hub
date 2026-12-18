# Prime-RL on LUMI

The LUMI runtime now has an owned, read-only dependency snapshot. **All 13 checked
native modules import successfully from the frozen runtime**, including the
trainer, orchestrator, inference server, token scoring and filesystem weight
reload. The check verifies 366 package records and all 2,271 source entries
against pinned Git revisions. GPU agreement for this exact snapshot is the next
gate. See the [frozen runtime receipt](runtime-frozen-20261218.json); the
[earlier retained-environment receipt](runtime-20261218.json) remains separate.

The candidate uses Torch 2.11, Transformers 5.6.2 and Triton 3.6, matching the
pinned Prelude requirements. Its vLLM 0.26 and FlashAttention 2.8.3 builds come
from LUMI's retained MI250X environment. They differ from the TensorWave wheels;
matching Python package versions alone does not establish kernel or numerical
equivalence. The dated container and its SHA-256 are recorded in the report.

The [reward prerequisites](reward-runtime-20261218.json) also pass CPU checks:
pinned English/Finnish Punkt resources satisfy native IFEval startup, and the
real fastText model applies the configured 0.25 language penalty. The retained
environment needed its missing fastText binding added separately. These checks
verify resource availability and reward execution, not detector quality or RL.

Two earlier runs provide useful context:

- LUMI job **22139272** reached step 500 with OLMo3-7B at 4K, using four trainer
  devices, three sampler devices and one judge device. Its final IFBench result
  reported 7% errors and mixed policy versions. This is runtime precedent, not a
  clean evaluation result or a Prelude 9B capacity test. The current retained
  environment and checkout are observations made today; they do not prove every
  byte used by that historical job.
- Job **23205166** completed the two-device reverse-text smoke test documented
  by the [native LUMI guide](https://github.com/LumiOpen/prime-rl/blob/f4de9b595c70d7e9cb84e5779a96cb779afed0dd/LUMI.md).
  That setup uses Torch 2.13 and vLLM 0.32 with a different Prime revision. It is
  a separate successful setup, not the runtime selected for Prelude here.

Use the
[native parity runner](../parity/NATIVE_CAPTURE.md) to check the same checkpoint
and tokens before and after an optimizer update. Preserve the allocation's
device visibility, bind LUMI's resolved `/pfs` paths, and put MIOpen/comgr caches
on node-local storage. Use the identified runtime rather than a mutable
`latest` image alias.

The source check caught a packaging defect before qualification: an earlier
derived tar archive kept old paths in its extended headers. The replacement
comes directly from Git archives and checks every tracked file and symlink.
Failed packages and probes remain in private attempt evidence.

An end-to-end pass additionally needs real, reviewed data preparation; SFT with
periodic and final inference exports; identified evaluation inputs and scores;
native RL rollout, reward, update and export; and reevaluation of that export.
All Taskboard evaluation slots remain a separate coverage requirement. A
successful short chain does not establish release quality or the full schedule.
