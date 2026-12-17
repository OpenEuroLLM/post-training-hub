# GPU integration review disposition

The reviewed implementation supports bounded single-GPU workflow trials in an
existing owned Slurm allocation. These reviews do not establish model quality,
release eligibility, convergence, distributed training, or LUMI qualification.
Final CPU and GPU acceptance results belong in the qualification records linked
from [PROGRESS.md](../PROGRESS.md).

Opus 5.5 high reviewed correctness by reading source. Gemini 4 Neon high reviewed
the human workflow, exercised CPU CLI discovery and configuration boundaries,
and authored [GPU_WORKFLOW.md](../GPU_WORKFLOW.md) and its README entry. Neither
reviewer submitted or cancelled scheduler jobs. Raw review transcripts, provider
metadata and retained inputs remain private; the findings and dispositions below
are the sanitized review record.

## Reviewed source

| Review | Exact source boundary | Evidence boundary |
|---|---|---|
| Initial correctness and usability | Working snapshot on `083cb7bde1c3d3ad297d86d56146dfa11e441b06`; source-manifest SHA256 `d06e606f12a1e90fb7cb6358a3d1f4550ff3d1f9d7224b90279ae55745f28ec3` | Correctness was static reading; usability included isolated CPU help/schema/authoring probes. |
| Correctness follow-up | `3fe14060dcd2aa6553c028bff84fd2c8cd72040d`; source-manifest SHA256 `8c86fa07524c97d21141b999c68f59fb72733829c7fb2b9d79e9db94166d344d` | Opus found no remaining source blocker in B1–B6, H4, H6 or the inspected worker/evidence delta. It did not review the setup helper in this pass. |
| Setup follow-up | `690bd7963036d66c93961ad6e8552a455ffa7e3c`; source-manifest SHA256 `607509ba4a018c302a62cd3e6b6d90de935e072e7871267480ef6a280c94dbbc` | Opus found no setup source blocker in generated commands, runtime/schema pins, template preservation/binding or doctor scope. The only additional working-tree change is generic site-template placeholders. |
| Integrated interpreter-path correction | Working snapshot on `8fdbe7eec4b739a9e42f5e9f69c28f5def63cde3`; source-manifest SHA256 `f1b4dc593e4e821a6606e1023fb857a8a14601a1ac1936ce9a6aa6a12b9a08a8` | Opus found no correctness blocker in the narrow path fix and traced argv unchanged through downstream launchers. The snapshot also records an unrelated working-tree CI-file change outside this review. |
| Transformers 5.2 constructor correction | `a4141c86ee2b5e81d2b3fc6f426941fff907173f`; source-manifest SHA256 `2c42e74e7258a99eb2653059def8ea51d5d89aa7d95929972753ad402326be2b` | Opus found no correctness blocker in the small constructor fix, checking retained upstream 4.57.6/5.2.0 argument and Trainer source plus native checkpoint enforcement. This snapshot is an archive of the exact committed tree. |

Public commit IDs above reflect a later author-metadata correction. The
coordinator independently verified that every rewritten commit kept its exact Git
tree. Earlier private review manifests retain their original commit IDs and
unchanged hashes; no reviewed source bytes were altered by that correction.

The first correctness follow-up could read its source snapshot but could not read
the adjacent private manifest or earlier review because its tools denied paths
outside its working directory. The coordinator retained and hashed the snapshot;
the reviewer did not independently recompute those hashes. The setup follow-up
read copies of that context inside its allowed directory.

## Confirmed findings and fixes

| ID | Finding | Disposition |
|---|---|---|
| B1 | Downstream compare/review/report validators rejected real workers or attempted to remove synthetic ancestry. | Fixed. Validators use frozen adapter execution flags; outer comparisons retain simulation and separately record real execution. Follow-up source review accepted the fix. |
| B2 | Independent evaluation lacked a retained native checkpoint and allocation-bound backend. | Fixed for retained native GPU checkpoints. Root-model and CPU-merge evaluation remain explicitly unsupported with `EVALUATION_STATE_UNAVAILABLE`. |
| B3 | A bounded real-generation screen could be described as scientific evidence. | Fixed. GPU bundles carry `qualification_scope: workflow`; validation and comparisons keep scientific-evidence claims false. |
| B4 | Pretrained generation defaults could override greedy controls. | Confirmed with Transformers 4.57.6. Fixed by replacing the dedicated evaluation model's in-memory generation defaults and using the old-version opt-out only where supported. A separate upstream CPU regression passed under Transformers 5.2.0. Live worker qualification remains separate. |
| B5 | A non-native merge parent could produce a generic exception before useful failure handling. | Fixed. Unsupported parent state receives a specific preflight error; failures after an accepted worker request retain failed attempts. GPU merging is not implemented. |
| B6 | Retry dropped the operational `stop_after_steps` bound. | Fixed. The request retains the bound, retry forwards it, and review validates it against committed steps. |
| H4 | A repeated field inside `scontrol` comment text could override scheduler facts. | Confirmed by an offline parser reproduction. Fixed by rejecting ambiguous repeated fields before `srun`. Regression tests verify that no step is submitted. |
| H6 | A local model locator entered authored scientific model identity. | Fixed. Registration and runtime identity exclude the locator while retaining the exact model revision and file pins. |
| G1 | Preparation and evaluation could use different effective template identities when handed the same upstream template. | Fixed in the configuration helper. It preserves the upstream template and tokenizer files, then exports the bound effective template for evaluation. Exact retained Prelude files passed the CPU check described below. |
| G2 | Resolving real `python3` commands on the controller forced a worker-container workaround. | Fixed at adapter composition: real commands retain literal executables for the site environment; simulated CPU adapters retain controller-Python resolution. No new site interpreter field was added. |
| G3 | Allocation and GPU configuration were absent from help/schema discovery. | Fixed. CLI help exposes allocation binding and the GPU/site schemas. Runtime schema discovery also exposes exact package pins. |
| G4 | Unconditional CPU labels misdescribed real worker execution. | Fixed in human run, registration, comparison, review and report summaries. |
| G5 | `doctor` attempted incompatible real-adapter probes. | Fixed. Real configurations receive explicitly labelled default CPU probes and `configured_adapters_probed: false`. |
| G6 | Generated commands used nonexistent worker subcommands and the wrong evaluation module. | Found during Gemini's documentation review and fixed in `690bd79`. Generated training/evaluation commands now target their separate module entry points. A regression feeds generated arguments through the actual parsers and stops before worker execution. |
| G7 | The runtime schema omitted package pins required by configuration and qualification. | Fixed in `690bd79`; exact worker versions are visible in the schema and verified at runtime. |
| G8 | The example site included concrete placement names. | Replaced with generic account, partition and shared-path placeholders. Actual site files remain independent inputs. |
| G9 | Command-path resolution dereferenced the packer's virtual-environment Python symlink and lost its installed packages. | Found in a retained integrated packaging failure before GPU launch; fixed in `8fdbe7e`. Executable and wrapper invocation paths remain absolute without dereferencing symlinks. Data locators still resolve normally. Real subprocess regressions verify environment identity, venv-only imports and wrapper paths through both loaded trainer and packager. |
| G10 | Transformers 5.2 removed the `save_safetensors` constructor argument, blocking native training initialization. | Found after actual WP3 packaging passed in the integrated trial; the failed attempt remains retained. Fixed in `a4141c8` by omitting the obsolete argument. The native verifier still requires safetensors, and tests bind all worker constructor arguments to the actual installed upstream signatures. |

## Remaining hypotheses and supported boundaries

These points were originally hypotheses, not all demonstrated defects. They remain
separate from the confirmed findings above.

| ID | Concern | Current boundary |
|---|---|---|
| H1 | Small pure-bfloat16 updates may round away. | The parameter-change guard fails explicitly; bounded workflow success does not establish convergence or appropriate training numerics. Actual model/dtype trials remain required. |
| H2 | Context or vocabulary mismatches could reach device execution. | Added checks for declared context, configured vocabulary and actual embedding capacity before training/generation. GPU execution still needs its own trial. |
| H3 | Actual Slurm/ROCm visibility might differ from fake scheduler tests. | The final real probe on `a4141c8` passed step success, owned-step timeout cancellation and recovery in the same allocation. This qualifies the exercised site binding, not other sites or device layouts. |
| H5 | A real adapter on a local backend lacks Slurm resource evidence. | The qualified entry point requires a Slurm site and one GPU. Local process receipts do not qualify scheduler/device allocation. |
| H7 | Effective settings might merely echo the request. | The bounded supported profile also verifies exact model input/label rows and native controls. It does not qualify arbitrary packing, batching or other trainer configurations. |
| H8 | Large checkpoints incur repeated hashing; files might change between verification and use. | Storage hashing is bounded in memory and source mutation during copying is rejected. Repeated I/O and producer trust remain limitations. Portable packets above 64 MiB are explicitly skipped by the qualification helper until the exporter streams large files. |
| H9 | GPU evaluation might accept protocol version 2 incorrectly. | The supported greedy-screen profile explicitly requires version 1; other profiles fail rather than silently inheriting support. |
| H10 | Package pins do not prove identical numerical execution after a runtime change. | Exact torch/Transformers/Accelerate versions are pinned and checked. Native-state restoration makes no bit-identical GPU claim. |

Duplicate-field rejection is deliberately conservative: ambiguous scheduler text
fails before execution. Bounded generation scope is a producer assertion checked
against retained evidence, not authenticated execution; the existing producer-trust
boundary still applies.

The setup follow-up also retained three nonblocking usability observations. Its
snapshot preceded the Gemini-authored GPU guide now linked from the README.
Package-version placeholders in schema examples pass structural configuration
checks and fail against observed worker versions; users must replace them before
launch. `doctor`'s `configured_adapters_probed` flag classifies the trainer and
evaluator, so it must not be read as qualification of a separately configured
preparer or packager. No claim of real preparation or packaging qualification
follows from that CPU reference probe.

The interpreter-path follow-up confirmed two further nonblocking boundaries.
Explicit interpreter basenames can change adapter descriptors when a symlink is
preserved, so old locks require refreezing after this loader/code change. Missing
packaging wrappers still fail during execution with a retained `WP3_PROCESS`
attempt instead of receiving the trainer's load-time `ADAPTER_PATH` error.

## Focused validation retained by the coordinator

- Execution and allocation evidence: **188 passing tests**, covering **488
  statements and 164 branches at 100%**. All scheduler tests use fake commands and
  local processes; they do not substitute for live Slurm qualification.
- Corrected setup helper and CLI discovery: **37 passing tests**. The helper has
  **125 statements and 18 branches at 100% coverage**. Parser checks stop before
  worker execution; `doctor` checks prove configured real workers were not run.
- Interpreter-path correction: **93 passing composition/discovery/helper tests**,
  with **82 composition statements and 40 branches at 100% coverage**. The added
  regressions create actual symlinked virtual environments and execute loaded
  trainer/packer commands from another directory, without pip or downloads.
- Training constructor compatibility: **114 passing focused tests under each of
  actual Transformers 4.57.6 and 5.2.0**. Combined worker/training/evaluation
  coverage is **364 statements and 118 branches at 100%**. Model computation is
  replaced by test doubles in these checks; actual library signatures are used,
  and a successful producer returning only pickle weights is rejected.
- Actual CPU controller: **Transformers 5.2.0 / tokenizers 0.22.2**, without torch.
  All three retained Prelude training-tokenizer files and the pinned upstream
  template matched [inputs.json](../../qualification/inputs.json). Configuration
  and preparation produced five supervised examples from the three committed GPU
  workflow fixtures; tokenizer and effective-template identities matched the
  evaluator, and original files remained unchanged.
- Ruff and whitespace checks passed for the fixes. Full-suite and live-trial
  results are intentionally not inferred from these focused checks.

Earlier developmental trials and their failures remain retained. The allocation
controller reports that the final tiny-model campaign on
`a4141c86ee2b5e81d2b3fc6f426941fff907173f` passed all **22 stages**, exit 0:
actual WP3 lint/release/merge, GPU partial-1/resume-2/treatment-3/fork-3, genuine
generation, comparison, remaining-data queries, native and artifact-closure
verification, portable packet preparation/verification/independent import, and
report export/verification. The real scheduler success/timeout/recovery probe
also passed on that candidate.

The full retained Prelude-9B campaign on the same scientific source is still in
progress. Its result and broader acceptance are not inferred from the tiny-model
run. All these fixtures retain synthetic ancestry and workflow-only claims;
LUMI, convergence and scientific model quality remain unqualified.
