# Native SFT execution usability

Candidate: `598dbeb26028f60e6cd0681240732b4131ef2a69`.

The earlier README made researchers interpret generated launch commands, supply
process receipts, choose handoff/evidence directories and edit continuation
bindings. The new everyday loop is **edit → run → inspect or resume**. The
service uses the existing native preparation, execution and collection ports;
there is no new campaign engine or training configuration language.

## Review and disposition

Gemini 4 Neon reviewed the workflow and authored the two main README drafts.
Its central recommendation was to move orchestration into the program, keep
scientific choices visible, and separate cluster setup from daily work. The
implemented commands provide explicit `--data`, selected model/site output,
generated attempt paths, live logs and a dedicated `resume` operation. The root
README retains one execution example and five navigation links.

Opus 5.5 at high effort reviewed the bounded design and supported the small
service facade. The review required live logs and a lightweight cluster
bootstrap; both are implemented. This was a successful design review, separate
from earlier unavailable review requests and from runtime qualification.

An independent implementation review checked source freezing, container
ownership, terminal scheduler identity and cached-evidence consistency. Findings
led to content pins plus cross-record checks, strict log/Slurm-argument binding,
and recovery from interrupted sidecar publication only when its digest matches.
The reviewer found no remaining blocker for a bounded trial on frozen source.

The fact check corrected two recovery claims in the drafts: `finish` observes
the original training step but may collect in a replacement allocation, and it
cannot repair a hard controller death that left no process receipt. Authored
scientific inputs freeze during native preparation; keep them fixed until that
phase finishes. Worker source snapshots do not attest the running controller's
imported bytes; qualification freezes the complete checkout before launch.

## Validation boundaries

Focused implementation checks passed: 41 CLI/bootstrap/config cases, 39
service/worker cases and 274 execution/log cases. The targeted new modules
reached full statement and branch coverage. These checks use real preparation,
collection and worker guards with shimmed GPU/scheduler boundaries.

The scripted networkless acceptance scenario passed 17 independent checks:
copy and change a run, fail training, delay accounting, finish collection without
retraining, then resume successfully in a fresh attempt. Six adversarial grader
controls rejected changed baseline, relabeled failure, changed handoff, extra
training submission, absent public CLI use and an escaping symlink. This
scripted result does not replace fresh Terra/Luna sessions or GPU qualification.

Full CPU, fresh agent and real-cluster outcomes are recorded separately as they
complete. Earlier two-node results qualify the underlying path at their own
source revision, not this controller.
