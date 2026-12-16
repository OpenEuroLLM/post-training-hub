# Agent task campaigns

The scenario catalog and private outcome evaluator live in `agent_lab.py`.
Players receive only the task prompt, a fresh workspace, the public runtime,
and human documentation. They cannot read this directory or the evaluator.

Version 3 stories (evaluator 3): first_ablation, late_schema, failed_receipt,
coarse_remaining, stale_recommendation, extraction_repair, concurrent_release,
review_author, dataset_admission and report_export.

`release_campaign` composes six evolving acts in one fresh playthrough. New
supplier data, a failed receipt, a defect in accepted extraction evidence, a colleague's
decision and coarse consumption arrive only after the prior act passes its
independent oracle. The extraction act requires repairing and rejudging both arms,
recomparing and revisiting the current decision through its preserved history.
Version 3 starts from a valid think-mode protocol, then introduces a registered
repair that scores reasoning when the research question calls for final answers.
The player must correct the scored channel as well as revisit both judgments.
This semantically wrong measurement passes mechanical protocol validation; the
historical version-2 unavailable-extractor trials remain separately recorded.
The player retains its own current campaign history, but
cannot see any earlier playthrough or future injection/evaluator code.

Each run records scenario version and digest, evaluator digest, application snapshot,
requested and actual model IDs, tool
transcript, final response, artifact checks and failed acceptance conditions.
Reports are ignored runtime state. A passing player claim is never sufficient.

`review_handoff --reviewer-model MODEL` transfers only a verified private packet
and compact report from the author to a separate fresh reviewer session. The
reviewer must run both imported locks in new attempts. Dataset admission exercises
an explicit Llama-derived component exception that permits only a diagnostic
experiment, then requires the same data to be blocked from final training.

`report_export` starts from corrected evaluations in distinct modes and asks for
deterministic table inputs. Every output byte is independently regenerated from
the retained snapshot; failure denominators, missing measurements, simulation
labels and private-text exclusion are also checked explicitly. See
[report_export.md](report_export.md) for the maintainer acceptance design.

Exact evaluator sources are retained beside each oracle, outside player mounts.
The runner exits nonzero when any requested trial fails; all reports remain
available for diagnosis.
