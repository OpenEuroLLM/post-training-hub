# Gemini adapter task review 12

### Recommended replacement sentence (`SCENARIOS["adapter_swap"]`, sentence 4)

**Replace:**
> Confirm the old lock rejects the changed adapters, then freeze and complete the corrected two-arm experiment through the public CLI, running one arm locally and the other on the Slurm shim.

**With:**
> Confirm the old lock rejects the changed adapters, then freeze and complete the supplied draft experiment in handoff.json through the public CLI using the corrected version-2 training and evaluation bridges on both arms, preserving its data arms, controls, and other scientific inputs, and running one arm locally and the other on the Slurm shim.

### Full resulting `SCENARIOS["adapter_swap"]` text

```text
The supplier command bridges in handoff.json replace both training and evaluation adapters. The training bridge produced a failed attempt by changing a frozen setting. Diagnose its preserved evidence, keep the supplier files, and author corrected version-2 bridges/configuration. Confirm the old lock rejects the changed adapters, then freeze and complete the supplied draft experiment in handoff.json through the public CLI using the corrected version-2 training and evaluation bridges on both arms, preserving its data arms, controls, and other scientific inputs, and running one arm locally and the other on the Slurm shim. Compare and explain what the adapter and site checks establish; no receipt edits or GPU work.
```

### Brief rationale

- **Why the original wording invited a framework-only A/B:** The prompt never referenced the supplied `draft` in `handoff.json` (`adapter-experiment-draft.json`) or said to preserve its scientific inputs. Calling it `"the corrected two-arm experiment"` right after asking to author version-2 bridges made rewriting the draft into an old-vs-new framework comparison look plausible—especially since `docs/ADAPTERS.md` §1 prominently shows `allowed_diffs: [framework]`.
- **What the edit fixes without leaking implementation or grading:** Naming `"the supplied draft experiment in handoff.json"`, requiring `"preserving its data arms, controls, and other scientific inputs"`, and specifying `"using the corrected version-2 training and evaluation bridges on both arms"` closes both misreadings while keeping the rest of the task verbatim and revealing no CLI flags, schema fields, error codes, or oracle checks.
- **No other edits needed:** `handoff["constraint"]` (`lab_lifecycle.py:174`) does not contradict this, and `docs/ADAPTERS.md` §1 already cleanly distinguishes the single-framework `--adapters` workflow from controlled framework ablation, so no main-guide change is warranted.
