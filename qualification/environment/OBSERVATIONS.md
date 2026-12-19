# Retained SFT runtime observations

Inspect runtime observations already bound to an immutable retained native SFT collection. The review reads the collection locally and leaves it unchanged: it never accesses a cluster, allocates GPUs, downloads files, runs training, or changes runtime qualification.

## Run a review

From the hub root:

```bash
uv run python qualification/environment/review_native.py PATH/TO/COLLECTION
```

By default, this prints a short human-readable summary.

- Add `--json` to print the sanitized diagnostic JSON report to stdout.
- Add `--output NEW_REPORT.json` to save that JSON report atomically to a new file **outside** the collection directory (existing files are never overwritten, and the collection stays unchanged).

Exit `0` covers both complete and incomplete observations; exit `2` means invalid arguments, invalid or unreadable collection data, or an invalid output path.

## Reading the result

- **Completeness:** `complete` (`observations_complete`) means every expected rank in the current attempt has attributable, supported records at both required stages: `trainer_attached_before_training` and `after_first_training_microstep`.
- **Missing stages and gaps:** `incomplete` (`observations_incomplete`) means current-attempt evidence is missing, unsupported, or ambiguous—not automatically that training failed. Earlier attempts are excluded from coverage and unattributed traces are counted separately.
- **Not qualification:** Complete observations only show saved stage coverage. The simulation marker records synthetic lineage; it does not by itself tell you whether GPUs were used. The review does **not** qualify a runtime, grant registry or release eligibility, or clear separate producer qualification gaps. For advisory runtime qualification checks, see [REGISTRY.md](REGISTRY.md).

## Privacy and provenance limits

Reports use digest-only trace references and omit raw paths, environment values, and secrets, avoiding local-path or secret leaks if you share a saved JSON file for review. The checker verifies trace membership, content digests, and current-attempt binding on disk, but it does **not** verify live runtime behavior, training accuracy, or producer authenticity.
