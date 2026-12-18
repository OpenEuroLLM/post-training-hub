# Native SFT sources

A run can declare how its input conversations are interpreted. Keep that choice
beside the training configuration; the private binding still supplies the local
`train_data` path. Moving to another cluster does not change the source policy.

Use `schema_version: 2` in `run.yaml` and add `source: source.yaml`. All other
run fields stay the same. Existing schema 1 runs keep their OpenAI conversation
input behavior.

For the published Prelude Phase 1 format, `source.yaml` is:

```yaml
schema_version: 1
kind: conversation_source
adapter: dolci
mapping:
  rename:
    lang: language
  retain:
    source: source
    n_tokens: n_tokens
    upstream_dataset: upstream_dataset
    upstream_subset: upstream_subset
    upstream_revision: upstream_revision
    license: license
identity_fields: [upstream_dataset, upstream_revision]
```

`retain` keeps source columns as metadata. `identity_fields` optionally uses
retained metadata to distinguish records with the same original ID in different
components or revisions. Each chosen field must be present and contain nonempty
text. The original ID remains in the source locator. Duplicate identities still
fail.

Run the usual `hub sft check`, `prepare`, or `run` commands. Preparation uses the
existing canonicalizer and then verifies Prelude rendering, tokenization and
assistant supervision. An unknown column or ambiguous tool result stops
preparation with a row location. This path does not omit, repair or quarantine
rows automatically. A cleaning or selection decision belongs upstream and needs
its own review and provenance.

## What reviewers receive

Preparation retains the exact raw input and adds three provenance files:

- `source-policy.json`: the normalized policy used for this preparation.
- `source-records.jsonl`: original locators, canonical IDs, metadata, language,
  raw-row digests, and each record's range in `preparation-examples.jsonl`.
- `source-provenance.json`: content pins joining the policy, records and raw
  input, with `admission: not_assessed`.

The ranges start at zero and exclude the stop index. Raw-row digests hash the
canonical JSON representation of each original row; the raw input pin identifies
the exact file bytes. Provenance records do not duplicate conversation text.

Collection retains all three source evidence files and checks their pins, so
they remain usable after the original handoff is removed. The collected source
locator still identifies the original input; raw source text stays in the
handoff. Resume requires the same authored bytes and source data. Edit the source
policy in a new run when its interpretation changes.

These checks establish format compatibility and traceability. Dataset quality,
licensing and release admission still require the normal dataset review. In the
retained 32-row Phase 1 sample, the ambiguous multi-call row remains rejected;
the other 31 rows passing preparation does not approve the dataset for training.
