# Streaming native preparation reference

The temporary `post-training` integration patch accepts this reference in `data.preparation_reference`, pinned by the existing `data.preparation_sha256`:

```json
{
  "schema_version": 2,
  "kind": "native_preparation_reference",
  "examples_file": "preparation-examples.jsonl",
  "examples_pin": {"bytes": 1234, "sha256": "sha256:<64 lowercase hex characters>"},
  "example_count": 123,
  "receipt": {"policy": "one-assistant-prefix@1"}
}
```

`receipt` retains the existing preparation policy, tokenizer/template identities and aggregate counts. The JSONL rows retain the existing per-example fields; the native verifier consumes `input_ids` and `assistant_masks`. `examples_file` resolves under the reference directory, with no traversal or symbolic links. Byte pins cover the complete file, including whitespace. `example_count` counts nonblank JSONL records.

The verifier streams reference rows into a temporary SQLite multiset, verifies the file's byte count, SHA256, stability and row count, then inspects the actual native trainer dataset. Full token/mask sequences are the database keys; duplicate multiplicity is preserved without relying on hash collisions. Packed native rows are split using their recorded `seq_lengths`. Every native row still passes through the actual trainer collator and its input IDs and labels must agree exactly. Scratch storage is local to each process, uses a bounded SQLite cache and is closed/deleted on success or failure. Dataset-sized Python lists and counters are not needed for schema 2.

The native success receipt remains `native_preparation_check` schema 1. It is written only by the main rank after complete verification, before the training method may perform an optimizer update. This is our integration extension; its earlier 10,000-example ceiling was not an upstream limitation.

Legacy inline `{ "examples": [...], "receipt": {...} }` references remain supported without that ceiling. Their JSON representation remains buffered for compatibility; new production references use schema 2.

Run `uv run --locked pytest -q qualification/native/streaming_reference_test.py --no-cov` for the dependency-light native-module checks. Tests apply the actual shipped patch to an isolated source directory and use generated datasets/collators: more than 10,000 examples, late mismatches, duplicates, packing, content pins, mutation, malformed references, unsafe paths and cleanup. These checks do not execute TRL training or GPUs; the separate native integration suite verifies the actual TRL dataset/collator boundary.
