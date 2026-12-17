"""Stream the native SFT handoff without an in-memory dataset or row quota."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .consumer import bind_prelude, export_prelude_example, iter_prelude_examples, prelude_receipt
from .data import iter_canonicalize
from .errors import HubError
from .identity import bytes_digest, canonical_json
from .pinned_files import file_entry
from .store import _file_metadata, _read_regular, _write


class ArrayDigest:
    """Hash canonical JSON arrays incrementally, preserving existing identities."""

    def __init__(self):
        self.hash = hashlib.sha256(b"[")
        self.count = 0

    def add(self, value):
        self.hash.update((b"," if self.count else b"") + canonical_json(value))
        self.count += 1

    def identity(self):
        result = self.hash.copy()
        result.update(b"]")
        return "sha256:" + result.hexdigest()


class RecordIds:
    """A stream-scoped uniqueness index stored on disk, not reset per batch."""

    def __init__(self, connection):
        self.connection = connection
        connection.execute("PRAGMA cache_size=-4096")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("CREATE TABLE ids (value TEXT PRIMARY KEY) WITHOUT ROWID")

    def __contains__(self, value):
        return self.connection.execute("SELECT 1 FROM ids WHERE value=?", (value,)).fetchone() is not None

    def add(self, value):
        self.connection.execute("INSERT INTO ids VALUES (?)", (value,))


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON object key: " + key)
        result[key] = value
    return result


def _rows(path, original):
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            if raw.strip():
                try:
                    yield json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
                except (UnicodeError, ValueError) as exc:
                    raise HubError("CAMPAIGN_DATA", "Supply UTF-8 JSONL conversations with unique keys.",
                                   f"{original}:{line}") from exc


@dataclass(frozen=True)
class PreparedData:
    directory: Path
    reference: dict
    source_rows: int
    examples: int

    def files(self):
        return {p.name: file_entry(p) for p in self.directory.iterdir()}


@contextmanager
def prepare_data(paths, config, template_hash):
    """Retain exact source/export/reference bytes; keep only one conversation in RAM."""
    from transformers import AutoTokenizer

    with TemporaryDirectory(prefix=".sft-data-", dir=paths["output_root"]) as temporary:
        root = Path(temporary)
        source = root / "source.jsonl"
        source_metadata = _file_metadata(paths["train_data"], source)
        upstream = _read_regular(paths["chat_template"])
        if bytes_digest(upstream) != "sha256:" + template_hash:
            raise HubError("CAMPAIGN_CONFIG", "The retained upstream template differs from its declared SHA256.", "chat_template")
        tokenizer = AutoTokenizer.from_pretrained(str(paths["tokenizer_path"]), local_files_only=True, trust_remote_code=False)
        binding = bind_prelude(tokenizer, upstream.decode("utf-8"))
        records, examples = ArrayDigest(), ArrayDigest()
        input_tokens = supervised_tokens = 0
        connection = sqlite3.connect(root / "record-ids.sqlite")
        try:
            ids = RecordIds(connection)
            rows = iter_canonicalize(_rows(source, paths["train_data"]),
                source_id=source_metadata["sha256"], file=str(paths["train_data"]), seen_ids=ids)
            with (root / "prepared.jsonl").open("xb") as exported, (root / "preparation-examples.jsonl").open("xb") as references:
                for record in rows:
                    records.add(record)
                    for example in iter_prelude_examples((record,), tokenizer, binding,
                            max_tokens=config["sft"].get("max_seq_length")):
                        row = export_prelude_example(record, example, tokenizer)
                        exported.write(canonical_json(row) + b"\n")
                        references.write(canonical_json(example) + b"\n")
                        examples.add(example)
                        input_tokens += len(example["input_ids"])
                        supervised_tokens += sum(example["assistant_masks"])
        finally:
            connection.close()
        (root / "record-ids.sqlite").unlink()
        if not records.count:
            raise HubError("CAMPAIGN_DATA", "Supply at least one source conversation.", str(paths["train_data"]))
        if _file_metadata(source) != source_metadata:
            raise HubError("CAMPAIGN_DATA", "Retained source changed during preparation.", str(source))
        receipt = prelude_receipt(tokenizer, binding, input_digest=records.identity(),
            examples_digest=examples.identity(), example_count=examples.count,
            input_tokens=input_tokens, supervised_tokens=supervised_tokens)
        reference = {"schema_version": 2, "kind": "native_preparation_reference",
            "examples_file": "preparation-examples.jsonl",
            "examples_pin": file_entry(root / "preparation-examples.jsonl"),
            "example_count": examples.count, "receipt": receipt}
        for name, raw in {"upstream-template.jinja": upstream,
                         "effective-template.jinja": tokenizer.chat_template.encode(),
                         "preparation.json": canonical_json(reference)}.items():
            _write(root / name, raw)
        yield PreparedData(root, reference, records.count, examples.count)
