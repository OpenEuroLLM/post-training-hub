"""Stream the native SFT handoff without an in-memory dataset or row quota."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .consumer import bind_prelude, export_prelude_example, iter_prelude_examples, prelude_receipt
from .config import fields
from .data import iter_canonicalize
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .pinned_files import file_entry
from .sft_bindings import needs_source_materialization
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


def validate_source_policy(value):
    """Validate authored source semantics independently of site/path bindings."""
    required = {"schema_version", "kind", "adapter", "mapping"}
    fields(value, required | {"identity_fields"}, required, "source")
    if (type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["kind"] != "conversation_source"):
        raise HubError("SFT_SOURCE", "Use schema_version: 1 and kind: conversation_source.", "source")
    mapping = value["mapping"]
    if not isinstance(mapping, dict) or mapping.get("omit"):
        raise HubError("SFT_SOURCE", "Explicitly retain or rename source fields; omission is unsupported for native source provenance.", "source.mapping")
    policy = {**value, "identity_fields": value.get("identity_fields", [])}
    # Reuse the canonicalizer's policy validation without inventing a second schema.
    list(iter_canonicalize([], value["adapter"], mapping=mapping,
                           identity_fields=policy["identity_fields"]))
    return json.loads(canonical_json(policy))


def validate_source_ingestion(value, declared, source_pin, manifest_pin):
    """Join native decoded rows to every explicitly ordered input occurrence."""
    required = {"schema_version", "kind", "input_manifest", "source", "source_rows",
                "members", "source_files", "claim"}
    if (not isinstance(value, dict) or set(value) != required
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["kind"] != "native_source_materialization"
            or value["input_manifest"] != {"file": "source-input-manifest.json", "pin": manifest_pin}
            or value["source"] != {"file": "source.jsonl", "pin": source_pin}
            or type(value["source_rows"]) is not int or value["source_rows"] < 1
            or not isinstance(value["members"], list)
            or not isinstance(declared, dict) or set(declared) != {"schema_version", "kind", "members"}
            or type(declared["schema_version"]) is not int or declared["schema_version"] != 1
            or declared["kind"] != "native_sft_source_members"
            or not isinstance(declared["members"], list) or not declared["members"]
            or len(declared["members"]) != len(value["members"])):
        raise HubError("SFT_SOURCE_INPUT", "Native source ingestion must bind the current input manifest and retained source bytes.")
    next_row = 1
    for ordinal, (member, observed) in enumerate(zip(declared["members"], value["members"], strict=True), 1):
        if (not isinstance(member, dict) or set(member) != {"path", "format", "pin"}
                or member["format"] not in ("jsonl", "parquet")
                or not isinstance(observed, dict)
                or set(observed) != {"path", "format", "pin", "ordinal", "row_count", "source_rows"}
                or {key: observed[key] for key in member} != member
                or type(observed["ordinal"]) is not int or observed["ordinal"] != ordinal
                or type(observed["row_count"]) is not int or observed["row_count"] < 0
                or not isinstance(observed["source_rows"], dict)
                or set(observed["source_rows"]) != {"start", "stop"}
                or any(type(number) is not int for number in observed["source_rows"].values())
                or observed["source_rows"] != {"start": next_row, "stop": next_row + observed["row_count"]}):
            raise HubError("SFT_SOURCE_INPUT", "Source member order, repetitions, pins or original-row intervals changed.")
        next_row += observed["row_count"]
    if next_row != value["source_rows"] + 1:
        raise HubError("SFT_SOURCE_INPUT", "Source member intervals must cover every original occurrence exactly once.")


def _materialized_source(root, source, materializer):
    if materializer is None:
        raise HubError("SFT_SOURCE_INPUT", "Parquet and *.sources.json inputs require the pinned native source materializer.")
    output = root / "materialized-source"
    materializer(source, output)
    names = ("source.jsonl", "source-input-manifest.json", "source-ingestion.json")
    pins = {name: file_entry(output / name) for name in names}
    declared = json.loads(_read_regular(output / "source-input-manifest.json"), object_pairs_hook=_pairs)
    ingestion = json.loads(_read_regular(output / "source-ingestion.json"), object_pairs_hook=_pairs)
    validate_source_ingestion(ingestion, declared, pins["source.jsonl"], pins["source-input-manifest.json"])
    if source.name.endswith(".sources.json"):
        if file_entry(source) != pins["source-input-manifest.json"]:
            raise HubError("SFT_SOURCE_INPUT", "Retained source manifest differs from the currently bound manifest bytes.")
    elif declared["members"] != [{"path": source.name, "format": "parquet", "pin": file_entry(source)}]:
        raise HubError("SFT_SOURCE_INPUT", "Native single-Parquet input differs from its original content pin.")
    for name in names:
        (output / name).rename(root / name)
    output.rmdir()
    source_pin = pins["source.jsonl"]
    return ({"size": source_pin["bytes"], "sha256": source_pin["sha256"]},
            digest({"source": source_pin, "input_manifest": pins["source-input-manifest.json"]}), ingestion)


def _conditioned_records(rows, current, root, source, source_metadata, config, policy, freezer):
    conditioning = config.get("thinking_conditioning", {})
    if conditioning.get("enable", False) is not True:
        for record in rows:
            yield record, None
        return
    if freezer is None:
        raise HubError("SFT_CONDITIONING", "Enabled thinking conditioning requires the pinned native producer freezer.")
    adapter = policy["adapter"] if policy is not None else "openai"
    if adapter not in {"openai", "dolci"}:
        raise HubError("SFT_CONDITIONING", "Freeze the original native source transform explicitly; this handoff supports openai and dolci source rows.")
    canonical = root / "canonical-records.pending.jsonl"
    identities = root / "conditioning-identities.jsonl"
    with canonical.open("xb") as records, identities.open("xb") as names:
        for record in rows:
            # Tool argument/schema insertion order is rendering data, even though
            # our identity digests deliberately canonicalize object keys.
            records.write(json.dumps(record, ensure_ascii=False, allow_nan=False,
                separators=(",", ":")).encode() + b"\n")
            names.write(canonical_json({"source_row": record["source_locator"]["row"],
                "record_id": record["record_id"], "raw_row_digest": current["digest"]}) + b"\n")
    output = root / "frozen-conditioning"
    seed = config.get("data", {}).get("seed", 42)
    probability = conditioning.get("default_mode_omission_probability", 0.5)
    transform = "dolci_tool_use" if adapter == "dolci" else None
    freezer(source, identities, output, seed=seed, omission_probability=probability, transform=transform)
    manifest = json.loads(_read_regular(output / "conditioning-reference.json"), object_pairs_hook=_pairs)
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1 or manifest.get("kind") != "native_frozen_thinking_conditioning"
            or manifest.get("policy_boundary") != "original-transformed-nonempty-occurrences-before-prefix-expansion@1"
            or manifest.get("source") != {"sha256": source_metadata["sha256"], "bytes": source_metadata["size"]}
            or manifest.get("identities") != file_entry(identities)
            or manifest.get("seed") != seed or manifest.get("omission_probability") != probability
            or manifest.get("transform") != transform
            or manifest.get("decisions") != {"file": "conditioning-decisions.jsonl",
                "pin": file_entry(output / "conditioning-decisions.jsonl")}):
        raise HubError("SFT_CONDITIONING", "The native frozen choices do not bind the original source, identities and authored policy.")
    for name in ("conditioning-reference.json", "conditioning-decisions.jsonl"):
        (output / name).rename(root / name)
    output.rmdir()
    count = 0
    for count, (record, decision) in enumerate(zip(_rows(canonical, source),
            _rows(root / "conditioning-decisions.jsonl", source), strict=True), 1):
        if (decision.get("source_row") != count or record["source_locator"]["row"] != count
                or decision.get("record_id") != record["record_id"]
                or decision.get("retained_for_conditioning") is not True
                or decision.get("thinking_instruction") not in (None, "think", "no_think")):
            raise HubError("SFT_CONDITIONING", "Original native occurrence identity/eligibility differs; resolve the source transform before expanding prefixes.")
        current["digest"] = decision["raw_row_digest"]
        yield record, {"thinking_instruction": decision["thinking_instruction"]}
    if count != manifest["source_rows"] or count != manifest["conditioning_rows"]:
        raise HubError("SFT_CONDITIONING", "Native choices do not cover every original occurrence.")
    canonical.unlink()


@contextmanager
def prepare_data(paths, config, template_hash, *, source_policy=None, conditioning_freezer=None,
                 source_materializer=None):
    """Retain exact source/export/reference bytes; keep only one conversation in RAM."""
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise HubError("SFT_PREPARATION_DEPENDENCY", f"Local SFT preparation needs the installed Hub/tokenizer environment ({exc.name} is missing).",
                       "prepare", "Run this advanced command in the compatible installed Hub environment, or use sft run to prepare inside the configured container. native_python selects later native subprocesses, not this canonicalizer.") from exc

    policy = validate_source_policy(source_policy) if source_policy is not None else None
    with TemporaryDirectory(prefix=".sft-data-", dir=paths["output_root"]) as temporary:
        root = Path(temporary)
        source = root / "source.jsonl"
        ingestion = None
        if needs_source_materialization(paths["train_data"]):
            source_metadata, source_identity, ingestion = _materialized_source(root, paths["train_data"], source_materializer)
        else:
            source_metadata = _file_metadata(paths["train_data"], source)
            source_identity = source_metadata["sha256"]
        upstream = _read_regular(paths["chat_template"])
        if bytes_digest(upstream) != "sha256:" + template_hash:
            raise HubError("CAMPAIGN_CONFIG", "The retained upstream template differs from its declared SHA256.", "chat_template")
        tokenizer = AutoTokenizer.from_pretrained(str(paths["tokenizer_path"]), local_files_only=True, trust_remote_code=False)
        binding = bind_prelude(tokenizer, upstream.decode("utf-8"),
            thinking_conditioning=config.get("thinking_conditioning", {}).get("enable", False))
        records, examples = ArrayDigest(), ArrayDigest()
        input_tokens = supervised_tokens = 0
        connection = sqlite3.connect(root / "record-ids.sqlite")
        try:
            ids = RecordIds(connection)
            current = {}

            def source_rows():
                for row in _rows(source, paths["train_data"]):
                    current["digest"] = digest(row)
                    yield row

            rows = iter_canonicalize(source_rows(),
                source_id=source_identity, file=str(paths["train_data"]), seen_ids=ids,
                **({"adapter": policy["adapter"], "mapping": policy["mapping"],
                    "identity_fields": policy["identity_fields"]} if policy is not None else {}))
            provenance_context = (root / "source-records.jsonl").open("xb") if policy is not None else nullcontext()
            with (root / "prepared.jsonl").open("xb") as exported, (root / "preparation-examples.jsonl").open("xb") as references, provenance_context as provenance:
                for record, rendering in _conditioned_records(rows, current, root, source, source_metadata,
                        config, policy, conditioning_freezer):
                    records.add(record)
                    start = examples.count
                    for example in iter_prelude_examples((record,), tokenizer, binding,
                            max_tokens=config["sft"].get("max_seq_length"), chat_template_kwargs=rendering):
                        row = export_prelude_example(record, example, tokenizer)
                        exported.write(canonical_json(row) + b"\n")
                        references.write(canonical_json(example) + b"\n")
                        examples.add(example)
                        input_tokens += len(example["input_ids"])
                        supervised_tokens += sum(example["assistant_masks"])
                    if policy is not None:
                        facts = {key: value for key, value in record.items()
                                 if key not in {"messages", "tools", "mapping"}}
                        facts.update(source_row_digest=current["digest"],
                                     example_range={"start": start, "stop": examples.count})
                        provenance.write(canonical_json(facts) + b"\n")
        finally:
            connection.close()
        (root / "record-ids.sqlite").unlink()
        if not records.count:
            raise HubError("CAMPAIGN_DATA", "Supply at least one source conversation.", str(paths["train_data"]))
        if ingestion is not None and records.count != ingestion["source_rows"]:
            raise HubError("SFT_SOURCE_INPUT", "Canonical records must retain every materialized original source occurrence.")
        if _file_metadata(source) != source_metadata:
            raise HubError("CAMPAIGN_DATA", "Retained source changed during preparation.", str(source))
        receipt = prelude_receipt(tokenizer, binding, input_digest=records.identity(),
            examples_digest=examples.identity(), example_count=examples.count,
            input_tokens=input_tokens, supervised_tokens=supervised_tokens)
        if (root / "conditioning-reference.json").is_file():
            receipt["conditioning"] = {"file": "conditioning-reference.json",
                "pin": file_entry(root / "conditioning-reference.json")}
        if ingestion is not None:
            receipt["source_ingestion"] = {"file": "source-ingestion.json",
                "pin": file_entry(root / "source-ingestion.json")}
        reference = {"schema_version": 2, "kind": "native_preparation_reference",
            "examples_file": "preparation-examples.jsonl",
            "examples_pin": file_entry(root / "preparation-examples.jsonl"),
            "example_count": examples.count, "receipt": receipt}
        if policy is not None:
            _write(root / "source-policy.json", canonical_json(policy))
            provenance = {
                "schema_version": 1, "kind": "native_source_provenance",
                "policy_file": "source-policy.json",
                "policy_pin": file_entry(root / "source-policy.json"),
                "records_file": "source-records.jsonl",
                "records_pin": file_entry(root / "source-records.jsonl"),
                "record_count": records.count,
                "raw_source_pin": {"bytes": source_metadata["size"], "sha256": source_metadata["sha256"]},
                "admission": "not_assessed",
            }
            _write(root / "source-provenance.json", canonical_json(provenance))
        for name, raw in {"upstream-template.jinja": upstream,
                         "effective-template.jinja": tokenizer.chat_template.encode(),
                         "preparation.json": canonical_json(reference)}.items():
            _write(root / name, raw)
        yield PreparedData(root, reference, records.count, examples.count)
