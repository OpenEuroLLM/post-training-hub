"""Discover retained traces and read verified bounded content without worker paths."""
import json
import os

import pytest

from prelude_hub import store as storage
from prelude_hub.cli import main
from prelude_hub.discovery import INSPECT_FILE_BYTES
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest
from prelude_hub.service import Hub
from test_cli import invoke


@pytest.fixture
def artifact(tmp_path):
    hub = Hub(tmp_path)
    trace = {"traces": [{"attempt_id": "attempt-1", "input_ids": [1, 2], "output_ids": [258]}]}
    raw = json.dumps(trace).encode()
    identity = hub.store.put("evaluation", {"simulation": True},
                             {"generation.json": raw, "notes.txt": "Hei, hyvää päivää!\n".encode()})
    return hub, identity, raw, trace


def test_discovery_leads_to_verified_generation_trace(artifact, capsys):
    hub, identity, raw, trace = artifact
    _, summary = invoke(capsys, hub.workspace, "inspect", identity)
    assert summary["files"]["generation.json"] == {"sha256": bytes_digest(raw), "size": len(raw)}
    assert summary["next"] == f"hub inspect {identity} --file generation.json"
    code, result = invoke(capsys, hub.workspace, "inspect", "eval:" + identity[7:19], "--file", "generation.json")
    assert code == 0
    assert result == {"id": identity, "kind": "evaluation", "file": "generation.json",
                      "sha256": bytes_digest(raw), "size": len(raw), "format": "json", "content": trace}
    assert main(["--workspace", str(hub.workspace), "inspect", identity, "--file", "generation.json"]) == 0
    human = capsys.readouterr().out
    assert identity in human and bytes_digest(raw) in human and json.dumps(trace, indent=2) in human


def test_verified_text_is_readable_without_json_quotes(artifact, capsys):
    hub, identity, _, _ = artifact
    assert main(["--workspace", str(hub.workspace), "inspect", identity, "--file", "notes.txt"]) == 0
    text = capsys.readouterr().out
    assert "\n\nHei, hyvää päivää!\n" in text
    _, result = invoke(capsys, hub.workspace, "inspect", identity, "--file", "notes.txt")
    assert result["format"] == "text" and result["content"] == "Hei, hyvää päivää!\n"


@pytest.mark.parametrize("flags", [[], ["--schema", "experiment"], ["--full"]])
def test_file_view_requires_one_artifact_and_unambiguous_mode(artifact, capsys, flags):
    hub, identity, _, _ = artifact
    arguments = [identity, *flags] if flags else []
    code, error = invoke(capsys, hub.workspace, "inspect", *arguments, "--file", "generation.json")
    assert code == 2 and error["code"] == "USAGE"


@pytest.mark.parametrize("name", ["missing", "../notes.txt", "/etc/passwd", "manifest.json"])
def test_file_view_only_reads_manifest_members(artifact, capsys, name):
    hub, identity, _, _ = artifact
    code, error = invoke(capsys, hub.workspace, "inspect", identity, "--file", name)
    assert code == 2 and error["code"] == "UNLISTED_FILE"


@pytest.mark.parametrize("name,raw,expected", [
    ("binary.bin", b"\xff\xfe", "INSPECT_FILE_ENCODING"),
    ("binary.bin", b"tensor\0bytes", "INSPECT_FILE_ENCODING"),
    ("control.txt", b"\x1b[2J", "INSPECT_FILE_ENCODING"),
    ("control.txt", b"text\x7f", "INSPECT_FILE_ENCODING"),
    ("bad.json", b"broken {", "INSPECT_FILE_JSON"),
    ("bad.json", b'{"score": NaN}', "INSPECT_FILE_JSON"),
])
def test_nontext_or_invalid_json_is_actionable(tmp_path, capsys, name, raw, expected):
    hub = Hub(tmp_path)
    identity = hub.store.put("fixture", {}, {name: raw})
    code, error = invoke(capsys, tmp_path, "inspect", identity, "--file", name)
    assert code == 2 and error["code"] == expected and error["hint"]


def test_json_parser_depth_failure_is_actionable(artifact, capsys, monkeypatch):
    hub, identity, raw, _ = artifact
    original = json.loads
    def depth_limited(content, *args, **kwargs):
        if content == raw.decode():
            raise RecursionError("parser depth limit")
        return original(content, *args, **kwargs)
    monkeypatch.setattr(json, "loads", depth_limited)
    code, error = invoke(capsys, hub.workspace, "inspect", identity, "--file", "generation.json")
    assert code == 2 and error["code"] == "INSPECT_FILE_JSON"


def test_discovery_quotes_names_and_never_suggests_large_weights(tmp_path, capsys):
    hub = Hub(tmp_path)
    name = "a note.txt"
    identity = hub.store.put("fixture", {}, {name: b"text"})
    _, summary = invoke(capsys, tmp_path, "inspect", identity)
    assert summary["next"].endswith("--file 'a note.txt'")
    large = hub.store.put("fixture", {}, {"weights.bin": b"x" * (INSPECT_FILE_BYTES + 1)})
    _, summary = invoke(capsys, tmp_path, "inspect", large)
    assert summary["next"].endswith("--full")
    code, error = invoke(capsys, tmp_path, "inspect", large, "--file", "weights.bin")
    assert code == 2 and error["code"] == "FILE_TOO_LARGE"
    boundary = hub.store.put("fixture", {}, {"note.txt": b"x" * INSPECT_FILE_BYTES})
    _, data = invoke(capsys, tmp_path, "inspect", boundary, "--file", "note.txt")
    assert len(data["content"]) == INSPECT_FILE_BYTES


@pytest.mark.parametrize("damage", ["corrupt", "symlink", "missing"])
def test_file_view_rejects_damaged_retained_evidence(artifact, capsys, damage, tmp_path):
    hub, identity, _, _ = artifact
    path = hub.store.path(identity) / "generation.json"
    if damage == "corrupt":
        path.write_bytes(b"changed")
    elif damage == "symlink":
        other = tmp_path / "outside.json"
        other.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(other)
    else:
        path.unlink()
    code, error = invoke(capsys, tmp_path, "inspect", identity, "--file", "generation.json")
    assert code == 2 and error["code"] in {"CORRUPT_ARTIFACT", "UNSAFE_PATH", "INCOMPLETE_ARTIFACT"}


@pytest.mark.parametrize("limit", [0, -1, True, "10"])
def test_store_bounded_read_validates_limit_before_io(artifact, limit):
    hub, identity, _, _ = artifact
    with pytest.raises(HubError, match="FILE_READ_LIMIT"):
        hub.store.read_file(identity, "generation.json", max_bytes=limit)


@pytest.mark.parametrize("damage", ["growth", "corrupt", "parent_link"])
def test_bounded_read_rechecks_after_manifest_verification(artifact, monkeypatch, tmp_path, damage):
    hub, identity, raw, _ = artifact
    path = hub.store.path(identity) / "generation.json"
    original = hub.store.get
    def changed(*args, **kwargs):
        manifest = original(*args, **kwargs)
        if damage == "growth":
            path.write_bytes(b"x" * (len(raw) + 1))
        elif damage == "corrupt":
            path.write_bytes(b"x" * len(raw))
        else:
            moved = tmp_path / "replaced"
            path.parent.rename(moved)
            path.parent.symlink_to(moved, target_is_directory=True)
        return manifest
    monkeypatch.setattr(hub.store, "get", changed)
    expected = {"growth": "FILE_TOO_LARGE", "corrupt": "CORRUPT_ARTIFACT", "parent_link": "INVALID_FILE"}
    with pytest.raises(HubError, match=expected[damage]):
        hub.store.read_file(identity, "generation.json", max_bytes=len(raw))


def test_growth_after_stat_still_has_a_bounded_buffer(artifact, monkeypatch):
    hub, identity, raw, _ = artifact
    path = hub.store.path(identity) / "generation.json"
    original = os.fdopen
    def grow(descriptor, *args, **kwargs):
        if os.readlink(f"/proc/self/fd/{descriptor}") == str(path):
            path.write_bytes(b"x" * (len(raw) * 100))
        return original(descriptor, *args, **kwargs)
    monkeypatch.setattr(storage.os, "fdopen", grow)
    with pytest.raises(HubError, match="FILE_TOO_LARGE"):
        hub.store.read_file(identity, "generation.json", max_bytes=len(raw))
