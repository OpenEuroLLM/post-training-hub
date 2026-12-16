"""Repeated invalid reads must not exhaust a long-running controller's descriptors."""
import os
from pathlib import Path

import pytest

from prelude_hub.errors import HubError
from prelude_hub.store import _read_regular


def test_directory_rejection_does_not_leak_open_descriptors(tmp_path):
    before = len(list(Path("/proc/self/fd").iterdir()))
    for _ in range(50):
        with pytest.raises(HubError, match="regular file"):
            _read_regular(tmp_path)
    assert len(list(Path("/proc/self/fd").iterdir())) == before


def test_reader_closes_descriptor_when_stream_creation_fails(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_bytes(b"evidence")
    observed = []

    def fail(descriptor, *args, **kwargs):
        observed.append(descriptor)
        raise OSError("stream unavailable")

    monkeypatch.setattr(os, "fdopen", fail)
    with pytest.raises(OSError, match="stream unavailable"):
        _read_regular(path)
    with pytest.raises(OSError):
        os.fstat(observed[0])
