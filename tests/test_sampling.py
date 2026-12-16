import io
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prelude_hub.errors import HubError
from prelude_hub.sampling import (
    RangeFile,
    _SafeRedirect,
    _opener,
    existing_hf_token,
    pinned_url,
    sample_file,
    sample_parquet_pages,
    sample_jsonl_window,
)

REVISION = "a" * 40


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status = status
        self.headers = headers

    def geturl(self):
        return "https://example.test/file"


class Remote:
    def __init__(self, data):
        self.data = data
        self.calls = []
        self.status = 206
        self.range = None
        self.length = None
        self.truncate = False
        self.head_size = str(len(data))

    def __call__(self, request, timeout):
        self.calls.append(request)
        if request.method == "HEAD":
            return Response(b"", 200, {"Content-Length": self.head_size})
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        content = self.data[start : end + 1]
        headers = {
            "Content-Length": self.length or str(len(content)),
            "Content-Range": self.range or f"bytes {start}-{end}/{len(self.data)}",
        }
        return Response(content[:-1] if self.truncate else content, self.status, headers)


def test_range_budget_seek_cache_and_readinto():
    remote = Remote(b"abcdefghij")
    with RangeFile("https://example.test/file", 8, token="test", opener=remote) as stream:
        assert stream.readable() and stream.seekable()
        assert remote.calls[0].get_header("Authorization") == "Bearer test"
        assert stream.read(2) == b"ab"
        assert stream.tell() == 2
        assert stream.seek(-2, 1) == 0
        assert stream.read(2) == b"ab" and stream.transferred == 2
        assert stream.seek(-2, 2) == 8
        buf = bytearray(2)
        assert stream.readinto(buf) == 2 and buf == b"ij"
        assert stream.read() == b""
        stream.seek(0)
        with pytest.raises(HubError, match="sample.limit"):
            stream.read()
        assert len(remote.calls) == 3  # HEAD and two actual ranges; refused budget makes no request
        with pytest.raises(ValueError):
            stream.seek(0, 9)
        with pytest.raises(ValueError):
            stream.seek(-1)
        stream.seek(20)
        assert stream.read(2) == b""


@pytest.mark.parametrize("value", [0, -1, True, "5"])
def test_invalid_budget(value):
    with pytest.raises(HubError, match="sample.limit"):
        RangeFile("https://example.test/file", value)


@pytest.mark.parametrize(
    "attribute,value",
    [("status", 200), ("range", "bytes 1-2/3"), ("length", "99"), ("truncate", True)],
)
def test_range_server_misbehavior(attribute, value):
    remote = Remote(b"abc")
    setattr(remote, attribute, value)
    with RangeFile("https://example.test/file", 3, opener=remote) as stream:
        with pytest.raises(HubError, match="sample.range"):
            stream.read(3)


def test_unknown_size_and_http_errors():
    remote = Remote(b"abc")
    remote.head_size = None
    with pytest.raises(HubError, match="sample.range"):
        RangeFile("https://example.test/file", 3, opener=remote)
    for exception, code in [
        (urllib.error.HTTPError("private", 401, "oops", {}, None), "sample.http"),
        (urllib.error.URLError("private"), "sample.network"),
        (TimeoutError("private"), "sample.network"),
    ]:

        def fail(*args, **kwargs):
            raise exception

        with pytest.raises(HubError, match=code) as caught:
            RangeFile("https://example.test/file", 3, opener=fail)
        assert "private" not in str(caught.value)


def test_safe_redirect_strips_cross_host_auth():
    handler = _SafeRedirect()
    request = urllib.request.Request(
        "https://huggingface.co/file",
        headers={"Authorization": "Bearer secret", "Range": "bytes=0-1"},
    )
    result = handler.redirect_request(
        request, None, 302, "found", {}, "https://cdn.example.test/file"
    )
    assert result.get_header("Authorization") is None and result.get_header("Range") == "bytes=0-1"
    result = handler.redirect_request(
        request, None, 302, "found", {}, "https://huggingface.co/other"
    )
    assert result.get_header("Authorization") == "Bearer secret"


def test_default_opener_delegation(monkeypatch):
    remote = Remote(b"abc")

    class Opener:
        open = staticmethod(remote)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    with _opener(urllib.request.Request("https://example.test/file", method="HEAD")) as response:
        assert response.status == 200


@pytest.mark.parametrize(
    "repo,revision,file,code",
    [
        ("bad", REVISION, "file", "sample.pin"),
        ("a/b", "main", "file", "sample.pin"),
        ("a/b", REVISION, "../file", "sample.path"),
        ("a/b", REVISION, "/file", "sample.path"),
        ("a/b", REVISION, "a\\b", "sample.path"),
        ("a/b", REVISION, "", "sample.path"),
    ],
)
def test_pin_validation(repo, revision, file, code):
    with pytest.raises(HubError, match=code):
        pinned_url(repo, revision, file)


def test_jsonl_sample_hash_and_locators():
    data = b'\n{"a":1}\n{"a":2}\n{"a":3}'
    sample = sample_file("a/b", REVISION, "data/file.jsonl", max_rows=2, opener=Remote(data))
    assert sample["rows"] == [{"a": 1}, {"a": 2}]
    assert sample["provenance"]["row_locators"] == [{"line": 2}, {"line": 3}]
    assert sample["provenance"]["transferred_bytes"] == len(data)
    sample = sample_file("a/b", REVISION, "file.jsonl", max_rows=9, opener=Remote(data))
    assert len(sample["rows"]) == 3
    selected = sample_file(
        "a/b", REVISION, "file.jsonl", max_rows=1, where=("a", 2), opener=Remote(data)
    )
    assert selected["rows"] == [{"a": 2}] and selected["provenance"]["row_locators"] == [
        {"line": 3}
    ]


@pytest.mark.parametrize(
    "data,kwargs,code",
    [
        (b"bad\n", {}, "sample.parse"),
        (b"[]\n", {}, "sample.rows"),
        (b"", {}, "sample.rows"),
        (b"{}\n", {"max_rows": 0}, "sample.limit"),
        (b"{}\n", {"max_decoded_bytes": 0}, "sample.limit"),
        (b'{"long":"abcdef"}\n', {"max_bytes": 10}, "sample.limit"),
        (b'{"long":"abcdef"}\n', {"max_decoded_bytes": 5}, "sample.limit"),
    ],
)
def test_jsonl_failures(data, kwargs, code):
    with pytest.raises(HubError, match=code):
        sample_file("a/b", REVISION, "file.jsonl", opener=Remote(data), **kwargs)


def parquet_bytes(rows):
    stream = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), stream, row_group_size=2)
    return stream.getvalue()


def test_parquet_subset_and_original_row_locator():
    data = parquet_bytes([{"text": f"row-{i}"} for i in range(5)])
    sample = sample_file(
        "a/b", REVISION, "file.parquet", max_rows=1, row_group=1, opener=Remote(data)
    )
    assert sample["rows"] == [{"text": "row-2"}]
    assert sample["provenance"]["row_locators"] == [{"row_group": 1, "row": 2}]
    assert "text: string" in sample["provenance"]["source_schema"]
    last = sample_file(
        "a/b", REVISION, "file.parquet", max_rows=1, row_group="smallest", opener=Remote(data)
    )
    assert last["rows"] == [{"text": "row-4"}]
    selected = sample_file(
        "a/b", REVISION, "file.parquet", where=("text", "row-1"), opener=Remote(data)
    )
    assert selected["provenance"]["row_locators"] == [{"row_group": 0, "row": 1}]
    with pytest.raises(HubError, match="sample.filter"):
        sample_file("a/b", REVISION, "file.parquet", where=("absent", "x"), opener=Remote(data))


def test_retained_encoding_budget():
    with pytest.raises(HubError, match="Retained rows exceed"):
        sample_file(
            "a/b", REVISION, "file.jsonl", max_rows=1, max_decoded_bytes=3, opener=Remote(b"{}\n")
        )


def test_parquet_limits_and_unsupported():
    data = parquet_bytes([{"text": "x" * 1000}])
    for kwargs, code in [
        ({"row_group": 2}, "sample.row_group"),
        ({"max_decoded_bytes": 5}, "sample.limit"),
        ({"max_bytes": 8}, "sample.limit"),
    ]:
        with pytest.raises(HubError, match=code):
            sample_file("a/b", REVISION, "file.parquet", opener=Remote(data), **kwargs)
    with pytest.raises(HubError, match="sample.format"):
        sample_file("a/b", REVISION, "file.csv", opener=Remote(b"a\n1"))


def test_zstd_prefix_and_token_discovery(monkeypatch):
    import zstandard
    from prelude_hub import sampling

    raw = b'\n{"a":1}\n{"a":2}\n'
    data = zstandard.ZstdCompressor().compress(raw)
    assert (
        len(sample_file("a/b", REVISION, "file.jsonl.zst", max_rows=1, opener=Remote(data))["rows"])
        == 1
    )
    monkeypatch.setenv("HF_TOKEN", "already-configured")
    assert existing_hf_token() == "already-configured"
    monkeypatch.delenv("HF_TOKEN")
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "cached")
    assert sampling.existing_hf_token() == "cached"


def test_page_reader_uses_shared_bounded_ranges_and_original_row_number():
    data = parquet_bytes(
        [
            {"text": "first", "source": "a"},
            {"text": "second", "source": "b"},
            {"text": "third", "source": "b"},
        ]
    )
    remote = Remote(data)
    sample = sample_parquet_pages("a/b", REVISION, "file.parquet", max_rows=1, opener=remote)
    assert sample["rows"] == [{"text": "first", "source": "a"}]
    assert sample["provenance"]["row_locators"] == [{"row": 0}]
    assert sample["provenance"]["reader"] == "duckdb-pages-no-prefetch@1"
    sample = sample_parquet_pages(
        "a/b", REVISION, "file.parquet", max_rows=1, where=("source", "b"), opener=Remote(data)
    )
    assert sample["rows"] == [{"text": "second", "source": "b"}]
    assert sample["provenance"]["row_locators"] == [{"row": 1}]
    with pytest.raises(HubError, match="sample.rows"):
        sample_parquet_pages(
            "a/b", REVISION, "file.parquet", where=("source", "absent"), opener=Remote(data)
        )
    with pytest.raises(HubError, match="sample.limit"):
        sample_parquet_pages("a/b", REVISION, "file.parquet", max_bytes=8, opener=Remote(data))
    with pytest.raises(HubError, match="sample.pages"):
        sample_parquet_pages(
            "a/b", REVISION, "file.parquet", where=("absent_column", "b"), opener=Remote(data)
        )


@pytest.mark.parametrize(
    "kwargs,code",
    [
        ({"max_rows": True}, "sample.limit"),
        ({"max_decoded_bytes": 0}, "sample.limit"),
        ({"where": (1, "x")}, "sample.filter"),
    ],
)
def test_page_reader_invalid_arguments(kwargs, code):
    with pytest.raises(HubError, match=code):
        sample_parquet_pages(
            "a/b", REVISION, "file.parquet", opener=Remote(parquet_bytes([{"a": "x"}])), **kwargs
        )
    with pytest.raises(HubError, match="sample.format"):
        sample_parquet_pages("a/b", REVISION, "file.jsonl")


def test_page_reader_retained_size_fault(monkeypatch):
    import prelude_hub.sampling as module

    monkeypatch.setattr(module, "canonical_json", lambda value: b"x" * (2 * 1024 * 1024))
    with pytest.raises(HubError, match="Retained rows exceed"):
        sample_parquet_pages(
            "a/b",
            REVISION,
            "file.parquet",
            max_decoded_bytes=1024 * 1024,
            opener=Remote(parquet_bytes([{"a": "x"}])),
        )


def test_jsonl_window_complete_byte_locators_and_strata():
    data = b'{"language":"en"}\n\n{"language":"fi"}\n{"language":"sv"}'
    sample = sample_jsonl_window(
        "a/b", REVISION, "file.jsonl", offset=2, max_rows=1, languages=["fi"], opener=Remote(data)
    )
    assert sample["rows"] == [{"language": "fi"}]
    assert sample["provenance"]["row_locators"] == [{"byte_offset": 19}]
    assert (
        len(
            sample_jsonl_window("a/b", REVISION, "file.jsonl", offset=0, opener=Remote(data))[
                "rows"
            ]
        )
        == 3
    )
    assert sample_jsonl_window("a/b", REVISION, "file.jsonl", opener=Remote(data))["rows"] == [
        {"language": "sv"}
    ]
    with pytest.raises(HubError, match="sample.rows"):
        sample_jsonl_window(
            "a/b", REVISION, "file.jsonl", offset=0, languages=["de"], opener=Remote(data)
        )
    with pytest.raises(HubError, match="sample.rows"):
        sample_jsonl_window(
            "a/b", REVISION, "file.jsonl", offset=0, max_bytes=5, opener=Remote(data)
        )


@pytest.mark.parametrize(
    "data,kwargs,code",
    [
        (b"[]\n", {"offset": 0}, "sample.rows"),
        (b"bad\n", {"offset": 0}, "sample.parse"),
        (b"{}\n", {"max_rows": 0}, "sample.limit"),
        (b"{}\n", {"offset": -1}, "sample.offset"),
    ],
)
def test_jsonl_window_failures(data, kwargs, code):
    with pytest.raises(HubError, match=code):
        sample_jsonl_window("a/b", REVISION, "file.jsonl", opener=Remote(data), **kwargs)
    with pytest.raises(HubError, match="sample.format"):
        sample_jsonl_window("a/b", REVISION, "file.parquet")


def test_duplicate_json_keys_are_rejected_before_sample_materialization():
    data = b'{"messages":[],"messages":["secret"]}\n'
    with pytest.raises(HubError, match="sample.parse"):
        sample_file("a/b", REVISION, "file.jsonl", opener=Remote(data))
    with pytest.raises(HubError, match="sample.parse"):
        sample_jsonl_window("a/b", REVISION, "file.jsonl", offset=0, opener=Remote(data))
