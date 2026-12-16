"""Revision-pinned, byte-bounded HF subset acquisition without full-file fallback.

Only named immutable files are opened. HTTP range responses are checked before
reading bodies. Parquet readers receive a seekable budgeted object, so their
footer/column requests cannot silently fetch a complete corpus or large shard.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
from datetime import datetime, timezone
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

from .errors import HubError
from .data import _json
from .identity import canonical_json, digest


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if urllib.parse.urlsplit(req.full_url).netloc != urllib.parse.urlsplit(newurl).netloc:
            redirected.remove_header("Authorization")
        return redirected


def _opener(request, timeout=30):
    return urllib.request.build_opener(_SafeRedirect()).open(request, timeout=timeout)


class RangeFile(io.RawIOBase):
    """Seekable HTTP ranges with a cumulative transfer budget and exact lengths."""

    def __init__(
        self, url: str, max_bytes: int, *, token: str | None = None, opener: Callable = _opener
    ):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise HubError("sample.limit", "max_bytes must be a positive integer.")
        self.url, self.max_bytes, self.transferred = url, max_bytes, 0
        self._request_url = url
        self.position, self.requests = 0, []
        self._open, self._cache = opener, {}
        self._headers = {"Accept-Encoding": "identity", "User-Agent": "prelude-hub-reference/0.1"}
        if token:
            self._headers["Authorization"] = "Bearer " + token
        with self._request("HEAD") as response:
            length = response.headers.get("Content-Length")
            if not length or not length.isdigit():
                raise HubError(
                    "sample.range", "Remote file size is unknown; refusing an unbounded read."
                )
            self.size = int(length)
            # Resolve once. Repeating the HF redirect/signing request for every
            # Parquet page needlessly hits metadata rate limits. The signed URL
            # remains private in memory and is never written to provenance.
            resolved = response.geturl()
            if urllib.parse.urlsplit(url).netloc != urllib.parse.urlsplit(resolved).netloc:
                self._headers.pop("Authorization", None)
            self._request_url = resolved

    def _request(self, method: str, extra: dict | None = None):
        request = urllib.request.Request(
            self._request_url, method=method, headers=self._headers | (extra or {})
        )
        try:
            return self._open(request, timeout=30)
        except urllib.error.HTTPError as exc:
            raise HubError(
                "sample.http",
                f"HTTP {exc.code} while reading the pinned file.",
                hint="Check the revision, file path and existing dataset access; no fallback download was attempted.",
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise HubError(
                "sample.network",
                "The pinned source could not be reached.",
                hint="Retry the same pinned source when connectivity returns.",
            ) from None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek origin")
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if position < 0:
            raise ValueError("Negative seek position")
        self.position = position
        return position

    def read(self, size=-1):
        size = (
            self.size - self.position
            if size is None or size < 0
            else min(size, self.size - self.position)
        )
        if size <= 0:
            return b""
        key = (self.position, size)
        if key in self._cache:
            self.position += size
            return self._cache[key]
        if self.transferred + size > self.max_bytes:
            raise HubError(
                "sample.limit",
                "A requested range exceeds the cumulative sample byte budget.",
                hint="Use a smaller row group or an explicitly reviewed larger subset budget; full-file fallback is disabled.",
            )
        start, end = self.position, self.position + size - 1
        with self._request("GET", {"Range": f"bytes={start}-{end}"}) as response:
            expected = f"bytes {start}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise HubError(
                    "sample.range",
                    "Server ignored or changed the requested byte range; body not read.",
                )
            if response.headers.get("Content-Length") != str(size):
                raise HubError(
                    "sample.range",
                    "Range Content-Length does not match the request; body not read.",
                )
            data = response.read(size)
        self.transferred += len(data)
        if len(data) != size:
            raise HubError("sample.range", "Range response was truncated; sample not accepted.")
        self.position += size
        self.requests.append(
            {"start": start, "end": end, "sha256": hashlib.sha256(data).hexdigest()}
        )
        self._cache[key] = data
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def pinned_url(repo: str, revision: str, file: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch(
        r"[0-9a-f]{40}", revision
    ):
        raise HubError(
            "sample.pin", "Supply a dataset repository and full immutable 40-character revision."
        )
    if not file or any(part in {"", ".", ".."} for part in file.split("/")) or "\\" in file:
        raise HubError("sample.path", "Source file must be a safe relative path.")
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(file, safe='/')}"


def sample_file(
    repo: str,
    revision: str,
    file: str,
    *,
    max_rows: int = 5,
    max_bytes: int = 32 * 1024 * 1024,
    max_decoded_bytes: int = 64 * 1024 * 1024,
    row_group: int | str = 0,
    where: tuple[str, str] | None = None,
    token: str | None = None,
    opener: Callable = _opener,
) -> dict:
    """Retain only a few rows from a pinned JSONL or Parquet file.

    Returned provenance records bytes actually transferred, original row
    locators and hashes of every requested range. It claims subset verification,
    never a digest of unseen source bytes or whole-dataset validation.
    """
    if (
        type(max_rows) is not int
        or max_rows <= 0
        or type(max_decoded_bytes) is not int
        or max_decoded_bytes <= 0
    ):
        raise HubError("sample.limit", "Row and decoded-byte limits must be positive integers.")
    url = pinned_url(repo, revision, file)
    with RangeFile(url, max_bytes, token=token, opener=opener) as remote:
        if file.endswith(".parquet"):
            import pyarrow as pa
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(remote, pre_buffer=False)
            if row_group == "smallest" and parquet.num_row_groups:
                row_group = min(
                    range(parquet.num_row_groups),
                    key=lambda i: parquet.metadata.row_group(i).total_byte_size,
                )
            if type(row_group) is not int or not 0 <= row_group < parquet.num_row_groups:
                raise HubError(
                    "sample.row_group", "The requested Parquet row group does not exist."
                )
            metadata = parquet.metadata.row_group(row_group)
            if metadata.total_byte_size > max_decoded_bytes:
                raise HubError(
                    "sample.limit",
                    "Parquet row group exceeds the decoded-byte budget before reading.",
                )
            table = parquet.read_row_group(row_group, use_threads=False)
            if where:
                if len(where) != 2 or where[0] not in table.column_names:
                    raise HubError(
                        "sample.filter",
                        "Sample filter must name an existing column and exact value.",
                    )
                indices = [
                    i for i, value in enumerate(table[where[0]].to_pylist()) if value == where[1]
                ][:max_rows]
            else:
                indices = list(range(min(max_rows, table.num_rows)))
            rows = table.take(pa.array(indices, type=pa.int64())).to_pylist()
            start = sum(parquet.metadata.row_group(i).num_rows for i in range(row_group))
            locators = [{"row_group": row_group, "row": start + i} for i in indices]
            source_schema = str(parquet.schema_arrow)
        elif file.endswith((".jsonl", ".jsonl.zst")):
            stream = remote
            if file.endswith(".zst"):
                import zstandard

                stream = zstandard.ZstdDecompressor().stream_reader(
                    remote, read_size=min(65536, max_bytes)
                )
            rows, locators, pending, decoded = [], [], b"", 0
            line_number = 0
            while len(rows) < max_rows:
                if remote.transferred >= max_bytes and remote.tell() < remote.size:
                    raise HubError(
                        "sample.limit",
                        "JSONL byte budget exhausted before the requested rows were complete.",
                    )
                block = stream.read(min(1024 * 1024, max_bytes - remote.transferred))
                decoded += len(block)
                if decoded > max_decoded_bytes:
                    raise HubError(
                        "sample.limit", "Decompressed JSONL prefix exceeds the decoded-byte budget."
                    )
                pending += block
                lines = pending.split(b"\n")
                pending = lines.pop()
                if not block and pending:
                    lines.append(pending)
                    pending = b""
                for line in lines:
                    line_number += 1
                    if line.strip():
                        try:
                            row = _json(line.decode("utf-8"), f"{file}:{line_number}")
                        except (HubError, UnicodeError):
                            raise HubError(
                                "sample.parse",
                                "Malformed JSONL row.",
                                location=f"{file}:{line_number}",
                            ) from None
                        if not isinstance(row, dict):
                            raise HubError(
                                "sample.rows",
                                "JSONL row must be an object.",
                                location=f"{file}:{line_number}",
                            )
                        if not where or row.get(where[0]) == where[1]:
                            rows.append(row)
                            locators.append({"line": line_number})
                    if len(rows) == max_rows:
                        break
                if not block:
                    break
            source_schema = sorted({key for row in rows for key in row})
        else:
            raise HubError(
                "sample.format", "Bounded remote reader supports JSONL, JSONL.zst and Parquet."
            )
        if not rows or any(not isinstance(row, dict) for row in rows):
            raise HubError("sample.rows", "Sample has no object records.")
        encoded = canonical_json(rows)
        if len(encoded) > max_decoded_bytes:
            raise HubError("sample.limit", "Retained rows exceed the decoded-byte budget.")
        return {
            "rows": rows,
            "provenance": {
                "repo": repo,
                "revision": revision,
                "file": file,
                "source_size": remote.size,
                "row_locators": locators,
                "max_rows": max_rows,
                "max_bytes": max_bytes,
                "max_decoded_bytes": max_decoded_bytes,
                "transferred_bytes": remote.transferred,
                "ranges": remote.requests,
                "sample_digest": digest(rows),
                "source_schema": source_schema,
                "where": list(where) if where else None,
                "claim": "pinned-subset-only; unseen rows and source-file digest not verified",
            },
        }


def existing_hf_token() -> str | None:
    """Use existing credentials, without logging them or initiating authentication."""
    from huggingface_hub import get_token

    return os.environ.get("HF_TOKEN") or get_token()


def sample_jsonl_window(
    repo: str,
    revision: str,
    file: str,
    *,
    offset: int | None = None,
    max_rows: int = 3,
    max_bytes: int = 1024 * 1024,
    languages: list[str] | None = None,
    opener: Callable = _opener,
) -> dict:
    """Sample complete rows in one bounded byte window, recording byte locators.

    A deterministic midpoint avoids pretending first-shard prefixes cover a
    multilingual corpus. Partial boundary rows are excluded, never repaired.
    Language filtering uses the declared field and makes no LID claim.
    """
    if type(max_rows) is not int or max_rows <= 0:
        raise HubError("sample.limit", "max_rows must be a positive integer.")
    if not file.endswith(".jsonl"):
        raise HubError("sample.format", "Byte-window sampling requires uncompressed JSONL.")
    with RangeFile(pinned_url(repo, revision, file), max_bytes, opener=opener) as remote:
        start = remote.size // 2 if offset is None else offset
        if type(start) is not int or not 0 <= start < remote.size:
            raise HubError("sample.offset", "Byte-window offset is outside the source file.")
        remote.seek(start)
        raw = remote.read(min(max_bytes, remote.size - start))
        rows, locators, cursor = [], [], start
        lines = raw.splitlines(keepends=True)
        for index, line in enumerate(lines):
            position = cursor
            cursor += len(line)
            if (index == 0 and start > 0) or (
                index == len(lines) - 1 and not line.endswith(b"\n") and cursor < remote.size
            ):
                continue
            if not line.strip():
                continue
            try:
                row = _json(line.decode("utf-8"), f"{file}:byte={position}")
            except (HubError, UnicodeError):
                raise HubError(
                    "sample.parse",
                    "Malformed complete JSONL row.",
                    location=f"{file}:byte={position}",
                ) from None
            if not isinstance(row, dict):
                raise HubError(
                    "sample.rows",
                    "JSONL row must be an object.",
                    location=f"{file}:byte={position}",
                )
            if languages and row.get("language") not in languages:
                continue
            rows.append(row)
            locators.append({"byte_offset": position})
            if len(rows) == max_rows:
                break
        if not rows:
            raise HubError(
                "sample.rows", "No complete matching rows occurred in the bounded byte window."
            )
        return {
            "rows": rows,
            "provenance": {
                "repo": repo,
                "revision": revision,
                "file": file,
                "source_size": remote.size,
                "row_locators": locators,
                "max_rows": max_rows,
                "max_bytes": max_bytes,
                "transferred_bytes": remote.transferred,
                "ranges": remote.requests,
                "sample_digest": digest(rows),
                "source_schema": sorted({k for r in rows for k in r}),
                "reader": "jsonl-byte-window@1",
                "window_offset": start,
                "declared_language_filter": languages,
                "claim": "pinned-subset-only; unseen rows and source-file digest not verified",
            },
        }


def sample_parquet_pages(
    repo: str,
    revision: str,
    file: str,
    *,
    max_rows: int = 3,
    max_bytes: int = 32 * 1024 * 1024,
    max_decoded_bytes: int = 256 * 1024 * 1024,
    where: tuple[str, str] | None = None,
    token: str | None = None,
    opener: Callable = _opener,
) -> dict:
    """Read just the first required Parquet pages, including huge-row-group files.

    DuckDB runs single-threaded with Parquet prefetch disabled. Every file handle
    shares the same strict network budget; DuckDB never receives an HTTP URL or
    unrestricted filesystem and cannot fall back to its own network client.
    """
    import duckdb
    import fsspec

    if (
        type(max_rows) is not int
        or max_rows <= 0
        or type(max_decoded_bytes) is not int
        or max_decoded_bytes <= 0
    ):
        raise HubError("sample.limit", "Row and decoded-byte limits must be positive integers.")
    url = pinned_url(repo, revision, file)
    if not file.endswith(".parquet"):
        raise HubError("sample.format", "Page sampling supports Parquet files only.")
    handles = []
    remote_errors = []
    with RangeFile(url, max_bytes, token=token, opener=opener) as metadata:
        source_size = metadata.size

    class BudgetedRange(RangeFile):
        def read(self, size=-1):
            self.max_bytes = max_bytes - sum(h.transferred for h in handles if h is not self)
            try:
                return super().read(size)
            except HubError as exc:
                remote_errors.append(exc)
                raise

    class PinnedFileSystem(fsspec.AbstractFileSystem):
        protocol = "pinnedsubset"
        cachable = False

        def _open(self, path, mode="rb", **kwargs):
            remote = BudgetedRange(url, max_bytes, token=token, opener=opener)
            handles.append(remote)
            return remote

        def info(self, path, **kwargs):
            return {"name": path, "size": source_size, "type": "file"}

        def modified(self, path):
            return datetime(1970, 1, 1, tzinfo=timezone.utc)

    connection = duckdb.connect()
    try:
        connection.execute("SET threads=1")
        connection.execute("SET disable_parquet_prefetching=true")
        connection.execute(f"SET memory_limit='{max_decoded_bytes}B'")
        connection.execute("SET temp_directory=''")
        connection.register_filesystem(PinnedFileSystem())
        query = "SELECT * FROM read_parquet(?, file_row_number=true)"
        parameters = ["pinnedsubset://source.parquet"]
        if where:
            if len(where) != 2 or not isinstance(where[0], str) or not isinstance(where[1], str):
                raise HubError(
                    "sample.filter", "Filter must be a column name and exact string value."
                )
            query += ' WHERE "' + where[0].replace('"', '""') + '" = ?'
            parameters.append(where[1])
        query += " LIMIT ?"
        parameters.append(max_rows)
        cursor = connection.execute(query, parameters)
        columns = [column[0] for column in cursor.description]
        source_schema = [(column[0], str(column[1])) for column in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
        if not rows:
            raise HubError("sample.rows", "No rows matched the bounded sample request.")
        locators = [{"row": row.pop("file_row_number")} for row in rows]
        if len(canonical_json(rows)) > max_decoded_bytes:
            raise HubError("sample.limit", "Retained rows exceed the decoded-byte budget.")
        return {
            "rows": rows,
            "provenance": {
                "repo": repo,
                "revision": revision,
                "file": file,
                "source_size": source_size,
                "row_locators": locators,
                "max_rows": max_rows,
                "max_bytes": max_bytes,
                "max_decoded_bytes": max_decoded_bytes,
                "transferred_bytes": sum(h.transferred for h in handles),
                "ranges": [item for handle in handles for item in handle.requests],
                "sample_digest": digest(rows),
                "source_schema": source_schema,
                "reader": "duckdb-pages-no-prefetch@1",
                "where": list(where) if where else None,
                "claim": "pinned-subset-only; unseen rows and source-file digest not verified",
            },
        }
    except duckdb.Error as exc:
        # Remote URLs are intentionally absent from SQL and exceptions. Do not
        # include engine error text, which may quote a decoded source value.
        if remote_errors:
            raise remote_errors[-1] from None
        raise HubError(
            "sample.pages",
            "Bounded Parquet page reader rejected the source: " + type(exc).__name__,
            hint="Inspect the source schema or raise an explicit bounded budget; no full-file fallback was used.",
        ) from None
    finally:
        connection.close()
        for handle in handles:
            handle.close()
