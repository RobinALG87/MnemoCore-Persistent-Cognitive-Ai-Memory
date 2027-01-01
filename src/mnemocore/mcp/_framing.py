"""JSON-RPC 2.0 Content-Length and NDJSON stdio framing helpers for MCP."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any, BinaryIO

MAX_PAYLOAD_BYTES = 1_048_576
MIN_PAYLOAD_BYTES = 128
MAX_CONFIGURABLE_PAYLOAD_BYTES = 64 * 1024 * 1024
MAX_HEADER_BYTES = 16_384
# RFC 7230 Content-Length is 1*DIGIT; anything else desyncs framing.
_CONTENT_LENGTH_RE = re.compile(r"[0-9]{1,20}")
MAX_DRAIN_BYTES = 2 * 1024 * 1024
#: What is kept of each end of a message that is too large, to find its id.
_END_BYTES = 1024
_ID_MEMBER = rb'"id"\s*:\s*(-?[0-9]{1,18}|"[^"\\]{0,200}")\s*'
# Only an id of the message itself counts, not one among its arguments: the first is
# reached over plain members only, and after the last one the message ends.
_FIRST_ID_RE = re.compile(
    rb'\s*\{\s*(?:"(?:jsonrpc|method)"\s*:\s*"[^"\\]*"\s*,\s*)*' + _ID_MEMBER + rb"[,}]"
)
_LAST_ID_RE = re.compile(rb"(?<!\\)" + _ID_MEMBER + rb"\}\s*\Z")


class PayloadTooLargeError(ValueError):
    """Raised when an incoming JSON-RPC line or Content-Length payload exceeds bounds."""

    def __init__(
        self,
        message: str,
        *,
        framing: str = "ndjson",
        fatal: bool = False,
        request_id: Any = None,
    ) -> None:
        super().__init__(message)
        self.framing = framing
        self.fatal = fatal
        self.request_id = request_id


class ProtocolParseError(ValueError):
    """Raised when incoming framing headers or JSON-RPC payload cannot be parsed."""

    def __init__(self, message: str, *, fatal: bool = False) -> None:
        super().__init__(message)
        self.fatal = fatal


def _validate_max_payload_bytes(value: Any) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (MIN_PAYLOAD_BYTES <= value <= MAX_CONFIGURABLE_PAYLOAD_BYTES)
    ):
        raise ValueError(
            f"max_payload_bytes must be an integer between {MIN_PAYLOAD_BYTES} "
            f"and {MAX_CONFIGURABLE_PAYLOAD_BYTES}"
        )
    return value


def _is_valid_jsonrpc_id(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (str, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


class _Ends:
    """The first and the last bytes of a message that is read past, not kept."""

    def __init__(self, start: bytes = b"") -> None:
        self.head = b""
        self.tail = b""
        self.add(start)

    def add(self, chunk: bytes) -> None:
        self.head += chunk[: _END_BYTES - len(self.head)]
        self.tail = (self.tail + chunk[-_END_BYTES:])[-_END_BYTES:]

    def request_id(self, *, to_the_end: bool) -> Any:
        """Return the id of the message, or ``None`` if neither end shows it.

        The SDKs for TypeScript and Python write the id last. *to_the_end* says
        whether the message was read that far.
        """
        found = _FIRST_ID_RE.match(self.head)
        if found is None and to_the_end:
            found = _LAST_ID_RE.search(self.tail)
        try:
            return json.loads(found.group(1)) if found else None
        except ValueError:  # No UTF-8.
            return None


def _drain_line(
    stream: BinaryIO,
    *,
    max_drain: int = MAX_DRAIN_BYTES,
    chunk_size: int = 8192,
    ends: _Ends | None = None,
) -> bool:
    """Drain until newline or EOF, bounded by *max_drain* bytes."""
    drained = 0
    while drained < max_drain:
        to_read = min(chunk_size, max_drain - drained)
        chunk = stream.readline(to_read)
        if ends is not None:
            ends.add(chunk)
        if not chunk or chunk.endswith(b"\n"):
            return True
        drained += len(chunk)
    return False


def _drain_bytes(
    stream: BinaryIO,
    count: int,
    *,
    max_drain: int = MAX_DRAIN_BYTES,
    chunk_size: int = 8192,
    ends: _Ends | None = None,
) -> bool:
    """Drain *count* bytes if within *max_drain*; otherwise abort immediately."""
    if count > max_drain:
        return False
    remaining = count
    while remaining > 0:
        chunk = stream.read(min(remaining, chunk_size))
        if not chunk:
            return False
        if ends is not None:
            ends.add(chunk)
        remaining -= len(chunk)
    return True


def _drain_headers(stream: BinaryIO, start_bytes: int) -> bool:
    """Drain remaining header lines up to the terminating blank line on parse error."""
    total = start_bytes
    while total < MAX_HEADER_BYTES:
        extra = stream.readline(MAX_HEADER_BYTES - total + 1)
        if not extra:
            return False
        if extra in (b"\r\n", b"\n"):
            return True
        total += len(extra)
    return False


def _read_exact_bytes(stream: BinaryIO, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise ProtocolParseError(
                "Unexpected EOF while reading message body", fatal=True
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_framed_message(
    stream: BinaryIO, *, max_payload_bytes: int = MAX_PAYLOAD_BYTES
) -> tuple[bytes, str] | None:
    """Read one JSON-RPC message using either Content-Length or newline framing."""
    _validate_max_payload_bytes(max_payload_bytes)
    drain_limit = min(max(max_payload_bytes * 4, 65_536), MAX_DRAIN_BYTES)
    while True:
        first_line = stream.readline(max_payload_bytes + 1)
        if not first_line:
            return None
        if len(first_line) > max_payload_bytes:
            ends = _Ends(first_line)
            drained = first_line.endswith(b"\n") or _drain_line(
                stream, max_drain=drain_limit, ends=ends
            )
            raise PayloadTooLargeError(
                f"Message line exceeds maximum size of {max_payload_bytes} bytes",
                framing="ndjson",
                fatal=not drained,
                request_id=ends.request_id(to_the_end=drained),
            )
        # Some Windows clients open the stream with a byte order mark.
        first_line = first_line.removeprefix(b"\xef\xbb\xbf")
        if first_line in (b"\r\n", b"\n"):
            continue
        break

    stripped = first_line.lstrip()
    if b":" in first_line and not stripped.startswith((b"{", b"[")):
        if len(first_line) > MAX_HEADER_BYTES:
            raise PayloadTooLargeError(
                f"Message headers exceed maximum size of {MAX_HEADER_BYTES} bytes",
                framing="content-length",
                fatal=True,
            )
        headers: dict[str, str] = {}
        header_bytes = len(first_line)
        line = first_line
        while True:
            if line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("ascii", errors="replace").strip()
            if ":" not in decoded:
                drained = _drain_headers(stream, header_bytes)
                raise ProtocolParseError(
                    f"Malformed header line: {decoded!r}", fatal=not drained
                )
            key, val = decoded.split(":", 1)
            normalized_key = key.strip().lower()
            normalized_val = val.strip()
            previous = headers.get(normalized_key)
            if previous is not None and previous != normalized_val:
                raise ProtocolParseError(
                    f"Conflicting duplicate {normalized_key} header",
                    fatal=True,
                )
            headers[normalized_key] = normalized_val

            line = stream.readline(MAX_HEADER_BYTES + 1)
            if not line:
                raise ProtocolParseError(
                    "Unexpected EOF while reading headers", fatal=True
                )
            header_bytes += len(line)
            if len(line) > MAX_HEADER_BYTES or header_bytes > MAX_HEADER_BYTES:
                raise PayloadTooLargeError(
                    f"Message headers exceed maximum size of {MAX_HEADER_BYTES} bytes",
                    framing="content-length",
                    fatal=True,
                )

        if "content-length" not in headers:
            raise ProtocolParseError("Missing Content-Length header", fatal=True)
        raw_length = headers["content-length"]
        if not _CONTENT_LENGTH_RE.fullmatch(raw_length):
            raise ProtocolParseError("Invalid Content-Length header", fatal=True)
        content_length = int(raw_length)
        if content_length > max_payload_bytes:
            ends = _Ends()
            drained = _drain_bytes(
                stream, content_length, max_drain=drain_limit, ends=ends
            )
            raise PayloadTooLargeError(
                f"Content-Length {content_length} exceeds maximum of {max_payload_bytes} bytes",
                framing="content-length",
                fatal=not drained,
                request_id=ends.request_id(to_the_end=drained),
            )
        body = _read_exact_bytes(stream, content_length)
        return body, "content-length"

    return first_line.rstrip(b"\r\n"), "ndjson"


def write_framed_message(
    stream: BinaryIO, message: Mapping[str, Any], *, framing: str = "ndjson"
) -> None:
    """Write one JSON-RPC message using the specified framing."""
    try:
        body = json.dumps(
            message, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate echoed from the request (an id, an argument name)
        # has no UTF-8 form; escaped JSON carries it unchanged.
        body = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
    if framing == "content-length":
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        stream.write(header + body)
    else:
        stream.write(body + b"\n")
    stream.flush()


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}
