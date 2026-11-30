"""An audit log for a locked benchmark: configurations scored on development data, and test reads.

Each line is canonical JSON naming the SHA-256 of the line before, so an edited, removed or reordered
line is refused, except at the end: dropping the last lines, or rewriting the digests after an edit,
shows only against the head (log_head) kept outside the log. A test partition is read once: a second
read under the same protocol or of the same data is refused, as are reading data scored in development
and any later attempt under that protocol or on that data. Record the read first. One writer at a time
holds "<real file>.lock", created exclusively. A failed or interrupted write is cut back, unless the
truncation fails too, and a record that would take the log past what it can read back is refused.
After a crash, remove the lock and any unterminated last line by hand, then compare the head. Times
come from the caller and must not run backwards, so a mistyped future time blocks every later one.
"""
from __future__ import annotations

import os
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from ..errors import InputError
from ..models import Identifier, Instant, Model
from ..serialization import MAX_BYTES, canonical_json, loads, parse_model

Sha256 = Annotated[str, Field(strict=True, pattern=r"^[a-f0-9]{64}$")]


class AuditRecord(Model):
    kind: Literal["attempt", "test-read"]
    protocol_sha256: Sha256
    configuration: Identifier | None  # what was scored; a test read names none
    data_sha256: Sha256
    at: Instant
    previous_sha256: Sha256

    @model_validator(mode="after")
    def named(self) -> Self:
        if (self.configuration is None) != (self.kind == "test-read"):
            raise ValueError("configuration_for_kind")
        return self


def _lines(path: str | Path) -> list[str]:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        raise InputError("input_unreadable") from None
    try:  # bytes, not read_text: a byte-order mark must not vanish before the canonical check
        with open(path, "rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        text = data.decode("utf-8")
    except (OSError, UnicodeError):
        raise InputError("input_unreadable") from None
    if len(data) > MAX_BYTES:
        raise InputError("input_too_large")
    if text and not text.endswith("\n"):
        raise InputError("audit-log-broken")
    return text.split("\n")[:-1]


def _read(path: str | Path) -> tuple[list[str], tuple[AuditRecord, ...], str]:
    lines, records = _lines(path), list[AuditRecord]()
    previous = "0" * 64
    for line in lines:
        record = parse_model(AuditRecord, loads(line))
        if (canonical_json(record) != line or record.previous_sha256 != previous
                or (records and record.at < records[-1].at)):
            raise InputError("audit-log-broken")
        records.append(record)
        previous = sha256(line.encode()).hexdigest()
    return lines, tuple(records), previous


def read_log(path: str | Path) -> tuple[AuditRecord, ...]:
    return _read(path)[1]


def log_head(path: str | Path) -> str:
    return _read(path)[2]


def _append(path: str | Path, fields: dict[str, object]) -> AuditRecord:
    try:  # named after the real file, so a path through a symbolic link shares the lock
        name = os.path.realpath(path) + ".lock"
        lock = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise InputError("audit-log-busy") from None
    except (OSError, ValueError, TypeError):
        raise InputError("output_unwritable") from None
    try:
        lines, records, head = _read(path)
        record = parse_model(AuditRecord, {**fields, "previous_sha256": head})
        if any(r.kind == "test-read" and (r.protocol_sha256 == record.protocol_sha256
                                          or r.data_sha256 == record.data_sha256) for r in records):
            raise InputError("test-partition-already-read" if record.kind == "test-read" else "attempt-after-test-read")
        if record.kind == "test-read" and any(r.data_sha256 == record.data_sha256 for r in records):
            raise InputError("test-data-used-in-development")
        if records and record.at < records[-1].at:
            raise InputError("audit-time-reversed")
        line = (canonical_json(record) + "\n").encode()  # ASCII, so one byte per character
        if sum(len(x) + 1 for x in lines) + len(line) > MAX_BYTES:  # or it could not be read again
            raise InputError("audit-log-full")
        try:  # unbuffered and binary, so a failed write can be cut back to where it started
            out = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o666)
            try:
                start = os.fstat(out).st_size
                try:
                    if os.write(out, line) != len(line):
                        raise OSError("short write")
                    os.fsync(out)
                except BaseException:  # an interrupt as well
                    os.ftruncate(out, start)
                    raise
            finally:
                os.close(out)
        except OSError:
            raise InputError("output_unwritable") from None
        return record
    finally:
        os.close(lock)
        with suppress(OSError):
            os.unlink(name)


def record_attempt(path: str | Path, *, protocol_sha256: str, configuration: str, data_sha256: str, at: str) -> AuditRecord:
    return _append(path, dict(kind="attempt", protocol_sha256=protocol_sha256, configuration=configuration, data_sha256=data_sha256, at=at))


def record_test_read(path: str | Path, *, protocol_sha256: str, data_sha256: str, at: str) -> AuditRecord:
    return _append(path, dict(kind="test-read", protocol_sha256=protocol_sha256, configuration=None, data_sha256=data_sha256, at=at))
