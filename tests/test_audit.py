import os
import stat
from hashlib import sha256

import pytest

from quietcycle.errors import InputError
from quietcycle.learning import audit
from quietcycle.learning.audit import log_head, read_log, record_attempt, record_test_read
from quietcycle.serialization import canonical_json

PROTOCOL = "a" * 64
OTHER = "b" * 64
DEVELOPMENT = "c" * 64
TEST = "d" * 64


def attempt(path, at, *, protocol=PROTOCOL, configuration="ridge-1", data=DEVELOPMENT):
    return record_attempt(path, protocol_sha256=protocol, configuration=configuration, data_sha256=data, at=at)


def read_test(path, at, *, protocol=PROTOCOL, data=TEST):
    return record_test_read(path, protocol_sha256=protocol, data_sha256=data, at=at)


def test_records_come_back_in_order_each_naming_the_line_before(tmp_path):
    log = tmp_path / "audit.jsonl"
    assert read_log(log) == () and log_head(log) == "0" * 64
    first = attempt(log, "2026-11-29T08:00:00Z")
    second = read_test(log, "2026-11-29T09:00:00+01:00")
    assert read_log(log) == (first, second)
    lines = log.read_text(encoding="utf-8").split("\n")
    assert lines[-1] == "" and len(lines) == 3
    assert first.previous_sha256 == "0" * 64
    assert second.previous_sha256 == sha256(lines[0].encode()).hexdigest()
    assert log_head(log) == sha256(lines[1].encode()).hexdigest()
    assert second.at == "2026-11-29T08:00:00.000Z" and second.configuration is None


def test_a_test_partition_is_read_once_and_nothing_is_tuned_after(tmp_path):
    log = tmp_path / "audit.jsonl"
    read_test(log, "2026-11-29T08:00:00Z")
    with pytest.raises(InputError, match="test-partition-already-read"):
        read_test(log, "2026-11-29T09:00:00Z", data="e" * 64)  # same protocol
    with pytest.raises(InputError, match="test-partition-already-read"):
        read_test(log, "2026-11-29T09:00:00Z", protocol=OTHER)  # same data
    with pytest.raises(InputError, match="attempt-after-test-read"):
        attempt(log, "2026-11-29T09:00:00Z")
    with pytest.raises(InputError, match="attempt-after-test-read"):
        attempt(log, "2026-11-29T09:00:00Z", protocol=OTHER, data=TEST)
    attempt(log, "2026-11-29T09:00:00Z", protocol=OTHER)  # another protocol on other data
    assert len(read_log(log)) == 2


def test_data_scored_in_development_cannot_be_read_as_a_test_partition(tmp_path):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z", data=TEST)
    with pytest.raises(InputError, match="test-data-used-in-development"):
        read_test(log, "2026-11-29T09:00:00Z", protocol=OTHER)
    read_test(log, "2026-11-29T09:00:00Z", protocol=OTHER, data="e" * 64)


def test_time_must_not_run_backwards(tmp_path):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z")
    attempt(log, "2026-11-29T10:00:00Z")
    attempt(log, "2026-11-29T10:00:00Z")  # equal times are allowed
    with pytest.raises(InputError, match="audit-time-reversed"):
        attempt(log, "2026-11-29T09:00:00Z")  # after the first record, before the last
    assert len(read_log(log)) == 3


@pytest.mark.parametrize("tamper", ["edit", "remove", "swap", "truncate-line", "crlf", "spacing", "bom"])
def test_an_altered_log_is_refused(tmp_path, tamper):
    log = tmp_path / "audit.jsonl"
    for hour in ("08", "09", "10"):
        attempt(log, f"2026-11-29T{hour}:00:00Z")
    lines = log.read_text(encoding="utf-8").split("\n")[:-1]
    if tamper == "edit":
        lines[1] = lines[1].replace("ridge-1", "ridge-2")
    elif tamper == "remove":
        del lines[1]
    elif tamper == "swap":
        lines[0], lines[1] = lines[1], lines[0]
    elif tamper == "truncate-line":
        lines[2] = lines[2][:-1]
    elif tamper == "crlf":  # the last line, which no later line's digest covers
        lines[2] += "\r"
    elif tamper == "spacing":
        lines[2] = lines[2].replace(":", ": ", 1)
    else:
        lines[0] = "﻿" + lines[0]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
    with pytest.raises(InputError):
        read_log(log)
    with pytest.raises(InputError):
        attempt(log, "2026-11-29T11:00:00Z")


def test_dropping_the_last_line_shows_only_against_a_head_kept_elsewhere(tmp_path):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z")
    kept = log_head(log)
    read_test(log, "2026-11-29T09:00:00Z")
    registered = log_head(log)
    log.write_text(log.read_text(encoding="utf-8").split("\n")[0] + "\n", encoding="utf-8", newline="")
    assert len(read_log(log)) == 1  # the chain alone cannot see it
    assert log_head(log) == kept != registered


def test_a_line_out_of_time_order_is_refused_even_with_its_chain_intact(tmp_path):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z")
    attempt(log, "2026-11-29T10:00:00Z")
    lines = log.read_text(encoding="utf-8").split("\n")[:-1]
    second = audit.AuditRecord.model_validate_json(lines[1])
    # A third line, correctly chained, back at 09:00: later than the first line but not the second.
    third = second.model_copy(update={"at": "2026-11-29T09:00:00.000Z",
                                      "previous_sha256": sha256(lines[1].encode()).hexdigest()})
    log.write_text("\n".join([*lines, canonical_json(third)]) + "\n", encoding="utf-8", newline="")
    with pytest.raises(InputError, match="audit-log-broken"):
        read_log(log)


def test_a_log_without_its_final_newline_is_refused_and_an_empty_file_is_empty(tmp_path):
    log = tmp_path / "audit.jsonl"
    log.write_bytes(b"")
    assert read_log(log) == ()
    attempt(log, "2026-11-29T08:00:00Z")
    log.write_text(log.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8", newline="")
    with pytest.raises(InputError, match="audit-log-broken"):
        read_log(log)


def test_a_second_writer_is_refused_while_the_lock_is_held(tmp_path):
    log, lock = tmp_path / "audit.jsonl", tmp_path / "audit.jsonl.lock"
    attempt(log, "2026-11-29T08:00:00Z")
    assert not lock.exists()  # released after writing
    lock.write_bytes(b"")
    with pytest.raises(InputError, match="audit-log-busy"):
        read_test(log, "2026-11-29T09:00:00Z")
    assert len(read_log(log)) == 1
    os.unlink(lock)
    with pytest.raises(InputError):
        attempt(log, "2026-11-29T09:00:00Z", configuration="not valid")
    assert not lock.exists()  # released after a refusal too


def test_a_write_that_fails_part_way_leaves_the_log_as_it_was(tmp_path, monkeypatch):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z")
    before = log.read_bytes()
    write = os.write

    def half(fd, data):  # as a full disk would: part of the line, then an error
        write(fd, data[:len(data) // 2])
        raise OSError("no space left")
    monkeypatch.setattr(audit.os, "write", half)
    with pytest.raises(InputError, match="output_unwritable"):
        attempt(log, "2026-11-29T09:00:00Z")
    monkeypatch.undo()
    assert log.read_bytes() == before and not (tmp_path / "audit.jsonl.lock").exists()
    attempt(log, "2026-11-29T09:00:00Z")
    assert len(read_log(log)) == 2


def test_appending_keeps_the_file_its_mode_and_links(tmp_path):
    real, link = tmp_path / "real.jsonl", tmp_path / "link.jsonl"
    attempt(real, "2026-11-29T08:00:00Z")
    if os.name == "posix":  # Windows has no such modes, and its links need privileges
        os.chmod(real, 0o644)
        os.symlink(real, link)
        attempt(link, "2026-11-29T09:00:00Z")
        assert link.is_symlink() and len(read_log(real)) == 2
        assert stat.S_IMODE(os.stat(real).st_mode) == 0o644
        os.symlink(tmp_path / "missing.jsonl", tmp_path / "dangling.jsonl")
        with pytest.raises(InputError, match="input_unreadable"):
            read_test(tmp_path / "dangling.jsonl", "2026-11-29T10:00:00Z")
    with pytest.raises(InputError, match="input_unreadable"):
        read_log(tmp_path)  # a directory is not a log
    with pytest.raises(InputError, match="input_unreadable"):
        read_log(str(tmp_path / "nul\0.jsonl"))


@pytest.mark.parametrize("arguments", [
    {"protocol_sha256": "A" * 64}, {"protocol_sha256": "a" * 63}, {"data_sha256": None},
    {"configuration": "has space"}, {"configuration": None}, {"at": "2026-11-29"}, {"at": "not a time"},
])
def test_invalid_records_are_input_errors_and_write_nothing(tmp_path, arguments):
    log = tmp_path / "audit.jsonl"
    with pytest.raises(InputError):
        record_attempt(log, **{"protocol_sha256": PROTOCOL, "configuration": "c", "data_sha256": DEVELOPMENT,
                               "at": "2026-11-29T08:00:00Z", **arguments})
    assert not log.exists()


def test_a_test_read_names_no_configuration(tmp_path):
    log = tmp_path / "audit.jsonl"
    read_test(log, "2026-11-29T08:00:00Z")
    text = log.read_text(encoding="utf-8")
    log.write_text(text.replace('"configuration":null', '"configuration":"ridge-1"'), encoding="utf-8", newline="")
    with pytest.raises(InputError):
        read_log(log)


@pytest.mark.parametrize("room,accepted", [(0, True), (-1, False)])
def test_a_record_that_would_overfill_the_log_is_refused(tmp_path, monkeypatch, room, accepted):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z")
    size = log.stat().st_size  # every line has the same length here
    monkeypatch.setattr(audit, "MAX_BYTES", 2 * size + room)
    if accepted:
        attempt(log, "2026-11-29T08:00:00Z")  # exactly full
        assert log.stat().st_size == 2 * size and len(read_log(log)) == 2
    else:
        with pytest.raises(InputError, match="audit-log-full"):
            attempt(log, "2026-11-29T08:00:00Z")
        assert log.stat().st_size == size


def test_writers_using_two_names_for_one_log_share_its_lock(tmp_path):
    real, link = tmp_path / "real.jsonl", tmp_path / "link.jsonl"
    attempt(real, "2026-11-29T08:00:00Z")
    if os.name == "posix":  # links on Windows need privileges
        os.symlink(real, link)
        (tmp_path / "real.jsonl.lock").write_bytes(b"")
        with pytest.raises(InputError, match="audit-log-busy"):
            attempt(link, "2026-11-29T09:00:00Z")
        os.unlink(tmp_path / "real.jsonl.lock")
        attempt(link, "2026-11-29T09:00:00Z")
        assert not (tmp_path / "real.jsonl.lock").exists() and not (tmp_path / "link.jsonl.lock").exists()
    assert len(read_log(real)) == (2 if os.name == "posix" else 1)


def test_a_short_write_is_cut_back_too(tmp_path, monkeypatch):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z")
    before, write = log.read_bytes(), os.write
    monkeypatch.setattr(audit.os, "write", lambda fd, data: write(fd, data[:len(data) // 2]))  # no error
    with pytest.raises(InputError, match="output_unwritable"):
        attempt(log, "2026-11-29T09:00:00Z")
    monkeypatch.undo()
    assert log.read_bytes() == before


def test_an_interrupted_write_is_cut_back_and_the_interrupt_goes_on(tmp_path, monkeypatch):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z")
    before = log.read_bytes()

    def interrupted(fd):
        raise KeyboardInterrupt
    monkeypatch.setattr(audit.os, "fsync", interrupted)
    with pytest.raises(KeyboardInterrupt):
        attempt(log, "2026-11-29T09:00:00Z")
    monkeypatch.undo()
    assert log.read_bytes() == before and not (tmp_path / "audit.jsonl.lock").exists()


def test_every_descriptor_opened_for_a_write_is_closed_even_when_it_fails(tmp_path, monkeypatch):
    log = tmp_path / "audit.jsonl"
    attempt(log, "2026-11-29T08:00:00Z")
    opened, closed, real_open, real_close = [], [], os.open, os.close
    monkeypatch.setattr(audit.os, "open", lambda *a, **k: opened.append(real_open(*a, **k)) or opened[-1])
    monkeypatch.setattr(audit.os, "close", lambda fd: closed.append(fd) or real_close(fd))

    def no_size(fd):
        raise OSError("fstat failed")
    monkeypatch.setattr(audit.os, "fstat", no_size)
    with pytest.raises(InputError, match="output_unwritable"):
        attempt(log, "2026-11-29T09:00:00Z")
    monkeypatch.undo()
    assert len(opened) == 2 and sorted(opened) == sorted(closed)  # the lock and the log
