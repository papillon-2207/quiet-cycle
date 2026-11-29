"""Which people and which data a benchmark may use for development, and which queries it may test.

new-subject: a person is tested when the first 8 bytes of SHAKE-256 over the bytes
b"quietcycle-benchmark-split-v1\\x00", the seed, a zero byte and their identifier (both ASCII), read
big-endian, fall below test_share * 2**64. The assignment depends on nothing else, so adding people
moves no one. Development uses the other people's events.
returning: development uses the events available before the calendar cutoff; a test query's cutoff
must be at or after it, and the person must have an event available before it, even a deleted one.
strict: new-subject people, returning cutoffs; development drops both test people and later events.
"""
from __future__ import annotations

import re
from hashlib import shake_256
from itertools import groupby
from typing import Literal, Self

from pydantic import TypeAdapter, ValidationError, model_validator

from ..errors import InputError
from ..models import CycleDataset, Event, Identifier, Instant, Model, Probability, Query
from ..serialization import parse_model
from .contracts import Cases, LabelledCase, LandmarkSpec
from .landmarks import _labels_cutoff, build_cases

_DOMAIN = b"quietcycle-benchmark-split-v1\x00"
_CASES: TypeAdapter[tuple[LabelledCase, ...]] = TypeAdapter(Cases)


class BenchmarkSplit(Model):
    scenario: Literal["new-subject", "returning", "strict"]
    seed: Identifier | None = None
    test_share: Probability | None = None
    calendar_cutoff: Instant | None = None

    @model_validator(mode="after")
    def complete(self) -> Self:
        by_person, by_time = self.scenario != "returning", self.scenario != "new-subject"
        if (self.seed is not None) != by_person:
            raise ValueError("seed_for_scenario")
        if (self.test_share is not None) != by_person:
            raise ValueError("test_share_for_scenario")
        if (self.calendar_cutoff is not None) != by_time:
            raise ValueError("calendar_cutoff_for_scenario")
        if self.test_share is not None and not 0 < self.test_share.as_fraction() < 1:
            raise ValueError("test_share_not_strictly_inside")
        return self


def _tested(split: BenchmarkSplit, subject_id: str) -> bool:
    if split.test_share is None or split.seed is None:
        return True
    word = shake_256(_DOMAIN + split.seed.encode() + b"\x00" + subject_id.encode()).digest(8)
    return int.from_bytes(word, "big") < split.test_share.as_fraction() * 2 ** 64


def in_test_group(split: BenchmarkSplit, subject_id: str) -> bool:
    if type(subject_id) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}", subject_id) is None:
        raise InputError("invalid_subject_id")
    return _tested(parse_model(BenchmarkSplit, split), subject_id)


def _development(split: BenchmarkSplit, dataset: CycleDataset) -> CycleDataset:
    tested = {s for s in {e.subject_id for e in dataset.events} if split.test_share is not None and _tested(split, s)}
    cutoff = split.calendar_cutoff
    # Normalized instants share one fixed-width UTC spelling, so text order is time order.
    return CycleDataset(events=tuple(e for e in dataset.events
                                     if e.subject_id not in tested and (cutoff is None or e.available_at < cutoff)))


def development_data(split: BenchmarkSplit, dataset: CycleDataset) -> CycleDataset:
    """The events of the people development keeps, those available before the calendar cutoff if there is one."""
    return _development(parse_model(BenchmarkSplit, split), parse_model(CycleDataset, dataset))


def check_test_queries(split: BenchmarkSplit, dataset: CycleDataset, queries: tuple[Query, ...]) -> None:
    split, dataset = parse_model(BenchmarkSplit, split), parse_model(CycleDataset, dataset)
    if not isinstance(queries, (tuple, list)):
        raise InputError("invalid_queries")
    cutoff = split.calendar_cutoff
    history = {e.subject_id for e in dataset.events if cutoff is not None and e.available_at < cutoff}
    for query in (parse_model(Query, q) for q in queries):
        if split.test_share is not None and not _tested(split, query.subject_id):
            raise InputError("query-outside-test-group")
        if cutoff is not None and query.cutoff < cutoff:
            raise InputError("query-before-calendar-cutoff")
        if split.scenario == "returning" and query.subject_id not in history:
            raise InputError("not-a-returning-user")


def check_development_cases(split: BenchmarkSplit, dataset: CycleDataset, cases: tuple[LabelledCase, ...], *,
                            spec: LandmarkSpec, labels_cutoff: str) -> None:
    """Refuse development cases unless development data alone rebuild them exactly, labels included.
    Each person's cases are rebuilt from that person's development events, as a snapshot reads them."""
    split, dataset, spec = parse_model(BenchmarkSplit, split), parse_model(CycleDataset, dataset), parse_model(LandmarkSpec, spec)
    _labels_cutoff(labels_cutoff)
    try:
        cases = _CASES.validate_python(cases)
    except ValidationError:
        raise InputError("invalid_cases") from None
    if any(split.test_share is not None and _tested(split, c.landmark.subject_id) for c in cases):
        raise InputError("test-subject-in-development")
    own: dict[str, list[Event]] = {}
    for event in _development(split, dataset).events:
        own.setdefault(event.subject_id, []).append(event)

    def key(case: LabelledCase) -> tuple[str, Literal["synthetic", "observational"], str]:
        return case.landmark.subject_id, case.data_kind, case.cohort
    for (subject, data_kind, cohort), group in groupby(sorted(cases, key=key), key=key):
        expected = tuple(group)
        # Validated above as part of the dataset; this only selects one person's events.
        data = CycleDataset.model_construct(events=tuple(own.get(subject, ())))
        rebuilt = build_cases(data, tuple(c.landmark.query for c in expected), spec=spec,
                              labels_cutoff=labels_cutoff, data_kind=data_kind, cohort=cohort)
        if rebuilt.rejected:
            raise InputError("development-case-not-rebuilt")
        if rebuilt.cases != expected:
            raise InputError("development-case-uses-held-out-data")
