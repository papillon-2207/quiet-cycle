import sys
from fractions import Fraction
from hashlib import shake_256
from pathlib import Path

import pytest
from pydantic import ValidationError

from quietcycle import CycleContext, CycleDataset, InputError, Onset, Query
from quietcycle.ledger import snapshot
from quietcycle.learning import LandmarkSpec, build_cases
from quietcycle.learning.split import (BenchmarkSplit, check_development_cases, check_test_queries, development_data,
                                       in_test_group)
from quietcycle.models import Checkin, Probability, Provenance, Tombstone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from synthetic_cohort import subject_fixture  # noqa: E402 (local example fixture path above)

THIRD = Probability.from_fraction(Fraction(1, 3))
CUTOFF = "2024-01-15T08:00:00.000Z"  # the fixture records the 2024-01-15 measurements at this instant
NEW = BenchmarkSplit(scenario="new-subject", seed="k5", test_share=THIRD)
RETURNING = BenchmarkSplit(scenario="returning", calendar_cutoff=CUTOFF)
STRICT = BenchmarkSplit(scenario="strict", seed="k5", test_share=THIRD, calendar_cutoff=CUTOFF)


def cohort(n, anchor="2024-01-01"):
    pairs = [subject_fixture(f"s{i}", anchor, i) for i in range(n)]
    return CycleDataset(events=sum((d.events for d, _ in pairs), ())), tuple(q for _, q in pairs)


def reference(seed, subject_id, share):
    """The documented rule: the first 8 bytes of SHAKE-256 over the domain tag, the seed, a zero byte
    and the identifier, read big-endian, fall below share * 2**64."""
    word = shake_256(b"quietcycle-benchmark-split-v1\x00" + seed.encode() + b"\x00" + subject_id.encode()).digest(8)
    return int.from_bytes(word, "big") < share * 2 ** 64


def test_a_person_is_assigned_by_the_seed_and_their_identifier_only():
    ids = [f"person-{i}" for i in range(3000)]
    assigned = [in_test_group(NEW, i) for i in ids]
    # Counts, not lists: under CI, pytest would spend minutes diffing two 3,000-item lists.
    assert sum(a != reference("k5", i, Fraction(1, 3)) for a, i in zip(assigned, ids)) == 0
    assert 900 < sum(assigned) < 1100
    other = BenchmarkSplit(scenario="new-subject", seed="k6", test_share=THIRD)
    assert sum(in_test_group(other, i) != a for a, i in zip(assigned, ids)) > 0
    assert all(in_test_group(RETURNING, i) for i in ids[:10])  # the group is everyone; history is checked per query


def test_new_subject_development_keeps_every_event_of_the_other_people_only():
    data, _ = cohort(12)
    test = {e.subject_id for e in data.events if in_test_group(NEW, e.subject_id)}
    assert 0 < len(test) < 12
    assert development_data(NEW, data).events == tuple(e for e in data.events if e.subject_id not in test)


def test_returning_development_holds_what_was_available_before_the_calendar_cutoff():
    data, _ = cohort(3)
    assert any(e.available_at == CUTOFF for e in data.events)
    development = development_data(RETURNING, data)
    assert development.events == tuple(e for e in data.events if e.available_at < CUTOFF)
    earlier = Query(subject_id="s1", as_of="2024-01-14", cutoff="2024-01-14T12:00:00Z", utc_offset_minutes=0,
                    context=CycleContext(mode="natural-cycle"))
    assert snapshot(development, earlier).sha256 == snapshot(data, earlier).sha256


def test_development_judges_an_event_by_when_it_became_available():
    # Recorded before the cutoff but imported after it; a revision and a deletion made after it.
    events = (
        Checkin(subject_id="a", id="late-import", date="2024-01-10", recorded_at="2024-01-10T08:00:00Z",
                utc_offset_minutes=0, state="marked", provenance=Provenance(imported_at="2024-01-20T08:00:00Z")),
        Checkin(subject_id="a", id="revised", date="2024-01-10", recorded_at="2024-01-10T08:00:00Z",
                utc_offset_minutes=0, state="marked"),
        Checkin(subject_id="a", id="revised", revision=2, date="2024-01-10", recorded_at="2024-01-16T08:00:00Z",
                utc_offset_minutes=0, state="none"),
        Tombstone(subject_id="a", id="late-import", revision=2, recorded_at="2024-01-21T08:00:00Z",
                  utc_offset_minutes=0, target_kind="checkin"),
    )
    kept = development_data(RETURNING, CycleDataset(events=events)).events
    assert kept == (events[1],)


def test_strict_development_drops_test_people_and_later_data():
    data, _ = cohort(12)
    assert development_data(STRICT, data).events == tuple(
        e for e in data.events if not in_test_group(STRICT, e.subject_id) and e.available_at < CUTOFF)


def test_a_test_query_must_come_from_the_test_group_at_or_after_the_calendar_cutoff():
    data, queries = cohort(12)  # the fixture queries at 2024-01-21
    inside = next(q for q in queries if in_test_group(STRICT, q.subject_id))
    outside = next(q for q in queries if not in_test_group(STRICT, q.subject_id))

    def on_cutoff_day(person, cutoff):
        return Query(subject_id=person.subject_id, as_of="2024-01-15", cutoff=cutoff, utc_offset_minutes=0,
                     context=person.context)
    check_test_queries(STRICT, data, (inside,))
    check_test_queries(RETURNING, data, (on_cutoff_day(inside, CUTOFF),))
    for split in (NEW, STRICT):
        with pytest.raises(InputError, match="query-outside-test-group"):
            check_test_queries(split, data, (inside, outside))
    for split in (RETURNING, STRICT):
        with pytest.raises(InputError, match="query-before-calendar-cutoff"):
            check_test_queries(split, data, (on_cutoff_day(inside, "2024-01-15T07:59:59.999Z"),))


def test_a_returning_user_needs_an_event_available_before_the_calendar_cutoff():
    data, queries = cohort(1)
    late = CycleDataset(events=tuple(e for e in data.events if e.available_at >= CUTOFF))
    assert late.events and any(e.subject_id == "s0" for e in late.events)
    with pytest.raises(InputError, match="not-a-returning-user"):
        check_test_queries(RETURNING, late, queries)
    check_test_queries(RETURNING, data, queries)


def cases(data, queries, labels_cutoff):
    return build_cases(data, queries, spec=LandmarkSpec(), labels_cutoff=labels_cutoff, data_kind="synthetic",
                       cohort="synthetic-engineering").cases


def check(split, data, built, labels_cutoff):
    check_development_cases(split, data, built, spec=LandmarkSpec(), labels_cutoff=labels_cutoff)


def test_development_cases_must_come_from_development_people():
    data, queries = cohort(12)
    built = cases(data, queries, "2024-04-01T00:00:00Z")
    assert len(built) == 12
    kept = tuple(c for c in built if not in_test_group(NEW, c.landmark.subject_id))
    check(NEW, data, kept, "2024-04-01T00:00:00Z")
    for split in (NEW, STRICT):
        with pytest.raises(InputError, match="test-subject-in-development"):
            check(split, data, built, "2024-04-01T00:00:00Z")


def test_development_cases_must_be_rebuilt_exactly_from_development_data():
    data, queries = cohort(4, anchor="2023-06-01")
    labels_cutoff = "2023-09-01T00:00:00Z"
    earlier = cases(data, queries, labels_cutoff)
    assert len(earlier) == 4 and max(c.outcome_known_at for c in earlier) < CUTOFF
    check(RETURNING, data, earlier, labels_cutoff)
    # An onset between the landmark and s0's next onset (2023-06-25), reported before the cutoff and
    # deleted only after it: the full data give s0 a label that the development data cannot.
    spurious = (Onset(subject_id="s0", id="x", date="2023-06-23", recorded_at="2023-06-23T08:00:00Z",
                      utc_offset_minutes=0, certainty="confirmed"),
                Tombstone(subject_id="s0", id="x", revision=2, recorded_at="2024-02-01T08:00:00Z",
                          utc_offset_minutes=0, target_kind="onset"))
    leaky_data = CycleDataset(events=data.events + spurious)
    leaky = cases(leaky_data, queries, "2024-04-01T00:00:00Z")
    assert leaky == cases(data, queries, "2024-04-01T00:00:00Z")  # the deletion restored the label
    assert not in_test_group(STRICT, "s0")
    for split in (RETURNING, STRICT):
        with pytest.raises(InputError, match="development-case-not-rebuilt"):
            check(split, leaky_data, leaky[:1], "2024-04-01T00:00:00Z")
    known = BenchmarkSplit(scenario="returning", calendar_cutoff=earlier[0].outcome_known_at)
    with pytest.raises(InputError, match="development-case-not-rebuilt"):  # known at the cutoff is too late
        check(known, data, earlier[:1], labels_cutoff)


def test_a_development_case_whose_label_was_revised_after_the_cutoff_is_refused():
    data, queries = cohort(1, anchor="2023-06-01")
    onset = next(e for e in data.events if e.kind == "onset" and e.id == "o5")
    revised = onset.model_copy(update={"revision": 2, "date": "2023-06-27", "recorded_at": "2024-02-01T08:00:00Z"})
    later = CycleDataset(events=data.events + (revised,))
    built = cases(later, queries, "2024-04-01T00:00:00Z")
    assert [c.outcome_date for c in built] == ["2023-06-27"]  # one case either way, with another date
    with pytest.raises(InputError, match="development-case-uses-held-out-data"):
        check(RETURNING, later, built, "2024-04-01T00:00:00Z")


def test_development_cases_of_several_cohorts_and_kinds_are_rebuilt_as_given():
    data, queries = cohort(3, anchor="2023-06-01")
    labels_cutoff = "2023-09-01T00:00:00Z"
    mixed = tuple(build_cases(data, (q,), spec=LandmarkSpec(), labels_cutoff=labels_cutoff, data_kind=kind,
                              cohort=name).cases[0]
                  for q, kind, name in zip(queries, ("synthetic", "observational", "synthetic"), ("a", "b", "c")))
    check(RETURNING, data, mixed, labels_cutoff)


def test_splits_given_as_plain_json_objects_work_everywhere():
    data, queries = cohort(3)
    plain = {"scenario": "returning", "calendar_cutoff": "2024-01-15T16:00:00+08:00"}
    assert development_data(plain, data) == development_data(RETURNING, data)
    assert in_test_group(plain, "s0")
    check_test_queries(plain, data, queries)
    old, old_queries = cohort(1, anchor="2023-06-01")
    check_development_cases(plain, old, cases(old, old_queries, "2023-09-01T00:00:00Z"), spec=LandmarkSpec(),
                            labels_cutoff="2023-09-01T00:00:00Z")


@pytest.mark.parametrize("fields,code", [
    ({"scenario": "new-subject", "seed": "k5"}, "test_share_for_scenario"),
    ({"scenario": "new-subject", "test_share": THIRD}, "seed_for_scenario"),
    ({"scenario": "new-subject", "seed": "k5", "test_share": THIRD, "calendar_cutoff": CUTOFF}, "calendar_cutoff_for_scenario"),
    ({"scenario": "returning"}, "calendar_cutoff_for_scenario"),
    ({"scenario": "returning", "calendar_cutoff": CUTOFF, "seed": "k5"}, "seed_for_scenario"),
    ({"scenario": "returning", "calendar_cutoff": CUTOFF, "test_share": THIRD}, "test_share_for_scenario"),
    ({"scenario": "strict", "seed": "k5", "test_share": THIRD}, "calendar_cutoff_for_scenario"),
    ({"scenario": "new-subject", "seed": "k5", "test_share": Probability.from_fraction(Fraction(0))}, "test_share_not_strictly_inside"),
    ({"scenario": "new-subject", "seed": "k5", "test_share": Probability.from_fraction(Fraction(1))}, "test_share_not_strictly_inside"),
])
def test_a_split_names_exactly_what_its_scenario_uses(fields, code):
    with pytest.raises(ValidationError, match=code):
        BenchmarkSplit.model_validate(fields)


def test_the_calendar_cutoff_is_normalized_so_text_order_is_time_order():
    split = BenchmarkSplit(scenario="returning", calendar_cutoff="2024-01-15T16:00:00+08:00")
    assert split.calendar_cutoff == CUTOFF


def test_arguments_are_validated_as_input_errors():
    data, queries = cohort(1)
    with pytest.raises(InputError):
        development_data(NEW, {"events": "no"})
    with pytest.raises(InputError):
        check_test_queries(NEW, data, ({"subject_id": "s0"},))
    with pytest.raises(InputError, match="invalid_queries"):
        check_test_queries(NEW, data, None)
    for bad in (None, 5, {}, ({"landmark": None},)):
        with pytest.raises(InputError, match="invalid_cases"):
            check(NEW, data, bad, "2024-04-01T00:00:00Z")
    with pytest.raises(InputError, match="invalid_labels_cutoff"):  # checked with no cases too
        check(NEW, data, (), "garbage")
    with pytest.raises(InputError):
        check_development_cases(NEW, data, (), spec=None, labels_cutoff="2024-04-01T00:00:00Z")
    with pytest.raises(InputError):
        development_data({"scenario": "nobody"}, data)
    for bad in (7, "", "a b", "s\ud800"):
        with pytest.raises(InputError, match="invalid_subject_id"):
            in_test_group(NEW, bad)
