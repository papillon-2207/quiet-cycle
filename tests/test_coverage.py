from fractions import Fraction

import pytest

from quietcycle.dates import MAX_DATE, MIN_DATE
from quietcycle.errors import InputError
from quietcycle.learning import coverage
from quietcycle.learning.coverage import coverage_bounds, interval_status

LONGEST = (MAX_DATE - MIN_DATE).days
TOO_LONG = LONGEST + 1


def status(lower, upper, interval):
    """The status, or the code of the refusal, so that a wrong refusal fails an assertion."""
    try:
        return interval_status(lower, upper, interval)
    except InputError as error:
        return error.code


def enumerated(lower, upper, interval):
    """Every length the labels allow, checked one by one. No interval below reaches past day 9, so a
    right-censored outcome only needs lengths up to 12."""
    allowed = range(lower, (12 if upper is None else upper) + 1)
    inside = [interval is None or interval[0] <= n <= interval[1] for n in allowed]
    return "covered" if all(inside) else "missed" if not any(inside) else "undetermined"


def test_the_status_matches_every_length_the_labels_allow():
    intervals = [None] + [(a, b) for a in range(1, 10) for b in range(a, 10)]
    for lower in range(1, 9):
        for upper in [None, *range(lower, 9)]:
            for interval in intervals:
                assert interval_status(lower, upper, interval) == enumerated(lower, upper, interval), (lower, upper, interval)


def test_a_finite_interval_never_certainly_covers_a_right_censored_outcome():
    assert interval_status(20, None, (18, 40)) == "undetermined"
    assert interval_status(20, None, (10, 19)) == "missed"
    assert interval_status(20, None, None) == "covered"
    assert interval_status(28, 28, (25, 30)) == "covered"
    assert interval_status(27, 31, (25, 30)) == "undetermined"
    assert interval_status(31, 35, (25, 30)) == "missed"
    assert interval_status(20, 24, (25, 30)) == "missed"


def test_the_counts_bound_coverage_and_give_the_finite_width():
    result = coverage_bounds((
        (28, 28, (25, 30)),    # covered, 6 days
        (27, 31, (25, 30)),    # undetermined, 6 days
        (20, None, (18, 40)),  # undetermined, 23 days
        (31, 35, (25, 29)),    # missed, 5 days
        (40, None, None),      # covered, unbounded
    ))
    assert (result.cases, result.covered, result.missed, result.undetermined, result.unbounded) == (5, 2, 1, 2, 1)
    assert (result.lower, result.upper) == (Fraction(2, 5), Fraction(4, 5))
    assert result.mean_finite_width == Fraction(6 + 6 + 23 + 5, 4)


def test_no_cases_give_no_rates():
    result = coverage_bounds(())
    assert (result.cases, result.lower, result.upper, result.mean_finite_width) == (0, None, None, None)


def test_only_unbounded_intervals_have_no_width():
    result = coverage_bounds(((5, None, None), (3, 4, None)))
    assert (result.unbounded, result.mean_finite_width, result.lower) == (2, None, Fraction(1))


@pytest.mark.parametrize("interval", [(1, 9), None])
@pytest.mark.parametrize("bounds", [(0, None), (True, None), (5, 4), (5, 2.0), (3.0, 4), (1, 0), (3, 4.0),
                                    (3, True), (TOO_LONG, None), (5, TOO_LONG)])
def test_invalid_outcome_bounds_are_refused(bounds, interval):
    with pytest.raises(InputError) as caught:
        interval_status(*bounds, interval)
    assert caught.value.code == "invalid_bounds"


def test_lengths_past_the_last_forecast_day_are_checked_too():
    # outcome_bounds can give lengths past survival.MAX_DAY; any two dates' distance is accepted.
    assert interval_status(1001, None, (25, 30)) == "missed"
    assert interval_status(20, 1200, (25, 30)) == "undetermined"
    assert status(LONGEST, LONGEST, (1, LONGEST)) == "covered"


@pytest.mark.parametrize("interval", [(3, 2), (0, 4), [1, 2], (1, 2, 3), (1, True), (1.0, 2), "12", (5, TOO_LONG)])
def test_invalid_intervals_are_refused(interval):
    with pytest.raises(InputError) as caught:
        interval_status(1, 5, interval)
    assert caught.value.code == "invalid_interval"


@pytest.mark.parametrize("cases", [[(1, 2, None)], ((1, 2),), ([1, 2, None],), "abc"])
def test_cases_must_be_a_tuple_of_triples(cases):
    with pytest.raises(InputError) as caught:
        coverage_bounds(cases)
    assert caught.value.code == "invalid_cases"


def test_too_many_cases_are_refused_before_any_is_read(monkeypatch):
    monkeypatch.setattr(coverage, "MAX_CASES", 3)
    try:
        assert coverage_bounds(((1, 1, None),) * 3).cases == 3
    except InputError as error:
        pytest.fail(f"three cases at the limit were refused: {error.code}")
    with pytest.raises(InputError) as caught:
        coverage_bounds(((1, 1, None),) * 3 + (("not", "a", "case"),))
    assert caught.value.code == "too_many_cases"
