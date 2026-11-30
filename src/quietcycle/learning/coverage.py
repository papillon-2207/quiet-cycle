"""Exploratory coverage of prediction intervals against censored outcomes.

Lengths count days from the anchor onset, as LabelledCase.length and outcome_bounds do; any length
from 1 to the number of days between the first and last supported dates is accepted. An interval is
a range of lengths, first to last inclusive, or None when it is unbounded; an interval of dates
converts with day_difference(date, landmark.anchor_date). The labels may allow a range of lengths
rather than one; for a right-censored outcome, every length from its lower bound on. Whether the
interval held the outcome can then be unknown, so each case is covered (every allowed length is
inside), missed (none is) or undetermined. Over the cases passed in, the counts bound the coverage
from below and above without any assumption about why an outcome was censored. A case that
outcome_bounds refuses, and a model's abstention, have to be counted by the caller: leaving them out
can move both bounds. An unbounded interval covers every case and is counted, not given a width.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from ..dates import MAX_DATE, MIN_DATE
from ..errors import InputError

MAX_CASES = 100_000
MAX_LENGTH = (MAX_DATE - MIN_DATE).days  # no two supported dates are further apart
Status = Literal["covered", "missed", "undetermined"]


def _length(value: object) -> bool:
    return type(value) is int and 1 <= value <= MAX_LENGTH


def interval_status(lower: int, upper: int | None, interval: tuple[int, int] | None) -> Status:
    """Whether the interval holds every length from lower to upper (None: no upper bound), none, or
    some only."""
    if not _length(lower) or (upper is not None and (not _length(upper) or upper < lower)):
        raise InputError("invalid_bounds")
    if interval is None:
        return "covered"
    if (type(interval) is not tuple or len(interval) != 2 or not all(_length(v) for v in interval)
            or interval[1] < interval[0]):
        raise InputError("invalid_interval")
    first, last = interval
    if last < lower or (upper is not None and upper < first):
        return "missed"
    if upper is not None and first <= lower and upper <= last:
        return "covered"
    return "undetermined"


@dataclass(frozen=True)
class CoverageBounds:
    cases: int
    covered: int
    missed: int
    undetermined: int
    unbounded: int
    mean_finite_width: Fraction | None  # days, over the bounded intervals only

    @property
    def lower(self) -> Fraction | None:
        return Fraction(self.covered, self.cases) if self.cases else None

    @property
    def upper(self) -> Fraction | None:
        return Fraction(self.covered + self.undetermined, self.cases) if self.cases else None


def coverage_bounds(cases: tuple[tuple[int, int | None, tuple[int, int] | None], ...]) -> CoverageBounds:
    """Count the cases each way. A case is (lower, upper, interval), as interval_status takes them."""
    if type(cases) is not tuple:
        raise InputError("invalid_cases")
    if len(cases) > MAX_CASES:
        raise InputError("too_many_cases")
    if not all(type(c) is tuple and len(c) == 3 for c in cases):
        raise InputError("invalid_cases")
    counts = {"covered": 0, "missed": 0, "undetermined": 0}
    widths: list[int] = []
    for lower, upper, interval in cases:
        counts[interval_status(lower, upper, interval)] += 1
        if interval is not None:
            widths.append(interval[1] - interval[0] + 1)
    return CoverageBounds(len(cases), counts["covered"], counts["missed"], counts["undetermined"],
                          len(cases) - len(widths), Fraction(sum(widths), len(widths)) if widths else None)
