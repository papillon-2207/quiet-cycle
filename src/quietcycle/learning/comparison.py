"""Paired comparison of two models scored on the same cases, resampling people rather than cases.

One person's cycles are not independent, so people, not cases, are drawn with replacement. Each person
counts once: the statistic is the mean over people of each person's mean difference, which can differ
from the mean over cases, even in sign. Scores are losses: a negative difference favours model A.

The arithmetic is exact, and the same inputs give the same result on every platform and Python
version. The draws come from SHAKE-256, not the random module, whose integer sampling is not promised
to stay the same across versions. People are sorted by identifier, in Python's string order. Replicate
r reads n 8-byte big-endian words of SHAKE-256 over the bytes b"quietcycle-paired-bootstrap-v1\\x00",
the seed, a zero byte and r as 8 big-endian bytes; draw j is word j mod n, so a person's chance of
each draw differs from 1/n by less than 2**-64.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from hashlib import shake_256

from ..errors import InputError
from .survival import PRECISION_BITS, _bits

MAX_CASES = 100_000
MAX_DRAWS = 10_000_000  # people times replicates
_DOMAIN = b"quietcycle-paired-bootstrap-v1\x00"


@dataclass(frozen=True)
class PairedComparison:
    subjects: int
    cases: int
    mean_difference: Fraction  # over people, of each person's mean difference
    lower: Fraction
    upper: Fraction
    level: Fraction
    replicates: int
    a_better: int  # people whose mean difference is below zero
    b_better: int
    ties: int


def _identifier(value: object) -> bool:
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}", value) is not None


def _person_means(differences: tuple[tuple[str, Fraction], ...]) -> list[Fraction]:
    if type(differences) is not tuple or not differences:
        raise InputError("invalid_differences")
    if len(differences) > MAX_CASES:
        raise InputError("too_many_cases")
    totals: dict[str, tuple[Fraction, int, int, int]] = {}
    for item in differences:
        if type(item) is not tuple or len(item) != 2 or not _identifier(item[0]) or type(item[1]) is not Fraction:
            raise InputError("invalid_differences")
        value = item[1]
        total, count, common, size = totals.get(item[0], (Fraction(), 0, 1, 0))
        # The sum's denominator divides common and its numerator is at most size. Both bounds ignore
        # cancellation, so they only grow and a refusal cannot depend on the order of the cases.
        grown = math.lcm(common, value.denominator)
        size = size * (grown // common) + abs(value.numerator) * (grown // value.denominator)
        if max(grown.bit_length(), size.bit_length()) > PRECISION_BITS:
            raise InputError("differences_too_precise")
        totals[item[0]] = (total + value, count + 1, grown, size)
    # Sorted by person, so the order of the cases cannot change the draws.
    return [total / count for _, (total, count, _, _) in sorted(totals.items())]


def paired_bootstrap(differences: tuple[tuple[str, Fraction], ...], *, replicates: int, level: Fraction,
                     seed: str) -> PairedComparison:
    """Per-case differences, score A minus score B, each with its person's identifier. The interval
    is the percentile one: the ceil(B(1 - level)/2)-th and ceil(B(1 + level)/2)-th smallest of the
    B replicate means. B(1 - level)/2 must be at least 1, or the level would ask for a tail smaller
    than one replicate."""
    if type(replicates) is not int or replicates < 1:
        raise InputError("invalid_replicates")
    if type(level) is not Fraction or not 0 < level < 1 or _bits(level) > PRECISION_BITS:
        raise InputError("invalid_level")
    if not _identifier(seed):
        raise InputError("invalid_seed")
    if replicates * (1 - level) / 2 < 1:
        raise InputError("too_few_replicates")
    means = _person_means(differences)
    n = len(means)
    if n * replicates > MAX_DRAWS:
        raise InputError("bootstrap_budget")
    # Over one common denominator, every replicate sum is an integer.
    common = 1
    for m in means:
        common = math.lcm(common, m.denominator)
        if common.bit_length() > PRECISION_BITS:
            raise InputError("differences_too_precise")
    scaled = [m.numerator * (common // m.denominator) for m in means]
    # A replicate mean is S / (n common) with |S| <= n max|scaled|, so these bound every result.
    if max((n * common).bit_length(), (n * max(abs(a) for a in scaled)).bit_length()) > PRECISION_BITS:
        raise InputError("differences_too_precise")
    key = _DOMAIN + seed.encode() + b"\x00"
    sums = []
    for r in range(replicates):
        words = shake_256(key + r.to_bytes(8, "big")).digest(8 * n)
        sums.append(sum(scaled[int.from_bytes(words[i:i + 8], "big") % n] for i in range(0, 8 * n, 8)))
    sums.sort()

    def percentile(p: Fraction) -> Fraction:
        return Fraction(sums[math.ceil(p * replicates) - 1], n * common)

    return PairedComparison(subjects=n, cases=len(differences), mean_difference=sum(means, Fraction()) / n,
                            lower=percentile((1 - level) / 2), upper=percentile((1 + level) / 2), level=level,
                            replicates=replicates, a_better=sum(m < 0 for m in means),
                            b_better=sum(m > 0 for m in means), ties=sum(m == 0 for m in means))
