"""Score a daily forecast against what the labels allow: a lower and an optional upper cycle length.

outcome_probability is exact. log_score is minus its natural logarithm, a float: the logarithm of a
rational number other than 1 is irrational, so the score leaves the exact backend here. Its last
bits can differ across platforms, as the C library's log can.

The censored log score assumes that when the person stopped reporting, for a right-censored outcome,
or when they looked, for an interval-censored one, does not depend on L; it is proper under that
assumption, which the data cannot check. log_score cannot divide a forecast's residual mass among
days. tail_log_score can: each day after the forecast's last has the same hazard, part of the model,
so every length has a probability and no bounds need coarsening, which could make the score
improper. A benchmark is to score with it.
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..errors import InputError
from .coverage import MAX_LENGTH
from .survival import MAX_DAY, DailyForecast, _valid

MAX_TAIL_BITS = 32  # of the tail hazard's denominator, which bounds its numerator too


def _valid_day(value: object) -> bool:
    return type(value) is int and 1 <= value <= MAX_DAY


def outcome_probability(forecast: DailyForecast, lower: int, upper: int | None) -> Fraction:
    """P(lower <= L <= upper) under the forecast; upper None means no upper bound, so the residual
    counts. Bounds that would divide a nonzero residual mass among days are refused."""
    forecast = _valid(DailyForecast, forecast, "invalid_forecast")
    # Without an upper bound, lower = MAX_DAY + 1 asks for L > MAX_DAY, which a residual can answer.
    if (not (_valid_day(lower) or (upper is None and lower == MAX_DAY + 1 and type(lower) is int))
            or (upper is not None and (not _valid_day(upper) or upper < lower))):
        raise InputError("invalid_bounds")
    if upper is not None and upper < forecast.elapsed_day:
        raise InputError("outcome_before_forecast")
    residual = forecast.residual_mass.as_fraction()
    last = forecast.elapsed_day + len(forecast.points) - 1
    if residual and (lower - 1 if upper is None else upper) > last:
        raise InputError("outcome_beyond_forecast")
    inside = sum((p.mass.as_fraction() for p in forecast.points
                  if lower <= p.cycle_length and (upper is None or p.cycle_length <= upper)), Fraction())
    return inside + (residual if upper is None else 0)


def log_score(forecast: DailyForecast, lower: int, upper: int | None) -> float:
    """-log P(lower <= L <= upper); infinite when the forecast gave the outcome no mass."""
    probability = outcome_probability(forecast, lower, upper)
    if probability == 0:
        return math.inf
    return _minus_log(probability.numerator, probability.denominator)


def _minus_log(numerator: int, denominator: int) -> float:
    """-log(numerator / denominator) for a probability above 0; the integers need not be reduced."""
    if 2 * numerator > denominator:
        # denominator - numerator is exact and int / int rounds once, so a tiny score stays accurate.
        return -math.log1p(-((denominator - numerator) / denominator))
    if numerator << 1022 >= denominator:
        return -math.log(numerator / denominator)
    # Below the smallest normal float. Scale the ratio by a power of two to near 1 first: the difference
    # of the integers' own logarithms would cancel most of their digits.
    shift = denominator.bit_length() - numerator.bit_length()
    return shift * math.log(2) - math.log((numerator << shift) / denominator)


def _valid_length(value: object) -> bool:
    return type(value) is int and 1 <= value <= MAX_LENGTH


def tail_log_score(forecast: DailyForecast, tail_hazard: Fraction, lower: int, upper: int | None) -> float:
    """-log P(lower <= L <= upper) when each day after the forecast's last has hazard tail_hazard, so
    the residual mass spreads geometrically over all later lengths. The forecast must give a mass to
    each of its days and to the residual; the score is then finite. Exact until the final division and
    logarithm. The longest lengths with a 32-bit tail hazard take about a second."""
    forecast = _valid(DailyForecast, forecast, "invalid_forecast")
    if (type(tail_hazard) is not Fraction or not 0 < tail_hazard < 1
            or tail_hazard.denominator.bit_length() > MAX_TAIL_BITS):
        raise InputError("invalid_tail_hazard")
    if not _valid_length(lower) or (upper is not None and (not _valid_length(upper) or upper < lower)):
        raise InputError("invalid_bounds")
    if upper is not None and upper < forecast.elapsed_day:
        raise InputError("outcome_before_forecast")
    residual = forecast.residual_mass.as_fraction()
    if residual == 0 or any(p.mass.as_fraction() == 0 for p in forecast.points):
        raise InputError("forecast_without_support")
    head = sum((p.mass.as_fraction() for p in forecast.points
                if lower <= p.cycle_length and (upper is None or p.cycle_length <= upper)), Fraction())
    # After the last day, P(L >= last + 1 + m) = residual * (q / d)**m: whole powers, not Fractions,
    # whose reductions would take seconds for the longest lengths.
    last = forecast.elapsed_day + len(forecast.points) - 1
    d = tail_hazard.denominator
    q = d - tail_hazard.numerator
    first = max(lower, last + 1) - last - 1
    if upper is None:
        tail, scale = q**first, d**first
    elif upper <= last:
        tail, scale = 0, 1
    else:
        tail, scale = q**first * d**(upper - last - first) - q**(upper - last), d**(upper - last)
    return _minus_log(head.numerator * residual.denominator * scale + residual.numerator * tail * head.denominator,
                      head.denominator * residual.denominator * scale)
