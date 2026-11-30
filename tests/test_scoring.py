import math
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from quietcycle.errors import InputError
from quietcycle.learning.coverage import MAX_LENGTH
from quietcycle.learning.scoring import log_score, outcome_probability, tail_log_score
from quietcycle.learning.survival import DailyForecast, from_hazards

# P(L = 20) = 1/2, P(L = 21) = 1/6, residual P(L > 21) = 1/3.
FORECAST = from_hazards(20, (Fraction(1, 2), Fraction(1, 3)))


@pytest.mark.parametrize("lower,upper,expected", [
    (20, 20, Fraction(1, 2)), (21, 21, Fraction(1, 6)),        # exact
    (21, None, Fraction(1, 2)), (22, None, Fraction(1, 3)),    # right-censored: the residual counts
    (20, 21, Fraction(2, 3)), (5, 21, Fraction(2, 3)),         # interval; the forecast holds no mass before day 20
    (5, None, Fraction(1)),
])
def test_the_probability_of_what_the_labels_allow(lower, upper, expected):
    assert outcome_probability(FORECAST, lower, upper) == expected


@pytest.mark.parametrize("lower,upper", [(22, 22), (21, 22), (23, None)])
def test_bounds_that_split_the_residual_are_refused(lower, upper):
    # The residual covers every day after 21 and no onset at all, so no part of it belongs to one day.
    with pytest.raises(InputError, match="outcome_beyond_forecast"):
        outcome_probability(FORECAST, lower, upper)


def test_a_forecast_without_residual_mass_scores_any_later_outcome():
    certain = from_hazards(20, (Fraction(1, 2), Fraction(1)))
    assert [outcome_probability(certain, *b) for b in ((20, 30), (23, None), (22, 22))] == [1, 0, 0]
    empty = from_hazards(20, ())
    assert outcome_probability(empty, 20, None) == 1
    with pytest.raises(InputError, match="outcome_beyond_forecast"):
        outcome_probability(empty, 20, 20)


def test_an_outcome_before_the_forecast_day_contradicts_it():
    with pytest.raises(InputError, match="outcome_before_forecast"):
        outcome_probability(FORECAST, 5, 19)


def test_an_unvalidated_forecast_is_refused():
    with pytest.raises(InputError, match="invalid_forecast"):
        outcome_probability(DailyForecast.model_construct(elapsed_day=20, points=(), residual_mass=None), 20, None)


@pytest.mark.parametrize("lower,upper", [(0, None), (21, 20), (True, None), (20, 20.0), (1002, None), (1001, 1001), (20, 1001)])
def test_invalid_bounds(lower, upper):
    with pytest.raises(InputError, match="invalid_bounds"):
        outcome_probability(FORECAST, lower, upper)


def test_log_score_is_minus_the_log_of_that_probability():
    assert math.isclose(log_score(FORECAST, 21, 21), math.log(6), rel_tol=1e-15)
    assert math.isclose(log_score(FORECAST, 22, None), math.log(3), rel_tol=1e-15)
    assert log_score(from_hazards(20, (Fraction(1),)), 21, None) == math.inf


@pytest.mark.parametrize("exponent", [60, 200, 1000])
def test_a_probability_near_one_keeps_its_small_score(exponent):
    # -log(1 - x) is about x for tiny x; subtracting two large logarithms would give 0.
    near_one = from_hazards(1, (Fraction(1, 2**exponent),))
    assert math.isclose(log_score(near_one, 2, None), 2.0**-exponent, rel_tol=1e-12)


def test_the_residual_of_a_thousand_day_forecast_scores_a_cycle_longer_than_that():
    long = from_hazards(1, (Fraction(1, 2),) * 1000)
    assert outcome_probability(long, 1001, None) == Fraction(1, 2**1000)


def test_a_subnormal_probability_keeps_its_score():
    subnormal = from_hazards(1, (1 - Fraction(1, 3 * 2**1072),))
    assert math.isclose(log_score(subnormal, 2, None), 1072 * math.log(2) + math.log(3), rel_tol=1e-12)


def test_a_tiny_probability_still_has_a_finite_score():
    tiny = from_hazards(1, (Fraction(1, 2**2000),))
    assert math.isclose(log_score(tiny, 1, 1), 2000 * math.log(2), rel_tol=1e-12)


def test_the_true_forecast_scores_better_than_a_swapped_one():
    other = from_hazards(20, (Fraction(1, 3), Fraction(1, 2)))
    outcomes = [((20, 20), Fraction(1, 2)), ((21, 21), Fraction(1, 6)), ((22, None), Fraction(1, 3))]

    def expected(forecast):
        return math.fsum(float(q) * log_score(forecast, *bounds) for bounds, q in outcomes)
    assert expected(FORECAST) < expected(other)


# Days 20 to 25 from varied hazards, then a tail hazard of 1/8 each day.
HEAD = tuple(Fraction(1, k) for k in (9, 7, 5, 4, 6, 3))
TAIL = Fraction(1, 8)


def test_the_tail_score_is_the_score_of_the_forecast_written_out_day_by_day():
    short = from_hazards(20, HEAD)
    long = from_hazards(20, HEAD + (TAIL,) * 40)  # days 20 to 65, residual after
    for lower in range(1, 67):  # the written-out forecast can score L >= 66 at most
        for upper in [None, *range(max(lower, 20), 66)]:
            assert tail_log_score(short, TAIL, lower, upper) == log_score(long, lower, upper), (lower, upper)


def test_lengths_far_past_the_forecast_follow_the_geometric_tail():
    forecast = from_hazards(20, HEAD)
    residual = float(forecast.residual_mass.as_fraction())
    for n in (26, 1000, 5000, MAX_LENGTH):
        expected = -(math.log(residual) + (n - 26) * math.log(7 / 8) + math.log(1 / 8))
        assert math.isclose(tail_log_score(forecast, TAIL, n, n), expected, rel_tol=1e-12), n
    assert math.isclose(tail_log_score(forecast, TAIL, 5000, None), -(math.log(residual) + 4974 * math.log(7 / 8)), rel_tol=1e-12)


def test_the_tail_score_rewards_the_true_forecast_whatever_the_reports():
    # Reports through day 29, then at day 45 either an onset ([30, 45]) or no onset ([46, None]).
    # The truth has hazard 1/21 each day from day 30; a rival moves mass from days 30 to 40 to later.
    def expected(head, tail):
        forecast = from_hazards(30, head)
        truth = from_hazards(30, (Fraction(1, 21),) * 30)
        cells = [(30, 45), (46, None)]
        return sum(float(outcome_probability(truth, lower, upper if upper else None)) * tail_log_score(forecast, tail, lower, upper)
                   for lower, upper in cells)
    truth = expected((Fraction(1, 21),) * 11, Fraction(1, 21))
    for rival in [((Fraction(1, 1000),) * 11, Fraction(1, 21)), ((Fraction(1, 21),) * 11, Fraction(1, 50)),
                  ((Fraction(1, 10),) * 11, Fraction(1, 5))]:
        assert truth < expected(*rival)


def test_a_score_needs_a_mass_for_every_day_and_a_tail():
    for forecast in (from_hazards(20, (Fraction(1, 2), Fraction(0), Fraction(1, 2))),  # day 21 has none
                     from_hazards(20, (Fraction(1, 2), Fraction(1)))):                  # nothing after day 21
        with pytest.raises(InputError) as caught:
            tail_log_score(forecast, TAIL, 20, 20)
        assert caught.value.code == "forecast_without_support"
    assert math.isfinite(tail_log_score(from_hazards(20, ()), TAIL, 20, None))  # a tail alone is enough


@pytest.mark.parametrize("hazard", [Fraction(0), Fraction(1), Fraction(3, 2), 0.5, True, Fraction(1, 2**32), Fraction(2**32 - 1, 2**32 + 1)])
def test_an_invalid_tail_hazard_is_refused(hazard):
    with pytest.raises(InputError) as caught:
        tail_log_score(from_hazards(20, HEAD), hazard, 20, 20)
    assert caught.value.code == "invalid_tail_hazard"


def test_a_tail_hazard_of_thirty_two_bits_is_accepted():
    try:
        score = tail_log_score(from_hazards(20, HEAD), Fraction(2**32 - 3, 2**32 - 1), 300, 300)
    except InputError as error:
        pytest.fail(f"refused: {error.code}")
    assert math.isfinite(score)


@pytest.mark.parametrize("lower,upper", [(0, None), (21, 20), (True, None), (20, 20.0), (20.0, None), (20, True),
                                         (MAX_LENGTH + 1, None), (20, MAX_LENGTH + 1)])
def test_invalid_bounds_with_a_tail(lower, upper):
    with pytest.raises(InputError) as caught:
        tail_log_score(from_hazards(20, HEAD), TAIL, lower, upper)
    assert caught.value.code == "invalid_bounds"


def test_an_outcome_before_the_forecast_contradicts_it_with_a_tail_too():
    with pytest.raises(InputError) as caught:
        tail_log_score(from_hazards(20, HEAD), TAIL, 5, 19)
    assert caught.value.code == "outcome_before_forecast"
    assert math.isfinite(tail_log_score(from_hazards(20, HEAD), TAIL, 5, 20))


def test_an_unvalidated_forecast_is_refused_with_a_tail_too():
    with pytest.raises(InputError) as caught:
        tail_log_score(None, TAIL, 20, 20)
    assert caught.value.code == "invalid_forecast"


def test_a_tiny_tail_probability_keeps_its_score_to_the_last_bits():
    # Below the smallest normal float, from integers of some 480,000 bits: subtracting their two
    # logarithms, each near 330,000, would lose hundreds of units in the last place.
    hazard = Fraction(214_748_365, 2**32 - 1)  # about 1/20
    d, q = hazard.denominator, hazard.denominator - hazard.numerator
    lower, upper = 14_995, 15_000
    numerator, denominator = q**(lower - 1) * d**(upper - lower + 1) - q**upper, d**upper
    shift = denominator.bit_length() - numerator.bit_length() + 200
    with localcontext() as context:
        context.prec = 60
        expected = shift * Decimal(2).ln() - Decimal((numerator << shift) // denominator).ln()
    score = tail_log_score(from_hazards(1, ()), hazard, lower, upper)
    assert score > 709  # so the probability is below 2**-1022, the smallest normal float
    assert abs(Decimal(score) - expected) <= Decimal(math.ulp(score)), (score, expected)
