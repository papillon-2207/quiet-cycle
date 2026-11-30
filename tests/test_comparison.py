import math
import random
from fractions import Fraction
from hashlib import shake_256

import pytest

from quietcycle.errors import InputError
from quietcycle.learning import comparison
from quietcycle.learning.comparison import paired_bootstrap

# Four people with different numbers of cases; one difference comes from a float, so the
# common denominator mixes a power of two with small integers.
DIFFERENCES = (
    ("p1", Fraction(1, 3)), ("p1", Fraction(-1)), ("p2", Fraction(2)),
    ("p3", Fraction(0.1)), ("p3", Fraction(1, 7)), ("p3", Fraction(-5, 2)), ("p4", Fraction(0)),
)
# Thirty people with scattered means, so that neighbouring replicate means differ.
_rng = random.Random(5)
PINNED_LOWER, PINNED_UPPER = Fraction(-231785260822001527, 504403158265495552), Fraction(1)
SCATTERED = tuple((f"q{i}", Fraction(_rng.randrange(-10**6, 10**6), 997)) for i in range(30))


def reference(differences, replicates, seed):
    """The documented procedure, written out again: people sorted by identifier, each replaced by
    their mean; replicate r reads n 8-byte words of SHAKE-256 over the domain tag, the seed, a zero
    byte and r, and draw j is word j mod n; the percentile interval takes the ceil(B(1 - level)/2)-th
    and ceil(B(1 + level)/2)-th smallest replicate means."""
    people = sorted({s for s, _ in differences})
    means = [Fraction(sum((d for s, d in differences if s == p), Fraction()), sum(s == p for s, _ in differences))
             for p in people]
    n = len(means)
    key = b"quietcycle-paired-bootstrap-v1\x00" + seed.encode() + b"\x00"
    replicate_means = []
    for r in range(replicates):
        words = shake_256(key + r.to_bytes(8, "big")).digest(8 * n)
        drawn = [means[int.from_bytes(words[8 * j:8 * j + 8], "big") % n] for j in range(n)]
        replicate_means.append(sum(drawn, Fraction()) / n)
    return sorted(replicate_means)


@pytest.mark.parametrize("differences,seed,replicates,level", [
    (DIFFERENCES, "k5", 400, Fraction(9, 10)), (DIFFERENCES, "other-seed", 333, Fraction(4, 5)),
    (SCATTERED, "k5", 401, Fraction(19, 20)),
])
def test_the_interval_follows_the_documented_draws_and_percentiles(differences, seed, replicates, level):
    result = paired_bootstrap(differences, replicates=replicates, level=level, seed=seed)
    means = reference(differences, replicates, seed)
    low, high = math.ceil(replicates * (1 - level) / 2) - 1, math.ceil(replicates * (1 + level) / 2) - 1
    assert (result.lower, result.upper) == (means[low], means[high])
    assert result.lower < result.upper
    if differences is SCATTERED:  # an index one off would give another value
        assert len({means[low - 1], means[low], means[low + 1]}) == len({means[high - 1], means[high], means[high + 1]}) == 3


def test_one_person_gives_their_mean_in_every_replicate():
    result = paired_bootstrap((("a", Fraction(1)), ("a", Fraction(2))), replicates=50, level=Fraction(9, 10), seed="s")
    assert (result.subjects, result.cases) == (1, 2)
    assert result.mean_difference == result.lower == result.upper == Fraction(3, 2)


def test_people_are_resampled_not_cases():
    # Three cases from b weigh as much as one from a: the mean is 1/2, not 3/4.
    many = (("a", Fraction(0)), ("b", Fraction(1)), ("b", Fraction(1)), ("b", Fraction(1)))
    one = (("a", Fraction(0)), ("b", Fraction(1)))
    result = paired_bootstrap(many, replicates=200, level=Fraction(9, 10), seed="s")
    assert result.mean_difference == Fraction(1, 2)
    assert (result.subjects, result.cases) == (2, 4)
    single = paired_bootstrap(one, replicates=200, level=Fraction(9, 10), seed="s")
    assert (result.lower, result.upper) == (single.lower, single.upper) == (0, 1)


def test_the_order_of_the_cases_changes_nothing():
    shuffled = list(DIFFERENCES)
    random.Random(7).shuffle(shuffled)
    assert list(dict.fromkeys(s for s, _ in shuffled)) != ["p1", "p2", "p3", "p4"]
    assert paired_bootstrap(tuple(shuffled), replicates=300, level=Fraction(9, 10), seed="k5") == \
        paired_bootstrap(DIFFERENCES, replicates=300, level=Fraction(9, 10), seed="k5")


def test_people_are_counted_by_which_model_scored_lower_on_average():
    # p1 -1/3, p2 2, p3 about -0.75, p4 0: a negative difference means model A scored lower.
    result = paired_bootstrap(DIFFERENCES, replicates=10, level=Fraction(1, 2), seed="s")
    assert (result.a_better, result.b_better, result.ties) == (2, 1, 1)
    assert result.mean_difference == (Fraction(-1, 3) + 2 + (Fraction(0.1) + Fraction(1, 7) - Fraction(5, 2)) / 3) / 4


@pytest.mark.parametrize("differences", [
    (), [("a", Fraction(1))], (("a", 1.0),), (("a", 1),), (("", Fraction(1)),), ((1, Fraction(1)),),
    (("a", Fraction(1), "x"),), (("p1 ", Fraction(1)),), (("a" * 97, Fraction(1)),), (("p\ud800", Fraction(1)),),
])
def test_differences_must_be_identified_people_with_exact_fractions(differences):
    with pytest.raises(InputError, match="invalid_differences"):
        paired_bootstrap(differences, replicates=20, level=Fraction(9, 10), seed="s")


@pytest.mark.parametrize("arguments,code", [
    ({"replicates": 0}, "invalid_replicates"), ({"replicates": True}, "invalid_replicates"),
    ({"replicates": 20.0}, "invalid_replicates"),
    ({"level": Fraction(0)}, "invalid_level"), ({"level": Fraction(1)}, "invalid_level"), ({"level": 0.9}, "invalid_level"),
    ({"level": Fraction(1, 2 ** 6800)}, "invalid_level"),
    ({"seed": ""}, "invalid_seed"), ({"seed": "a b"}, "invalid_seed"), ({"seed": "s\ud800"}, "invalid_seed"),
    ({"seed": b"s"}, "invalid_seed"), ({"replicates": 19}, "too_few_replicates"),
])
def test_invalid_settings_are_input_errors(arguments, code):
    settings = {"replicates": 20, "level": Fraction(9, 10), "seed": "s", **arguments}
    with pytest.raises(InputError, match=code):
        paired_bootstrap(DIFFERENCES, **settings)


def test_the_longest_identifier_and_the_most_precise_level_are_accepted():
    longest = (("a" * 96, Fraction(1)), ("b", Fraction(0)))
    assert paired_bootstrap(longest, replicates=4, level=Fraction(1, 2), seed="s" * 96).subjects == 2
    assert paired_bootstrap(DIFFERENCES, replicates=4, level=Fraction(1, 2 ** 6799), seed="s").level.denominator == 2 ** 6799


def test_twenty_replicates_reach_a_ninety_percent_interval():
    # B(1 - level)/2 = 1: the lower end is the smallest replicate, and the level asks for no less.
    assert paired_bootstrap(DIFFERENCES, replicates=20, level=Fraction(9, 10), seed="s").replicates == 20


def test_the_budgets_are_inclusive_and_checked_before_any_draw(monkeypatch):
    monkeypatch.setattr(comparison, "MAX_DRAWS", 40)  # four people
    assert paired_bootstrap(DIFFERENCES, replicates=10, level=Fraction(1, 2), seed="s").replicates == 10

    def no_draws(*_):
        raise AssertionError("drew before checking the budget")
    monkeypatch.setattr(comparison, "shake_256", no_draws)
    with pytest.raises(AssertionError, match="drew"):  # the patch does stop a run that draws
        paired_bootstrap(DIFFERENCES, replicates=10, level=Fraction(1, 2), seed="s")
    with pytest.raises(InputError, match="bootstrap_budget"):
        paired_bootstrap(DIFFERENCES, replicates=11, level=Fraction(1, 2), seed="s")
    monkeypatch.setattr(comparison, "MAX_CASES", 7)
    with pytest.raises(AssertionError, match="drew"):  # seven cases are allowed
        paired_bootstrap(DIFFERENCES, replicates=4, level=Fraction(1, 2), seed="s")
    with pytest.raises(InputError, match="too_many_cases"):
        paired_bootstrap(DIFFERENCES + (("p5", Fraction(1)),), replicates=4, level=Fraction(1, 2), seed="s")
    with pytest.raises(InputError, match="differences_too_precise"):
        paired_bootstrap((("a", Fraction(1, 3)), ("b", Fraction(2 ** 6798))), replicates=4, level=Fraction(1, 2), seed="s")


@pytest.mark.parametrize("differences,accepted", [
    ((("a", Fraction(2 ** 6799)),), True),                       # 6,800 bits, the budget
    ((("a", Fraction(2 ** 6800)),), False),
    ((("a", Fraction(1, 2 ** 6799)),), True),
    ((("a", Fraction(1, 2 ** 6799)), ("b", Fraction(0))), False),  # the mean over two people needs 6,801
    ((("a", Fraction(2 ** 6799)), ("a", Fraction(2 ** 6799))), False),  # a person's sum outgrows it
])
def test_the_precision_budget_bounds_every_input_sum_and_result(differences, accepted):
    def run():
        return paired_bootstrap(differences, replicates=4, level=Fraction(1, 2), seed="s")
    if accepted:
        assert run().mean_difference == differences[0][1]
    else:
        with pytest.raises(InputError, match="differences_too_precise"):
            run()


def test_a_person_whose_sum_outgrows_the_budget_is_refused_before_later_cases_are_read():
    primes = [p for p in range(2, 20000) if all(p % q for q in range(2, int(p ** 0.5) + 1))][:900]
    one_person = tuple(("a", Fraction(1, p)) for p in primes) + (("not an identifier", Fraction(0)),)
    with pytest.raises(InputError, match="differences_too_precise"):
        paired_bootstrap(one_person, replicates=4, level=Fraction(1, 2), seed="s")


def test_whether_a_person_fits_the_budget_does_not_depend_on_the_order_of_their_cases():
    # Two coprime denominators of about 3,500 bits each: x and -x cancel, but the bound does not.
    p, q = 2 ** 3500 + 1, 3 ** 2200 + 2
    assert math.gcd(p, q) == 1 and (p * q).bit_length() > 6800
    x, y = Fraction(1, p), Fraction(1, q)
    big = Fraction(2 ** 6799)  # fits alone; two of them, ignoring signs, do not
    # A large numerator first, a larger denominator later: the earlier size must be rescaled.
    wide, fine = Fraction(2 ** 6100), Fraction(1, 2 ** 800)
    for order in ((x, y, -x), (x, -x, y), (y, x, -x), (big, big, -big), (big, -big, big),
                  (wide, -wide, fine), (fine, wide, -wide)):
        with pytest.raises(InputError, match="differences_too_precise"):
            paired_bootstrap(tuple(("a", v) for v in order), replicates=4, level=Fraction(1, 2), seed="s")
    # The same large denominator three times keeps the bound at one denominator.
    assert paired_bootstrap((("a", x), ("a", x), ("a", x)), replicates=4, level=Fraction(1, 2), seed="s").mean_difference == x


def test_coprime_denominators_are_refused_as_soon_as_they_outgrow_the_budget(monkeypatch):
    primes = [p for p in range(2, 20000) if all(p % q for q in range(2, int(p ** 0.5) + 1))][:900]
    product, first_over = 1, None
    for i, p in enumerate(primes):
        product *= p
        if first_over is None and product.bit_length() > 6800:
            first_over = i
    seen, lcm = [], math.lcm
    monkeypatch.setattr(comparison.math, "lcm", lambda a, b: seen.append(b) or lcm(a, b))
    with pytest.raises(InputError, match="differences_too_precise"):
        paired_bootstrap(tuple((f"p{i:04d}", Fraction(1, p)) for i, p in enumerate(primes)), replicates=4,
                         level=Fraction(1, 2), seed="s")
    assert first_over < 899 and seen[-1] == primes[first_over]  # the last lcm taken is the one that overflowed


def test_a_pinned_result_catches_any_change_in_the_draws():
    result = paired_bootstrap(DIFFERENCES, replicates=400, level=Fraction(9, 10), seed="k5")
    assert (result.lower, result.upper) == (PINNED_LOWER, PINNED_UPPER)
