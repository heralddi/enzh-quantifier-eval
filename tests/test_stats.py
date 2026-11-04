import math

import pytest

from analysis.stats import (
    Z95,
    binom_test,
    choose,
    length_normalised,
    sign_test,
    wilson_interval,
)


def test_wilson_closed_form_at_the_boundaries():
    # For k = 0 the upper bound is z^2 / (n + z^2), for k = n the lower bound
    # is n / (n + z^2).
    n = 10
    lo, hi = wilson_interval(0, n)
    assert lo == 0.0
    assert math.isclose(hi, Z95**2 / (n + Z95**2), rel_tol=1e-12)
    lo, hi = wilson_interval(n, n)
    assert hi == 1.0
    assert math.isclose(lo, n / (n + Z95**2), rel_tol=1e-12)


def test_wilson_symmetry_and_coverage():
    lo, hi = wilson_interval(8, 16)
    assert math.isclose(lo + hi, 1.0, rel_tol=1e-12)
    lo3, hi3 = wilson_interval(3, 16)
    lo13, hi13 = wilson_interval(13, 16)
    assert math.isclose(lo3, 1 - hi13, rel_tol=1e-12)
    assert math.isclose(hi3, 1 - lo13, rel_tol=1e-12)
    assert lo13 < 13 / 16 < hi13
    # More data, narrower interval.
    lo_big, hi_big = wilson_interval(130, 160)
    assert hi_big - lo_big < hi13 - lo13
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_binom_test_matches_exact_tails():
    tail = sum(math.comb(16, i) for i in range(13, 17)) / 2**16
    assert math.isclose(binom_test(13, 16), 2 * tail, rel_tol=1e-12)
    assert math.isclose(binom_test(3, 16), 2 * tail, rel_tol=1e-12)
    assert binom_test(8, 16) == 1.0
    assert math.isclose(binom_test(0, 3), 0.25, rel_tol=1e-12)
    # Unequal p: with p = 0.25 and n = 2 the outcome probabilities are
    # 9/16, 6/16 and 1/16.
    assert math.isclose(binom_test(2, 2, p=0.25), 1 / 16, rel_tol=1e-12)
    assert math.isclose(binom_test(1, 2, p=0.25), 7 / 16, rel_tol=1e-12)
    assert binom_test(0, 2, p=0.25) == 1.0


def test_sign_test():
    expected = 2 * sum(math.comb(25, i) for i in range(8)) / 2**25
    assert math.isclose(sign_test(7, 18), expected, rel_tol=1e-12)
    assert sign_test(7, 18) == sign_test(18, 7)
    assert sign_test(0, 0) == 1.0
    assert math.isclose(sign_test(0, 5), 2 / 2**5, rel_tol=1e-12)


def test_length_normalisation_interpolates_sum_and_mean():
    assert length_normalised(-12.0, 9, 0.0) == -12.0
    assert math.isclose(length_normalised(-12.0, 9, 1.0), -12.0 / 9)
    assert math.isclose(length_normalised(-12.0, 9, 0.5), -4.0)
    with pytest.raises(ValueError):
        length_normalised(-1.0, 0, 0.5)


def test_choose_depends_on_alpha():
    # A: 10 tokens at -2 nats each. B: 5 tokens at -3 nats each.
    lp_a, n_a, lp_b, n_b = -20.0, 10, -15.0, 5
    assert choose(lp_a, n_a, lp_b, n_b, alpha=0.0) == "B"
    assert choose(lp_a, n_a, lp_b, n_b, alpha=1.0) == "A"
    # SLLN-LP: -20 / sqrt(10) = -6.32 beats -15 / sqrt(5) = -6.71.
    assert choose(lp_a, n_a, lp_b, n_b, alpha=0.5) == "A"
    # Ties go to B, as in src/score.py.
    assert choose(-5.0, 4, -5.0, 4) == "B"
