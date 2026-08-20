from __future__ import annotations

import pytest

from finance_rsi.utils.statistics import binomial_two_sided_p_value, continuous_effect_p_value, two_tailed_normal_p_value


def test_binomial_two_sided_p_value_is_high_for_a_50_50_split():
    # 2 wins out of 4 trials is exactly the null expectation -- p should be 1.0.
    assert binomial_two_sided_p_value(2, 4) == pytest.approx(1.0)


def test_binomial_two_sided_p_value_is_low_for_a_lopsided_record():
    # 10/10 wins is extremely unlikely under a fair coin-flip null.
    assert binomial_two_sided_p_value(10, 10) < 0.01


def test_binomial_two_sided_p_value_with_zero_trials_is_uninformative():
    assert binomial_two_sided_p_value(0, 0) == 1.0


def test_two_tailed_normal_p_value_is_one_at_t_zero():
    assert two_tailed_normal_p_value(0.0) == pytest.approx(1.0)


def test_two_tailed_normal_p_value_shrinks_as_t_grows():
    assert two_tailed_normal_p_value(1.0) > two_tailed_normal_p_value(2.0) > two_tailed_normal_p_value(4.0)


def test_continuous_effect_p_value_needs_at_least_two_values():
    assert continuous_effect_p_value([5.0]) == 1.0
    assert continuous_effect_p_value([]) == 1.0


def test_continuous_effect_p_value_is_low_for_a_small_consistent_effect():
    # Small in magnitude, but every value points the same direction with
    # almost no spread -- a sign-only test at n=3 could never distinguish
    # this from noise (best possible binomial p at n=3 is 0.25), but a
    # magnitude-aware test correctly finds it highly consistent.
    assert continuous_effect_p_value([-1.0, -1.1, -0.9]) < 0.05


def test_continuous_effect_p_value_is_high_for_a_noisy_effect_dominated_by_one_outlier():
    # Same 2-of-3 "losing" sign pattern as the test above, but this time
    # the values are wildly inconsistent (one huge outlier) -- much less
    # evidence of a real, reliable effect.
    assert continuous_effect_p_value([-40.0, 38.0, -1.0]) > 0.5


def test_continuous_effect_p_value_is_zero_for_a_perfectly_consistent_nonzero_effect():
    # Zero variance, nonzero mean -- as confident as this test can be.
    assert continuous_effect_p_value([2.0, 2.0, 2.0]) == 0.0


def test_continuous_effect_p_value_is_uninformative_when_everything_is_exactly_zero():
    assert continuous_effect_p_value([0.0, 0.0, 0.0]) == 1.0
