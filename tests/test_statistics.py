import pytest

from llmeval import (
    bootstrap_ci,
    cohens_d_paired,
    cohens_kappa,
    compare_models,
    interpret_kappa,
    paired_permutation_test,
    required_sample_size,
)


def test_ci_contains_the_true_mean():
    scores = [0.5] * 50 + [1.0] * 50   # mean 0.75
    ci = bootstrap_ci(scores, seed=0)
    assert ci.contains(0.75)
    assert ci.lower < ci.point < ci.upper


def test_ci_narrows_with_more_data():
    import random
    rng = random.Random(0)
    small = [rng.random() for _ in range(20)]
    large = [rng.random() for _ in range(2000)]
    assert bootstrap_ci(large, seed=0).width < bootstrap_ci(small, seed=0).width


def test_ci_of_constant_scores_has_zero_width():
    assert bootstrap_ci([0.7] * 30, seed=0).width == pytest.approx(0.0, abs=1e-9)


def test_ci_handles_empty_and_single():
    assert bootstrap_ci([]).width == 0.0
    ci = bootstrap_ci([0.4])
    assert ci.point == 0.4 and ci.width == 0.0


def test_ci_overlap_detection():
    a = bootstrap_ci([0.1] * 20 + [0.2] * 20, seed=0)
    b = bootstrap_ci([0.8] * 20 + [0.9] * 20, seed=0)
    assert not a.overlaps(b)
    assert a.overlaps(a)


def test_identical_scores_are_not_significant():
    scores = [0.6, 0.7, 0.8, 0.5, 0.9] * 20
    assert paired_permutation_test(scores, scores, seed=0) == 1.0


def test_large_consistent_difference_is_significant():
    a = [0.9] * 60
    b = [0.4] * 60
    assert paired_permutation_test(a, b, seed=0) < 0.01


def test_tiny_difference_on_small_n_is_not_significant():
    """The headline failure this module exists to prevent."""
    import random
    rng = random.Random(1)
    a = [rng.gauss(0.71, 0.3) for _ in range(40)]
    b = [x - 0.014 for x in a[:20]] + [x + 0.02 for x in a[20:]]
    result = compare_models(a, b, seed=0)
    assert not result.significant
    assert "within noise" in result.verdict()


def test_permutation_test_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_permutation_test([1.0, 2.0], [1.0])


def test_p_value_is_never_exactly_zero():
    """A finite permutation test cannot establish p=0."""
    p = paired_permutation_test([1.0] * 50, [0.0] * 50, n_permutations=100, seed=0)
    assert p > 0


def test_effect_size_sign_and_magnitude():
    import random
    rng = random.Random(0)
    a = [0.9 + rng.gauss(0, 0.05) for _ in range(30)]
    b = [0.5 + rng.gauss(0, 0.05) for _ in range(30)]
    assert cohens_d_paired(a, b) > 0
    assert cohens_d_paired(b, a) < 0


def test_constant_difference_is_an_infinite_effect_not_zero():
    """Every example improved by exactly the same amount.

    The naive divide-by-zero guard returns 0.0 here, reporting the strongest
    possible effect as no effect at all.
    """
    import math
    assert cohens_d_paired([0.9] * 30, [0.5] * 30) == math.inf
    assert cohens_d_paired([0.5] * 30, [0.9] * 30) == -math.inf


def test_constant_data_has_exactly_zero_spread():
    """The guard above is an equality test against zero, so the spread of a
    constant list has to be exactly 0.0 and not 1.7e-16.

    Naive float accumulation does not give that. sum([0.4] * 30) is
    12.000000000000005 when it is added up left to right, the mean comes out
    one ulp high, and every squared deviation becomes a small positive
    number. Python 3.12 made the builtin sum() compensate, which is why this
    silently held there and broke on 3.10 and 3.11 until mean() and stddev()
    were moved onto math.fsum.
    """
    from llmeval.statistics import mean, stddev
    for value in (0.1, 0.4, 1.0 / 3.0, 0.07, 123.456):
        xs = [value] * 30
        assert mean(xs) == value
        assert stddev(xs) == 0.0


def test_identical_scores_are_genuinely_zero_effect():
    assert cohens_d_paired([0.7] * 10, [0.7] * 10) == 0.0


def test_effect_size_zero_when_identical():
    assert cohens_d_paired([0.5] * 10, [0.5] * 10) == 0.0


def test_compare_models_full_report():
    a = [1.0] * 40 + [0.0] * 10
    b = [0.0] * 40 + [1.0] * 10
    r = compare_models(a, b, name_a="new", name_b="old", seed=0)
    assert r.significant and r.difference > 0
    assert r.n == 50
    assert "new is better" in r.verdict()


def test_compare_rejects_unpaired():
    with pytest.raises(ValueError, match="paired"):
        compare_models([1.0], [1.0, 2.0])


def test_required_sample_size_grows_as_effect_shrinks():
    assert required_sample_size(0.1) > required_sample_size(0.5)
    assert required_sample_size(0.0) > 10**6


def test_kappa_perfect_and_chance():
    labels = ["pass", "fail", "pass", "fail"] * 10
    assert cohens_kappa(labels, labels) == pytest.approx(1.0)


def test_kappa_corrects_for_imbalanced_agreement():
    """Two raters who almost always say 'pass' agree by luck, not skill."""
    a = ["pass"] * 95 + ["fail"] * 5
    b = ["pass"] * 90 + ["fail"] * 5 + ["pass"] * 5
    raw_agreement = sum(1 for x, y in zip(a, b, strict=True) if x == y) / len(a)
    k = cohens_kappa(a, b)
    assert raw_agreement > 0.85
    assert k < raw_agreement      # chance correction bites
    assert k < 0.5                # and reveals the agreement is weak


def test_kappa_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="same number"):
        cohens_kappa(["a"], ["a", "b"])


def test_kappa_empty_is_zero():
    assert cohens_kappa([], []) == 0.0


@pytest.mark.parametrize("k,expected", [
    (-0.1, "worse than chance"), (0.1, "slight"), (0.3, "fair"),
    (0.5, "moderate"), (0.7, "substantial"), (0.9, "almost perfect"),
])
def test_kappa_interpretation(k, expected):
    assert interpret_kappa(k) == expected
