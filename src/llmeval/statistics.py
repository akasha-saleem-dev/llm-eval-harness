"""Statistics for model comparison.

The most common mistake in LLM evaluation is reporting that model A scored
71.2% and model B scored 69.8%, and concluding A is better. On 200 examples
that difference is well inside the noise, and the next run will often reverse
it.

Every comparison here comes with a confidence interval and a significance
test, because a benchmark number without an interval is not a measurement.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


def mean(xs: list[float]) -> float:
    """Exactly-rounded mean.

    math.fsum rather than sum() is not pedantry here. Before Python 3.12 the
    builtin sum() accumulated floats naively, so the mean of thirty copies of
    0.4 came out as 0.4000000000000002 instead of 0.4. That residue is
    meaningless on its own, but stddev squares it into a variance of 2.9e-32
    where the true variance is exactly zero -- and cohens_d_paired then
    divides by it and reports an effect size of 2.4e15 instead of infinity.
    The CI matrix caught exactly that: the same test passed on 3.12 and
    failed on 3.10 and 3.11. fsum removes the version dependence and makes
    the degenerate cases land on the values the guards below are written for.
    """
    return math.fsum(xs) / len(xs) if xs else 0.0


def stddev(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def standard_error(xs: list[float]) -> float:
    return stddev(xs) / math.sqrt(len(xs)) if xs else 0.0


@dataclass
class ConfidenceInterval:
    point: float
    lower: float
    upper: float
    level: float = 0.95

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def margin(self) -> float:
        return self.width / 2

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    def overlaps(self, other: ConfidenceInterval) -> bool:
        return not (self.upper < other.lower or other.upper < self.lower)

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.lower:.4f}, {self.upper:.4f}]"


def bootstrap_ci(scores: list[float], *, n_resamples: int = 2000,
                 level: float = 0.95, seed: int | None = 0) -> ConfidenceInterval:
    """Percentile bootstrap confidence interval.

    Preferred over a normal approximation because eval scores are usually
    bounded in [0,1] and often bimodal (a rubric that mostly emits 0 or 1), so
    a symmetric interval can extend past the possible range.
    """
    if not scores:
        return ConfidenceInterval(0.0, 0.0, 0.0, level)
    if len(scores) == 1:
        return ConfidenceInterval(scores[0], scores[0], scores[0], level)

    rng = random.Random(seed)
    n = len(scores)
    means = []
    for _ in range(n_resamples):
        means.append(mean([scores[rng.randrange(n)] for _ in range(n)]))
    means.sort()

    alpha = 1 - level
    lo = means[int(alpha / 2 * n_resamples)]
    hi = means[min(int((1 - alpha / 2) * n_resamples), n_resamples - 1)]
    return ConfidenceInterval(point=mean(scores), lower=lo, upper=hi, level=level)


@dataclass
class ComparisonResult:
    name_a: str
    name_b: str
    mean_a: float
    mean_b: float
    difference: float
    ci: ConfidenceInterval
    p_value: float
    n: int
    significant: bool
    effect_size: float

    def verdict(self, alpha: float = 0.05) -> str:
        if not self.significant:
            return (f"No significant difference (p={self.p_value:.3f}, "
                    f"n={self.n}). The {self.difference:+.4f} gap is within noise.")
        better = self.name_a if self.difference > 0 else self.name_b
        return (f"{better} is better by {abs(self.difference):.4f} "
                f"(p={self.p_value:.4f}, d={self.effect_size:.2f}, n={self.n})")


def paired_permutation_test(scores_a: list[float], scores_b: list[float], *,
                            n_permutations: int = 10_000,
                            seed: int | None = 0) -> float:
    """Two-sided paired permutation test.

    Paired, because both models are evaluated on the *same* examples. Pairing
    removes per-example difficulty as a source of variance, which is usually
    far larger than the difference between the models and is the reason an
    unpaired t-test on eval data has so little power.

    Permutation rather than t-test, because it makes no normality assumption
    about a bounded, often-bimodal score distribution.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"paired test needs equal lengths, got {len(scores_a)} and {len(scores_b)}"
        )
    if not scores_a:
        return 1.0

    diffs = [a - b for a, b in zip(scores_a, scores_b, strict=True)]
    observed = abs(mean(diffs))
    if observed == 0:
        return 1.0

    rng = random.Random(seed)
    count = 0
    for _ in range(n_permutations):
        # Under the null, the sign of each paired difference is arbitrary.
        flipped = [d if rng.random() < 0.5 else -d for d in diffs]
        if abs(mean(flipped)) >= observed:
            count += 1
    # +1 smoothing: a p-value of exactly 0 is not a thing a finite
    # permutation test can establish.
    return (count + 1) / (n_permutations + 1)


def cohens_d_paired(scores_a: list[float], scores_b: list[float]) -> float:
    """Effect size for paired samples.

    Significance says a difference is real; effect size says whether it
    matters. With 10,000 examples a 0.2% difference is significant and
    irrelevant.

    The zero-variance case needs care. If every paired difference is identical
    and non-zero, the model improved by the same amount on every single
    example -- the strongest effect the data can show. Returning 0.0 there
    (the obvious guard against dividing by zero) reports a perfectly
    consistent improvement as no effect at all, so this returns an infinite
    effect size instead, signed by the direction of the difference.
    """
    if len(scores_a) != len(scores_b) or not scores_a:
        return 0.0
    diffs = [a - b for a, b in zip(scores_a, scores_b, strict=True)]
    m = mean(diffs)
    sd = stddev(diffs)
    if sd > 0:
        return m / sd
    if m == 0:
        return 0.0          # identical scores: genuinely no effect
    return math.inf if m > 0 else -math.inf


def compare_models(scores_a: list[float], scores_b: list[float], *,
                   name_a: str = "A", name_b: str = "B",
                   alpha: float = 0.05, seed: int | None = 0,
                   n_permutations: int = 10_000,
                   n_resamples: int = 2_000) -> ComparisonResult:
    """Full paired comparison: difference, CI, p-value, effect size.

    `n_permutations` and `n_resamples` are exposed because the defaults are
    tuned for reporting a single result, and are far too expensive when this
    is called in a loop (a power simulation runs it hundreds of times). The
    resolution floor of the p-value is 1/(n_permutations+1), so dropping to
    1000 still resolves p down to ~0.001 -- well below any alpha worth using.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("compare_models requires paired scores of equal length")

    diffs = [a - b for a, b in zip(scores_a, scores_b, strict=True)]
    p = paired_permutation_test(scores_a, scores_b, seed=seed,
                                n_permutations=n_permutations)
    return ComparisonResult(
        name_a=name_a, name_b=name_b,
        mean_a=mean(scores_a), mean_b=mean(scores_b),
        difference=mean(diffs),
        ci=bootstrap_ci(diffs, seed=seed, n_resamples=n_resamples),
        p_value=p, n=len(scores_a), significant=p < alpha,
        effect_size=cohens_d_paired(scores_a, scores_b),
    )


def required_sample_size(effect_size: float, *, power: float = 0.8,
                         alpha: float = 0.05) -> int:
    """Approximate paired-sample size needed to detect an effect.

    Answers the question people should ask before running an eval: "is 100
    examples enough to see the difference I care about?" Usually it is not.
    """
    if effect_size <= 0:
        return 10**9
    z_alpha = 1.96 if alpha <= 0.05 else 1.645
    z_beta = {0.8: 0.84, 0.9: 1.28, 0.95: 1.645}.get(power, 0.84)
    return max(2, math.ceil(((z_alpha + z_beta) / effect_size) ** 2))


def cohens_kappa(rater_a: list, rater_b: list) -> float:
    """Inter-rater agreement corrected for chance.

    Raw agreement is misleading when labels are imbalanced: two raters who
    both say "pass" 95% of the time agree 90% of the time by luck alone.
    Kappa subtracts that expected agreement.

    Interpretation: <0 worse than chance, 0-0.2 slight, 0.2-0.4 fair,
    0.4-0.6 moderate, 0.6-0.8 substantial, >0.8 almost perfect.
    """
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must have scored the same number of items")
    if not rater_a:
        return 0.0

    n = len(rater_a)
    observed = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n

    labels = set(rater_a) | set(rater_b)
    expected = sum(
        (sum(1 for a in rater_a if a == label) / n)
        * (sum(1 for b in rater_b if b == label) / n)
        for label in labels
    )
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def interpret_kappa(kappa: float) -> str:
    if kappa < 0:
        return "worse than chance"
    for threshold, label in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"),
                             (0.8, "substantial")):
        if kappa < threshold:
            return label
    return "almost perfect"
