#!/usr/bin/env python
"""Why a benchmark number without a confidence interval is not a measurement.

Simulates two models whose TRUE quality differs by a known 2 points, runs the
eval many times at several sample sizes, and counts how often the headline
comparison picks the wrong winner.

The simulation deliberately gives the two models *partially* correlated
behaviour: they share per-example difficulty (both find hard questions hard)
but each also has independent variation. Perfectly correlated models would
make the better one win every single time, which is not a useful model of
reality -- and is exactly the kind of degenerate simulation that makes an
eval look more reliable than it is.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmeval import compare_models, required_sample_size  # noqa: E402

# Latent ability thresholds, not pass rates: blending two uniforms concentrates
# the distribution, so the OBSERVED pass rate lands above these numbers. What
# matters for the demonstration is that A's threshold is 2 points above B's,
# so A is genuinely the better model by a small, fixed margin.
ABILITY_A = 0.72
ABILITY_B = 0.70
SHARED = 0.6   # share of the outcome from common difficulty vs independent noise


def simulate(n: int, rng: random.Random) -> tuple[list[float], list[float]]:
    """Both models on the same n examples, partially correlated."""
    a, b = [], []
    for _ in range(n):
        difficulty = rng.random()
        # Blend shared difficulty with per-model independent noise.
        ea = SHARED * difficulty + (1 - SHARED) * rng.random()
        eb = SHARED * difficulty + (1 - SHARED) * rng.random()
        a.append(1.0 if ea < ABILITY_A else 0.0)
        b.append(1.0 if eb < ABILITY_B else 0.0)
    return a, b


TRIALS = 1_000      # a rate estimated from 150 trials has its own wide CI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="fewer trials, for CI; README numbers are the full run")
    args = ap.parse_args(argv)
    trials_budget = 60 if args.quick else TRIALS

    print("=" * 78)
    print("A benchmark number without a confidence interval is not a measurement")
    print("=" * 78)
    print(f"\n  Latent ability: A = {ABILITY_A:.2f}, B = {ABILITY_B:.2f}"
          f"  (A is genuinely better, by {ABILITY_A - ABILITY_B:+.2f})")
    print("  Observed pass rates sit above these, since blending two uniform")
    print("  draws concentrates the distribution. The margin is what matters.\n")

    hdr = (f"{'n':>7}{'A':>8}{'B':>8}{'diff':>8}"
           f"{'95% CI of diff':>22}{'p':>8}{'verdict':>15}")
    print(hdr)
    print("-" * len(hdr))

    for n in (50, 100, 500, 2000, 10000):
        rng = random.Random(n)
        a, b = simulate(n, rng)
        r = compare_models(a, b, name_a="A", name_b="B", seed=0)
        ci = f"[{r.ci.lower:+.3f}, {r.ci.upper:+.3f}]"
        verdict = "significant" if r.significant else "inconclusive"
        print(f"{n:>7}{r.mean_a:>8.3f}{r.mean_b:>8.3f}{r.difference:>+8.3f}"
              f"{ci:>22}{r.p_value:>8.3f}{verdict:>15}")

    # --- how often does a small eval mislead? ----------------------------
    print(f"\n  Repeating the whole evaluation {trials_budget} times at each size:\n")
    print(f"  {'n':>7}{'wrong winner':>15}{'falsely significant':>22}"
          f"{'correctly significant':>24}")
    print("  " + "-" * 66)

    trials = trials_budget
    for n in (50, 100, 200, 500, 1000, 2000):
        wrong = false_sig = true_sig = 0
        for t in range(trials):
            rng = random.Random(100_000 + t * 31 + n)
            a, b = simulate(n, rng)
            diff = sum(a) / n - sum(b) / n
            # Cheap budget: this runs hundreds of times, and p only needs
            # enough resolution to compare against alpha=0.05.
            r = compare_models(a, b, seed=t, n_permutations=600,
                               n_resamples=200)
            if diff < 0:
                wrong += 1
                if r.significant:
                    false_sig += 1
            elif r.significant:
                true_sig += 1
        print(f"  {n:>7}{wrong / trials:>14.1%}{false_sig / trials:>21.1%}"
              f"{true_sig / trials:>23.1%}")

    print("\n  At n=50 a two-point true difference picks the wrong winner")
    print("  often enough that the headline number is close to a coin flip.")
    print(f"\n  Detecting an effect this small (d=0.1) needs roughly "
          f"{required_sample_size(0.1):,} paired examples.")
    print("  Many published evals use 200.")

    print("\n  " + "-" * 66)
    print("  This harness reports an interval alongside every number, and")
    print("  check_regression() fails CI only on a *significant* drop -- a")
    print("  gate that fires on noise gets switched off within a week.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
