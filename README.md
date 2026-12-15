# llm-eval-harness

LLM evaluation with the statistics done properly: every number comes with a
confidence interval, every comparison with a significance test, and the judge's
position bias is measured rather than assumed away.

[![CI](https://github.com/akasha-saleem-dev/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/akasha-saleem-dev/llm-eval-harness/actions)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-72%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

---

## The problem

> "Model A scored 71.2%, model B scored 69.8%. Ship A."

On 200 examples that difference is well inside the noise, and the next run will
often reverse it. A benchmark number without an interval is not a measurement.

`python examples/significance_demo.py` — two models whose *true* ability differs by a
fixed 2 points, evaluated **1,000 times** at each sample size:

| n | picks the wrong winner | falsely significant | correctly significant (power) |
|------:|---------:|------:|------:|
|    50 | **28.8%** |  0.6% |  2.6% |
|   100 | **25.6%** |  0.1% |  5.4% |
|   200 | **18.3%** |  0.4% |  8.3% |
|   500 |     10.7% |  0.0% | 22.7% |
| 1,000 |      3.2% |  0.0% | 42.3% |
| 2,000 |      0.6% |  0.0% | 69.9% |

**At n=50 the headline number names the wrong model nearly a third of the time.** At
n=200 — the size this page opened by criticising — it is still wrong 18% of the time
and has 8% power. The permutation test is well calibrated: false positives stay at or
under 0.6% against a nominal 5%, so when it does call a winner you can believe it. It
simply has almost no power at small n, and correctly refuses to call a winner it
cannot see.

### The demo caught itself

This ran 150 trials per size before it ran 1,000, and at 150 the "falsely significant"
column was **0.0% at every size** — a clean, wrong result. False positives here occur
at well under 1%, so 150 trials cannot resolve them: the expected count was under one.
The demo's own measurement of its own error rate was underpowered, which is precisely
the failure it exists to warn about. It now runs 1,000 trials, and `--quick` (60
trials) is reserved for CI, where the point is only that the code executes.

A single run at each size, showing the interval doing its job:

```
      n       A       B    diff        95% CI of diff       p        verdict
     50   0.780   0.800  -0.020      [-0.160, +0.120]   1.000   inconclusive
    100   0.880   0.850  +0.030      [-0.050, +0.120]   0.659   inconclusive
    500   0.858   0.782  +0.076      [+0.040, +0.110]   0.000    significant
  2,000   0.841   0.801  +0.040      [+0.021, +0.058]   0.000    significant
 10,000   0.836   0.812  +0.024      [+0.015, +0.033]   0.000    significant
```

At n=50 and n=100 the interval spans zero. The data cannot tell you which model is
better, whatever the point estimate says.

## Statistical choices, and why

**Paired, not unpaired.** Both models are evaluated on the *same* examples. Pairing
removes per-example difficulty from the variance, and that variance is usually far
larger than the gap between the models — which is why an unpaired t-test on eval data
has so little power.

**Permutation test, not a t-test.** Eval scores are bounded in [0,1] and often bimodal
(a rubric that mostly emits 0 or 1). A permutation test assumes nothing about the
distribution.

**Percentile bootstrap for intervals.** A normal approximation can put an interval
outside [0,1] on a bounded score.

**p is never exactly zero.** A finite permutation test cannot establish p=0, so the
count is +1 smoothed. `test_p_value_is_never_exactly_zero` pins it.

**Effect size alongside significance.** With 10,000 examples a 0.2% difference is
significant and irrelevant. `required_sample_size(0.1)` reports that detecting a small
effect needs ~784 paired examples; many published evals use 200.

## LLM-as-judge, with the biases handled

Judges are systematically wrong in known ways. The largest and most fixable is
**position bias** — judges favour whichever response is shown first.

Every pairwise comparison is run in **both orders**. A judge free of position bias
gives mirror-image verdicts. If it does not, the result is `INCONSISTENT`:

```python
out = run_pairwise_eval(judge, dataset, responses_a, responses_b)
# {'win_rate_a': 0.62, 'position_bias_rate': 0.31, 'trustworthy': False,
#  'warning': 'position bias 31.0% exceeds 15%: the judge is not reliably
#              distinguishing these responses, so the win rate is not meaningful'}
```

**Inconsistent verdicts are excluded, not counted as ties.** A judge that contradicts
itself has given no information; recording that as a tie makes two systems look more
similar than was actually measured.

Also handled: **verbosity bias** (`length_stats` — a quality gain alongside a large
length increase deserves suspicion first), **refusal rate** (a safety change that raises
refusals also raises average quality on the examples it still answers, which looks like
an improvement), and **inter-rater agreement** via Cohen's kappa, because two raters who
both say "pass" 95% of the time agree 90% of the time by luck alone.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                                  # 71 tests, no network
python examples/significance_demo.py       # the tables above
```

```python
from llmeval import run_eval, check_regression, load_dataset

dataset = load_dataset("data/eval.jsonl")
baseline  = run_eval(model_v1, dataset, model_name="v1", metrics=["exact_match", "token_f1"])
candidate = run_eval(model_v2, dataset, model_name="v2", metrics=["exact_match", "token_f1"])

print(candidate.summary())
#   exact_match          0.7120 [0.6540, 0.7680]
#   token_f1             0.8340 [0.7910, 0.8750]

report = check_regression(baseline, candidate)
print(report.summary())
if not report.passed:
    raise SystemExit(1)       # CI gate
```

`check_regression` fails **only on a statistically significant drop**. Treating every
negative delta as a regression makes CI fail on noise, and a gate that cries wolf gets
switched off within a week.

## Reference metrics

Deterministic, free, and they do not drift when the judge model is updated underneath
you. `exact_match`, `token_f1`, `contains_answer`, `rouge_l`, `ngram_overlap`.

The distinction worth knowing — token F1 is a bag of tokens and scores a *shuffled*
answer perfectly; ROUGE-L uses longest common subsequence and penalises it.
`test_rouge_l_penalises_shuffled_order` demonstrates exactly that.

`contains_answer` exists because a verbose model that answers correctly inside a
paragraph of preamble scores zero on exact match.

## Project layout

```
src/llmeval/
├── statistics.py   bootstrap CIs, paired permutation tests, effect size, kappa
├── judges.py       rubrics, position-bias control, win rates
├── metrics.py      reference metrics, refusal rate, length stats
└── harness.py      datasets, runs, per-category breakdown, regression gate
```

## Known limitations

- `HeuristicJudge` is a keyword-overlap scorer, not a good judge. It exists so the
  whole harness — position swapping, agreement, aggregation, statistics — is testable
  offline. Real evaluation needs a real model behind the `Judge` interface.
- No multiple-comparison correction. Running `check_regression` across 20 metrics at
  alpha=0.05 will flag one by chance; a Bonferroni or Benjamini-Hochberg adjustment
  belongs here and is not implemented.
- The bootstrap assumes examples are independent. A dataset with several questions per
  source document violates that, and the intervals will be too narrow.
- Position-bias control doubles judge cost. There is no cheaper sampling scheme (e.g.
  swap only near-ties) implemented.
- `required_sample_size` uses a normal approximation, so it is a rough guide rather
  than an exact power calculation.
- Self-preference bias is named in the docs but not measured — doing so requires
  judging with several model families and comparing, which this does not orchestrate.

## License

MIT
