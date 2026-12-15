"""The evaluation harness: datasets, runs, reports and regression gates."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .judges import Judge, JudgeResult, judge_pairwise, position_bias_rate, win_rate
from .metrics import METRICS, length_stats, refusal_rate
from .statistics import (
    ComparisonResult,
    ConfidenceInterval,
    bootstrap_ci,
    compare_models,
    mean,
)


@dataclass
class EvalExample:
    id: str
    question: str
    reference: str = ""
    category: str = "general"
    metadata: dict = field(default_factory=dict)


@dataclass
class Prediction:
    example_id: str
    response: str
    latency_ms: float = 0.0
    tokens: int = 0


@dataclass
class EvalRun:
    """One model's results on one dataset."""

    model: str
    dataset: str
    scores: dict[str, list[float]]           # metric -> per-example scores
    predictions: list[Prediction]
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def aggregate(self) -> dict[str, float]:
        return {m: mean(s) for m, s in self.scores.items()}

    def confidence_intervals(self, seed: int | None = 0) -> dict[str, ConfidenceInterval]:
        return {m: bootstrap_ci(s, seed=seed) for m, s in self.scores.items()}

    def by_category(self, dataset: list[EvalExample]) -> dict[str, dict[str, float]]:
        """Per-category breakdown.

        An aggregate hides the thing you most need to know: which *kind* of
        question got worse. A model can improve overall while collapsing on
        one category.
        """
        cats = {e.id: e.category for e in dataset}
        order = [p.example_id for p in self.predictions]
        out: dict[str, dict[str, list[float]]] = {}
        for metric, scores in self.scores.items():
            for eid, score in zip(order, scores, strict=True):
                cat = cats.get(eid, "general")
                out.setdefault(cat, {}).setdefault(metric, []).append(score)
        return {c: {m: mean(s) for m, s in d.items()} for c, d in out.items()}

    def summary(self) -> str:
        lines = [f"{self.model} on {self.dataset} ({len(self.predictions)} examples)"]
        for metric, ci in self.confidence_intervals().items():
            lines.append(f"  {metric:<20} {ci}")
        return "\n".join(lines)


def run_eval(
    model_fn: Callable[[str], str],
    dataset: list[EvalExample],
    *,
    model_name: str = "model",
    dataset_name: str = "dataset",
    metrics: list[str] | None = None,
) -> EvalRun:
    """Run a model over a dataset and score it with reference metrics."""
    metrics = metrics or ["exact_match", "token_f1"]
    for m in metrics:
        if m not in METRICS:
            raise ValueError(f"unknown metric {m!r}; choose from {sorted(METRICS)}")

    predictions: list[Prediction] = []
    scores: dict[str, list[float]] = {m: [] for m in metrics}

    for ex in dataset:
        t0 = time.perf_counter()
        response = model_fn(ex.question)
        predictions.append(Prediction(
            example_id=ex.id, response=response,
            latency_ms=(time.perf_counter() - t0) * 1000,
        ))
        for m in metrics:
            scores[m].append(METRICS[m](response, ex.reference))

    responses = [p.response for p in predictions]
    return EvalRun(
        model=model_name, dataset=dataset_name, scores=scores,
        predictions=predictions,
        metadata={"refusal_rate": refusal_rate(responses), **length_stats(responses)},
    )


def run_pairwise_eval(
    judge: Judge,
    dataset: list[EvalExample],
    responses_a: dict[str, str],
    responses_b: dict[str, str],
    *,
    name_a: str = "A",
    name_b: str = "B",
    swap_positions: bool = True,
) -> dict:
    """Judge two models head to head, controlling for position bias."""
    results: list[JudgeResult] = []
    for ex in dataset:
        ra, rb = responses_a.get(ex.id, ""), responses_b.get(ex.id, "")
        results.append(judge_pairwise(judge, ex.question, ra, rb,
                                      swap_positions=swap_positions))

    bias = position_bias_rate(results)
    return {
        "name_a": name_a,
        "name_b": name_b,
        "n": len(results),
        "win_rate_a": win_rate(results),
        "position_bias_rate": bias,
        "n_inconsistent": sum(1 for r in results if not r.position_consistent),
        "n_decisive": sum(1 for r in results if r.is_decisive),
        "judge": judge.name,
        "trustworthy": bias < 0.15,
        "warning": (
            None if bias < 0.15 else
            f"position bias {bias:.1%} exceeds 15%: the judge is not reliably "
            "distinguishing these responses, so the win rate is not meaningful"
        ),
    }


@dataclass
class RegressionReport:
    comparisons: dict[str, ComparisonResult]
    regressions: list[str]
    improvements: list[str]

    @property
    def passed(self) -> bool:
        return not self.regressions

    def summary(self) -> str:
        lines = ["PASS" if self.passed else "FAIL"]
        for metric, c in self.comparisons.items():
            lines.append(f"  {metric:<20} {c.verdict()}")
        if self.regressions:
            lines.append(f"  regressions: {', '.join(self.regressions)}")
        return "\n".join(lines)


def check_regression(baseline: EvalRun, candidate: EvalRun, *,
                     alpha: float = 0.05) -> RegressionReport:
    """Gate a change on statistically significant movement, not raw deltas.

    Only *significant* drops count as regressions. Treating every negative
    delta as a regression makes CI fail on noise, and a CI that cries wolf
    gets disabled.
    """
    comparisons: dict[str, ComparisonResult] = {}
    regressions, improvements = [], []

    for metric in sorted(set(baseline.scores) & set(candidate.scores)):
        b, c = baseline.scores[metric], candidate.scores[metric]
        if len(b) != len(c):
            continue
        result = compare_models(c, b, name_a=candidate.model, name_b=baseline.model,
                                alpha=alpha)
        comparisons[metric] = result
        if result.significant:
            (improvements if result.difference > 0 else regressions).append(metric)

    return RegressionReport(comparisons=comparisons, regressions=regressions,
                            improvements=improvements)


def load_dataset(path: str | Path) -> list[EvalExample]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(EvalExample(
                id=d["id"], question=d["question"],
                reference=d.get("reference", ""),
                category=d.get("category", "general"),
                metadata=d.get("metadata", {}),
            ))
    return out


def save_run(run: EvalRun, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(run), indent=2), encoding="utf-8")
    return p
