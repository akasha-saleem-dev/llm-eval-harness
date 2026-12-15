"""LLM-as-judge scoring, with the known biases handled explicitly.

Using a model to grade another model works, but only if you account for the
ways judges are systematically wrong:

  position bias  -- judges favour whichever response is shown first
  verbosity bias -- judges favour longer answers regardless of quality
  self-preference-- judges favour text from their own model family

Position bias is the largest and the most fixable: present each pair in both
orders and keep the result only if the verdict is consistent. Disagreement
between the two orders is not noise to be averaged away, it is the judge
telling you it cannot distinguish the responses.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


class Verdict(str, Enum):
    A_WINS = "a_wins"
    B_WINS = "b_wins"
    TIE = "tie"
    INCONSISTENT = "inconsistent"   # the two orderings disagreed


@dataclass
class JudgeResult:
    verdict: Verdict
    score_a: float = 0.0
    score_b: float = 0.0
    reasoning: str = ""
    position_consistent: bool = True
    raw_verdicts: tuple[str, ...] = ()

    @property
    def is_decisive(self) -> bool:
        return self.verdict in (Verdict.A_WINS, Verdict.B_WINS)


@dataclass
class RubricCriterion:
    name: str
    description: str
    weight: float = 1.0
    scale: int = 5

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"{self.name}: weight must be positive")
        if self.scale < 2:
            raise ValueError(f"{self.name}: scale must be >= 2")


@dataclass
class Rubric:
    """A weighted scoring rubric.

    Rubrics beat a single "rate this 1-10" prompt because they decompose the
    judgement. A judge asked for one holistic number anchors on fluency; asked
    separately about correctness and completeness, it has to look at each.
    """

    name: str
    criteria: list[RubricCriterion] = field(default_factory=list)

    def add(self, name: str, description: str, weight: float = 1.0,
            scale: int = 5) -> "Rubric":
        self.criteria.append(RubricCriterion(name, description, weight, scale))
        return self

    @property
    def total_weight(self) -> float:
        return sum(c.weight for c in self.criteria)

    def score(self, per_criterion: dict[str, float]) -> float:
        """Weighted score normalised to [0, 1]."""
        if not self.criteria:
            return 0.0
        total = 0.0
        for c in self.criteria:
            raw = per_criterion.get(c.name, 0.0)
            clamped = max(0.0, min(float(raw), float(c.scale)))
            total += (clamped / c.scale) * c.weight
        return total / self.total_weight

    def render_prompt(self) -> str:
        lines = [f"Evaluate the response against the following criteria "
                 f"({self.name}):", ""]
        for c in self.criteria:
            lines.append(f"- {c.name} (1-{c.scale}): {c.description}")
        lines += ["", "Respond with one line per criterion in the form "
                      "`criterion: score`, then a line `reasoning: ...`."]
        return "\n".join(lines)


class Judge(ABC):
    name: str = "judge"

    @abstractmethod
    def compare(self, question: str, response_a: str, response_b: str) -> str:
        """Return 'A', 'B' or 'TIE'."""

    @abstractmethod
    def score(self, question: str, response: str, rubric: Rubric) -> dict[str, float]:
        """Return a per-criterion score dict."""


class HeuristicJudge(Judge):
    """A deterministic, offline judge.

    Scores on keyword coverage against a reference plus a length penalty. It
    is not a good judge -- but it is a *real* one: it produces consistent
    verdicts, exhibits a measurable bias, and lets the whole harness (position
    swapping, agreement, aggregation, statistics) be tested without an API key.
    """

    name = "heuristic"

    def __init__(self, reference: dict[str, str] | None = None,
                 verbosity_bias: float = 0.0) -> None:
        self.reference = reference or {}
        self.verbosity_bias = verbosity_bias

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def _quality(self, question: str, response: str) -> float:
        ref = self.reference.get(question)
        if ref:
            ref_tokens = self._tokens(ref)
            overlap = len(self._tokens(response) & ref_tokens)
            base = overlap / len(ref_tokens) if ref_tokens else 0.0
        else:
            q = self._tokens(question)
            base = len(self._tokens(response) & q) / len(q) if q else 0.0
        return base + self.verbosity_bias * min(len(response) / 1000, 1.0)

    def compare(self, question, response_a, response_b):
        qa, qb = self._quality(question, response_a), self._quality(question, response_b)
        if abs(qa - qb) < 0.02:
            return "TIE"
        return "A" if qa > qb else "B"

    def score(self, question, response, rubric):
        q = self._quality(question, response)
        return {c.name: round(1 + q * (c.scale - 1), 3) for c in rubric.criteria}


def judge_pairwise(judge: Judge, question: str, response_a: str, response_b: str,
                   *, swap_positions: bool = True) -> JudgeResult:
    """Pairwise comparison with position-bias control.

    Presents the pair in both orders. A judge free of position bias gives
    mirror-image verdicts; if it does not, the result is INCONSISTENT and
    should be excluded or escalated rather than averaged into the score.
    """
    first = judge.compare(question, response_a, response_b)
    if not swap_positions:
        return JudgeResult(
            verdict={"A": Verdict.A_WINS, "B": Verdict.B_WINS}.get(first, Verdict.TIE),
            raw_verdicts=(first,),
        )

    # Swapped: a consistent judge should now say the mirror of `first`.
    second = judge.compare(question, response_b, response_a)
    mirrored = {"A": "B", "B": "A", "TIE": "TIE"}.get(second, "TIE")

    if first == mirrored:
        verdict = {"A": Verdict.A_WINS, "B": Verdict.B_WINS}.get(first, Verdict.TIE)
        consistent = True
    else:
        verdict = Verdict.INCONSISTENT
        consistent = False

    return JudgeResult(verdict=verdict, position_consistent=consistent,
                       raw_verdicts=(first, second))


def position_bias_rate(results: list[JudgeResult]) -> float:
    """Share of comparisons where the two orderings disagreed.

    A rate above ~15% means the judge is not reliably distinguishing the
    responses and the eval should not be trusted at face value.
    """
    if not results:
        return 0.0
    return sum(1 for r in results if not r.position_consistent) / len(results)


def win_rate(results: list[JudgeResult], *, exclude_inconsistent: bool = True,
             ties_count_half: bool = True) -> float:
    """Win rate for A over B.

    Inconsistent verdicts are excluded by default rather than counted as ties:
    a judge that contradicts itself has given no information, and silently
    recording that as a tie makes two systems look more similar than measured.
    """
    pool = [r for r in results
            if not (exclude_inconsistent and r.verdict is Verdict.INCONSISTENT)]
    if not pool:
        return 0.0
    wins = sum(1 for r in pool if r.verdict is Verdict.A_WINS)
    ties = sum(1 for r in pool if r.verdict is Verdict.TIE)
    return (wins + (0.5 * ties if ties_count_half else 0)) / len(pool)
