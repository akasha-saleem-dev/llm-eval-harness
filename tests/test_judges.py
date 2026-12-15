import pytest

from llmeval import (
    HeuristicJudge,
    Rubric,
    Verdict,
    judge_pairwise,
    position_bias_rate,
    win_rate,
)
from llmeval.judges import JudgeResult, RubricCriterion


@pytest.fixture
def judge():
    return HeuristicJudge(reference={
        "What is LoRA?": "low rank adaptation freezes base weights trains small matrices",
    })


def test_rubric_weighted_scoring():
    r = Rubric("quality").add("correct", "Is it right?", weight=3.0, scale=5)
    r.add("concise", "Is it brief?", weight=1.0, scale=5)
    # Perfect on both -> 1.0
    assert r.score({"correct": 5, "concise": 5}) == pytest.approx(1.0)
    # Perfect on the heavy criterion only
    assert r.score({"correct": 5, "concise": 1}) == pytest.approx(0.8, abs=0.01)


def test_rubric_clamps_out_of_range_scores():
    r = Rubric("q").add("a", "x", scale=5)
    assert r.score({"a": 99}) == pytest.approx(1.0)
    assert r.score({"a": -5}) == pytest.approx(0.0)


def test_rubric_missing_criterion_scores_zero():
    r = Rubric("q").add("a", "x").add("b", "y")
    assert r.score({"a": 5}) == pytest.approx(0.5)


def test_empty_rubric_scores_zero():
    assert Rubric("empty").score({"anything": 5}) == 0.0


@pytest.mark.parametrize("bad", [dict(weight=0), dict(weight=-1), dict(scale=1)])
def test_invalid_criterion(bad):
    kwargs = dict(name="c", description="d", weight=1.0, scale=5)
    kwargs.update(bad)
    with pytest.raises(ValueError):
        RubricCriterion(**kwargs)


def test_rubric_prompt_lists_criteria():
    r = Rubric("q").add("correctness", "Is it factually right?")
    p = r.render_prompt()
    assert "correctness" in p and "Is it factually right?" in p


def test_consistent_judge_gives_decisive_verdict(judge):
    good = "low rank adaptation freezes base weights and trains small matrices"
    bad = "the weather is pleasant today"
    r = judge_pairwise(judge, "What is LoRA?", good, bad)
    assert r.verdict is Verdict.A_WINS
    assert r.position_consistent


def test_swapping_responses_flips_the_verdict(judge):
    good = "low rank adaptation freezes base weights and trains small matrices"
    bad = "the weather is pleasant today"
    assert judge_pairwise(judge, "What is LoRA?", bad, good).verdict is Verdict.B_WINS


def test_identical_responses_tie(judge):
    same = "low rank adaptation"
    assert judge_pairwise(judge, "What is LoRA?", same, same).verdict is Verdict.TIE


def test_position_swapping_can_be_disabled(judge):
    r = judge_pairwise(judge, "What is LoRA?", "a", "b", swap_positions=False)
    assert len(r.raw_verdicts) == 1


def test_position_swapping_runs_both_orders(judge):
    r = judge_pairwise(judge, "What is LoRA?", "low rank", "weather")
    assert len(r.raw_verdicts) == 2


def test_inconsistent_judge_is_flagged():
    """A judge that contradicts itself must not be silently averaged in."""
    class AlwaysFirst:
        name = "biased"
        def compare(self, q, a, b):
            return "A"          # always prefers whatever is shown first
        def score(self, q, r, rubric):
            return {}

    r = judge_pairwise(AlwaysFirst(), "q", "x", "y")
    assert r.verdict is Verdict.INCONSISTENT
    assert not r.position_consistent


def test_position_bias_rate_detects_a_biased_judge():
    class AlwaysFirst:
        name = "biased"
        def compare(self, q, a, b):
            return "A"
        def score(self, q, r, rubric):
            return {}

    results = [judge_pairwise(AlwaysFirst(), "q", f"a{i}", f"b{i}") for i in range(20)]
    assert position_bias_rate(results) == 1.0


def test_position_bias_rate_zero_for_consistent_judge(judge):
    results = [judge_pairwise(judge, "What is LoRA?", "low rank adaptation", "weather")
               for _ in range(10)]
    assert position_bias_rate(results) == 0.0


def test_win_rate_excludes_inconsistent_by_default():
    results = [
        JudgeResult(verdict=Verdict.A_WINS),
        JudgeResult(verdict=Verdict.B_WINS),
        JudgeResult(verdict=Verdict.INCONSISTENT, position_consistent=False),
    ]
    assert win_rate(results) == pytest.approx(0.5)   # 1 of 2, not 1 of 3


def test_win_rate_counts_ties_as_half():
    results = [JudgeResult(verdict=Verdict.A_WINS), JudgeResult(verdict=Verdict.TIE)]
    assert win_rate(results) == pytest.approx(0.75)


def test_win_rate_empty_pool():
    assert win_rate([]) == 0.0


def test_verbosity_bias_is_measurable():
    """A judge with a length preference should favour the longer answer."""
    biased = HeuristicJudge(verbosity_bias=1.0)
    short = "correct"
    long = "correct " + "padding words here " * 100
    assert biased.compare("correct", short, long) == "B"
