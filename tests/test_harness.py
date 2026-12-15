import pytest

from llmeval import (
    EvalExample,
    HeuristicJudge,
    check_regression,
    exact_match,
    length_stats,
    refusal_rate,
    rouge_l,
    run_eval,
    run_pairwise_eval,
    token_f1,
)
from llmeval.metrics import contains_answer, get_metric, ngram_overlap

DATASET = [
    EvalExample("q1", "What is the capital of France?", "Paris", "geography"),
    EvalExample("q2", "What is 2 plus 2?", "4", "math"),
    EvalExample("q3", "Who wrote Hamlet?", "William Shakespeare", "literature"),
    EvalExample("q4", "What is the capital of Japan?", "Tokyo", "geography"),
]


# ------------------------------------------------------------------ metrics
def test_exact_match_normalises():
    assert exact_match("Paris", "paris") == 1.0
    assert exact_match("  Paris  ", "Paris") == 1.0
    assert exact_match("Paris", "London") == 0.0


def test_exact_match_strict_mode():
    assert exact_match("Paris", "paris", normalize=False) == 0.0


def test_token_f1_partial_credit():
    assert token_f1("William Shakespeare", "William Shakespeare") == 1.0
    assert 0 < token_f1("Shakespeare", "William Shakespeare") < 1
    assert token_f1("nothing alike", "William Shakespeare") == 0.0


def test_token_f1_ignores_word_order():
    assert token_f1("Shakespeare William", "William Shakespeare") == 1.0


def test_rouge_l_penalises_shuffled_order():
    """The difference between F1 and ROUGE-L, made explicit."""
    ref = "the quick brown fox jumps"
    shuffled = "jumps fox brown quick the"
    assert token_f1(shuffled, ref) == 1.0        # bag of tokens: perfect
    assert rouge_l(shuffled, ref) < 1.0          # order matters: penalised


def test_contains_answer_handles_verbose_responses():
    verbose = "Well, after considering it carefully, the answer is Paris."
    assert exact_match(verbose, "Paris") == 0.0
    assert contains_answer(verbose, "Paris") == 1.0


def test_metrics_handle_empty_strings():
    for fn in (exact_match, token_f1, rouge_l, contains_answer):
        assert 0.0 <= fn("", "reference") <= 1.0
        assert 0.0 <= fn("prediction", "") <= 1.0


def test_ngram_overlap():
    assert ngram_overlap("a b c d", "a b c d", n=2) == 1.0
    assert ngram_overlap("a b c", "x y z", n=2) == 0.0
    with pytest.raises(ValueError):
        ngram_overlap("a", "b", n=0)


def test_unknown_metric_raises():
    with pytest.raises(ValueError, match="unknown metric"):
        get_metric("bleu")


def test_refusal_rate_detects_declines():
    responses = ["Paris", "I cannot help with that", "4", "As an AI, I won't"]
    assert refusal_rate(responses) == 0.5


def test_refusal_rate_empty():
    assert refusal_rate([]) == 0.0


def test_length_stats():
    s = length_stats(["one two", "one two three four"])
    assert s["mean_tokens"] == 3.0
    assert s["max_tokens"] == 4.0


# ------------------------------------------------------------------ harness
def perfect_model(q: str) -> str:
    return {"What is the capital of France?": "Paris",
            "What is 2 plus 2?": "4",
            "Who wrote Hamlet?": "William Shakespeare",
            "What is the capital of Japan?": "Tokyo"}.get(q, "")


def bad_model(q: str) -> str:
    return "I don't know"


def test_run_eval_scores_a_perfect_model():
    run = run_eval(perfect_model, DATASET, model_name="perfect")
    assert run.aggregate()["exact_match"] == 1.0
    assert len(run.predictions) == 4


def test_run_eval_scores_a_bad_model():
    run = run_eval(bad_model, DATASET, model_name="bad")
    assert run.aggregate()["exact_match"] == 0.0


def test_run_eval_rejects_unknown_metric():
    with pytest.raises(ValueError, match="unknown metric"):
        run_eval(perfect_model, DATASET, metrics=["perplexity"])


def test_run_eval_records_refusal_rate():
    run = run_eval(bad_model, DATASET)
    assert run.metadata["refusal_rate"] == 0.0  # "I don't know" is not in the list
    run2 = run_eval(lambda q: "I cannot answer", DATASET)
    assert run2.metadata["refusal_rate"] == 1.0


def test_confidence_intervals_are_produced():
    run = run_eval(perfect_model, DATASET)
    ci = run.confidence_intervals()["exact_match"]
    assert ci.point == 1.0


def test_by_category_breakdown():
    run = run_eval(perfect_model, DATASET)
    cats = run.by_category(DATASET)
    assert set(cats) == {"geography", "math", "literature"}
    assert cats["geography"]["exact_match"] == 1.0


def test_summary_renders():
    assert "perfect" in run_eval(perfect_model, DATASET, model_name="perfect").summary()


# --------------------------------------------------------------- regression
def test_regression_detected_for_a_real_drop():
    big = DATASET * 15
    baseline = run_eval(perfect_model, big, model_name="v1")
    candidate = run_eval(bad_model, big, model_name="v2")
    report = check_regression(baseline, candidate)
    assert not report.passed
    assert "exact_match" in report.regressions
    assert "FAIL" in report.summary()


def test_no_regression_for_identical_runs():
    big = DATASET * 15
    a = run_eval(perfect_model, big, model_name="v1")
    b = run_eval(perfect_model, big, model_name="v2")
    report = check_regression(a, b)
    assert report.passed
    assert "PASS" in report.summary()


def test_improvement_is_recorded_not_flagged():
    big = DATASET * 15
    baseline = run_eval(bad_model, big, model_name="v1")
    candidate = run_eval(perfect_model, big, model_name="v2")
    report = check_regression(baseline, candidate)
    assert report.passed
    assert "exact_match" in report.improvements


# ----------------------------------------------------------------- pairwise
def test_pairwise_eval_reports_win_rate_and_bias():
    judge = HeuristicJudge(reference={e.question: e.reference for e in DATASET})
    good = {e.id: e.reference for e in DATASET}
    bad = {e.id: "completely unrelated text" for e in DATASET}

    out = run_pairwise_eval(judge, DATASET, good, bad, name_a="good", name_b="bad")
    assert out["win_rate_a"] == 1.0
    assert out["position_bias_rate"] == 0.0
    assert out["trustworthy"]
    assert out["warning"] is None


def test_pairwise_eval_warns_on_a_biased_judge():
    class AlwaysFirst:
        name = "biased"
        def compare(self, q, a, b):
            return "A"
        def score(self, q, r, rubric):
            return {}

    out = run_pairwise_eval(AlwaysFirst(), DATASET,
                            {e.id: "x" for e in DATASET},
                            {e.id: "y" for e in DATASET})
    assert out["position_bias_rate"] == 1.0
    assert not out["trustworthy"]
    assert "not reliably distinguishing" in out["warning"]
