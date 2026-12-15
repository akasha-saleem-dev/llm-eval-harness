"""llm-eval-harness: statistically sound LLM evaluation."""
from .harness import (
    EvalExample,
    EvalRun,
    Prediction,
    RegressionReport,
    check_regression,
    load_dataset,
    run_eval,
    run_pairwise_eval,
    save_run,
)
from .judges import (
    HeuristicJudge,
    Judge,
    JudgeResult,
    Rubric,
    RubricCriterion,
    Verdict,
    judge_pairwise,
    position_bias_rate,
    win_rate,
)
from .metrics import (
    METRICS,
    contains_answer,
    exact_match,
    length_stats,
    refusal_rate,
    rouge_l,
    token_f1,
)
from .statistics import (
    ComparisonResult,
    ConfidenceInterval,
    bootstrap_ci,
    cohens_d_paired,
    cohens_kappa,
    compare_models,
    interpret_kappa,
    paired_permutation_test,
    required_sample_size,
)

__version__ = "0.3.0"
__all__ = [
"ComparisonResult", "ConfidenceInterval", "EvalExample",
    "EvalRun", "HeuristicJudge", "Judge", "JudgeResult", "METRICS",
    "Prediction", "RegressionReport", "Rubric", "RubricCriterion", "Verdict",
    "bootstrap_ci", "check_regression", "cohens_d_paired", "cohens_kappa",
    "compare_models", "contains_answer", "exact_match", "interpret_kappa",
    "judge_pairwise", "length_stats", "load_dataset",
    "paired_permutation_test", "position_bias_rate", "refusal_rate",
    "required_sample_size", "rouge_l", "run_eval", "run_pairwise_eval",
    "save_run", "token_f1", "win_rate",
]
