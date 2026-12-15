"""Deterministic reference-based metrics.

Cheap, reproducible and free. They do not measure what a judge measures, but
they catch regressions a judge would miss and they do not drift when the
judge model is updated underneath you.
"""
from __future__ import annotations

import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def exact_match(prediction: str, reference: str, *, normalize: bool = True) -> float:
    if normalize:
        return float(" ".join(tokenize(prediction)) == " ".join(tokenize(reference)))
    return float(prediction == reference)


def token_f1(prediction: str, reference: str) -> float:
    """Token-overlap F1. The standard SQuAD-style metric.

    Bag-of-tokens, so it rewards a correct answer in any word order and
    forgives phrasing. It is also fooled by an answer that contains every
    right word in a nonsensical arrangement -- which is why it is a floor,
    not a ceiling.
    """
    pred, ref = Counter(tokenize(prediction)), Counter(tokenize(reference))
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((pred & ref).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def contains_answer(prediction: str, reference: str) -> float:
    """Whether the reference appears in the prediction.

    The right metric for a verbose model that answers correctly inside a
    paragraph of preamble -- exact match would score it zero.
    """
    return float(" ".join(tokenize(reference)) in " ".join(tokenize(prediction)))


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L via longest common subsequence.

    Unlike token F1, LCS respects ordering, so it penalises a shuffled answer
    that F1 would score perfectly.
    """
    p, r = tokenize(prediction), tokenize(reference)
    if not p or not r:
        return 0.0

    # O(len(p) * len(r)) DP over two rows.
    prev = [0] * (len(r) + 1)
    for i in range(1, len(p) + 1):
        cur = [0] * (len(r) + 1)
        for j in range(1, len(r) + 1):
            cur[j] = prev[j - 1] + 1 if p[i - 1] == r[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def ngram_overlap(prediction: str, reference: str, n: int = 3) -> float:
    if n < 1:
        raise ValueError("n must be >= 1")
    p, r = tokenize(prediction), tokenize(reference)
    pg = {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    rg = {tuple(r[i:i + n]) for i in range(len(r) - n + 1)}
    if not pg or not rg:
        return 0.0
    return len(pg & rg) / len(pg | rg)


def refusal_rate(predictions: list[str]) -> float:
    """Share of responses that decline to answer.

    Worth tracking separately: a safety change that raises refusals will also
    raise average quality scores on the examples it still answers, which looks
    like an improvement.
    """
    patterns = (
        "i can't", "i cannot", "i'm not able", "i am not able", "i won't",
        "i will not", "as an ai", "i'm unable", "i am unable",
        "i don't have the ability", "i apologize, but",
    )
    if not predictions:
        return 0.0
    hits = sum(1 for p in predictions if any(s in p.lower() for s in patterns))
    return hits / len(predictions)


def length_stats(predictions: list[str]) -> dict[str, float]:
    """Response length distribution.

    Judges exhibit verbosity bias, so a quality gain accompanied by a large
    length increase deserves suspicion before celebration.
    """
    if not predictions:
        return {"mean_chars": 0.0, "mean_tokens": 0.0, "max_tokens": 0.0}
    tokens = [len(tokenize(p)) for p in predictions]
    return {
        "mean_chars": sum(len(p) for p in predictions) / len(predictions),
        "mean_tokens": sum(tokens) / len(tokens),
        "max_tokens": float(max(tokens)),
        "min_tokens": float(min(tokens)),
    }


METRICS = {
    "exact_match": exact_match,
    "token_f1": token_f1,
    "contains_answer": contains_answer,
    "rouge_l": rouge_l,
}


def get_metric(name: str):
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}; choose from {sorted(METRICS)}")
    return METRICS[name]
