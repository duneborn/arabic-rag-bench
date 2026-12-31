"""Unit tests for IR retrieval and groundedness metrics."""

from __future__ import annotations

import pytest

from arabic_rag_bench.metrics import faithfulness_score, mrr, ndcg_at_k, recall_at_k


def test_recall_at_k_basic_and_edge_cases() -> None:
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, k=1) == 0.0
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, k=2) == 0.5
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, k=3) == 1.0
    assert recall_at_k(["a"], set(), k=3) == 0.0
    assert recall_at_k(["a"], {"a"}, k=0) == 0.0


def test_mrr_ranks() -> None:
    assert mrr(["a", "b", "c"], {"a"}) == 1.0
    assert mrr(["a", "b", "c"], {"b"}) == 0.5
    assert mrr(["a", "b", "c"], {"z"}) == 0.0


def test_ndcg_at_k_ideal_and_discounted() -> None:
    assert ndcg_at_k(["a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)
    assert 0.0 < ndcg_at_k(["x", "a"], {"a"}, k=2) < 1.0
    assert ndcg_at_k(["x", "y"], {"a"}, k=2) == 0.0


def test_faithfulness_handles_arabic_diacritics() -> None:
    answer = "تَكْلِفَةُ الرُّخْصَةِ ١٥٠٠ دولار"
    contexts = ["توفر رخصة الذكاء الاصطناعي بتكلفة 1500 دولار سنويا"]
    score = faithfulness_score(answer, contexts)
    assert score >= 0.75
