"""End-to-end tests for bilingual retrievers and benchmark invariants."""

from __future__ import annotations

from arabic_rag_bench.runner import DEFAULT_DATA_DIR, run_benchmark


def test_arabic_normalization_lifts_noisy_arabic_mrr() -> None:
    results = run_benchmark(DEFAULT_DATA_DIR)
    by_name = {r["retriever"]: r for r in results}

    raw_noisy = by_name["bm25_raw"]["slices"]["arabic_noisy_diacritics"]["mrr"]
    norm_noisy = by_name["bm25_arabic_norm"]["slices"]["arabic_noisy_diacritics"]["mrr"]
    hybrid_noisy = by_name["hybrid_rrf"]["slices"]["arabic_noisy_diacritics"]["mrr"]

    assert norm_noisy > raw_noisy
    assert hybrid_noisy > raw_noisy


def test_hybrid_rrf_achieves_strong_overall_recall() -> None:
    results = run_benchmark(DEFAULT_DATA_DIR)
    by_name = {r["retriever"]: r for r in results}

    hybrid = by_name["hybrid_rrf"]["overall"]
    raw = by_name["bm25_raw"]["overall"]

    assert hybrid["recall_at_3"] >= 0.85
    assert hybrid["mrr"] > raw["mrr"]
