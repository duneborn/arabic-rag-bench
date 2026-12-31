"""IR retrieval and RAG groundedness evaluation metrics."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from arabic_rag_bench.normalize import tokenize
from arabic_rag_bench.retrievers import Retriever


@dataclass(frozen=True)
class QueryCase:
    """One labeled query in the bilingual evaluation set."""

    query_id: str
    slice_name: str
    query: str
    relevant_doc_ids: tuple[str, ...]
    reference_answer: str


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant documents found in the top-k retrieved results."""
    if not relevant or k <= 0:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return hits / len(relevant)


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    """Reciprocal rank of the first relevant document."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Binary Normalized Discounted Cumulative Gain at cutoff k."""
    if not relevant or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def faithfulness_score(answer: str, contexts: list[str]) -> float:
    """Normalized lexical groundedness of an answer against retrieved contexts."""
    ans_tokens = set(tokenize(answer, arabic_norm=True, light_stem=True))
    if not ans_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for ctx in contexts:
        ctx_tokens.update(tokenize(ctx, arabic_norm=True, light_stem=True))
    if not ctx_tokens:
        return 0.0
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def evaluate_run(
    retriever: Retriever,
    queries: list[QueryCase],
    doc_texts: dict[str, str],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate a retriever across all queries and return overall + per-slice metrics."""
    by_slice: dict[str, list[dict[str, float]]] = {}
    all_rows: list[dict[str, float]] = []

    for case in queries:
        t0 = time.perf_counter()
        ranked = retriever.retrieve(case.query, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        retrieved_ids = [doc_id for doc_id, _ in ranked]
        relevant = set(case.relevant_doc_ids)
        top_contexts = [doc_texts[d] for d in retrieved_ids[:3] if d in doc_texts]

        row = {
            "recall_at_1": recall_at_k(retrieved_ids, relevant, 1),
            "recall_at_3": recall_at_k(retrieved_ids, relevant, 3),
            "recall_at_5": recall_at_k(retrieved_ids, relevant, 5),
            "mrr": mrr(retrieved_ids, relevant),
            "ndcg_at_5": ndcg_at_k(retrieved_ids, relevant, 5),
            "groundedness": faithfulness_score(case.reference_answer, top_contexts),
            "latency_ms": elapsed_ms,
        }
        all_rows.append(row)
        by_slice.setdefault(case.slice_name, []).append(row)

    def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
        n = len(rows) or 1
        latencies = [r["latency_ms"] for r in rows]
        return {
            "count": float(len(rows)),
            "recall_at_1": round(sum(r["recall_at_1"] for r in rows) / n, 4),
            "recall_at_3": round(sum(r["recall_at_3"] for r in rows) / n, 4),
            "recall_at_5": round(sum(r["recall_at_5"] for r in rows) / n, 4),
            "mrr": round(sum(r["mrr"] for r in rows) / n, 4),
            "ndcg_at_5": round(sum(r["ndcg_at_5"] for r in rows) / n, 4),
            "groundedness": round(sum(r["groundedness"] for r in rows) / n, 4),
            "p50_ms": round(_percentile(latencies, 50), 3),
            "p95_ms": round(_percentile(latencies, 95), 3),
        }

    return {
        "retriever": retriever.name,
        "overall": summarize(all_rows),
        "slices": {name: summarize(rows) for name, rows in sorted(by_slice.items())},
    }
