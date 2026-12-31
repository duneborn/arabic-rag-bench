"""Arabic + English RAG retrieval and groundedness benchmark."""

from arabic_rag_bench.metrics import evaluate_run, faithfulness_score, mrr, ndcg_at_k, recall_at_k
from arabic_rag_bench.normalize import normalize_text, tokenize
from arabic_rag_bench.retrievers import (
    BM25Retriever,
    CharNgramTFIDFRetriever,
    HybridRRFRetriever,
)

__all__ = [
    "BM25Retriever",
    "CharNgramTFIDFRetriever",
    "HybridRRFRetriever",
    "evaluate_run",
    "faithfulness_score",
    "mrr",
    "ndcg_at_k",
    "normalize_text",
    "recall_at_k",
    "tokenize",
]
