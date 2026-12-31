"""CLI runner to execute and reproduce the Arabic + English RAG benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from arabic_rag_bench.metrics import QueryCase, evaluate_run
from arabic_rag_bench.retrievers import (
    BM25Retriever,
    CharNgramTFIDFRetriever,
    Document,
    HybridRRFRetriever,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT_PATH = REPO_ROOT / "results" / "benchmark_results.json"


def load_corpus(path: Path) -> list[Document]:
    docs: list[Document] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            docs.append(
                Document(
                    doc_id=row["doc_id"],
                    lang=row["lang"],
                    domain=row["domain"],
                    title=row["title"],
                    text=row["text"],
                )
            )
    return docs


def load_queries(path: Path) -> list[QueryCase]:
    cases: list[QueryCase] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cases.append(
                QueryCase(
                    query_id=row["query_id"],
                    slice_name=row["slice"],
                    query=row["query"],
                    relevant_doc_ids=tuple(row["relevant_doc_ids"]),
                    reference_answer=row["reference_answer"],
                )
            )
    return cases


def run_benchmark(data_dir: Path = DEFAULT_DATA_DIR) -> list[dict[str, Any]]:
    docs = load_corpus(data_dir / "corpus.jsonl")
    queries = load_queries(data_dir / "queries.jsonl")
    doc_texts = {d.doc_id: d.full_text for d in docs}

    bm25_raw = BM25Retriever(docs, arabic_norm=False, light_stem=False, name="bm25_raw")
    bm25_norm = BM25Retriever(docs, arabic_norm=True, light_stem=True, name="bm25_arabic_norm")
    char_tfidf = CharNgramTFIDFRetriever(docs, name="char_ngram_tfidf")
    hybrid = HybridRRFRetriever([bm25_norm, char_tfidf], name="hybrid_rrf")

    return [evaluate_run(r, queries, doc_texts) for r in (bm25_raw, bm25_norm, char_tfidf, hybrid)]


def format_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Groundedness | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        o = row["overall"]
        lines.append(
            f"| `{row['retriever']}` | {o['recall_at_1']:.4f} | {o['recall_at_3']:.4f} | "
            f"{o['recall_at_5']:.4f} | {o['mrr']:.4f} | {o['ndcg_at_5']:.4f} | "
            f"{o['groundedness']:.4f} | {o['p95_ms']:.3f} |"
        )
    lines.append("")
    lines.append("### Per-Slice MRR Breakdown")
    lines.append("")
    slice_names = sorted(results[0]["slices"].keys()) if results else []
    header = "| Retriever | " + " | ".join(f"`{s}`" for s in slice_names) + " |"
    sep = "|---|" + "|".join("---:" for _ in slice_names) + "|"
    lines.extend([header, sep])
    for row in results:
        vals = " | ".join(f"{row['slices'][s]['mrr']:.4f}" for s in slice_names)
        lines.append(f"| `{row['retriever']}` | {vals} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run arabic-rag-bench evaluation suite")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that Arabic-normalized and hybrid retrievers outperform raw BM25 on noisy Arabic.",
    )
    args = parser.parse_args(argv)

    results = run_benchmark(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(format_markdown(results))

    if args.check:
        by_name = {r["retriever"]: r for r in results}
        raw_noisy = by_name["bm25_raw"]["slices"]["arabic_noisy_diacritics"]["mrr"]
        norm_noisy = by_name["bm25_arabic_norm"]["slices"]["arabic_noisy_diacritics"]["mrr"]
        hybrid_overall = by_name["hybrid_rrf"]["overall"]["mrr"]
        raw_overall = by_name["bm25_raw"]["overall"]["mrr"]
        if norm_noisy <= raw_noisy:
            raise SystemExit(
                f"Expected bm25_arabic_norm noisy-Arabic MRR ({norm_noisy}) > bm25_raw ({raw_noisy})"
            )
        if hybrid_overall < raw_overall:
            raise SystemExit(
                f"Expected hybrid_rrf overall MRR ({hybrid_overall}) >= bm25_raw ({raw_overall})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
