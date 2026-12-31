# arabic-rag-bench

[![CI](https://github.com/duneborn/arabic-rag-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/duneborn/arabic-rag-bench/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

A reproducible, zero-API-key **Arabic + English RAG retrieval and groundedness benchmark** designed to measure real failure modes in bilingual Gulf/MENA retrieval pipelines.

## Why This Exists

Standard English-first RAG pipelines quietly break on Arabic and bilingual queries when users enter:
- **Diacritics (tashkeel) and kashida elongation** (`رُخْصَةُ الذَّكَاءِ` vs `رخصة الذكاء`)
- **Orthographic variants** (`أ / إ / آ` vs `ا`, `ة` vs `ه`, `ى` vs `ي`)
- **Eastern Arabic numerals** (`١٥٠٠` vs `1500`)
- **Arabic proclitic prefixes** (`والذكاء`, `بالذكاء`, `الذكاء`)
- **Code-switched Arabic + English queries** (e.g., `"ما هي مزايا AI Licence في DIFC و Ignyte؟"`)

`arabic-rag-bench` evaluates 4 pure-Python retrievers across 30 bilingual documents (15 Arabic, 15 English) and 36 labeled queries split into 4 slices (`arabic_clean`, `arabic_noisy_diacritics`, `code_switched_bilingual`, `english`).

## Verified Benchmark Results

Reproduced via `python -m arabic_rag_bench.runner --check` (see [`results/benchmark_results.json`](results/benchmark_results.json)):

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Groundedness | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25_raw` | 0.6343 | 0.7824 | 0.8241 | 0.7856 | 0.7822 | 0.7416 | 0.076 |
| `bm25_arabic_norm` | 0.8565 | 0.9491 | 0.9630 | 0.9792 | 0.9623 | 0.8730 | 0.089 |
| `char_ngram_tfidf` | 0.8565 | 0.9722 | 1.0000 | 0.9861 | 0.9861 | 0.9068 | 0.979 |
| `hybrid_rrf` | 0.8565 | 0.9630 | 0.9861 | 0.9861 | 0.9764 | 0.8837 | 1.030 |

### Per-Slice MRR Breakdown

| Retriever | `arabic_clean` | `arabic_noisy_diacritics` | `code_switched_bilingual` | `english` |
|---|---:|---:|---:|---:|
| `bm25_raw` | 1.0000 | 0.2259 | 0.9167 | 1.0000 |
| `bm25_arabic_norm` | 1.0000 | 1.0000 | 0.9167 | 1.0000 |
| `char_ngram_tfidf` | 1.0000 | 1.0000 | 0.9444 | 1.0000 |
| `hybrid_rrf` | 1.0000 | 1.0000 | 0.9444 | 1.0000 |

**Key takeaway:** Raw BM25 drops to **0.2259 MRR** on diacritized/variant Arabic queries. Adding Arabic Unicode normalization + light prefix stripping lifts noisy-Arabic MRR to **1.0000** and overall Recall@3 from **0.7824 → 0.9491**, while character n-gram TF-IDF and Hybrid RRF push overall MRR to **0.9861** and code-switched bilingual MRR to **0.9444**.

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v
python -m arabic_rag_bench.runner --check
```

## Project Layout

```text
arabic-rag-bench/
├── .github/workflows/ci.yml        # Python 3.11 & 3.12 test + benchmark CI
├── data/
│   ├── corpus.jsonl                # 30 bilingual Arabic + English documents
│   └── queries.jsonl               # 36 labeled queries across 4 slices
├── results/
│   └── benchmark_results.json      # Reproducible benchmark output
├── src/arabic_rag_bench/
│   ├── normalize.py                # Arabic/English NFC, tashkeel, Alef/Ta Marbuta, prefix stripping
│   ├── retrievers.py               # BM25 (raw & normalized), CharNgram TF-IDF, Hybrid RRF
│   ├── metrics.py                  # Recall@k, MRR, NDCG@k, Groundedness, p50/p95 latency
│   └── runner.py                   # CLI runner + CI regression check
└── tests/
    ├── test_normalize.py
    ├── test_metrics.py
    └── test_retrievers.py
```

## Author

Built by **Ibrahim Ali Murad Al Bulshi** ([GitHub](https://github.com/duneborn) · [Portfolio](https://duneborn.github.io)).
