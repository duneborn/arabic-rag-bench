"""Pure-Python retrievers for reproducible Arabic + English RAG benchmarking."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from arabic_rag_bench.normalize import normalize_text, tokenize


@dataclass(frozen=True)
class Document:
    """A single document in the benchmark corpus."""

    doc_id: str
    lang: str
    domain: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.title} {self.text}"


class Retriever(Protocol):
    """Protocol implemented by all benchmark retrievers."""

    name: str

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Return ``top_k`` ``(doc_id, score)`` pairs sorted descending by score."""
        ...


class BM25Retriever:
    """Okapi BM25 retriever with configurable Arabic normalization."""

    def __init__(
        self,
        documents: list[Document],
        *,
        arabic_norm: bool = True,
        light_stem: bool = True,
        k1: float = 1.5,
        b: float = 0.75,
        name: str | None = None,
    ) -> None:
        self.arabic_norm = arabic_norm
        self.light_stem = light_stem
        self.k1 = k1
        self.b = b
        self.name = name or ("bm25_arabic_norm" if arabic_norm else "bm25_raw")
        self._doc_ids: list[str] = [d.doc_id for d in documents]
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for doc in documents:
            tokens = tokenize(
                doc.full_text,
                arabic_norm=self.arabic_norm,
                light_stem=self.light_stem,
            )
            tf = Counter(tokens)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(documents)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        q_tokens = tokenize(
            query,
            arabic_norm=self.arabic_norm,
            light_stem=self.light_stem,
        )
        scores: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self._doc_ids):
            tf = self._doc_tfs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append((doc_id, score))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


def _char_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> Counter[str]:
    norm = " ".join(normalize_text(text, arabic_norm=True).split())
    padded = f" {norm} "
    counts: Counter[str] = Counter()
    length = len(padded)
    for n in range(min_n, max_n + 1):
        for i in range(max(0, length - n + 1)):
            gram = padded[i : i + n]
            if gram.strip():
                counts[gram] += 1
    return counts


class CharNgramTFIDFRetriever:
    """Character n-gram TF-IDF cosine retriever resilient to Arabic morphology."""

    def __init__(
        self,
        documents: list[Document],
        *,
        min_n: int = 3,
        max_n: int = 5,
        name: str = "char_ngram_tfidf",
    ) -> None:
        self.name = name
        self.min_n = min_n
        self.max_n = max_n
        self._doc_ids = [d.doc_id for d in documents]
        raw_tfs = [_char_ngrams(d.full_text, min_n, max_n) for d in documents]
        df: Counter[str] = Counter()
        for tf in raw_tfs:
            for gram in tf:
                df[gram] += 1

        n_docs = len(documents)
        self._idf = {
            gram: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for gram, freq in df.items()
        }
        self._vectors: list[dict[str, float]] = []
        self._norms: list[float] = []
        for tf in raw_tfs:
            vec = {g: (1.0 + math.log(c)) * self._idf[g] for g, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._vectors.append(vec)
            self._norms.append(norm)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        q_tf = _char_ngrams(query, self.min_n, self.max_n)
        q_vec = {
            g: (1.0 + math.log(c)) * self._idf[g]
            for g, c in q_tf.items()
            if g in self._idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scores: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self._doc_ids):
            d_vec = self._vectors[idx]
            dot = sum(v * d_vec.get(g, 0.0) for g, v in q_vec.items())
            scores.append((doc_id, dot / (q_norm * self._norms[idx])))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


class HybridRRFRetriever:
    """Reciprocal Rank Fusion (RRF) combining multiple retrievers."""

    def __init__(
        self,
        retrievers: list[Retriever],
        *,
        rrf_k: int = 60,
        candidate_k: int = 20,
        name: str = "hybrid_rrf",
    ) -> None:
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.name = name

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        fused: dict[str, float] = {}
        for retriever in self.retrievers:
            ranked = retriever.retrieve(query, top_k=self.candidate_k)
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                if score <= 0.0:
                    continue
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
        return ordered[:top_k]
