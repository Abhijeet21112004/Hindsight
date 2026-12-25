"""Find the passages that answer a question, using only rules in force on a given date."""
import math
import re
from collections import Counter
from datetime import date

import numpy as np

from .corpus import Chunk, Document


def tokenize(text: str) -> list[str]:
    """Lowercased words and numbers. Digit commas go first, so "1,00,000" becomes "100000"."""
    return re.findall(r"[a-z0-9]+", re.sub(r"(?<=\d),(?=\d)", "", text.lower()))


class BM25:
    """Keyword ranking: rare words count more, repeats count less each time, long texts are damped."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.size = len(texts)
        counts = [Counter(tokenize(text)) for text in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=float)
        average = lengths.mean() if self.size and lengths.any() else 1.0
        damping = k1 * (1 - b + b * lengths / average)

        # For each word: which texts contain it, and how much it adds to each one's score.
        postings: dict[str, list[tuple[int, int]]] = {}
        for i, counter in enumerate(counts):
            for word, tf in counter.items():
                postings.setdefault(word, []).append((i, tf))
        self.weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for word, entries in postings.items():
            rows = np.array([i for i, _ in entries])
            tf = np.array([t for _, t in entries], dtype=float)
            idf = math.log(1 + (self.size - len(entries) + 0.5) / (len(entries) + 0.5))
            self.weights[word] = (rows, idf * tf * (k1 + 1) / (tf + damping[rows]))

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(self.size)
        for word in tokenize(query):
            if word in self.weights:
                rows, weights = self.weights[word]
                total[rows] += weights
        return total


def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Similarity of direction, ignoring length. The small constant avoids dividing by zero."""
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    return matrix @ query / np.maximum(lengths, 1e-12)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Merge rankings by position. BM25 and cosine scores are on different scales; ranks are not."""
    totals: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            totals[item] = totals.get(item, 0.0) + 1 / (k + rank)
    return sorted(totals, key=totals.get, reverse=True)


def in_force(doc: Document, as_of: date) -> bool:
    return doc.effective_from <= as_of and (doc.effective_to is None or as_of < doc.effective_to)


def amenders(doc_id: str, documents: dict[str, Document], as_of: date) -> set[str]:
    """Documents in force that change `doc_id`, directly or through another amendment."""
    found: set[str] = set()
    queue = [doc_id]
    while queue:
        target = queue.pop()
        for doc in documents.values():
            if target in doc.amends and doc.doc_id not in found and in_force(doc, as_of):
                found.add(doc.doc_id)
                queue.append(doc.doc_id)
    return found


class Retriever:
    """`embed` is a function: list[str] -> 2-D array, one row per text."""

    def __init__(self, chunks: list[Chunk], documents: dict[str, Document], embed):
        self.chunks, self.documents, self.embed = chunks, documents, embed
        # "The limit is increased to Rs 500" does not say which limit, so index the title as well.
        self.texts = [f"{documents[c.doc_id].title}\n{c.text}" for c in chunks]
        self.bm25 = BM25(self.texts)
        self._matrix: np.ndarray | None = None

    @property
    def matrix(self) -> np.ndarray:
        """Embedded on first use, so keyword search works without Ollama."""
        if self._matrix is None:
            self._matrix = self.embed([f"search_document: {t}" for t in self.texts])
        return self._matrix

    def search(
        self,
        question: str,
        as_of: date,
        k: int = 5,
        mode: str = "hybrid",
        use_dates: bool = True,
    ) -> list[Chunk]:
        """The k best chunks, best first. mode is "bm25", "dense" or "hybrid".

        use_dates drops rules not in force on `as_of` before ranking, so k results remain.
        """
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"unknown mode {mode!r}")
        allowed = [
            i
            for i, chunk in enumerate(self.chunks)
            if not use_dates or in_force(self.documents[chunk.doc_id], as_of)
        ]
        rankings = []
        if mode != "dense":
            keyword = self.bm25.scores(question)
            rankings.append(sorted(allowed, key=lambda i: -keyword[i]))
        if mode != "bm25":
            query = self.embed([f"search_query: {question}"])[0]
            meaning = cosine_scores(query, self.matrix)
            rankings.append(sorted(allowed, key=lambda i: -meaning[i]))
        ranking = reciprocal_rank_fusion(rankings)
        return [self.chunks[i] for i in ranking[:k]]
