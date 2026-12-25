import math
from datetime import date

import numpy as np
import pytest

from hindsight.corpus import Chunk, load_documents
from hindsight.retriever import BM25, Retriever, cosine_scores, reciprocal_rank_fusion, tokenize

TODAY = date(2026, 12, 25)


def test_tokenize_makes_amounts_match():
    assert "15000" in tokenize("up to ₹15,000/- per transaction")
    assert "15000" in tokenize("15000")
    assert tokenize("FASTag, NCMC.") == ["fastag", "ncmc"]


def test_bm25_ranks_rare_words_higher():
    scores = BM25(["the bank and the card", "the bank and the fastag", "the bank"]).scores("bank fastag")
    assert scores.shape == (3,) and int(np.argmax(scores)) == 1


def test_bm25_unknown_word_scores_zero():
    assert BM25(["a b", "c d"]).scores("zzz").tolist() == [0, 0]


def test_bm25_matches_the_formula_by_hand():
    # idf = ln(1 + (N - df + 0.5) / (df + 0.5)); lengths 3 and 1, average 2
    score = BM25(["cat cat dog", "dog"], k1=1.5, b=0.75).scores("cat")[0]
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    assert score == pytest.approx(idf * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2)))


def test_cosine_ignores_vector_length():
    scores = cosine_scores(np.array([1.0, 0.0]), np.array([[10.0, 0.0], [1.0, 1.0], [0.0, 3.0]]))
    assert scores == pytest.approx([1.0, 1 / math.sqrt(2), 0.0])


def test_rrf_rewards_agreement():
    assert reciprocal_rank_fusion([[0, 1, 2], [3, 1, 0]])[:2] == [0, 1]
    assert sorted(reciprocal_rank_fusion([[0], [1]])) == [0, 1]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_returns_k_chunks_best_first(mode):
    docs = load_documents()
    chunks = [Chunk(f"emandate-2026#{i}", "emandate-2026", t) for i, t in
              enumerate(["fastag top up", "insurance premium", "customer notice"])]
    vocabulary = ["fastag", "insurance", "notice"]

    def embed(texts):
        return np.array([[float(w in t.lower()) + 0.01 for w in vocabulary] for t in texts])

    hits = Retriever(chunks, docs, embed).search("insurance", TODAY, k=2, mode=mode)
    assert len(hits) == 2 and hits[0].chunk_id == "emandate-2026#1"
