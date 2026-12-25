from datetime import date

import numpy as np
import pytest

from hindsight.corpus import Chunk, load_documents
from hindsight.retriever import Retriever, in_force

DOCS = load_documents()


@pytest.mark.parametrize("doc_id,day,expected", [
    ("emandate-2022", date(2022, 6, 15), False),
    ("emandate-2022", date(2022, 6, 16), True),  # first day counts
    ("emandate-2022", date(2026, 4, 20), True),
    ("emandate-2022", date(2026, 4, 21), False),  # repeal day does not
    ("emandate-2026", date(2030, 1, 1), True),
    ("contactless-2020", date(2020, 12, 15), False),  # issued December 4, applies from January 1
    ("liability-2027", date(2026, 12, 25), False),
])
def test_in_force(doc_id, day, expected):
    assert in_force(DOCS[doc_id], day) is expected


@pytest.fixture
def retriever():
    chunks = [Chunk(f"{d}#0", d, "recurring limit") for d in
              ("emandate-2019", "emandate-2020", "emandate-2022", "emandate-2026", "auth-2025")]
    return Retriever(chunks, DOCS, lambda texts: np.ones((len(texts), 3)))


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_filter_happens_before_the_top_k_cut(retriever, mode):
    hits = retriever.search("recurring limit", date(2026, 12, 25), k=2, mode=mode)
    assert {c.doc_id for c in hits} == {"emandate-2026", "auth-2025"}


def test_filter_can_be_switched_off(retriever):
    assert len(retriever.search("recurring limit", date(2026, 12, 25), k=5, use_dates=False)) == 5
