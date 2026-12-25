"""The test set is only as good as its evidence: every gold quote must exist in the RBI text."""
import re
from datetime import date

import pytest

from hindsight.corpus import load_documents
from hindsight.evaluate import load_questions

DOCS = load_documents()
QUESTIONS = load_questions("all")


def squash(text):
    return re.sub(r"\s+", " ", text)


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_evidence_is_real_and_in_force(q):
    as_of = date.fromisoformat(q["as_of"])
    assert bool(q["evidence"]) == bool(q["accept"]), "answerable questions need both"
    for e in q["evidence"]:
        doc = DOCS[e["doc_id"]]
        assert squash(e["quote"]) in squash(doc.text)
        assert doc.effective_from <= as_of
        assert doc.effective_to is None or as_of < doc.effective_to


def test_ids_unique_and_amendments_exist():
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)
    for doc in DOCS.values():
        assert all(DOCS[a].issued <= doc.issued for a in doc.amends)
