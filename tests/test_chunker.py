from dataclasses import replace

import pytest

from hindsight.chunker import body_lines, chunk_document
from hindsight.corpus import load_documents
from hindsight.evaluate import load_questions
from hindsight.scoring import supports

DOCS = load_documents()
DOC = DOCS["emandate-2026"]


def make(text):
    return replace(DOC, doc_id="demo", text=text)


def test_neighbouring_lines_are_packed_together():
    chunks = chunk_document(make("a b c\nd e\nf g h i"), max_words=5)
    assert [c.text.split() for c in chunks] == [["a", "b", "c", "d", "e"], ["f", "g", "h", "i"]]


def test_ids_and_doc_ids():
    chunks = chunk_document(make("a b\nc d"), max_words=2)
    assert [(c.chunk_id, c.doc_id) for c in chunks] == [("demo#0", "demo"), ("demo#1", "demo")]


def test_long_line_is_split_without_losing_words():
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_document(make(" ".join(words)), max_words=10)
    assert all(len(c.text.split()) <= 10 for c in chunks)
    assert set(words) == {w for c in chunks for w in c.text.split()}


def test_empty_document():
    assert chunk_document(make("")) == []


@pytest.mark.parametrize("doc", DOCS.values(), ids=lambda d: d.doc_id)
def test_real_documents(doc):
    chunks = chunk_document(doc, max_words=180)
    assert all(0 < len(c.text.split()) <= 180 for c in chunks)
    assert set(" ".join(body_lines(doc.text)).split()) == {w for c in chunks for w in c.text.split()}


def test_letterhead_is_dropped_but_rules_are_not():
    text = "Title\nMay 1, 2020\nThe Chairman\nMadam / Dear Sir,\nThe limit is 5.\nYours faithfully"
    assert body_lines(text) == ["The limit is 5.", "Yours faithfully"]
    assert body_lines("Chapter I\n1. The limit is 5.") == ["Chapter I", "1. The limit is 5."]


def test_every_gold_quote_survives_chunking():
    chunks = [c for doc in DOCS.values() for c in chunk_document(doc)]
    lost = [q["id"] for q in load_questions("all") if q["evidence"] and not any(supports(q, c) for c in chunks)]
    assert lost == []
