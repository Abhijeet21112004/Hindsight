from datetime import date

import pytest

from hindsight.corpus import Chunk, load_documents
from hindsight.prompts import VERSIONS, build_messages

DOCS = load_documents()
CHUNKS = [Chunk("emandate-2026#4", "emandate-2026", "up to ₹15,000 per transaction"),
          Chunk("auth-2025#1", "auth-2025", "two distinct factors")]


@pytest.mark.parametrize("version", VERSIONS)
def test_model_sees_everything_it_needs(version):
    messages = build_messages(version, "What is the limit?", date(2026, 12, 25), CHUNKS, DOCS)
    assert next(m["role"] for m in messages) == "system" and messages[-1]["role"] == "user"
    text = "\n".join(m["content"] for m in messages)
    for needed in ("What is the limit?", "2026-12-25", "emandate-2026#4", "auth-2025#1",
                   "up to ₹15,000 per transaction", "two distinct factors", "2026-04-21", "2026-04-01",
                   "value", "citations", "abstain"):
        assert needed in text, f"prompt never mentions {needed!r}"


def test_unknown_version():
    with pytest.raises(ValueError):
        build_messages("no-such-version", "q", date(2026, 12, 25), CHUNKS, DOCS)


def test_v4_orders_sources_and_flags_amended_rules():
    chunks = [Chunk("contactless-2020#0", "contactless-2020", "limit is 5,000"),
              Chunk("contactless-2015#0", "contactless-2015", "limit is 2,000")]
    now = build_messages("v4", "q", date(2026, 12, 25), chunks, DOCS)[-1]["content"]
    assert now.index("2,000") < now.index("5,000") and now.count("OLDER RULE") == 1
    before = build_messages("v4", "q", date(2018, 1, 1), chunks[1:], DOCS)[-1]["content"]
    assert "OLDER RULE" not in before
