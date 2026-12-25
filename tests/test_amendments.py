from datetime import date

import pytest

from hindsight.corpus import load_documents
from hindsight.retriever import amenders

DOCS = load_documents()


@pytest.mark.parametrize("doc_id,day,expected", [
    ("contactless-2015", date(2018, 6, 1), set()),
    ("contactless-2015", date(2020, 12, 15), set()),  # issued but not yet in effect
    ("contactless-2015", date(2026, 12, 25), {"contactless-2020"}),
    ("emandate-2020", date(2024, 1, 1), {"emandate-2021", "emandate-2022", "emandate-2023"}),  # chained
    ("emandate-2019", date(2026, 12, 25), set()),  # every amender is itself repealed
])
def test_amenders(doc_id, day, expected):
    assert amenders(doc_id, DOCS, day) == expected
