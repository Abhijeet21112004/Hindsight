import pytest

from hindsight.corpus import Chunk
from hindsight.scoring import judge, mentions, normalise, supports, wilson


@pytest.mark.parametrize("text", ["₹1,00,000/-", "Rs. 1 lakh", "INR 100000", "1.0 lakh", "100,000"])
def test_money_forms_agree(text):
    assert normalise(text) == "100000"


@pytest.mark.parametrize("text,target,expected", [
    ("₹15,000 per transaction", "5000", False), ("₹5,000.", "5000", True), ("five per cent", "5%", True),
    ("15%", "5%", False), ("T + 5 days", "t+5", True), ("T+5", "5", False), ("three working days", "3", True),
    ("5.5 days", "5", False), ("not", "no", False), ("No.", "no", True), ("0.5", "5", False),
])
def test_whole_token_matching(text, target, expected):
    assert mentions(text, target) is expected


Q = {"accept": ["15000"], "reject": ["5000"], "evidence": [{"doc_id": "d", "quote": "up to  ₹15,000"}]}
NONE = {"accept": [], "reject": [], "evidence": []}


@pytest.mark.parametrize("question,value,abstain,label", [
    (Q, "₹15,000", False, "correct"), (Q, "₹5,000", False, "stale"),
    (Q, "₹5,000 or ₹15,000", False, "stale"), (Q, "₹70", False, "wrong"), (Q, "", True, "missed"),
    (NONE, "", True, "correct"), (NONE, "₹70", False, "invented"),
])
def test_labels(question, value, abstain, label):
    assert judge(question, {"value": value, "abstain": abstain}) == label


def test_support_needs_quote_and_document():
    assert supports(Q, Chunk("d#0", "d", "limit is up to ₹15,000 now"))
    assert not supports(Q, Chunk("x#0", "x", "limit is up to ₹15,000 now"))
    assert not supports(Q, Chunk("d#1", "d", "unrelated"))


def test_wilson_is_wide_for_small_samples():
    low, high = wilson(15, 20)
    assert low == pytest.approx(0.531, abs=0.01) and high == pytest.approx(0.888, abs=0.01)
