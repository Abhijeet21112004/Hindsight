"""Rule-based scoring. No LLM judge, so scores are repeatable and free."""
import math
import re

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
NUMBER = {word: str(i) for i, word in enumerate(WORDS)}


def normalise(text: str) -> str:
    """Bring "₹1,00,000/-", "Rs. 1 lakh" and "100000" to the same form."""
    text = text.lower().replace(",", "").replace("₹", " ").replace("/-", " ")
    text = re.sub(r"\b(rs|inr)\b\.?", " ", text)
    text = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: NUMBER[m.group()], text)
    text = re.sub(r"\s*(per\s?cent|percent|%)", "%", text)
    for word, factor in (("lakh", 100_000), ("crore", 10_000_000)):
        text = re.sub(rf"(\d+(?:\.\d+)?)\s*{word}s?\b", lambda m, f=factor: f"{float(m[1]) * f:.0f}", text)
    text = re.sub(r"\bt\s*\+\s*(\d)", r"t+\1", text)
    text = re.sub(r"(\d)\.0+\b", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def mentions(text: str, target: str) -> bool:
    """Whole-token match: "5000" is not found inside "15000"."""
    pattern = rf"(?<![\w.+]){re.escape(normalise(target))}(?![\w%+]|\.\d)"
    if target.endswith("%"):
        pattern = rf"(?<![\w.]){re.escape(normalise(target))}"
    return re.search(pattern, normalise(text)) is not None


def judge(question: dict, reply: dict) -> str:
    """One label per answer.

    correct        right value, or abstained when the rules in force do not answer the question
    stale          gave a value from another version of the rule (the failure this project targets)
    wrong          any other wrong value
    missed         abstained although the answer was available
    invented       answered although nothing in force answers the question
    broken         the reply was not usable JSON
    """
    if reply.get("broken"):
        return "broken"
    answerable = bool(question["accept"])
    if reply["abstain"]:
        return "missed" if answerable else "correct"
    if not answerable:
        return "invented"
    if any(mentions(reply["value"], bad) for bad in question["reject"]):
        return "stale"
    return "correct" if any(mentions(reply["value"], ok) for ok in question["accept"]) else "wrong"


def supports(question: dict, chunk) -> bool:
    """Does this chunk contain one of the gold quotes, from the right document?"""
    squash = re.compile(r"\s+")
    text = squash.sub(" ", chunk.text)
    return any(
        e["doc_id"] == chunk.doc_id and squash.sub(" ", e["quote"]) in text
        for e in question["evidence"]
    )


def wilson(successes: int, n: int) -> tuple[float, float]:
    """95% interval for a proportion. With about 20 questions it is wide; report it anyway."""
    if n == 0:
        return (0.0, 1.0)
    z, p = 1.96, successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))
