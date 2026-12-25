"""Prompt versions. All are kept, so that any two can be compared with hindsight.evaluate."""
from datetime import date

from .corpus import Chunk, Document
from .retriever import amenders

# v1: the simplest prompt that could work.
V1 = (
    "Answer the question using the sources. Reply with these fields. answer: one sentence. "
    "value: only the figure, date or yes/no. citations: the ids of the sources that state the "
    "answer. abstain: true if the sources do not answer the question, otherwise false."
)

# v2: only the output format changes. With v1 the model put text such as "one sentence" or "yes" in
# `value`. The examples use figures that appear in no rule, so they cannot leak into an answer.
V2 = """Answer the question using only the sources.

Fill in the fields like this:
- answer: a full sentence that answers the question.
- value: the figure, date or yes/no from your answer, on its own. Examples: "₹700", "6 days", "no".
- citations: ids of the sources that state the answer, copied exactly, without brackets.
- abstain: true if the sources do not state the answer, otherwise false."""

# v3: v2 plus when to abstain and which limit to use. With v2 the model wrote "the sources do not say"
# but left `abstain` false, and mixed up the general limit with limits for special categories.
V3 = V2 + """

Rules:
1. If the sources do not state the answer, set value to "none" and abstain to true. A source about a
   different kind of payment or a related topic does not count as stating the answer.
2. A general limit and a limit for special categories are different. Use the special one only if the
   question is about that category.

Example when the sources state the answer:
{"answer": "The fee is ₹700.", "value": "₹700", "citations": ["fees-2019#2"], "abstain": false}
Example when they do not:
{"answer": "The sources do not state this.", "value": "none", "citations": [], "abstain": true}"""

# v4: v3's instructions, but the sources are ordered oldest first and an amended rule is labelled.
# With v2, 4 of 6 outdated answers quoted a rule whose amendment was also in the prompt.
V4 = V3.replace(
    "\n\nExample when the sources state",
    "\n3. Sources are ordered from oldest to newest. If two give different figures for the same thing,"
    "\n   the newer one replaces the older one.\n\nExample when the sources state",
)

SYSTEM = {"v1": V1, "v2": V2, "v3": V3, "v4": V4}
VERSIONS = list(SYSTEM)


def format_source(chunk: Chunk, doc: Document) -> str:
    return f"[{chunk.chunk_id}] {doc.title} (in effect from {doc.effective_from})\n{chunk.text}"


def amendment_note(chunk: Chunk, as_of: date, documents: dict[str, Document]) -> str:
    changed_by = amenders(chunk.doc_id, documents, as_of)
    if not changed_by:
        return ""
    newest = max(documents[d].effective_from for d in changed_by)
    return f"(OLDER RULE: amended later, most recently from {newest}. Its figures may be outdated.)\n"


def build_messages(
    version: str, question: str, as_of: date, chunks: list[Chunk], documents: dict[str, Document]
) -> list[dict]:
    if version not in SYSTEM:
        raise ValueError(f"unknown prompt version {version!r}; choose from {VERSIONS}")
    if version == "v4":
        ordered = sorted(chunks, key=lambda c: documents[c.doc_id].effective_from)
        blocks = [amendment_note(c, as_of, documents) + format_source(c, documents[c.doc_id]) for c in ordered]
    else:
        blocks = [format_source(c, documents[c.doc_id]) for c in chunks]
    sources = "\n\n".join(blocks)
    user = f"Sources:\n\n{sources}\n\nDate: {as_of}\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM[version]}, {"role": "user", "content": user}]
