"""Split documents into passages small enough to search and to fit in a prompt."""
import re

from .corpus import Chunk, Document

SALUTATION = re.compile(r"^(madam|dear sir|sir)\b", re.IGNORECASE)


def body_lines(text: str) -> list[str]:
    """Drop a circular's letterhead: everything up to "Madam / Dear Sir".

    It is about 80 words of addressees. Left in, it filled the first chunk of short circulars and
    pushed the new limit into the second one, which search then did not return. The title and dates
    are kept as metadata. Directions have no salutation and are returned whole.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    for i, line in enumerate(lines[:30]):
        if SALUTATION.match(line):
            return lines[i + 1 :]
    return lines


def chunk_document(doc: Document, max_words: int = 180) -> list[Chunk]:
    """Pack whole lines into chunks of at most `max_words` words.

    Each line of a document is one paragraph, clause or table row. Keeping lines whole keeps a rule
    next to its amount. Only a line that is too long on its own gets split.
    """
    pieces: list[str] = []
    current: list[str] = []
    count = 0

    def close() -> None:
        nonlocal count
        if current:
            pieces.append("\n".join(current))
        current.clear()
        count = 0

    for line in body_lines(doc.text):
        words = line.split()
        if len(words) > max_words:
            close()
            pieces.extend(
                " ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)
            )
            continue
        if count + len(words) > max_words:
            close()
        current.append(line)
        count += len(words)
    close()
    return [Chunk(f"{doc.doc_id}#{i}", doc.doc_id, text) for i, text in enumerate(pieces)]
