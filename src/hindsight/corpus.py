"""Data types and loading."""
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    url: str
    issued: date
    effective_from: date
    effective_to: date | None  # exclusive; None means still in force
    amends: tuple[str, ...]  # older documents whose figures this one changes without repealing them
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<doc_id>#<n>", for example "emandate-2026#3"
    doc_id: str
    text: str


def load_documents(root: Path = ROOT) -> dict[str, Document]:
    sources = json.loads((root / "data" / "sources.json").read_text(encoding="utf-8"))
    documents = {}
    for s in sources:
        path = root / "data" / "docs" / f"{s['doc_id']}.txt"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python scripts/fetch_corpus.py")
        documents[s["doc_id"]] = Document(
            doc_id=s["doc_id"],
            title=s["title"],
            url=s["url"],
            issued=date.fromisoformat(s["issued"]),
            effective_from=date.fromisoformat(s["effective_from"]),
            effective_to=date.fromisoformat(s["effective_to"]) if s["effective_to"] else None,
            amends=tuple(s["amends"]),
            text=path.read_text(encoding="utf-8"),
        )
    return documents
