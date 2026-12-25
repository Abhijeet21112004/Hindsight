"""Ask one question from the command line.

python -m hindsight.ask "What is the UPI Lite limit per transaction?" --as-of 2024-01-15
"""
import argparse
import sys
from datetime import date

from .chunker import chunk_document
from .corpus import load_documents
from .llm import Ollama
from .prompts import VERSIONS, build_messages
from .retriever import Retriever


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--prompt", default=VERSIONS[-1])
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    documents, llm = load_documents(), Ollama()
    chunks = [c for doc in documents.values() for c in chunk_document(doc)]
    found = Retriever(chunks, documents, llm.embed).search(args.question, args.as_of, args.k)
    reply = llm.chat_json(build_messages(args.prompt, args.question, args.as_of, found, documents))

    print(f"As of {args.as_of}: " + ("Not answered by these sources." if reply["abstain"] else reply["answer"]))
    for chunk in found:
        if chunk.chunk_id in reply["citations"]:
            doc = documents[chunk.doc_id]
            print(f"  [{chunk.chunk_id}] {doc.title}\n    {doc.url}")


if __name__ == "__main__":
    main()
