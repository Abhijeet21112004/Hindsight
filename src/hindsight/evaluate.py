"""Measure retrieval and answers.

python -m hindsight.evaluate retrieval                    # takes seconds once embeddings are cached
python -m hindsight.evaluate answers --prompt closed_book # baseline: the model without any documents
python -m hindsight.evaluate answers --prompt v1
python -m hindsight.evaluate answers --prompt v1 --setup plain

Tune on --split dev (the default). Run --split test once per finished system, not while tuning.
Every run writes its per-question output to results/.
"""
import argparse
import json
import sys
import time
from collections import Counter
from datetime import date

from .chunker import chunk_document
from .corpus import ROOT, load_documents
from .llm import CHAT_MODEL, EMBED_MODEL, Ollama
from .prompts import build_messages
from .retriever import Retriever, in_force
from .scoring import judge, supports, wilson


def load_questions(split: str) -> list[dict]:
    lines = (ROOT / "data" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [q for q in map(json.loads, lines) if split in ("all", q["split"])]


def closed_book_messages(question: str, as_of: date) -> list[dict]:
    # Same field instructions as the best prompts, so the baseline does not lose on formatting.
    system = (
        "You answer questions about Reserve Bank of India rules from memory.\n\n"
        "Fill in the fields like this:\n"
        "- answer: a full sentence that answers the question.\n"
        '- value: the figure, date or yes/no from your answer, on its own. Examples: "₹700", "6 days", "no".\n'
        "- citations: leave empty.\n"
        '- abstain: true if you do not know, and then set value to "none". Otherwise false.'
    )
    user = f"Date: {as_of}\nQuestion: {question}\nAnswer with the rule in force on that date."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_retriever(llm: Ollama):
    documents = load_documents()
    chunks = [c for doc in documents.values() for c in chunk_document(doc)]
    return documents, Retriever(chunks, documents, llm.embed)


SETUPS = {"plain": False, "dates": True}  # name -> use_dates


def evaluate_retrieval(split: str, k: int) -> None:
    documents, retriever = build_retriever(Ollama())
    questions = [q for q in load_questions(split) if q["evidence"]]
    print(f"{len(questions)} answerable {split} questions, k={k}\n")
    print(f"{'mode':<8}{'setup':<8}{'found@k':>9}{'MRR':>7}{'not in force':>14}")
    for mode in ("bm25", "dense", "hybrid"):
        for setup, use_dates in SETUPS.items():
            found, reciprocal, outdated, returned, missing = 0, 0.0, 0, 0, []
            for q in questions:
                as_of = date.fromisoformat(q["as_of"])
                hits = retriever.search(q["question"], as_of, k, mode, use_dates)
                ranks = [i for i, c in enumerate(hits, 1) if supports(q, c)]
                found += bool(ranks)
                missing += [] if ranks else [q["id"]]
                reciprocal += 1 / ranks[0] if ranks else 0
                outdated += sum(not in_force(documents[c.doc_id], as_of) for c in hits)
                returned += len(hits)
            n = len(questions)
            print(f"{mode:<8}{setup:<8}{f'{found}/{n}':>9}{reciprocal / n:>7.2f}"
                  f"{outdated / max(returned, 1):>14.0%}   missed: {', '.join(missing) or '-'}")


def evaluate_answers(split: str, k: int, prompt: str, mode: str, setup: str, limit: int | None) -> None:
    llm, closed = Ollama(), prompt == "closed_book"
    use_dates = SETUPS[setup]
    documents, retriever = ({}, None) if closed else build_retriever(llm)
    rows, started = [], time.time()
    for q in load_questions(split)[:limit]:
        as_of = date.fromisoformat(q["as_of"])
        hits = [] if closed else retriever.search(q["question"], as_of, k, mode, use_dates)
        messages = (closed_book_messages(q["question"], as_of) if closed
                    else build_messages(prompt, q["question"], as_of, hits, documents))
        reply = llm.chat_json(messages)
        cited = [c for c in hits if c.chunk_id in reply["citations"]]
        rows.append({
            "id": q["id"], "kind": q["kind"], "label": judge(q, reply),
            "found": any(supports(q, c) for c in hits),
            "cited_evidence": any(supports(q, c) for c in cited),
            "made_up_citation": len(set(reply["citations"])) > len({c.chunk_id for c in cited}),
            "retrieved": [c.chunk_id for c in hits], "reply": reply,
        })
        print(f"{rows[-1]['label']:<20} {q['id']:<16} value={reply['value']!r}", flush=True)

    n, labels = len(rows), Counter(r["label"] for r in rows)
    low, high = wilson(labels["correct"], n)
    print(f"\ncorrect {labels['correct']}/{n} (95% interval {low:.0%} to {high:.0%})")
    print("labels:", dict(labels.most_common()))
    answered = [r for r in rows if r["label"] == "correct" and not r["reply"]["abstain"]]
    if answered and not closed:
        print(f"correct answers citing the passage that proves them: "
              f"{sum(r['cited_evidence'] for r in answered)}/{len(answered)}")
        print(f"replies with a citation that was not retrieved: {sum(r['made_up_citation'] for r in rows)}/{n}")
    print(f"{time.time() - started:.0f}s (cached replies are instant)")

    name = f"{split}_{prompt}" if closed else f"{split}_{prompt}_{mode}_{setup}_k{k}"
    config = {"split": split, "prompt": prompt, "mode": mode, "setup": setup, "k": k, "limit": limit,
                  "chat_model": CHAT_MODEL, "embed_model": EMBED_MODEL}
    path = ROOT / "results" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"config": config, "labels": labels, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", path.relative_to(ROOT))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["retrieval", "answers"])
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--prompt", default="v1")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--setup", choices=list(SETUPS), default="dates",
                        help="plain: ignore dates. dates: only rules in force")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    a = parser.parse_args()
    if a.what == "retrieval":
        evaluate_retrieval(a.split, a.k)
    else:
        evaluate_answers(a.split, a.k, a.prompt, a.mode, a.setup, a.limit)


if __name__ == "__main__":
    main()
