# Hindsight

Ask a question about Indian payment and lending rules, and get the answer that was **in force on a given date**,
with a link to the RBI document that says so.

```
python -m hindsight.ask "What is the per-transaction limit for a contactless card payment without a PIN?" --as-of 2018-06-01
```

## Why

RBI rules replace each other often. The limit for recurring card payments without extra authentication was
₹2,000 in 2019, ₹5,000 in 2021 and ₹15,000 from 2022. The circulars use almost the same words, so ordinary
retrieval-augmented generation (RAG) can quote the wrong one with full confidence.

Two cases make it harder:

- **Repealed**: the old document no longer applies at all. A date filter handles this.
- **Amended**: the old document still applies, but one figure in it is out of date. A date filter is not enough.

## How it works

1. **Chunk**: split 23 RBI documents into passages of up to 180 words, dropping each circular's address block and
   keeping clauses and table rows whole.
2. **Search**: BM25 and embeddings, both ranked in NumPy and merged by reciprocal rank fusion. Rules not in force on the
   date are removed before ranking.
3. **Prompt**: sources go in oldest first, and any rule amended by a later one is labelled.
4. **Answer**: a local 3B model (Qwen2.5) replies in a fixed JSON shape with a value and citations, or declines.
5. **Score**: fixed rules, no LLM judge. Outdated answers are counted separately from other errors.

## Results

Held-out test split: 24 questions, run after all tuning was finished on 20 separate dev questions.

| System | Correct | 95% interval | Outdated | Invented | Wrong | Missed |
|---|---|---|---|---|---|---|
| Model alone, no documents | 7/24 | 15% to 49% | 4 | 4 | 7 | 2 |
| Ordinary RAG (prompt v2) | 16/24 | 47% to 82% | 3 | 5 | 0 | 0 |
| + date filter | 17/24 | 51% to 85% | 2 | 5 | 0 | 0 |
| + final prompt (v4) | **22/24** | 74% to 98% | 2 | 0 | 0 | 0 |

"Invented" means it answered although no rule in force answers the question.

What the numbers say:

- **The final prompt helped most.** The gain from v2 to v4 on test is entirely in declining when there is no answer (5 invented to 0).
- **The date filter alone added one answer, which is within noise.** Its effect is clearer in search: without it about half of
  the retrieved passages (48%) were not in force on the date asked about.
- **Adding documents that amend a retrieved rule to the search results did not help**, so that step was removed. Labelling
  amended rules in the prompt was kept: on dev, v4 had 1 outdated answer against 6 for v3.
- **Citations are weaker than answers.** 12 of the 16 correct, answered questions cite the passage that proves them.
- Both remaining errors had the right passage in the prompt: the model read the wrong row of a table, and missed a
  condition on loan length.

Dev scores by prompt version: v1 3/20, v2 9/20, v3 12/20, v4 16/20. Per-question output is in `results/`.

**Limits.** The test set is small, was written by the same author as the system, and covers 23 documents whose dates were
entered by hand.

## Run it

Needs Python 3.11 or newer and [Ollama](https://ollama.com). No API key, no GPU.

```
pip install -e ".[dev]"
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python scripts/fetch_corpus.py
pytest
python -m hindsight.evaluate retrieval
python -m hindsight.evaluate answers --split test --prompt v4
```

## How it was built

Built with Claude Code, which wrote the code, test set and documentation.

[docs/EXPLAIN_IT.md](docs/EXPLAIN_IT.md) walks through every design decision.
See [data/README.md](data/README.md) for sources and known limits. Not legal advice.
