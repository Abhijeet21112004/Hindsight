# Data

**`sources.json`**: 23 documents from [rbi.org.in](https://www.rbi.org.in), with the dates each one
applied and the RBI text that supports those dates. The text itself is not in the repository;
`python scripts/fetch_corpus.py` downloads it.

**`questions.jsonl`**: 44 hand-written questions (20 dev, 24 test), each with an as-of date. Answerable ones carry a
quote that a test checks word for word against the RBI text. 11 have no answer: 8 are out of scope and 3 ask about a
rule before it existed. Dev and test mostly cover different topics; both include questions on the large bank conduct directions.

## Things to know

- **RBI's "Withdrawn" banner is ignored.** Some pages show a red "Withdrawn with effect from..." line listing
  seven dates. It appears on the December 2020 contactless circular, which RBI's 2025 authentication
  directions list as an existing exemption. Dates here come from the text of the documents.
- **RBI edits some pages in place.** `hashes.json` records the text the questions were written against, and the fetch
  script warns when a document has changed.
- **The offline payments framework** is available only as updated on December 4, 2024, so it is dated from then.
- **The failed-transactions circular (2019)** is treated as in force because no repeal was found in these documents.
  That is weaker evidence than for the others.
- **Lending and liability rules** are dated for commercial banks. Other lenders have separate directions.
- This is a learning project, not legal advice.
