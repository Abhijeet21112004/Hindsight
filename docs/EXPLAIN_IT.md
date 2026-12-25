# Explain it yourself

Read this with the code open. You are ready to list the project when you can answer each question aloud
without looking. A good test: delete the body of one function, rewrite it from memory, and run `pytest`.

Suggested order: `chunker.py`, `retriever.py`, `prompts.py`, `scoring.py`, `evaluate.py`.

## The 30-second version

> RBI rules keep replacing each other in nearly the same words, so ordinary RAG quotes outdated limits. I built a
> system that takes a date, searches only the rules in force on it, and has a small local model answer with
> citations or decline. I measured outdated answers separately from other errors.

## LLM basics

**What is RAG, and why use it here?**
Find relevant passages first, then have the model answer from them. The model's memory is frozen at training
time, cannot cite, and blends old rules with new ones.

**Why temperature 0?**
The model then picks its most likely next token each time, so runs are repeatable and a change in score comes from
my change, not from chance.

**What is a context window, and why not paste in all 23 documents?**
It is how much text the model can read at once, set to 8,192 tokens here. The corpus is far larger. Extra text
also slows a CPU model down and gives it more wrong figures to pick from.

**What does the JSON schema guarantee?**
Only the shape. The model can still put a wrong number in `value` or cite a source that does not support it, which
is why both are scored.

## Chunking

**Why 180 words, and why keep lines whole?**
Large chunks blur several rules together; tiny ones separate a rule from its condition. One line is one clause or
table row, so keeping it whole keeps the amount next to what it applies to.

**What was the most useful bug you found?**
Search found the right circular but returned the wrong part of it. The first chunk was mostly the list of addressees
and the new limit was in the second. Removing the letterhead took keyword search from 12 to 15 of 15 dev questions.

## Search

**How does BM25 work?**
It adds up a score per query word. Rare words count more (`idf`). Repeats help less each time (`k1`). Long texts
are marked down (`b`).

**What is an embedding?**
A list of numbers for a text, placed so that similar meanings point in similar directions. Cosine similarity compares
the direction of two vectors and ignores their length.

**When does each one win?**
BM25 for exact terms such as "FASTag" or "BSBD". Embeddings when the wording differs, such as "tap to pay"
for "contactless".

**Why merge by rank rather than adding the scores?**
BM25 scores have no upper limit and cosine is at most 1, so adding them lets BM25 dominate. Ranks are comparable.

**Why filter by date before ranking?**
If you take the top 5 and then remove repealed rules, you may have 1 left. Filtering first still gives 5.

**Issued is not the same as in effect. Example?**
The ₹5,000 contactless limit was issued on December 4, 2020 and applied from January 1, 2021. On December 15, 2020
the answer is still ₹2,000.

## Prompt engineering

**What changed between versions, and what did each one do on the 20 dev questions?**
- v1, the simplest prompt: 3. The model wrote things like "one sentence" in the `value` field.
- v2, clear field descriptions with examples: 9.
- v3, rules and an example for declining: 12.
- v4, sources ordered by date and amended rules labelled: 16. Outdated answers fell from 6 to 1.

**Why do the examples in the prompt use ₹700 and "6 days"?**
No rule uses those figures, so if one appears in an answer I know the model copied the example.

**What did you find that was not about wording?**
The client was sorting the JSON fields alphabetically, so the model had to fill in `abstain` before writing its answer.
Models write left to right, so field order matters.

**Something you tried that failed?**
When a retrieved rule had been amended, I forced the amending document into the search results. It never found more
passages and once found fewer, so I removed it and put the amendment label in the prompt instead.

## Results

**What did you get?**
On 24 held-out questions: 7 correct with no documents, 16 with ordinary RAG, 17 with date filtering, 22 with the final
prompt.

**So the date filter barely helped?**
Alone it added one answer, which could be chance. It removes repealed rules from what the model sees (48% of passages without
it), but the bigger gain came from teaching the model to decline. Say this before they ask.

**What are the two remaining errors?**
In both, the right passage was in the prompt. It read the wrong row of a liability table, and missed that the
cooling-off period depends on loan length. A larger model or a one-row-per-chunk table format would be the next test.

## Evaluation

**Why not let another LLM grade the answers?**
The answers are figures, dates or yes/no, so fixed rules can check them. That is free, repeatable, and does not add a
second model's mistakes.

**Why separate dev and test?**
I tuned on dev. A score on questions you tuned for is too optimistic, so test was run once at the end.

**How sure are you of the result?**
Not very, for small differences. With 24 test questions the 95% interval spans tens of percentage points.

**What are its limits?**
A small test set written by the builder, 23 documents, dates entered by hand, and a 3B model. To extend it I would add
questions written by someone else and extract the dates automatically.
