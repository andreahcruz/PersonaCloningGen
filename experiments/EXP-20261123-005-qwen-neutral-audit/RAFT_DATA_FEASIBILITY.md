# RAFT data feasibility

Source: Zhang et al., local file `docs/research/papers/[091] Zhang 2024 - RAFT Domain-Specific RAG.pdf`, 12 pages. RAFT trains on a question, a golden document, and distractor documents. For a fraction P of the rows the golden document is present. For the rest it is absent and the answer is still the target, which is the paper's memorization condition. The answer includes a chain of thought and a verbatim citation between `##begin_quote##` and `##end_quote##`. Their training setup uses four distractors. The test setting is a question plus retrieved documents. RAFT is not an author-style method.

## What was built

`config/raft_sample.py` used train-split blogs only. The eight EDITORS audit ids were excluded. No evaluation article was used as an oracle. Each oracle is one sentence, not the full post. The answer quotes that sentence. Four distractors are other train posts whose snippets lack the chosen entity string and the chosen number. The script's own checks passed 8 of 8. That file is `metrics/raft_pilot_sample.json`.

## Reading

The automatic checks do not make the questions valid.

- `blog:29` treats the digits inside `co/n555YzLPyc` as a figure about "Four Founders".
- `blog:296` asks about the span "Daniel Dines Built An".
- `blog:464` asks about "Enterprise Customers Continue". The sentence does contain 1,119 customers, and it also contains 963, 16%, and $100K. The answer names only 1,119.
- `blog:599` asks about "Million Problem That Doesn".
- `blog:647` is used twice. One question ties $955 million to "American Depositary Shares". The sentence gives that sum for the Cognigy transaction and gives 158,000 shares separately.
- `blog:84` is the clearest sentence: "Gross Payments Volume went from $54 billion to $248 billion in five years." The answer then calls $54 billion the figure and leaves the $248 billion only inside the quotation.
- `blog:585` names Nebraska Medicine and 2,000%, and the same sentence also states 99%, 1,100%, 80 minutes, and 7 minutes.

Distractor snippets do not contain the chosen strings. That does not repair a question that points at the wrong span. No oracle-absent training rows were built. No adapter was trained. This is not a result about whether RAFT improves retrieval. It is a failed question template.

## What would make a valid set

A question has to name one organization and ask for one figure that the oracle sentence states, with every other figure in that sentence either included in the answer or absent from the sentence. Distractors still have to lack that figure. The paper's P split and the quote-marked chain of thought come after that check. A human has to accept the eight rows before any training.
