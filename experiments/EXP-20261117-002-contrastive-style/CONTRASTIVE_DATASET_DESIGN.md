# Contrastive dataset

This is a representation check. A pair is an authentic passage and a neutral rewrite of that same passage. It is not a DPO pair, and a classifier that separates the two sides is not evidence that the classifier understands the author.

The earlier preference pilot compared an authentic article with a new article written from the title. Those drafts differed in facts, examples, length, and completion. This design holds the passage fixed and asks a local model to change the wording.

## Who is eligible

Passages come from the repaired train split. A family is excluded when any of these is true:

- The recorded disposition marks `gold_overlap_family`.
- The headline overlap check matches the frozen gold file.
- The family has any validation or test row.
- The family is one of the 24 development-question sources.

One passage is kept per family. Blog rows contribute a 150–220 word sentence-bounded window, with the window start chosen from the family id. LinkedIn rows contribute the whole post when it is 80–280 words. X rows contribute the whole post when it is 28–70 words. Posts that are not sentence-final, that carry three or more URLs, or that match a small promotion pattern are left out. The draw is 50, 50, and 50, spread across length thirds.

The partition is `sha256(group_id)` first byte modulo 5. Zero is development. Everything else is training. That rule is in `config/gates.json` and is applied before any rewrite is read.

## Rewrite

The rewriter is local Ollama `qwen2.5:14b`, temperature 0.3, top_p 0.9. Each attempt uses `sha256(pair_id:attempt)` as the seed. Lemkin adapters are not used. The prompt asks for the same claims, entities, numbers, negations, examples, and approximate length, and forbids a summary or new facts. One initial rewrite is saved. One correction is allowed later only for a candidate that fails a preservation check.

## Labels

`config/verify_pairs.py` labels pairs after generation. The October style distance is not a label and is not an optimization target.

A pair is unsuitable when the word ratio is outside 0.67–1.50, when three or more authentic numbers have Jaccard below 0.50, when a shared word run reaches 18, or when the rewrite is not sentence-final.

A remaining pair is a suitable candidate when the word ratio is inside 0.80–1.25, number and entity Jaccard clear the floors in `gates.json` once the authentic side has enough of them, the shared run is 1–10 words, and the negation count differs by at most 2.

Everything else is questionable. Model agreement here is a heuristic, not human ground truth.

## Training gate

A logistic regression on word one- and two-grams is the only model this experiment may train. It runs only when suitable pairs number at least 60, the held-out families include at least 12, each medium has at least 8 suitable training pairs, the median word ratio is inside 0.85–1.15, and no single rewrite opening accounts for more than a quarter of the negatives.

Hyperparameters, if that gate passes, stay fixed: `TfidfVectorizer` word n-grams of size 1–2, 20,000 features, minimum document frequency 2, and liblinear logistic regression with `C=1` and balanced classes. No second fit is used to chase the development score.

Reranking of checkpoint-250 drafts is allowed only if the held-out balanced accuracy is at least 0.70, its 95% lower bootstrap bound is above 0.55, each medium with at least 6 development pairs stays at or above 0.60, and a second rewriter on the same held-out authentic texts stays at or above 0.65. Those cuts were written into `gates.json` before the rewrites were reviewed.
