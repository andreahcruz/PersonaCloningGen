# Generalization and leakage

This adapter trained on 2,721 eligible blogs: 1,637 historical train, 545 historical validation, and 539 historical test. The split files were not changed. Those validation and test blogs are not holdouts for this adapter.

1,085 eligible blogs never appeared in any checkpoint-250 blog visit. Almost all of those are the historical validation and test blogs. Training on them does not create a new untouched test.

October 2026 was not rescored. A score on that panel would be contaminated by full-corpus exposure and would not be a promotion test. Checkpoint 250's published October results were not edited.

The eight development prompts were written after the training manifest was frozen. They do not copy source titles or article text. Word overlap with the nearest training title is still 0.31 to 0.56, so they are topical neighbors, not an external author set.

No separate author file outside the cleaned corpus was verified as disjoint, so no external set was scored. The prompts were not rewritten after seeing the drafts.

The style profile used in the distance can include text this adapter was trained on. A lower distance can mean the model moved toward text it has already seen. It is reported as a diagnostic beside the draft reading, not as a confirmatory result.

Eight-word copies of training text were counted against the frozen visit file. The all-blog arm had 7 such copies across two drafts. Checkpoint 250 had 2 in one draft. The instruct baseline had 0.
