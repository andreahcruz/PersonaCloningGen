# Evaluation limitations

This is a fine-tuning holdout. The 433 eligible articles were not in either adapter's executed training file. They may still have been in the base model's pretraining. One recovered article, `blog:1215`, was quarantined at trigram cosine 0.796 against trained `blog:2858` and was not generated.

The prompts are the publication titles. For 371 of the original overlap flags, that title is also the article's first line, so a draft that restates the title shares words with the source without having seen the body. Eight-word overlap with the source is reported separately from overlap with the training manifests.

The conventional style reference has 10 articles. Dear SaaStr has 343. A corpus-wide style distance was not used as evidence of generalization.

October 2026 was not rerun. No gold topic met a 0.50 word Jaccard with these titles.

The all-blog adapter was trained with more blog tokens, more steps, a longer cosine schedule, and no social tasks. Checkpoint 250 was trained with fewer blogs plus LinkedIn and X. A difference here is not the effect of adding the 434 articles.

The blind judge is an eight-prompt diagnostic. Two of its answers were unusable. It is not a human preference study.

Factual overlap with the real article was not required. A title does not supply the article's numbers, names, or anecdotes. Invented links and dates were scored as reliability defects, not as missing facts.
