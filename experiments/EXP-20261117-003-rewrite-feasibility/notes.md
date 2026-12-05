# Rewrite feasibility

Question: can a neutral rewrite keep the passage’s meaning and drop the Qwen fingerprint that showed up in EXP-20261117-002?

Held fixed: checkpoint 250, the October evaluator, the 150 saved pairs and their labels, and the family split. The prompt, the 20 passage ids, and the checker were written down before the new drafts. No generator was trained.

The corrected checker finds 56 hard failures and 17 content-ok pairs in the old 150. The new 20-draft pilot lowers copied word runs and does not clear “However.” Four Llama 3.2 drafts, using the same prompt, do not provide a cleaner negative. The recommendation is to stop this contrastive method.
