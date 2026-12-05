# EXP-20261125-020-panza-blog

WAVE-C-23 has prepared a blog-note retrieval comparison and has not generated it. This manifest registers the scripts. It is not a finished result.

`config/generate.py` adds two train-only BM25 notes to eight development titles and drafts with checkpoint 250, content step 104, and title step 104. No-retrieval drafts stay in EXP-20261122-005. `config/score.py` and `config/coverage.py` read `raw/generations.jsonl`, which does not exist yet. Gold evaluation does not apply. Chroma and an embedding model do not apply because the retriever is BM25. The random seed is the seed on each topic row. Panza's email archive is still absent, so this directory does not claim an email-archive result.
