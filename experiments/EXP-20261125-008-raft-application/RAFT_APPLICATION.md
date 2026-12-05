# RAFT application

This inference run does not retrain the adapter. The adapter remains `0d66046113275770636ac81d5636238d8dd314dcb1d4e0520def1d45e9cc721a`. Four development titles, `blog:1000`, `blog:1011`, `blog:1015`, and `blog:1021`, are an exploratory slice of the reused development panel. The two retrieved passages are train-only blog openings. Development, confirmation, and 32-topic ids are excluded, as is each title's own source id.

October style, lower closer: checkpoint 250 without notes 0.604, checkpoint 250 with the notes 0.781, RAFT with the same notes 1.322. Perspective is 0.579, 0.476, and 1.353. Topic coverage is 0.972, 0.681, and 0.558. Mean length is 1,007.5, 598.0, and 283.2 words. Word overlap with the retrieved notes is 0.463 for checkpoint 250 and 0.341 for RAFT. That overlap is not established factual correctness. On these four titles the sentence-level evidence adapter is farther from the author than checkpoint 250, with and without the notes.
