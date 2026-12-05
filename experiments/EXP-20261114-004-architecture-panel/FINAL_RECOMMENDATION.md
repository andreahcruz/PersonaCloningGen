# Final recommendation

Use checkpoint 250 with retrieval off as the persona demonstration generator.

The application is a topic and a format in, and author-persona content out. On the frozen 30-topic panel, checkpoint 250 is the closest system to the author profile: style distance 0.568, against 0.750 for the October relabel adapter and 0.892 for the structured prompt. The paired style and perspective intervals against the relabel adapter exclude zero. Overall task adherence does not change. Copy failures stay at zero. Format compliance is complete.

Dense retrieval should not be on by default. Adding the historical train-only index makes factual grounding measurable, at 0.996 claim support, and that rate matches the October relabel-plus-dense arm. It also moves style farther from the author (paired style +0.126, interval excludes zero) and lowers task adherence. Retrieval can ground claims without preserving the voice. Keep the existing v1 index for a separate factual mode, not as the default persona path.

The structured persona prompt is a real improvement over the unmodified base, especially on blogs, and it is still not close to the adapter. It is the no-training baseline, not the demonstration model.

Two limits decide how the demonstration should be run:

- Under the frozen blog and talk budgets, checkpoint 250 hits the length cap on most drafts. Completion is 0.133 against 0.658 for the relabel adapter. The drafts are long, not prematurely empty: mean blog length is 529 words, and only 8 of 120 cells are early EOS. A demonstration that must finish inside 768 new tokens will look cut off. A demonstration of this adapter needs a longer generation budget than this panel used. This experiment did not measure that longer budget.
- Blog writing quality is lower than the relabel adapter even though the pooled writing score is higher. The pooled gain comes from X. Do not describe the adapter as a uniform writing improvement.

The October relabel adapter remains the better choice only if the demonstration is required to end inside the old token budgets. It completes more often and scores higher on blog writing, at a measured cost in author-style distance.

Do not use the staged schedule adapter, a new fine-tune, LightRAG expansion, or ontology retrieval for this demonstration. F-REL stays a measured graph experiment with partial coverage. The demo path in `generate.py` still points at `lemkin_content` with no adapter. Pointing that path at checkpoint 250 is remaining implementation work, and this experiment does not deploy it.

The 30-topic file has known training-family exposure. The recommendation is for this benchmark, not for an untouched final test.
