# Review handoff — architecture panel

Experiment: `experiments/EXP-20261114-004-architecture-panel`. No training, no new topics, no index rebuild, no historical row was regenerated.

Adapter: checkpoint 250, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Base: pinned Llama 3.1 8B Instruct 4-bit snapshot `f15c379f`. Index for arm C only: `lemkin_train_only` v1, 21,193 documents, top 4, `nomic-embed-text`, atomic evidence. `rag_active.json` points at v2 and was not used. Decoding: temperature 0.7, top_p 0.9, repetition penalty 1.15, seed `42 + topic*4 + medium`, budgets 768/320/160/768, window 2048. Judge: `qwen2.5:14b`, temperature 0. The existing writing-order check passed.

Gold file SHA-256 `d7c4f997…` is the existing comparison benchmark and has training-family exposure.

## Answers

1. Checkpoint 250 is closer in author style and perspective than the October relabel adapter. Style mean difference −0.182, CI [−0.246, −0.122], n=90.
2. Overall task adherence does not change. Blog task is higher and X task is lower. Format is slightly higher and already near the ceiling. Completion is much worse (0.133 versus 0.658) because 91/120 drafts hit the token cap.
3. The structured persona prompt is closer than the unmodified base (style −0.151, CI excludes zero), especially on blogs. It does not approach the adapter.
4. Dense retrieval gives checkpoint 250 a claim-support rate of 0.996 on 101 cells. Retrieval-off has no retrieval grounding score. Against relabel-plus-dense, the paired grounding difference is +0.002 and the interval includes zero.
5. Dense retrieval moves checkpoint 250 farther from the author profile (style +0.126, CI excludes zero).
6. Checkpoint 250 plus dense matches relabel-plus-dense on grounding, is closer on LinkedIn and X style, is not closer on blog style, and completes fewer blog and talk drafts.
7. Demonstrate checkpoint 250 with retrieval off. Give the demo a longer budget than this panel. Add the v1 index only for a factual mode. Do not prefer the larger system by default.

Fixed-length style was not recomputed. F-REL was not rerun. Do not start another fine-tune from this result.
