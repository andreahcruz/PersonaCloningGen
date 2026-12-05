# Final fine-tuning closeout

Standalone weight training stops here. The active adapter is multitask DPO pass 2, selected by the user on 2026-11-30 and recorded in DEC-035. Directory hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`, step 8000, on base revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Checkpoint 250 remains the historical SFT baseline. Original 12-pair DPO, full-blog pass 1, and multitask pass 3 stay on disk and leave the active shortlist.

On the consumed 64-family panel, all three DPO finalists met the frozen replacement rule against checkpoint 250. Multitask pass 2 had the largest mean full-article style improvement, −0.0496, compared with −0.0328 and −0.0303. Pairwise intervals against original 12-pair DPO include zero. Superiority over that adapter is not established.

## Inference decisions

The 2,008-token budget is the blog-body p90 of 2,007, plus one token. It is not a leftover from a 2,048 context window. The model advertises 131,072 positions. A real 4,096-token prefill fit and ran in 4.5 seconds. An 8,192 prefill was too slow and too large to treat as reliable, and 16,384 failed to allocate. The operational output ceiling is 4,096 new tokens.

On the diagnostic development subset, token prefixes matched between a 2,008 ceiling and a 4,096 ceiling. Nine of twelve drafts were identical to the stored 2,008-token texts because they already stopped. Two of the three capped drafts then reached EOS. Their full-article style moved slightly farther, so the extra text is a completion change rather than a style gain. One draft still hits 4,096.

The decoding comparison kept temperature 0.7, top-p 0.9, and repetition penalty 1.15. Temperature 0.5 and both lower penalties were worse on this subset. Penalty 1.00 produced a repeated-span rate of 0.356 and five caps. Temperature 0.9 looked slightly closer, by less than the second-seed style movement on the same control. No combined setting was added.

Prompt supplements were smoke-tested on four titles. A format note and a persona summary shifted behavior without overflowing context. An appended train excerpt made every answer continue the excerpt. The canonical instruction is unchanged.

Batch sizes 2, 4, and 8 increased greedy token throughput, and the right-padded implementation was invalid for this decoder. Left padding also failed a 128-token greedy match. Production generation stays one sequence at a time. Unsloth fast inference stays off.

## What stays closed

No new adapter will be trained under this decision. The consumed 64-title panel stays consumed. The 376 reserved families stay unused. Historical 2,008-token evaluations stay in their original experiment directories.

The next phase can study persona profiles, format profiles, dense retrieval, and LightRAG on this adapter. It starts from `research_campaign/DOWNSTREAM_INTEGRATION_CONTRACT.md`.

## Resources

The main closeout process ran 9,910,913 milliseconds, about 2.75 hours, and exited 0. The follow-up seed and padding check ran 479 seconds. Sampled drafts used about 9,400 MiB with shared memory 0. The invalid batch-8 probe reached 12,742 MiB, still with shared memory 0. The 8,192 prefill is the case that was not reliable.
