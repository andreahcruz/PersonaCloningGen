# Joint735 targeted inference architecture search

Question: which inference-time context recipe should a frozen Joint735 use for blogs, LinkedIn, and X?

Joint735 is the improved DPO step 735 adapter, directory hash `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. It is not DPO pass 2 and it is not interleaved SFT step 3632. The weights are not trained, merged, or installed.

The 3B architecture search is a source of hypotheses. This run is the 8B measurement. The final test set is not an input.

## Fixed choices

- Retrieval is none, dense, or LightRAG. PersonaRAG is not included.
- Profile, style exemplars, and detailed format instructions are on or off, on the targeted 15-row matrix rather than the 72-cell factorial.
- Blog prompts use the source title. LinkedIn and X posts in the admitted validation split have empty titles and a placeholder topic ("a SaaS founder takeaway" / "a sharp SaaS observation"), so those prompts use the opening sentence, clipped at 24 words. The placeholder is not used. The hidden remainder of the post is not shown to the model.
- The user instruction is the Joint735 sentence, including the medium and the Jason Lemkin task, in every cell.
- Detailed format text is the existing `_FORMAT` block. The medium contract line from `generator-context.v1` is present in every matrix cell, including C00.
- H00, in calibration only, is the historical user-only prompt with no system message.
- Dense and LightRAG are capped at 240 words. Hits are chosen from the request. The hidden source post is not a relevance filter. Validation and test families, the target family, and a 12-word verbatim overlap with the target are excluded.
- Decoding is temperature 0.7, top-p 0.9, repetition penalty 1.15, seed 298735, set again before every generation.

## Round 1

170 generations finished, 169 EOS and one LinkedIn token cap (C12). Peak GPU stayed under 6 GiB. Ceilings stayed locked.

X joint success mostly fails the two-content-word overlap gate when a tweet paraphrases the opening. That gate is still reported. X retention used the actual posts as well as style and perspective distance.

Retained for the 10-prompt panel, always including C00:

- Blog: C00, C05, C06, C08. Dense plus profile and dense plus style both finished more usable posts than C00 and moved style closer. LightRAG alone lost one joint success and moved style and perspective closer, so it stays.
- LinkedIn: C00, C01, C04, C11. Profile alone was 5/5 joint success. Dense tied the baseline and had the closest perspective. Profile plus format lost one joint success and moved perspective closer. Style alone fell to 1/5 and is not expanded.
- X: C00, C01, C03, C05. Format-only and profile-only wrote five actual posts and moved style closer. LightRAG had the closest style distance, but three of five posts were "New!!" headlines, so it stays as the retrieval comparator. Style-only had the same headline collapse and is not expanded.

## Round 2

120 generations on the pre-assigned fresh panel. The fresh panel is reported separately from the pooled 15.

Blog C06 was 9/10 joint success against C00 at 4/10, with perspective closer. Blog C08 was 7/10, with the closest perspective. LightRAG-only C05 also moved perspective closer but did not beat those two. Round 3 keeps C00, C06, and C08.

LinkedIn C01 tied C00 at 4/10 joint success and moved style closer. It hit the token ceiling once. Dense C04 and profile-plus-format C11 did not beat C00 on this panel, including the perspective advantage C04 had on the five-prompt screen. Round 3 keeps C00 and C01.

X joint success remains a weak selector because many finished posts share fewer than two content words with the opening. On the fresh panel, C01 and C05 moved style farther from the author. C03 matched C00. "New!!" headlines appear in C00 as well as the contextual cells, more often under LightRAG. Round 3 keeps C00 and C03.

## Round 3 and the recommendation

The fresh 15-prompt panel is the selection evidence. Blog dense-plus-style finished 15/15 against 11/15 for the context-free cell and moved perspective closer, with a standard error that still covers no change. Style did not get closer. Dense-plus-profile did not beat the context-free cell on that panel. LinkedIn profile and X format tied the context-free cell.

The default is Joint735 with the one-line medium contract and no profile, style exemplar, detailed format, or retrieval. Dense plus one style exemplar remains an optional blog arm for closing lines, not a default. The planted-fact check is in `metrics/counterfactual.json`. The write-up is `REPORT.md`. No adapter was installed and the final test set was not scored.
