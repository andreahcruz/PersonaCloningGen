# Development budget pilot

Twenty-four generations. Checkpoint 250, local 4-bit load, context window 4,096, retrieval off. Questions `dev_candidate_005` through `dev_candidate_008`. The one-line prompt is unchanged. Seeds are `7100 + topic_index * 20 + medium_index * 2 + preset_index`. October ceilings are the historical comparison arm. They were not written back into the October evaluator.

Corpus ceilings are maxima, not target lengths. Authentic body-token anchors from EXP-20261108-011 are blog p90 2,007 (median 718), LinkedIn p90 550 (median 161), and X p95 90 (median 40).

| Cell | EOS | Length cap | Sentence-final | Plausible ending | Style distance | Mean tokens | Mean words | Topic-word overlap | Unverified number flags | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blog 768 | 0.25 | 0.75 | 0.25 | 0.25 | 0.567 | 761 | 600 | 0.56 | 6.75 | 28.9 |
| Blog 2,008 | 1.00 | 0.00 | 1.00 | 1.00 | 0.678 | 620 | 490 | 0.36 | 4.00 | 22.9 |
| LinkedIn 320 | 0.50 | 0.50 | 0.25 | 0.25 | 0.536 | 282 | 224 | 0.44 | 1.50 | 9.9 |
| LinkedIn 551 | 0.75 | 0.25 | 0.50 | 0.50 | 0.597 | 331 | 269 | 0.24 | 0.75 | 12.2 |
| X 160 | 0.50 | 0.50 | 0.50 | 0.50 | 0.592 | 129 | 100 | 0.24 | 0.25 | 5.1 |
| X 91 | 0.25 | 0.75 | 0.25 | 0.25 | 0.673 | 91 | 71 | 0.13 | 1.00 | 3.6 |

Each cell has four drafts. Repetition of repeated 8-grams was 0 in every cell. Topic-word overlap is the share of question words of five or more letters that appear in the draft. It is not the October task-adherence score. Number flags count digits, percents, and dollar amounts. They were not fact-checked.

What the endings showed:

- Three of the four 768-token blogs stop mid-sentence. All four 2,008-token blogs stop on their own, at 412, 470, 408, and 1,191 tokens. The long ceiling was used once and was still an ending, not a forced 2,008-token essay.
- One LinkedIn draft still hits 551 tokens in the middle of a numbered list. Another natural LinkedIn ending is a title plus a short link, so the sentence-final gate fails even though generation stopped on EOS.
- Three of the four 91-token X posts stop mid-sentence. Two of the four 160-token posts stop on EOS, and the other two are still cut. The 160-token posts are also long for this corpus: mean 129 tokens against an X median of 40 and a p95 of 90.

Style distance on the finished blogs is higher than on the capped blogs. This slice does not replace the October comparison that selected checkpoint 250. The finished blogs are the ones a reader can use. The capped blogs score closer while stopping in the middle of a sentence.

After the optional trim, sentence-final rates on the length-capped cells move to 0.75 or 1.00. Style distance on the 768, 320, and 160 cells moves by less than 0.015. That is the cleanup result, not a new narrative.
