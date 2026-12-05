# Factual scorer audit

The October claim judge is unchanged. The diagnostic below is a separate lexical check. It was frozen, including the name-span rule, before the new screening outputs are scored.

## What 0.996 actually is

`host_finetune/claim_judge.py` `rag_grounding_report` returns `claim_support_rate = supported / (supported + unsupported + contradicted)`. Claims labeled not verifiable are outside that denominator. If retrieval is off, the function returns `claim_support_rate: null` and `reason: retrieval_off`. It does not return zero.

EXP-20261114-004 `ARCHITECTURE_COMPARISON.md` reports 0.996 for checkpoint 250 plus the v1 dense index on 101 cells where the judge returned claims. That panel is not 120 cells, and retrieval-off has no grounding score. The rate is an LLM-judge label over claims the judge chose to check against saved retrieval hits. It is not lexical precision, and it is not a count of named entities, numbers, or URLs.

A matching historical cell, `docs/evaluation/examples/architecture/compare_personarag_vs_relabel_rag_seed43.md`, shows claim support 1.000 versus 0.996 on 45 paired items. Another file in that directory reports evidence support 0.996 versus 0.958 on 56 items. Those are different denominators. The 101-cell figure is the architecture-panel aggregate, not those smaller tables.

## Diagnostic contract used from here

`config/prepare.py` `score_draft`:

- A money string, percent, long number, URL, or @-handle counts as unsupported only when that exact surface string is absent from the allowed text.
- Allowed text for saved drafts is the title prompt plus the authentic held-out article. Allowed text for the new comparison is the prompt plus the frozen evidence only. The held-out article is not given to the model and is not treated as support.
- Capitalized multiword spans absent from the allowed text are counted as unsupported name spans. A short skip list drops “Dear SaaStr” and a few genre phrases. This is a high-recall, low-precision name detector.
- First-person event regex hits stay candidates.
- Stock openings are only “so i had”, “echosign”, or “adobe sign” inside the first 40 words.
- Copying is shared 12-grams with evidence or with the held-out source. The source overlap is a leakage diagnostic. Evidence overlap is the copying metric for retrieval.

Thresholds are the counts themselves. There is no pass/fail cutoff that selects an adapter. Selection uses October style and the unsupported-URL rate, as written in the execution plan.

## Stratified read of saved checkpoint-250 drafts

`prepare.py` scored the 192 existing validation generations with empty evidence and the authentic article in the allowed text. It flagged 149 and left 21 with every count at zero. Twelve rows were queued: eight with flags and four without, all checkpoint 250.

Reading those twelve:

- Unsupported money and percents are often advice ranges (`0%`, `10%`, `$500k`, `$2m`) that the title does not contain. When they also miss the authentic article, the flag means the surface string is not in that article. It does not prove the number is false. Spacing variants such as `$2.8 B` can flag a number the article states in another form.
- `validation_dear_saastr_02` invents a role: it calls Harry Stebbings “CPO at Bessemer Venture Partners” and attaches a list of acquisitions to the narrator. The money/URL rules did not catch the role error. The name-span rule, added after this read and before new scoring, is meant to surface that class. The first-person event rule does catch “I … invested” style sentences. Several of those sentences repeat the author’s public biography. They are unsupported by the prompt, not automatically false.
- The four unflagged drafts are not factually clean. They still give general advice and can introduce roles or institutions with no digits. A zero count means this lexical list did not fire.
- None of the twelve queued drafts contained an unsupported URL. Fabricated links were not the dominant pattern in this checkpoint-250 slice. Invented or unsupported quantities were.
- Stock-opening detection missed EchoSign when it appeared after the first 40 words, as in the acquisition draft. Mid-draft biography is a known miss.

Manual precision, on this 12-draft read, for “the flagged string is absent from the title and the authentic article” is high by construction of the matcher. Precision for “the statement is false” is low. The comparison will report unsupported rates and will not call them error rates.

## What this changes about the old ranking

The 0.996 figure cannot rank retrieval-off arms, and it does not measure the Harry Stebbings class of error. It remains the published judge result for that panel. This run does not rescore that panel with the local judge. Whether the new diagnostic changes adapter order is answered only after the new generations are scored, in `SCREENING_RESULTS.md`.
