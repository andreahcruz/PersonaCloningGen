# Staged schedule

Training status: PASS. Final checkpoint: `adapter/checkpoint-250`. Adapter sha256: `338567a39e43765b18285ba5d2b06cbe3b663587acf81564fc39b31d260df81b`. The best copy is the same file. Validation loss is not the selector.

The run used a fresh rank-16 adapter and the frozen 4,000-row file from EXP-20261111-010, reordered and not rewritten. It did not load checkpoint 250 (`11af8df6…`). All 2,986,457 supervised tokens were visited. Mean throughput was 777.9 supervised tokens per second. Supervisor time was 3,938 seconds.

Steps 1–80 were the first 1,280 complete-article rows in the execution file, 1,651,328 supervised tokens. Steps 81–250 were the approved rotation: 320 articles, 800 openings, 600 continuations, 700 X posts, and 300 LinkedIn posts, with two mixed windows. Step 81 was openings. The cosine schedule was not reset. Token-mean validation loss: 3.5886 at step 0, 3.1524 at 50, 2.7806 at 100, 2.7174 at 150, 2.6885 at 200, and 2.6876 at 250. The token-mean control at step 250 was 2.7042. Reload of the step-250 loss matched.

Host RAM reached a minimum of 161 MiB, above the 100 MiB floor. Peak GPU use was 11,674 MiB of 16,303 MiB. Minimum free disk was 11.9 GiB. Peak commit was 0.689.

## Comparison

The new adapter was generated on the frozen EXP-20261112-001 suite. Checkpoint 250 and relabel outputs were reused. Retrieval was off. The later leading-length sentence was not added. Writing quality was not scored. X and LinkedIn are one prompt each. The interval uses 14 distinct prompts, seed 42. An interval that includes zero does not prove the adapters are equivalent. Six article prompts are a small set.

Copy failures stayed at zero. No prompt echo of the instruction or the length line was detected.

Distinct-prompt task adherence moved by −0.049, median 0, interval −0.148 to 0.035. Article task adherence moved by −0.113, interval −0.294 to 0.052. Neither interval excludes zero, so the improvement gate fails.

Style distance moved by +0.002 overall, interval −0.120 to 0.153. Article style moved closer by 0.031, interval −0.078 to 0.022. Perspective moved by +0.045 overall, interval −0.068 to 0.167. Opening perspective moved farther by 0.159, interval −0.027 to 0.344. None of those intervals excludes zero. That is not a supported regression, and it is not evidence the distances are unchanged.

Article length stayed long: mean 1,283 words, median 1,281, versus 1,233 for checkpoint 250. The interval against checkpoint 250 includes zero. Against the relabel adapter the articles are 960 words longer, interval 916 to 1,002. Length did not collapse to the short-article regime.

Natural article endings did get worse. Sentence-final completion was 0/6, and 5/6 articles hit the token cap. Checkpoint 250 completed 3/6 and hit the cap on 3/6. Early EOS on the six articles stayed 0. The one X prompt stopped mid-sentence at 29 words. The one LinkedIn prompt stopped at a sentence after 133 words and still opened “So I had my first CEO interview…”. It did not use the EchoSign sentence. That is still an autobiographical opening on a generic prompt.

## Decision

Retain checkpoint 250. The staged adapter misses the task-adherence gate. Training, checkpoint reload, copy checks, and the article-length gate passed. Style and perspective did not show a supported regression. The result is not a pure order effect: format-pure windows and the learning-rate path changed as well.

Do not start another fine-tune from this result. The next work is the missing architecture comparison, not a longer run or a new mixture.
