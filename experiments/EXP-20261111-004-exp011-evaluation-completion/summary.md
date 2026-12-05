# EXP011 final evaluation summary

**The pilot shows a positive judge-rated author-style signal, but better overall writing quality is not established. Do not scale training from this result yet.**

## Completion and calibration

All **120/120 unique generation cells** are complete:48 fixed plus12 completion-aware per arm, across48 independent source families. All48 original base fixed outputs were preserved and reused. Resource probes were excluded.

Style calibration passed6/6 and factual calibration9/9. Quality passed8/9 controls but failed its strict gate on the counterbalanced relevance control, despite valid structured schemas. All60 quality slots remain explicitly unscored. Final scoring has **59/60 valid style comparisons and59/60 valid factual comparisons**, with one preserved exhausted invalid in each channel. No absent score records remain. The invalid style record is fixed/topic_generalization_01 (truncatedJSON after both attempts); the invalid factual record is fixed/blog_opening_07 (evidence-rule failures after both attempts). No invalid was silently rescored or assigned zero.

## Base versus pilot

Fixed-budget style, on47 valid family pairs: base **2.745**, pilot **3.340** on the1–5 scale. Pilot-minus-base **+0.596**, exploratory95% family-bootstrap interval **[+0.149,+1.043]**. The prespecified post-treatment length-adjusted sensitivity is+0.899[+0.225,+1.542]; this is not a causal adjustment. Per-category differences vary, and uncorrected category intervals are exploratory.

Completion-aware style, on12 of the same families: base2.583,pilot3.583; paired difference **+1.000[+0.167,+1.750]**. These12 families are not new independent observations. Within those same families, the change in relative style advantage across budgets is-0.250[-1.333,+0.833], so there is no clear evidence that the larger allowance changes the relative style effect. No equivalence claim follows.

No calibrated coherence/organization, relevance or holistic instruction-adherence scores are available. Positive style ratings do not establish an overall quality improvement or factual truth; uncertainty is conditional on this judge and does not include unknown human-rating disagreement.

## Length, stopping and format

At the fixed budget, base/pilot mean output lengths are317/505 new tokens and248/408 words. Cap termination is **0/48 versus21/48**; terminal EOS/EOT stops48/48 versus27/48. Requested word-range compliance is **28/48 versus9/48**. Mean repeated4 gram fractions are0.00168/0.00179; this surface measure does not certify semantic coherence.

On the matched12-family allowance subset, pilot cap hits fall **7/12 → 3/12**, while base remains0/12. Extended pilot EOS/EOT stops are9/12, versus12/12 forbase. Larger budgets resolve some truncation, not every ending problem; a terminal token alone is not a coherent conclusion. Extended pilot mean length is1,518 tokens/1,156 words versus560 tokens/437 words forbase. Both meet the unchanged requested word ranges in3/12 cases. All24 cross-budget output pairs had matching measured prefixes;17 were fully identical token sequences. This was checked from raw IDs, not assumed from seeds.

## Factual-support reliability

For fixed-budget47 valid pairs, the judge classified202 base and256 pilot ranked sentences: supported43/68,contradicted1/1,unverifiable37/115,not_applicable121/72. At least one judge-labeled unverifiable sentence occurs in19/47 base versus32/47 pilot outputs. Lexically first-person unverifiable flags occur in9/47 versus22/47; paired rate difference+27.7 percentage points, descriptive95%interval[+10.6,+44.7]. **These are classification/flag rates, not validated autobiographical hallucination rates.**

Post-hoc agent spot-checks found advice and hypothetical recommendations labeled unverifiable even though the frozen rubric calls them not_applicable. Therefore the9/9 control pass did not establish semantic reliability across the suite. The extraction covers at most8 ranked sentences/output and longer outputs differ in exposure. A specific statement such as “When I was at Palantir” is checkable but not supported by supplied evidence; absence does not establish falsehood. Raw labels remain unchanged. There was no independent human validation or random factual-accuracy audit.

Completion-aware factual coverage is12/12 pairs:72 base and75 pilot sentences, with supported13/29,contradicted1/1,unverifiable8/30,not_applicable50/15. These share families with the fixed analysis and carry the same semantic/extraction limitations.

## Execution and preservation

The pilot completed60 pending cells in one25 minute residency: sampled peak **13,398 MiB VRAM**, minimum available RAM **9.37 GiB**. The base completion job passed in220 seconds: peak8,230 MiB,minRAM8.76 GiB.

Scoring's first attempt stopped below the4 GiB disk floor; a continuation was blocked at11.98 GiBstartup RAM, and another stopped at3.98 GiBruntime RAM. Those attempts remain intact. After user memory cleanup, the final missing-only attempt passed, starting near15 GiBavailable and retaining at least11.02 GiBavailable. Existing completed records and exhausted invalids were skipped. All runtime limits, tree-aware monitoring and predictive margins remained unchanged. The first24 calibration calls were schema-valid with no retries. Final score journals contain122 durable scoring attempts; interrupted in-flight requests without final records are not included in that journal count.

## Recommendation

**D: repair and independently validate the quality/factual evaluation before selecting further training.** The independent-topic persona objective remains appropriate. The immediate next experiment should use independent human review and prospectively frozen counterbalanced relevance/advice controls, then rescore existing outputs under a separate version rather than regenerate them.

No immediate larger training run is recommended. If subsequent validation supports a training comparison, a bounded matched-budget full-document target-construction ablation with explicit speaker attribution and provenance-backed personal context is preferable to simply scaling corpus size. This is a proposal, not authorization or execution. Historical relabeled-model findings remain useful, but different exposure, source mix, instruction formats and generation protocols prevent a document-length-only causal comparison.

Detailed per-category scores, all paired diagnostic intervals, representative examples and limitations are in report.md and examples.md. Machine-readable evidence is in metrics/integrity.json,results.json,additional_results.json and factual_claims.json. No training, installation, deployment or commit occurred.
