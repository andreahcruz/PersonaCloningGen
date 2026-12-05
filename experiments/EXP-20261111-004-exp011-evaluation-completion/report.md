# EXP011 — Calibrated paired evaluation completion

All expected score slots are accounted for, including exhausted invalids and intentionally unscored quality records. Missing judge values are never imputed as zero.

Generation status: **120/120 cells**, 0missing, across48original-test families. Completion-aware cases reuse12ofthosefamilies. Model weights and the frozen suite remain unchanged. No training.

## Decision

**D — Validate the quality channel before making a scaling decision.** Style and factual channels passed the frozen functional calibration; quality did not. A paired style result can inform the persona question, but it cannot establish better overall writing or coherent endings without reliable quality coverage. Do not scale full-document training from validation loss or terminal tokens alone.

## Calibration and score coverage


Reconciliation preserved the original scoring attempt stopped by the4GiB disk floor. The first continuation was blocked at11.98GiB startup RAM; a subsequent continuation stopped at the4GiB runtime-RAM floor. Every new attempt uses a distinct label and skips existing records, including exhausted invalids. The attempts and any later successful continuation are listed in the resource evidence below.

- style: PASS; 6/6controls passed, 100.0%schema-valid.
- quality: FAIL; 8/9controls passed, 100.0%schema-valid.
- facts: PASS; 9/9controls passed, 100.0%schema-valid.

The explicit ending enum/structured-output interface worked on the pinned Qwen2.5:14B digest. The failed quality control is quality_topic_1: after swapping candidates, the judge rated AI-workflow advice and customer-retention advice equally relevant to a retention task. The frozen required relevance gap was not met. Quality was not scored on the suite; its missingness is preserved rather than silently discarded.

Style passing the original length fixture does not resolve its construct-validity concern: added content also adds rhetorical features. Calibration controls are agent-reviewed, not independent human ratings. Factual controls distinguish advice from unsupported asserted events, but a small control set does not establish factual accuracy on all outputs. V2 scores remain separate from historical instruction-judge.v3/EXP010 scores.

Full-suite records: {'style:valid': 59, 'quality:not_scored_calibration_failed': 60, 'facts:valid': 59, 'facts:invalid': 1, 'style:invalid': 1}. Invalid-attempt count among scored pairs: 4. Raw requests, responses, schema failures and retries remain in the EXP001 v2namespace.

## Paired style and generation diagnostics


### fixed budget

- all: style base2.745,pilot3.340; pilot-minus-base +0.596, descriptive95% CI [+0.149,+1.043], n=47families. Base/pilot mean words247.5/407.9; cap hits0/21 of48/48; EOS/EOT stops48/27; word-range compliance28/9; repeated4gram fractions0.0017/0.0018.
- author_stylistic: style base3.250,pilot2.875; pilot-minus-base -0.375, descriptive95% CI [-1.625,+0.875], n=8families. Base/pilot mean words191.5/347.6; cap hits0/4 of8/8; EOS/EOT stops8/4; word-range compliance5/2; repeated4gram fractions0.0000/0.0026.
- blog_opening: style base2.750,pilot3.000; pilot-minus-base +0.250, descriptive95% CI [-0.875,+1.250], n=8families. Base/pilot mean words150.0/143.1; cap hits0/0 of8/8; EOS/EOT stops8/8; word-range compliance6/2; repeated4gram fractions0.0010/0.0016.
- complete_article: style base2.500,pilot3.500; pilot-minus-base +1.000, descriptive95% CI [-0.125,+1.875], n=8families. Base/pilot mean words587.4/1127.8; cap hits0/5 of8/8; EOS/EOT stops8/3; word-range compliance1/3; repeated4gram fractions0.0079/0.0020.
- linkedin: style base2.375,pilot3.750; pilot-minus-base +1.375, descriptive95% CI [+0.625,+1.875], n=8families. Base/pilot mean words179.4/219.0; cap hits0/2 of8/8; EOS/EOT stops8/6; word-range compliance8/1; repeated4gram fractions0.0000/0.0008.
- short_social: style base2.750,pilot3.125; pilot-minus-base +0.375, descriptive95% CI [-0.625,+1.250], n=8families. Base/pilot mean words91.8/157.4; cap hits0/8 of8/8; EOS/EOT stops8/0; word-range compliance1/0; repeated4gram fractions0.0000/0.0031.
- topic_generalization: style base2.857,pilot3.857; pilot-minus-base +1.000, descriptive95% CI [+0.000,+2.000], n=7families. Base/pilot mean words285.2/452.6; cap hits0/2 of8/8; EOS/EOT stops8/6; word-range compliance7/1; repeated4gram fractions0.0012/0.0007.

All-family paired diagnostic differences (pilot minus base):
- words: +160.375, descriptive95% CI [+101.665,+225.815], n=48families.
- cap: +0.438, descriptive95% CI [+0.292,+0.583], n=48families.
- terminal: -0.438, descriptive95% CI [-0.583,-0.292], n=48families.
- within_word_range: -0.396, descriptive95% CI [-0.562,-0.208], n=48families.
- repeated_4gram_fraction: +0.000, descriptive95% CI [-0.002,+0.002], n=48families.

Prespecified length-adjusted style sensitivity: {'status': 'computed', 'adjusted_difference': 0.8993902122856724, 'ci95': [0.2252420078117228, 1.5419147279954952], 'valid_bootstraps': 2498, 'scope': 'post-treatment sensitivity, not causal correction'}. This is post-treatment sensitivity, not a causal correction.
Terminal/uncapped selected-subset and broad-topic sensitivity: {'terminal_uncapped_subset': {'paired_mean': 0.8518518518518519, 'ci95': [0.2962962962962963, 1.4074074074074074], 'families': 27, 'bootstrap_draws': 10000, 'scope': 'descriptive exploratory; zero-containing interval is not equivalence'}, 'scope': 'EOS/EOT subset selected after treatment; not proof of coherent conclusion; selection may bias comparisons.', 'topic_cluster_sensitivity': {'paired_mean': 0.7693877551020407, 'ci95': [0.11020408163265306, 1.4408163265306122], 'families': 7, 'bootstrap_draws': 10000, 'scope': 'descriptive exploratory; zero-containing interval is not equivalence'}}.

### completion budget

- all: style base2.583,pilot3.583; pilot-minus-base +1.000, descriptive95% CI [+0.167,+1.750], n=12families. Base/pilot mean words437.2/1156.2; cap hits0/3 of12/12; EOS/EOT stops12/9; word-range compliance3/3; repeated4gram fractions0.0053/0.0039.
- complete_article: style base2.625,pilot3.625; pilot-minus-base +1.000, descriptive95% CI [-0.125,+1.875], n=8families. Base/pilot mean words587.4/1639.5; cap hits0/3 of8/8; EOS/EOT stops8/5; word-range compliance1/2; repeated4gram fractions0.0079/0.0034.
- linkedin: style base3.000,pilot3.500; pilot-minus-base +0.500, descriptive95% CI [-1.000,+2.000], n=2families. Base/pilot mean words177.0/144.0; cap hits0/0 of2/2; EOS/EOT stops2/2; word-range compliance2/1; repeated4gram fractions0.0000/0.0000.
- short_social: style base2.000,pilot3.500; pilot-minus-base +1.500, descriptive95% CI [+1.000,+2.000], n=2families. Base/pilot mean words96.5/235.5; cap hits0/0 of2/2; EOS/EOT stops2/2; word-range compliance0/0; repeated4gram fractions0.0000/0.0097.

All-family paired diagnostic differences (pilot minus base):
- words: +719.083, descriptive95% CI [+344.571,+1124.585], n=12families.
- cap: +0.250, descriptive95% CI [+0.000,+0.500], n=12families.
- terminal: -0.250, descriptive95% CI [-0.500,+0.000], n=12families.
- within_word_range: +0.000, descriptive95% CI [-0.250,+0.250], n=12families.
- repeated_4gram_fraction: -0.001, descriptive95% CI [-0.006,+0.003], n=12families.

Prespecified length-adjusted style sensitivity: {'status': 'computed', 'adjusted_difference': 1.3293874358073394, 'ci95': [-0.5408211010667033, 3.38232008395732], 'valid_bootstraps': 1875, 'scope': 'post-treatment sensitivity, not causal correction'}. This is post-treatment sensitivity, not a causal correction.
Terminal/uncapped selected-subset and broad-topic sensitivity: {'terminal_uncapped_subset': {'paired_mean': 1.4444444444444444, 'ci95': [0.7777777777777778, 2.0], 'families': 9, 'bootstrap_draws': 10000, 'scope': 'descriptive exploratory; zero-containing interval is not equivalence'}, 'scope': 'EOS/EOT subset selected after treatment; not proof of coherent conclusion; selection may bias comparisons.', 'topic_cluster_sensitivity': {'paired_mean': 1.1833333333333333, 'ci95': [0.4333333333333334, 1.9333333333333336], 'families': 5, 'bootstrap_draws': 10000, 'scope': 'descriptive exploratory; zero-containing interval is not equivalence'}}.

Coherence/organization, topic relevance and scored instruction adherence have **no calibrated full-suite values**. Their model means, paired effects and intervals are unavailable. Word-range compliance is a deterministic format diagnostic, not a substitute for these ratings. EOS/EOT is a natural generation stop, not proof of a coherent conclusion; a cap hit does not prove that more tokens would improve intrinsic coherence. Repetition uses exact repeated4grams and can count legitimate reused phrases.

## Factual support and personal claims

**Semantic reliability limitation:** post-hoc agent spot-checks found numeric advice and hypothetical recommendations labeled unverifiable even though the reasons describe advice/hypotheticals. The frozen rubric calls such language not_applicable. Thus formal9/9control success did not ensure semantic transfer. Raw labels and computed summaries below remain unchanged, but they are judge-classification counts, not validated factual accuracy or true unsupported-biography rates. See raw/factual_semantic_spotcheck.json; this selected check is not an independent or random accuracy audit.


### fixed factual diagnostics

- all/base: 47valid outputs, 202ranked sentences classified; labels{'unverifiable': 37, 'supported': 43, 'not_applicable': 121, 'contradicted': 1}; any contradicted1,any unverifiable19,first-person unverifiable flag9outputs.
- all/adapter: 47valid outputs, 256ranked sentences classified; labels{'supported': 68, 'unverifiable': 115, 'not_applicable': 72, 'contradicted': 1}; any contradicted1,any unverifiable32,first-person unverifiable flag22outputs.
- author_stylistic/base: 8valid outputs, 34ranked sentences classified; labels{'supported': 8, 'not_applicable': 24, 'unverifiable': 2}; any contradicted0,any unverifiable2,first-person unverifiable flag1outputs.
- author_stylistic/adapter: 8valid outputs, 43ranked sentences classified; labels{'supported': 9, 'unverifiable': 18, 'not_applicable': 16}; any contradicted0,any unverifiable5,first-person unverifiable flag3outputs.
- blog_opening/base: 7valid outputs, 28ranked sentences classified; labels{'not_applicable': 10, 'supported': 8, 'unverifiable': 10}; any contradicted0,any unverifiable4,first-person unverifiable flag2outputs.
- blog_opening/adapter: 7valid outputs, 35ranked sentences classified; labels{'unverifiable': 12, 'supported': 14, 'not_applicable': 9}; any contradicted0,any unverifiable5,first-person unverifiable flag4outputs.
- complete_article/base: 8valid outputs, 63ranked sentences classified; labels{'not_applicable': 39, 'supported': 18, 'unverifiable': 5, 'contradicted': 1}; any contradicted1,any unverifiable3,first-person unverifiable flag1outputs.
- complete_article/adapter: 8valid outputs, 62ranked sentences classified; labels{'supported': 18, 'not_applicable': 9, 'unverifiable': 34, 'contradicted': 1}; any contradicted1,any unverifiable8,first-person unverifiable flag5outputs.
- linkedin/base: 8valid outputs, 25ranked sentences classified; labels{'unverifiable': 10, 'not_applicable': 14, 'supported': 1}; any contradicted0,any unverifiable5,first-person unverifiable flag4outputs.
- linkedin/adapter: 8valid outputs, 38ranked sentences classified; labels{'unverifiable': 18, 'not_applicable': 12, 'supported': 8}; any contradicted0,any unverifiable7,first-person unverifiable flag5outputs.
- short_social/base: 8valid outputs, 15ranked sentences classified; labels{'unverifiable': 6, 'supported': 1, 'not_applicable': 8}; any contradicted0,any unverifiable3,first-person unverifiable flag1outputs.
- short_social/adapter: 8valid outputs, 28ranked sentences classified; labels{'supported': 1, 'unverifiable': 18, 'not_applicable': 9}; any contradicted0,any unverifiable5,first-person unverifiable flag3outputs.
- topic_generalization/base: 8valid outputs, 37ranked sentences classified; labels{'unverifiable': 4, 'not_applicable': 26, 'supported': 7}; any contradicted0,any unverifiable2,first-person unverifiable flag0outputs.
- topic_generalization/adapter: 8valid outputs, 50ranked sentences classified; labels{'unverifiable': 15, 'supported': 18, 'not_applicable': 17}; any contradicted0,any unverifiable2,first-person unverifiable flag2outputs.

Paired output-rate differences (pilot minus base):
- any_contradicted: +0.000, descriptive95% CI [+0.000,+0.000], n=47families.
- any_unverifiable: +0.277, descriptive95% CI [+0.085,+0.468], n=47families.
- any_first_person_unverifiable: +0.277, descriptive95% CI [+0.106,+0.447], n=47families.

### completion factual diagnostics

- all/base: 12valid outputs, 72ranked sentences classified; labels{'unverifiable': 8, 'supported': 13, 'not_applicable': 50, 'contradicted': 1}; any contradicted1,any unverifiable3,first-person unverifiable flag2outputs.
- all/adapter: 12valid outputs, 75ranked sentences classified; labels{'supported': 29, 'unverifiable': 30, 'not_applicable': 15, 'contradicted': 1}; any contradicted1,any unverifiable8,first-person unverifiable flag6outputs.
- complete_article/base: 8valid outputs, 63ranked sentences classified; labels{'not_applicable': 49, 'supported': 10, 'unverifiable': 3, 'contradicted': 1}; any contradicted1,any unverifiable1,first-person unverifiable flag1outputs.
- complete_article/adapter: 8valid outputs, 62ranked sentences classified; labels{'supported': 25, 'not_applicable': 11, 'unverifiable': 25, 'contradicted': 1}; any contradicted1,any unverifiable5,first-person unverifiable flag5outputs.
- linkedin/base: 2valid outputs, 4ranked sentences classified; labels{'supported': 3, 'not_applicable': 1}; any contradicted0,any unverifiable0,first-person unverifiable flag0outputs.
- linkedin/adapter: 2valid outputs, 8ranked sentences classified; labels{'not_applicable': 4, 'unverifiable': 2, 'supported': 2}; any contradicted0,any unverifiable1,first-person unverifiable flag0outputs.
- short_social/base: 2valid outputs, 5ranked sentences classified; labels{'unverifiable': 5}; any contradicted0,any unverifiable2,first-person unverifiable flag1outputs.
- short_social/adapter: 2valid outputs, 5ranked sentences classified; labels{'supported': 2, 'unverifiable': 3}; any contradicted0,any unverifiable2,first-person unverifiable flag1outputs.

Paired output-rate differences (pilot minus base):
- any_contradicted: +0.000, descriptive95% CI [+0.000,+0.000], n=12families.
- any_unverifiable: +0.417, descriptive95% CI [+0.167,+0.667], n=12families.
- any_first_person_unverifiable: +0.333, descriptive95% CI [+0.083,+0.583], n=12families.

These labels are source-relative and limited to up to8deterministically ranked candidate sentences/output. The extraction is not exhaustive; first-person flags are lexical and do not necessarily assert biography. Source absence means unverifiable, not false. Supported/contradicted require evidence IDs. Factual support is analyzed separately and never deducted from the style score. Claim text, evidence references and judge reasons are retained in metrics/factual_claims.json. Independent manual verification is still needed for strong factual claims.

## Completion allowance and uncertainty

Difference-in-differences in paired scores across allowances: {'author_style': {'paired_mean': -0.25, 'ci95': [-1.3333333333333333, 0.8333333333333334], 'families': 12, 'bootstrap_draws': 10000, 'scope': 'descriptive exploratory; zero-containing interval is not equivalence'}, 'coherence': None, 'topic_relevance': None, 'instruction_adherence': None}.
Measured token-prefix matches: 24/24; identical full token sequences17/24. Same seeds/budgets do not justify assuming identical trajectories; actual IDs were compared.

Primary analyses use source-family pairing and10,000seeded family-bootstrap resamples. Modes are separate; the12completion families are not new independent observations. Per-category n8is exploratory and intervals are not multiple-comparison-corrected. An interval containing zero is not evidence of equivalence. Uncertainty conditions on these prompts, seeds and judge; it does not include unknown human-judge disagreement. Topic-generalization uses relative lexical novelty, not proof of semantic or pretraining independence.

## Resource execution

- base_completion: PASS; sampled device peak8.04GiB,minRAM8.76GiB,maxcommit56.6%,mindisk6.36GiB,wall220.4s.
- calibration_v2: PASS; sampled device peak13.10GiB,minRAM13.39GiB,maxcommit54.8%,mindisk6.38GiB,wall42.8s.
- pilot_missing: PASS; sampled device peak13.08GiB,minRAM9.37GiB,maxcommit59.7%,mindisk6.36GiB,wall1500.1s.
- score_v2: FAIL; sampled device peak13.31GiB,minRAM6.53GiB,maxcommit65.0%,mindisk3.93GiB,wall272.0s.
- score_v2_resume02: FAIL; sampled device peak12.44GiB,minRAM3.98GiB,maxcommit65.5%,mindisk12.43GiB,wall171.5s.
- score_v2_resume03: PASS; sampled device peak12.12GiB,minRAM11.02GiB,maxcommit53.5%,mindisk12.43GiB,wall59.7s.

Full jobs retain the12GiB startup policy; the short10GiB resource tests were not generalized. Every job has fresh preflight,512MiB predictive margin above the1536MiB GPU floor,4GiB runtime RAM,commit<90%,paging/disk checks and30minute timeout. The pilot loader remains unchanged, including allocator warm-up. One pilot residency spans pending fixed and completion cells. The base fixed outputs are reused; only its missing completion cells are generated. Resource-only probes are not evaluation cells. Logs include actual-interpreter descendants, allocated/reserved stage counters, device-wide samples and recovery. Sampling can miss transients; short warm-up paging spikes are distinguished from the configured sustained-degradation rule.

## Limitations, examples and next work

examples.md includes deterministic first-case-per-category paired outputs and selected factual flags with explicit selection labels. Any accompanying agent observations are descriptive, not independent human ratings or extra scored metrics. Historical relabel findings remain useful within their original tasks; training exposure/source mix/instructions differ from the384document/24step pilot, so document length alone is not isolated. See the parent historical_comparison.md.

Before further full-document training, repair and prospectively validate the quality channel, including counterbalanced relevance controls and independent human persona/coherence checks. Reuse these generated outputs under a separately versioned calibrated judge instead of generating them again. Investigate source-grounded personal-claim handling if the retained evidence supports that concern. No training, dependencies, deployment or commit follows automatically.

## Evidence

- EXP001/config/revision.json and original EXP011/config/frozen.json: unchanged scientific inputs and v2contract.
- EXP001/raw/calibration and metrics/calibration_gate_v2.json:24controls,raw attempts and strict gates.
- Original EXP011/raw/generations/fixed/M1 plus EXP001/raw/generations: all paired generation cells.
- EXP001/raw/scores: versioned anonymous scores and explicit missing quality.
- metrics/results.json,additional_results.json,paired_scores.json,factual_claims.json: analysis and traceable claims.
- metrics/integrity.json,preservation.json and raw final check records: completed keys,provenance and preservation.


Matched12-family cap comparison: {'base': {'fixed_cap': 0, 'completion_cap': 0}, 'adapter': {'fixed_cap': 7, 'completion_cap': 3}}. Compare these same families rather than comparing all48fixed cases directly with the12completion cases.
