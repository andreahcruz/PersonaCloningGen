# EXP-20261110-010 — Full-document SFT pilot

## Decision

**Training/stability PASS; persona-quality acceptance NOT MET. Do not scale to full-corpus training yet.**

The pilot completed one pass over384 distinct complete training documents,24 optimizer steps, canonical CUDA supervision checks, finite nonzero gradients, observed backward recomputation, actual adapter parameter changes, and checkpoint save/reload. Validation loss decreased from3.1074 to2.7649.

All16 base/pilot generations completed. Seven of eight blinded judge pairs passed the frozen output contract; the remaining pair failed exact unsupported-claim quote validation twice and remains missing. On the seven valid pairs, the exploratory mean of author style and organization/coherence changed by−0.071 points on a1–5 scale, with95% paired-family bootstrap interval[−1.143,+0.857]. This does not demonstrate improved persona writing. The wide interval is compatible with benefit or harm; it does not establish equivalence or prove no effect.

The model work is finished. No full-corpus training, deployment, dependency installation/upgrade or commit occurred.

## Dataset, provenance and exclusions

The versioned derivative `full-document-pilot.v1` contains420 complete existing cleaned-source records. Targets are byte-identical to those records; no pilot-specific body editing, fragmenting, summarization or concatenation was applied. Existing historical cleaning is inherited, so this is not a claim that raw scraped pages were reconstructed. Internal paragraph/list structure is retained.

| Existing split | Blog | LinkedIn | X | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 256 | 96 | 32 | 384 |
| Validation | 16 | 6 | 2 | 24 |
| Test | 8 | 2 | 2 | 12 |
| Total | 280 | 104 | 36 | 420 |

Every document retains source file,1-based cleaned-source record identifier, body SHA256, existing source-family ID and split ownership in `raw/provenance.jsonl`. All420 family IDs and target hashes are unique. No train/validation/test assignment was changed. The eight-family evaluation suite uses six blogs, one LinkedIn post and one X post from the existing test partition; four other selected test documents are unused by generation evaluation.

Blog authorship is based on the user's statement that the blogs are Jason's, not independent per-page byline verification. LinkedIn requires HTML author metadata `Jason M. Lemkin`; X requires username `jasonlk`, with reply/repost/quote flags false. Conflicting guest/interview/transcript markers, dialogue/timestamp patterns, incomplete-extraction signs, selected promotional calls to action, ambiguous/missing ownership and previously excluded/gold-overlap families were screened out. Exclusion reasons are screening flags, not findings that every rejected item was written by another author.

The screen queried29,749 cleaned written records. It excluded23,360 at initial eligibility screening. A deterministic stratified shortlist of1,860 candidates was compared against all29,749 records using normalized binary hashed word-trigram cosine. Any candidate with another record at similarity>=0.80 was conservatively excluded, even in the same split:443 shortlisted candidates were removed. This is an operational lexical near-duplicate screen, not a guarantee against all semantic paraphrases. Final selected-pair similarity and ownership checks passed. Eligible records not selected for the bounded sample are not classified as excluded or defective.

Sampling covered seven rule-based topic categories and six token-length buckets. Formatted lengths were83–5,107 tokens, median556.5. Counts by upper bucket:256→86,512→105,1,024→121,2,048→65,4,096→40,8,192→3. The cap remains16,384; this pilot does not repeat EXP-009's13,494-token capacity test. Its transcript-related longest example was not used in this stricter pilot. Topic labels are heuristic sampling categories, not independently validated semantic labels.

Blog instructions use existing publication titles. Social posts have no titles; their prompts use broad frozen keyword-derived categories and no target excerpts. Those labels are derived topics, not independently recorded publication metadata. This pilot is not a causal comparison of instruction-construction methods or full documents versus fragments.

Detailed distributions and screening counts: `metrics/dataset_preparation.json`, `raw/exclusions.jsonl`, `raw/duplicate_exclusions.jsonl`. Original corpora and historical experiments were not edited.

## Training format and execution

The pinned base/tokenizer revision remains `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. The EXP-009 stack is retained: NF4/double quantization with BF16 compute, LoRA rank16/alpha32, seven projection groups, dropout0/bias none, AdamW8bit, batch1/accumulation16, seed42, learning rate1e-4 with the existing warmup/cosine schedule, canonical-chat.v1 and assistant-only loss. No production training script was edited; wrappers and outputs are isolated here.

Exactly384 distinct training examples were each consumed once, independently checked through runtime exposure counts. At effective batch16, a single pass gives24 optimizer steps. Reaching100 steps would require1,600 distinct training examples or repeated cycling; the latter was explicitly avoided. The smaller step count follows the user's distinct-data constraint.

Microbatch1 uses dynamic collation and no packing or padding to16K. Actual CUDA input IDs and labels were checked against complete canonical records. Exactly one intended BOS, first-target causal-shift supervision, terminal EOT, full target coverage, masked prompt tokens and valid padding masks were required. No target truncation guard failed.

Checkpointing flags and sampled layer0/31 execution were checked at every training microstep. Each sampled layer recorded384 no-grad forwards alternating with384 grad-enabled backward recomputations. All24 pre-optimizer gradient checks were finite/nonzero. A direct before/after LoRA tensor comparison passed. The native cuDNN-only public SDPA context and backend guards reuse EXP-009's verified implementation; no large profiler ran concurrently and no new kernel capture was collected for this pilot. Explicit quantization fallback was prohibited.

The importable library `UnslothSFTConfig` remains intact. The actual worker configuration passed the same restricted132-field save/load verification as EXP-009, and the Trainer-produced final checkpoint arguments passed verification. The final adapter saved and reloaded successfully, reproducing validation loss exactly. Optimizer-resume-from-checkpoint behavior was not tested.

## Learning and resources

| Validation step | Loss |
| --- | ---: |
| 0 | 3.107385 |
| 8 | 2.834656 |
| 16 | 2.776983 |
| 24 | 2.764951 |
| Reload | 2.764951 |

Training supervised307,609 target tokens. Observed warm-step throughput was577.0 supervised tokens/sec, with median step22.17s and mean22.33s; step durations ranged17.31–26.69s. These measurements include runtime correctness checks and variable-length shape/warmup effects. They are not a clean long-run throughput benchmark. The training worker took617.25s including setup, validation, saves and reload; end-to-end training-target throughput was about498.4 tokens/sec. Reported gradient norms ranged0.2734–0.5352; the configured clipping threshold remained0.3. Learning-rate and all per-step measurements are in `metrics/training.json` and `metrics/learning_curves.json`.

![Learning curves](figures/learning_curves.png)

Training peak PyTorch allocated/reserved memory was6.90/8.52GiB. Device-wide readings are sampled, approximately0.5s plus query overhead:

| Phase | Peak device VRAM (GiB) | Minimum available RAM (GiB) | Minimum GPU headroom (GiB) |
| --- | ---: | ---: | ---: |
| Base generation | 12.02 | 13.10 | 3.90 |
| Training | 10.17 | 9.45 | 5.75 |
| Pilot generation | 12.71 | 12.69 | 3.21 |
| Judging | 11.22 | 14.71 | 4.70 |

Peak system RAM in use during training was21.71GiB, including unrelated system processes; process-only RSS was not measured. Peak system commit was40.23GiB,53.53% of the limit. Paging/hard-fault bursts occurred, but no sustained-paging stop or runtime safety event occurred. All persisted samples passed the4GiB available-RAM floor,1.5GiB dedicated GPU-headroom floor,90% commit ceiling and disk floor. Each worker stayed below30minutes.

Initial startup was blocked at12.54GiB available RAM. After the user freed memory, the gate passed at19.28GiB before model execution. Both states remain recorded. The total four-phase workflow took about16.6minutes. Raw monitor/preflight/status files are under `raw/execution_attempt_001/`; `metrics/pilot_summary.json` contains resource derivations.

## Frozen held-out evaluation

`pilot-eval.v1.1` and the eight source families were frozen before the first model generation/training. Both arms used identical prompts, seed42, temperature0.7, top_p0.9, repetition_penalty1.15 and per-source output caps:1,024 blog,384 LinkedIn,192 X tokens. Chat encoding uses one BOS with no duplicate automatic specials. The base arm had no adapter; the pilot arm loaded the final step24 adapter, not a quality-selected checkpoint.

The local judge was pinned `qwen2.5:14b`, digest `7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6`, temperature0/seed298/context8,192/output768. It received anonymous randomized A/B candidates and full frozen references as data; no candidate text was deleted. The8K judge context was versioned during CPU preparation before any outputs, replacing a preparatory4K context to accommodate two candidates plus reference. Earlier versions are retained.

Eight unique pairs were attempted, with nine API calls in total. Seven pairs passed; `blog:2050:2ca81abcef79` failed exact quoted-span validation twice. It is not assigned zero or a fabricated score, and raw attempts remain available. There are16 complete generation records and14 accepted candidate scores from seven distinct paired families.

| Dimension (1–5) | Base | Pilot | Paired pilot−base | Descriptive95% interval |
| --- | ---: | ---: | ---: | --- |
| Author-style similarity | 3.571 | 3.571 | 0.000 | [−1.286,1.143] |
| Organization/coherence | 4.286 | 4.143 | −0.143 | [−1.000,0.714] |
| Instruction adherence | 3.714 | 3.571 | −0.143 | [−1.429,1.000] |
| Topic relevance | 4.143 | 4.000 | −0.143 | [−1.000,0.714] |
| Reference-relative factual support | 3.143 | 3.429 | 0.286 | [−0.571,1.143] |
| Exploratory style/coherence mean | — | — | −0.071 | [−1.143,0.857] |

Intervals use10,000 paired source-family bootstrap draws, seed298, n=7. They are exploratory, not confirmatory significance claims. Missing-pair bias and uncalibrated judge behavior add uncertainty beyond the intervals. No equivalence or population-wide quality conclusion is supported.

Across all eight outputs per arm, mean whitespace word counts were392.9 base and533.1 pilot; ranges144–539 and155–792. Mean repeated4-gram fractions were0.0061 and0.0014. No output met the predeclared short-EOT heuristic. Output-budget stops increased from1/8 to4/8: two pilot blogs, LinkedIn, and X, versus only base X. The decacorn blog clearly cuts off mid-sentence (ending “raised $450 million at”); LinkedIn ends without terminal punctuation at its cap, which is less conclusive. Fixed equal caps make this an observed bounded-generation behavior, not proof of intrinsic incoherence at unlimited length.

Train-reference surface-style distance decreased from1.184 to0.647, but this uncalibrated diagnostic is not evidence of improved persona fidelity by itself. Full individual examples and distributions: `examples.md`, `metrics/individual_examples.json`, `metrics/evaluation_status.json`.

## Individual review and evaluator limitations

The saved examples show both occasional improvements and important risks. The SDR/events pair received higher pilot style/coherence scores; the acquisition and viral-growth pairs scored lower. The sales-deal pair contains new first-person historical details not supplied by its reference. The pilot also uses the opening “So I had” in5/8 outputs versus0/8 base outputs and0/384 training-target starts. This is a post-hoc one-seed cross-prompt diagnostic, not a confirmatory collapse metric; the base has its own greeting/title boilerplate.

Source-relative checks found unsupported specifics in both arms. For example, base LinkedIn says “EchoSign (sold to Dropbox)” although its frozen reference contains no Dropbox biography; the judge nevertheless gives that output factual_support5. The pilot sales example introduces “summer of 2002,” absent from its reference. Pilot X introduces a$40k-per-seat anecdote absent from its reference. These are checks against the provided source, not independent verification of world truth. Numeric factual-support gains must not be treated as verified accuracy gains.

The new paired rubric has not been independently calibrated. Some returned “unsupported” spans are generic rhetoric rather than factual claims, while concrete specifics can be overlooked. A post-hoc full-body review also flagged the schema-invalid held-out community article as a third-person session recap; no training target matched that additional marker. This weakens that reference's suitability for persona-style assessment. Frozen records/scores were not silently replaced or dropped in response to these findings. See `metrics/posthoc_review.json` and `raw/posthoc_fullbody_marker_review.json`.

Held-out references were selected at<=1,400 formatted tokens and blog outputs capped at1,024. This does not evaluate5K+ token article generation. The eight-family/one-seed suite, user-attested blog authorship and heuristic curation limit generalization. Pretraining exposure of the base to old public posts is unknown.

## Recommendation

Do not scale to full-corpus training on this evidence. The infrastructure and bounded full-document learning tests passed; persona benefit did not meet the frozen criterion, and quality evaluation remains provisional. Training success and lower validation loss are insufficient.

The next proposed experiment should first validate the evaluator with independently reviewed examples and repair evidence-span handling in a new version. Then freeze a broader held-out suite and matched output budgets appropriate for complete articles, with explicit factual evidence/constraints if factual faithfulness is required. The current eight prompts are now development material, not an untouched final test. Only if that evaluation demonstrates plausible benefit should a larger distinct-document training pilot be considered. No additional training/evaluation experiment was launched to improve these results.

## Preservation and deliverable map

Dataset/provenance: `config/dataset.jsonl`, `config/splits.jsonl`, `raw/provenance.jsonl`. Exclusions/deduplication: `raw/exclusions.jsonl`, `raw/duplicate_exclusions.jsonl`, `metrics/dataset_preparation.json`. Frozen configuration: `config/frozen.json`, `pilot_protocol.json`, `environment.json`, `evaluation_protocol.json`, `evaluation_suite.jsonl`. Learning/resource data: `metrics/training.json`, `learning_curves.json`, `pilot_summary.json`, `figures/learning_curves.{png,svg}`. Checkpoint/config verification: `raw/worker_training_args.json`, `adapter/checkpoint-24/training_args.json`, and saved adapter artifacts. Evaluation: `raw/generations/`, `raw/judgments/`, `examples.md`, `metrics/individual_examples.json` and `evaluation_status.json`.

Eleven focused CPU tests passed, including all420 whole-target/canonical records, inherited ownership, duplicate checks, installed preprocessing/masking/collation samples and negative guards. Two preparation issues were corrected before model execution: physical JSONL parsing for embedded Unicode line separators, and duplicate Windows/slash aliases in frozen-hash metadata. Earlier source/logs and versioned protocol/freezes are retained. No experimental inputs or model settings were changed after first generation. Post-hoc diagnostics are marked separately.

Final independent checks confirmed384 unique training IDs each once,24 actual validation IDs,307,609 target tokens,16 matched generation cells and unchanged input hashes. All981 protected historical files and the original frozen sources remain unchanged; installed Python packages match the initial snapshot. The judge cleanup check confirms no loaded local judge model, with no active experiment Python worker. See metrics/verification.json and raw/judge_cleanup_verification.json.

## Project checks

`python -B -m project_pm check-manifest experiments/EXP-20261110-010-full-document-pilot/manifest.yaml` passed with zero errors/warnings. `python -B -m project_pm check` passed with zero errors and the two pre-existing historical unregistered-run warnings. Exact logs are raw/manifest_check.log and raw/project_check.log. Administrative checks do not convert the provisional quality result into a positive finding.
