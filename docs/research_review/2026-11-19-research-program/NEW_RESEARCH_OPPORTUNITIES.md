# New research opportunities

Only ideas that are absent from the executed training runs, or present only as a confounded cousin. Each line says what would falsify it.

## 1. Split factual context from style context

**Status:** hypothesis, supported by two different measurements and by RAGs to Style's design, not by a Lemkin win.

`EXP-20261114-004`: train-only dense retrieval on checkpoint 250 moved October style +0.126 farther, interval [+0.084, +0.174], and raised claim support to 0.996 on 101 cells. The same index on the unmodified base moved style from 1.043 to 0.906. Retrieval and the adapter are not additive. RAGs to Style (`[062]`) retrieves style exemplars rather than topic documents, and on LaMP the gain over BM25 is marginal and k=3 can hurt.

**Untried:** a style-exemplar block that is not the factual evidence block. k=1, same medium, source family disjoint from the prompt, no gold article.

**Falsify if** the exemplar arm moves style away by as much as dense retrieval did, on the same prompts.

## 2. Activation steering instead of another LoRA

**Status:** preprint mechanism, local `[064]` and `[061]`. Not in our code.

StyleVector's abstract claims an 8% relative gain on their personalization metric and a large storage cut versus a per-user adapter. That number is not a forecast for Lemkin. The useful property is that the trial does not train and does not touch the unused test sample.

**Untried:** one direction from held-out validation posts, applied at decode to the base model and to checkpoint 250, retrieval off.

**Falsify if** October style and the stock-opening rate do not both move in the desired direction on a 12-prompt development slice.

## 3. Name masking as the memorization control

**Status:** paper result on other authors (`[039]`). Our EchoSign ablation deleted auxiliary visits and left the articles (`EXP-20261114-002`). The opening remained.

**Untried:** keep the articles, drop the gradient on person-name tokens, or hold out the 82 EchoSign/Adobe complete articles. These are two experiments. The holdout is the cleaner causal test. Masking is the one that keeps the prose.

**Falsify if** the generic LinkedIn opening still contains the story at the same rate.

## 4. Ensembled selection instead of one z-score

**Status:** Jangra et al., local `[063]`, arXiv:2508.06374v2, 14 Oct 2025. They argue single metrics, including LLM judges, do not track style personalization, and ensembles do better on their discrimination tasks. Our promotion rule is full-draft style distance (`voice_distance.py`). One-epoch and three-epoch blog SFT tied that number while citation rates moved (`EXP-20261118-002`).

**Untried as a rule:** a pre-registered conjunction. Style non-inferiority, fixed-length style, unsupported-link rate, stock-opening rate. No component can promote alone.

**Falsify if** the extra rates do not separate any saved adapter from checkpoint 250. Then the tie is real and the metric was not hiding a winner.

## 5. RAFT, only as a follow-up

**Status:** preprint `[091]`. Domain QA. Inference RAG on our adapter already hurt style. Training the model to cite a supplied passage and ignore distractors might change that. It might also teach copying.

**Untried.** Gate it on the factorial pilot. If every finetuned adapter gets worse when evidence is in the prompt, a short RAFT continuation from checkpoint 250 is the training response. If the base model is the only one that improves, RAFT is the wrong spend: the adapter is not using context, and more SFT on documents will not fix prompting.

## 6. Prefix preferences

**Status:** DPO/CPO helped ASTRAPOP on rewrite. Our negatives were rewrites with semantic drift (`EXP-20261117-003`: 56 hard failures of 150). Title-versus-full-article pairs were correctly rejected (`EXP-20261115-008`: 1 of 24 suitable).

**Untried:** preferred text is the author's next span; rejected text is checkpoint 250 continuing the same long prefix. No paraphraser.

**Falsify if** fewer than the pre-registered pair count survives a copy gate and an entity-overlap gate. Stop, as `EXP-20261117-002` stopped.

## 7. Format-specific adapters

**Status:** Llama 3's report says short-only SFT hurt long context, which is an argument for a mix inside one model, and also an argument against forcing X into a blog-dominated loss. Our mix puts 3.6% of token-mean loss on social posts. Adding social visits inside that mix made LinkedIn and X worse (`EXP-20261117-005`).

**Untried:** a social LoRA that never sees an article, evaluated only on distinct topics. Blocked on label quality (`EXP-20261115-007`: no human-approved topic).

## 8. Papers we should acquire before citing

Panza, GLASS, and the style-eliciting-prompt paper are not in `docs/research/papers/`. Opportunities (7) above do not depend on them. If those PDFs are added later, read the tables before inserting a roadmap step. Do not schedule a run from a title.
