# M-RAGS-STYLE — Wegmann centroid retrieval

Legacy handoff number 19. Canonical id: `M-RAGS-STYLE`.

## Research context

- Paper: local `research_campaign/papers/rags-to-style-2024.personalize-1.11.pdf`. Documents are ranked by cosine similarity to the mean Wegmann style embedding. The paper also fine-tunes Flan-T5.
- Wegmann et al. 2022 is local: `research_campaign/papers/wegmann-2022.repl4nlp-1.26.pdf`.
- Hypothesis: one train-owned exemplar chosen by that centroid moves checkpoint 250 closer to the October style profile than retrieval off.

## Current status

- Registry status 5, adapted, not an exact reproduction. `EXP-20261122-001` scored 36 validation drafts. Centroid rank was document `blog:2724` for every title. BM25 returned other documents and lowered topic coverage. Neither arm was promoted. Three BM25 drafts and one centroid draft stopped at 2,008 tokens.
- Flan-T5 training was not run. This pilot is not the paper's full result.
- Reusable: the experiment notes, checkpoint 250, and the October scorers. The no-retrieval drafts were copied from `EXP-20261121-007`.

## Implementation

- Paper-faithful remainder: fine-tune Flan-T5 as the paper specifies, on a style corpus that is not the spent 32-topic test. That is a separate GPU job.
- Controlled follow-up that is still not Flan-T5: repeat centroid retrieval with k greater than 1, or exclude the single dominant document, and generate again from checkpoint 250.
- Colab can rank with the Wegmann encoder if that checkpoint is downloaded from its public id. Do not point at a workstation Hugging Face cache path.
- Compute: ranking can be CPU. Generation wants a free-tier GPU. Flan-T5 training may need a paid GPU.

## Evaluation

- Baseline: checkpoint 250, one-line prompt, retrieval off. BM25 is a second control, not the paper method.
- Metrics: October style, perspective, topic coverage, and completion. Report the retrieved id per title.
- Ablations: k=1 versus k>1; centroid versus BM25; generation model held fixed.
- Failure: calling the pilot a successful replication, or training Flan-T5 on held-out targets.
- Improvement: a new validation interval that excludes zero in the favorable direction. The existing pilot did not establish that.

## Completion criteria

- Working ranking: every title logs the embedding model id and the retrieved train ids.
- Valid experiment: new drafts under a new `experiments/EXP-*` id, fidelity `adapted_ranking` or `flan_t5_reproduction`.
- Submit retrieval logs, raw drafts, and October summaries. Leave `EXP-20261122-001` unchanged.
