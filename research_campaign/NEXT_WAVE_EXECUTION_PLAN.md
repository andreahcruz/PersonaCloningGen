# Next wave

The 32-topic test stays closed. Checkpoint 250 is not retrained. October evaluators stay as they are.

## Shared pieces that now exist

| Piece | Where it is | What it can serve |
|---|---|---|
| Wegmann mean-pooled RoBERTa, revision `d7d0f5ca` | Local snapshot, verified repeat difference 0.0 | RAGs to Style and any later author-style retrieval. The train index is 1,642 admitted blogs. |
| BM25 on the same 400-word openings | `EXP-20261122-001` | A query-dependent control for style retrieval. |
| Last-token activation readout and decode-time MLP addition | `EXP-20261122-003` | Konen. The same readout can feed a one-layer variant. Lambda 0 matched the unsteered decode. |
| Residual-stream addition on generated tokens | `EXP-20261120-003` | StyleVector. It is not the Konen MLP site. |
| 24 style-agnostic blog answers | `EXP-20261120-003/raw/neutral.jsonl` | A negative class only. They do not preserve the authentic article’s claims. |

## Next run

Run Konen again at one layer and a smaller coefficient. Lambda 1.0 on layers 18, 19, and 20 together made the drafts non-linguistic, so the style distance from that run does not say whether the direction is useless. The paper treats lambda as a knob from 0 to 4. The next pilot should freeze, before generation:

- Layer 20 only.
- Lambda 0.25, and lambda 0.1 if 0.25 still fails to emit an end-of-sequence token on a two-title smoke.
- The same 12 validation titles, seed 260, one-line prompt, and the existing scorers.
- Checkpoint 250 only, after the smoke still produces sentences. The base arm can wait.
- Promotion only if October style moves closer and the interval excludes zero, and topic coverage does not fall with an interval entirely below zero.

That is `EXP-20261122-004-konen-lambda`. It is not a rewrite of the lambda-1.0 result.

## What each other method needs before a pilot

| Method | Next executable step | Faithful pilot would be |
|---|---|---|
| RAGs to Style | Ranking pilot is done. | Flan-T5 training on LaMP, or an explicit decision that this project will not reproduce that training. |
| Chen prompts | Recover Figure 1, Table IV, and the appendix strings. They are absent from arXiv v1. | The three paper strings against the one-line prompt. |
| StyleVector | Keep the negative screen. A repair needs claim-preserving neutral rewrites, not another pass on the same 21 pairs. | One preregistered layer and alpha on those new pairs. |
| LongForm | The paper is local. Generate reverse instructions for train blogs with a local model, then inspect them before any training. | Train on those pairs and compare with checkpoint 250. Title paraphrases do not count. |
| Panza | Paper is local. | Blocked until there is a lawful email archive. The blog corpus is not that archive. |
| EDITORS | Paper is local. | Build style-neutral statements from train text, fit the diagnostic LoRA, then the deflated style LoRA. |
| AuthorMix | Paper is local. | Blocked until a second lawful author exists. One author cannot mix source adapters. |
| DSPA | Paper is local by exact title. | Blocked until a sparse autoencoder exists for this Llama. Do not invent features. |
| Style-eliciting prompts | Paper is local. | Train or load their prompt decoder. A hand-written persona prompt is not the method. |
| Critique-Post-Edit | Paper is local. | Needs their annotated critiques and an RL step. A single critique rewrite is not the method. |
| GLASS, LOGIC, PerFine | No paper identified. | Stay blocked. Do not substitute a nearby title. |
| Predicting steering vectors / LoRA adapters | Paper is now registered. | Needs the arXiv-abstract corpus and the hypernetwork. The contrastive baseline is a later activation pilot, not a reuse of the StyleVector file. |
| CharacterBot, CharLoRA, APR | Paper was already local. | Read section 4, then a source-backed perspective set. APR stays third-person attribution. |
| TinyStyler | Still needs their 800M model and a meaning-preserving rewrite. | Do not train on the rejected Qwen rewrites. |
| DPO | Still needs pairs whose negative changes style and keeps the claim. | Do not train on the invalid pair files. |
