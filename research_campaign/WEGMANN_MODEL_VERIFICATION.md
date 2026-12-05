# Wegmann style-embedding verification

The RAGs to Style paper says its style embeddings come from Wegmann, Schraagen, and Nguyen (2022). The public checkpoint `AnnaWegmann/Style-Embedding` names that paper: ACL anthology `2022.repl4nlp-1.26`, arXiv:2204.04907. The base model is `FacebookAI/roberta-base`. This is the representation the RAGs paper cites. It is not the Patel prompt-embedding paper.

## Checkpoint

| Item | Value |
|---|---|
| Repository | https://huggingface.co/AnnaWegmann/Style-Embedding |
| Revision | `d7d0f5ca829316a8f5695e49dfce80b86db5e76c` |
| Local snapshot | `C:\Users\okevi\.cache\huggingface\hub\models--AnnaWegmann--Style-Embedding\snapshots\d7d0f5ca829316a8f5695e49dfce80b86db5e76c` |
| Architecture | `RobertaModel`, hidden size 768 |
| Pooling | `pooling_mode_mean_tokens: true`. CLS, max, and mean-sqrt are false. |
| Remote code | None. `AutoModel` and `AutoTokenizer` load with `local_files_only=True`. |
| License field | Absent from the model card and from the snapshot. The README does not add a license file. |
| Load note | `embeddings.position_ids` was reported UNEXPECTED. Generation of embeddings still ran. |

The README’s mean-pooling function is the one used: token states times the attention mask, divided by the mask sum, with a floor of 1e-9. `sentence-transformers` was not installed. The training environment was not otherwise changed.

## Determinism

Two sentences were encoded twice in one process:

- “The renewal clause belongs in the first enterprise contract.”
- “Usage pricing needs a floor.”

The maximum absolute difference between the two encodings was 0.0.

## Corpus used later by the pilot

1,642 admitted train blogs. Validation-panel families and frozen-test families were excluded before embedding. Each document is the first 400 words, then truncated to 512 tokens, which is the checkpoint’s position limit. Cosine to the centroid: minimum 0.049, 10th percentile 0.904, median 0.964, maximum 0.996. The nearest document is `blog:2724`, “5 Interesting Learnings from Palantir at $2B in ARR,” cosine 0.9958. Repeated encodings of the probe did not move. The high median cosine is anisotropy of this embedding on long openings, and it is reported with the ranking rather than corrected after the fact.
