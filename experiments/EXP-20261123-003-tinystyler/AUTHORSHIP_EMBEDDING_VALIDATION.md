# Authorship embedding validation

`AnnaWegmann/Style-Embedding`, revision `d7d0f5ca829316a8f5695e49dfce80b86db5e76c`, loaded as a RoBERTa encoder. The checkpoint has no normalization module. Mean pooling matches `1_Pooling/config.json`. The cosine figures below use an extra L2 norm only for the comparison.

The vector length is 768. Encoding the same train span twice gives cosine 1.000. Across the eight train spans, the mean pairwise cosine is 0.475 and the maximum is 0.913. Those spans are the same author’s posts, so a high cosine does not test separation from another author. No second-author corpus was available, and no evaluation reference body was embedded.

`embeddings.position_ids` is an unexpected buffer and was ignored. The encoder was not connected to a T5 training batch, because the paraphrase audit failed.
