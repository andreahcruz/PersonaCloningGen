# Model dependencies

| Role | Checkpoint | Revision seen | Weights |
|---|---|---|---|
| Reconstruction model | `google/t5-v1_1-large` | `a98b0fcd0b8137ded40cdf0c0cf0ee884e7c9726` | PyTorch bin 3,132,858,253 bytes; `d_model` 1024; not fine-tuned |
| Paraphraser | `tuner007/pegasus_paraphrase` | `0159e2949ca73657a2f1329898f51b7bb53b9ab2` | PyTorch bin 2,275,437,102 bytes |
| STYLE embeddings | `AnnaWegmann/Style-Embedding` | `d7d0f5ca829316a8f5695e49dfce80b86db5e76c` | `pytorch_model.bin`, 498,669,047 bytes |

All three repositories are public. None ships a Python modeling file. STYLE is a RoBERTa encoder plus mean pooling. `sentence-transformers` is not installed in the Unsloth environment, and it was not added. Mean pooling is applied with the existing Transformers loader.

The paper’s 230,000-step A100 run is not a workstation configuration. The paraphrase audit accepted zero pairs, so the T5 checkpoint was not fine-tuned. PEGASUS reported two missing position-embedding keys and initialized them. The rest of the paraphraser loaded, and its outputs still name the companies in the spans.
