# Style-transfer results

This is inference with the authors' pretrained checkpoints. It is not an author-specific fine-tune.

October distances use the unchanged train-blog profile. Lower is closer to that profile. The texts are about 20 to 56 words, so these distances are not a blog-generation score and are not the paper's LUAR score.

| Arm | Style | Perspective | Words |
|---|---:|---:|---:|
| Original input | 2.529 | 0.878 | 20.0 |
| Prompt baseline | 4.077 | 2.345 | 46.3 |
| TinyStyler | 1.634 | 0.881 | 49.0 |
| TinyStyler-Sim | 1.744 | 0.821 | 55.8 |

Both pretrained checkpoints move the short outputs closer in October style than the untouched input. The prompt baseline moves farther and inserts the name Jason Lemkin. Perspective stays near the original for both TinyStyler checkpoints and gets worse for the prompt.

The qualitative reading of all six inputs is in `CONTENT_PRESERVATION_AUDIT.md`. Style movement is not factual preservation. No title-to-article pipeline was run, and checkpoint 250 was not loaded.
