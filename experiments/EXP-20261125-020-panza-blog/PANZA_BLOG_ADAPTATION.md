# Panza-inspired blog adaptation

This is not a reproduction of Panza's email system. The paper trains on a personal email archive and retrieves prior emails (PMLR v328, Nicolicioiu et al.; `IST-DASLab/PanzaMail`). There is no local email archive, and the Enron research sets were not downloaded. The email-domain method stays blocked.

The blog-domain counterpart uses adapters that already exist. No adapter was retrained.

| Arm | Adapter | SHA-256 |
| --- | --- | --- |
| Checkpoint 250 | `checkpoint-250` | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` |
| Content-reverse | `adapter/content/checkpoint-104` | `ab26f778dc3134166856b8937d75901ca1f2c0939af9feaf4801405212406978` |
| Title-only continuation | `adapter/title/checkpoint-104` | `0ed10bb6692a03b10d7afc0a22786ad92467fbc3c5c542d5d3c36fb17fe5ac03` |

No-retrieval drafts are the existing rows in `experiments/EXP-20261122-005-content-reverse-sft/PAIRED_GENERATIONS.jsonl`. The hashes above match those rows. Retrieval drafts are new: the same decoding contract, plus the first 160 words of the top two train-only BM25 notes. Development ids, confirmation ids, the 32-topic test, `blog:1`, and the prompt's own source id are excluded. Held-out reference bodies are not retrieved.

The new generations cover the first eight development titles: blog:1000, blog:1011, blog:1015, blog:1021, blog:1030, blog:1037, blog:1039, and blog:1047. The 24-title no-retrieval means below are the earlier scored file, not a new generation.

## Eight-title comparison

Lower style and perspective are closer. Note overlap is the share of retrieved-note word types that also appear in the draft. It is a retrieval-use measure, not an 8-gram quotation audit.

| Arm | Style | Perspective | Topic | Completion | Words | Note overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Checkpoint 250 | 0.611 | 0.545 | 0.882 | 0.375 | 646.1 | none |
| B. Checkpoint 250 with retrieval | 0.770 | 0.452 | 0.759 | 0.625 | 661.9 | 0.438 |
| C. Content-reverse | 0.607 | 0.453 | 0.899 | 0.375 | 482.8 | none |
| D. Content-reverse with retrieval | 0.737 | 0.660 | 0.766 | 0.375 | 390.8 | 0.317 |
| E. Title adapter | 0.713 | 0.662 | 0.958 | 0.625 | 936.0 | none |
| E. Title adapter with retrieval | 0.627 | 0.447 | 0.828 | 0.500 | 916.8 | 0.458 |

Paired style, retrieval minus the same adapter without retrieval, seed 298:

| Contrast | Style difference |
| --- | --- |
| B minus A | +0.159 [−0.061, +0.348] |
| D minus C | +0.129 [+0.018, +0.239] |
| E retrieval minus E | −0.086 [−0.465, +0.151] |

Adding notes makes the content-reverse adapter farther on style; that interval excludes zero. Checkpoint 250 with notes is also farther on the mean, and that interval includes zero. The title adapter's style interval includes zero. Topic coverage falls for every retrieval arm. The drafts do use the notes: overlap is 0.32 to 0.46.

## Existing 24-title no-retrieval context

On all 24 development titles, without retrieval, checkpoint 250 and the content adapter both have full style 0.622. The title adapter is 0.641. Perspective is 0.452, 0.602, and 0.534. The content-reverse adapter does not improve the 24-title style score, and it is farther on perspective.

## Candidate decision

The blog combination of reverse-instruction fine-tuning and retrieval does not earn a place ahead of checkpoint 250. The email method remains unimplemented.
