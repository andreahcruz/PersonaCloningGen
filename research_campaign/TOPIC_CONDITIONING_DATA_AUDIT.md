# Topic-conditioning data

DEC-038 said not to take a topic from the target. This training file is an explicit exception, and only for fitting. The topic is one label from a seven-item vocabulary. It is assigned when that label's keywords are the unique winner in the authentic post. Ties and posts with no keyword are left on the historical placeholder only. Evaluation prompts are written by hand and are not spans of these targets.

| Label | Rows |
|---|---:|
| founder-led sales | 134 |
| hiring a VP | 89 |
| AI in B2B software | 75 |
| fundraising | 25 |
| pricing | 22 |
| customer retention | 10 |
| first customers | 1 |

Of 1,000 train-split social posts, 474 matched nothing, 170 tied, and 356 received a label. Thirteen of those 356 targets contain the label string itself. The other 343 do not, so the instruction is not a copied sentence from the post. The method is `closed_vocabulary_unique_keyword`, not an independent title. X and LinkedIn in the execution file do not have a separate title field. No blog title was copied onto a social target.

These labels are not used as the fresh evaluation requests. The evaluation requests name the same subjects in new sentences so a memorized target sentence is not the thing being scored.
