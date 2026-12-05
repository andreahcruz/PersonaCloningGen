# Generation failure analysis

These observations are qualitative. They are not new metric scores, and they do not change checkpoint 250 or the October and production presets.

## What is actually supported

Across 1,642 admitted train blogs, 452 other train blogs, 11,552 train X posts, and 566 train LinkedIn posts:

- There is no 12-word or 20-word exact copy in any of the four drafts.
- Articles 1–3 have no 8-word exact copy.
- Article 4’s two 8-word copies are stock clauses whose source sentences continue differently.
- The distinctive anecdotes and the generic seven-point outline are absent as phrases from that train set.
- No matched span comes from a ledger row marked as a third-party or mixed author.

Long copied passages, and stitches of long copied passages, are not the explanation these searches support. A source outside the train files remains possible. That possibility is why an unidentified passage is not called fabricated.

## Discontinuities in the drafts

Article 1 changes argument after a malformed update note. Before the note, a VP of Sales can wait until roughly $5M ARR. After the note, a VP of Sales should not be hired before $1M ARR, and the draft points at “the session below” without a session. The note’s usual corpus form names a classic post. The draft’s “here” has no target. That is an internal restart plus a broken formula, not two retrieved articles joined together.

Article 2 changes register. The opening and the close use the short, hedged Dear SaaStr voice. The middle is a seven-part general memo with parallel headings. The memo does not answer the finance-workflow question in the title, and it has no identified source passage. The best description is unsupported generation in a second register, not a copied guest essay.

Article 3 does not keep a stable speaker. It is a founder who never ran procurement, then a vendor who closed and then lost a $400K deal, then a moral about buyers. The $20M and $400K sentences were not found in the train corpus. The story is internally inconsistent. Memorization of one anecdote would be expected to keep one set of roles and, if it were a long copy, to leave an 8-word or longer trail. Neither happened.

Article 4 states a second-product rule, then tells a CEO-replacement story about a marketing-automation company, then cites a title that the train search did not find. The only exact overlaps are the two 8-word formulas from a compensation post and a Dropbox post. Those formulas are not the story. Calling this source stitching would overstate an 8-word clause that is immediately abandoned.

## Which explanation fits

| Explanation | Fit |
|---|---|
| Long source memorization | Poor fit. No 12- or 20-word span, and only two 8-word clauses, both discontinued. |
| Stitching of substantial passages from different sources | Poor fit. The two identified sources do not supply the surrounding sentences. |
| Poor cleaning of the update-note formula | Partial fit for article 1’s “updated version of here” only. Ten training posts contain the intact note. That does not explain the anecdotes or the seven-point memo. |
| Unsupported generation, including register shift and self-contradiction | Best fit for the passages the user flagged. The drafts continue in a Lemkin-like voice without a recoverable source passage, and several of them change claim or speaker mid-draft. |

The uncertainty is the unread material: validation and test bodies, and any Lemkin text that was never in these train files. A later search of those bodies could still find a source. It would have to be authorized separately, because this audit did not open them.

## What is not justified

Do not fine-tune on these four drafts. Do not add an evaluator or change the 0.05 rule because of this reading. Do not turn dense retrieval or LightRAG on as a correction: this audit did not test that intervention, and the earlier crossover measured a style penalty for dense notes.

A later data pass could normalize or drop the recurring “(note: an updated version of …)” line, because article 1 shows the model emitting a broken form of it and then restarting. That is a cleaning hypothesis about one formula, not a reason to retrain checkpoint 250 now. The selected inference configuration stays.
