# Generation source overlap

The four production blogs in `experiments/EXP-20261121-003-end-to-end-readiness/GENERATED_BLOG_EXAMPLES.md` were compared with the train-only corpus. No new text was generated. Validation and test bodies were not read. The frozen blog test was not used.

Search set:

| Slice | Rows searched | Text field |
|---|---:|---|
| Admitted train blogs | 1,642 | `data/cleaned/jasonlemkin_blog.jsonl` `content` |
| Other train blogs (`excluded_or_review`, `authorship_review`) | 452 | same file, train ledger lines only |
| Train X posts | 11,552 | `data/jasonlk_originals.jsonl` `text` |
| Train LinkedIn posts | 566 | `data/jasonlemkinlinkedin.jsonl` `content` |

Exact overlap uses the existing alphabetic tokenizer from `experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py`: runs of `[A-Za-z']+`, lowercased. A span is reported only when that many tokens are contiguous in both the draft and one source. Digits are not tokens, so dollar amounts were also searched as literal phrases.

## Exact spans

No draft has a contiguous 12-word or 20-word exact match in any searched train source.

Articles 1, 2, and 3 have no 8-word exact match in admitted blogs, other train blogs, train X, or train LinkedIn.

Article 4 has two 8-word matches in admitted blogs. Both stop at 8 words. The next source words are different from the next draft words.

| Draft | Words | Document | Family `group_id` | Authorship | Passage |
|---|---:|---|---|---|---|
| 4, `second-product`, seed 253 | 8 | `blog:2740`, “A Basic Structure for a VP, Sales Comp Plan: 50/50/25+ (Updated)” | `4f5fe972f7dda6863d91d8017d22910d43a4d88c38047a6f673c9e3571a48d93` | `ordinary_source_record` | here s what i ve learned over time |
| 4, `second-product`, seed 253 | 8 | `blog:3293`, “5 Interesting Learnings from Dropbox at $2B in ARR” | `391a83f5b3f2ec11090a8a9d39ef34125ac54d4e4d77a3b55299902884075e4b` | `ordinary_source_record` | there are only so many times you can |

Source context, not copied further:

- `blog:2740` continues “after doing this dozens of times: A Relatively High OTE is No Big Deal.” The draft continues with renewal revenue for a first product.
- `blog:3293` continues “increase core prices. Dropbox has driven pricing at the low end from $5/user to $12/user.” The draft continues with M&A and giving up.

Those are shared stock clauses. They are not copied anecdotes, and they do not join into one passage.

## Phrase probes

These distinctive strings from the four drafts have zero hits in all four train slices: “you are ready for an ae manager,” “put off the vp of sales until,” “the short answer is no, you should,” “want more on scaling your sales team,” “usage-based pricing can indeed work,” “predictable revenue vs. variable,” “twilio charges by text message,” “i recently met with a great startup founder,” “we closed a $400k deal,” “we don't do business differently in saas,” “almost no vc wants to fund two products,” “early leader in marketing automation,” “current ceo stepped aside,” and “when to give up on your first startup.”

“an updated version of” occurs in 10 admitted train blogs and in no other searched slice. The usual source wording is “(note: an updated version of a classic saastr post)” or “(note: an updated version of a saastr classic post).” The draft writes “(note: an updated version of here ).” That is a broken formula, not a copy of one of those notes.

“saastr classic” occurs in 178 admitted blogs. It is a repeated label, not a pointer to one article.

## What this does not show

A missing span is not proof that a claim was invented. The source could sit outside the train files, including in validation or test documents that this audit did not open. A high overlap of ordinary SaaS words with a long transcript, such as `blog:2628`, is topical vocabulary. The longest exact token run in those comparisons was four words (“a vp of sales,” “explain what i mean”). That is not memorization of a passage.
