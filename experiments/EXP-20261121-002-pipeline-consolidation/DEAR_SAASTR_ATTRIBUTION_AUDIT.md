# Dear SaaStr attribution audit

The 262 question-titled articles are the train rows in `experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl` whose title starts with "Dear SaaStr" and contains a question mark. That file has 265 Dear SaaStr rows. Three of those titles do not contain a question mark, which leaves 262.

Checkpoint 250's 4,000 executed visits include 89 of the 262. The other 173 were not in that executed set. This is document identity against `source_document_id`. It is not a claim about near-duplicate wording.

The historical authorship filter stored on the document ledger passes all 262. Zero fail it. Those rows were admitted as ordinary source records under the user-attested blog rule. The filter does not certify that every sentence is Jason Lemkin's own answer.

A second automatic scan of the full article text, looking for guest-post or interview phrasing, two speaker labels, or a named person plus "said," "says," "told me," "explained," or "shared," hits 3 articles. 259 do not match those patterns. The scan is narrow. The perspective inspection in `EXP-20261121-001` already found guest quotations inside passages that this kind of filter kept. Surviving the automatic filters is not a human attribution decision.

No row was marked human-approved. No adapter was trained.
