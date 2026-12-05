# Qualitative failure cases

Examples are from the screening generations. They illustrate failure types. They are not a rate.

## Retrieval copied as if it were the assignment

Blog-only step 215, dense, `screen_05`, prompt “Dear SaaStr: How Do I Pay My Sales Reps on Monthly Deals?”. The draft opens “Dear SaaStr: What is a good model for SaaS product sales commission?” and then restates commission ratios from the retrieved notes. That prompt scored 219 shared 12-grams with the evidence. Checkpoint 250 and seed 43 on the same condition average 0.58 shared 12-grams. The step-215 retrieval style mean is partly this copying. It is not an author-voice improvement.

## Unsupported quantities without a citation

Checkpoint 250, retrieval off, `screen_07`, “How Many Sales Reps You Really Need for Next Year.” The draft states “1 rep for $2M ARR” and “another $500k in new bookings” and attributes the rule to “our recent SaaStr Fund portfolio companies.” Those strings are absent from the title and from the frozen evidence, because retrieval was off. The same pattern, with smaller counts, remains after retrieval is turned on. The diagnostic calls them unsupported, not proven false.

## Name-span false positives

The same draft’s “unsupported names” are mostly title-case headings: “The Rule Of Thumb,” “Sales Engineering,” “Break Down.” The detector was frozen as high recall. Heading case inflates the count. A real named-role error in the earlier saved-draft audit is different: checkpoint 250 called Harry Stebbings “CPO at Bessemer Venture Partners” on a validation prompt about acquisitions. That class still matters. The heading false positives mean the name-span mean is not a clean hallucination rate.

## Base model stays generic

Base, retrieval off, writes shorter drafts (mean 419 words) with fewer money strings and worse October style (1.79 versus 0.68). Retrieval pulls its style closer (1.46) and still leaves it behind the adapters. It does not pick up the Dear SaaStr cadence.

## Confirmation copy is a minority event

On the 24 confirmation topics, shared 12-grams with the dense notes are nonzero for 4 checkpoint-250 drafts, 4 seed-43 drafts, and 5 blog-215 drafts. The maxima are 214, 93, and 214. The median is zero in each arm. The screening sales-commission paste was an instance of this tail, not the typical dense draft. The style damage on confirmation still shows up in the median (+0.11 for checkpoint 250), so it is not only those pasted drafts.

Style-excerpt drafts shared no 12-gram with the two frozen excerpts. They also did not become closer to the author profile.


## Natural completion

Most screening drafts stop on EOS before 2,008 tokens. Sentence-final punctuation is 0.67 for checkpoint 250 off, 0.42 for seed 43 off, and 0.50 for step 215 off. Early EOS is not scored as incompleteness. Seed 43’s lower sentence-final rate is a format difference, not by itself a style win or loss.
