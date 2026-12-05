# Verification fixes

The labels in EXP-20261117-002 are unchanged. This checker lives only in this experiment.

## Names

A name is two consecutive capitalized words on a line that also contains a lowercase word. The match does not cross a newline, so “Databricks” at the end of one line is not joined to “Through” at the start of the next. Sentence-initial words such as The, However, and Additionally are removed before a pair is kept. A line with no lowercase word, such as “Territory Matters More Than Tech Stack,” is not scanned. That avoids the old false positive where a title became a person.

A pair fails hard when both words of such a name are absent from the rewrite. If one word remains, the result is a warning. Acronyms of three or more letters and @handles are recorded. A missing acronym is a warning, because the rewrite may spell it out. A missing handle is a hard failure.

False negatives that remain: a one-word name such as “Chris” is not a name under this rule. A person mentioned only inside a title-case heading is not checked. `blog-022` is the example. The rewrite drops “which Chris argues” and the new checker calls the pair content-ok.

## Numbers

`$200k` and `$200,000` both become 200,000 dollars. `$1m` and `$20m` keep their scale. `30` and “thirty” both become 30. A percent, a year, a multiplier such as `100x`, and a comma-grouped count are compared as their own kinds.

`$250` and `$250,000` stay different. An added `$4` does not get a pass because the source contains `$4m`. Dropped `$400m` and `20%` are hard failures. Small bare integers, including list numbers and “one,” are warnings. They are not treated as the same kind of claim as a percent or a dollar amount.

## What stays hard

A shared run of 18 words or more, a word-ratio outside 0.67–1.50, a negation-count gap above 2, and a rewrite that ends mid-sentence when the source did not end on an ellipsis or a URL.

A shared run of 11–17 words, a ratio outside 0.80–1.25, and an added “However,” “Additionally,” or sentence-initial “It is” are warnings. A warning keeps the pair out of `CONTENT_OK`. It is not, by itself, a claim that the meaning changed.
