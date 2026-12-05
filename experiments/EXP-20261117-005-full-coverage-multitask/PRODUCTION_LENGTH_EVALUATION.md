# Development-length check

Four development questions, the same one-line prompts and seeds as EXP-20261117-001. Ceilings were blog 2,008, LinkedIn 551, X 91, and X 160. Retrieval was off. This is not an October rescore. Positive style difference means farther from the author than the saved checkpoint-250 draft.

| Cell | New EOS | Checkpoint 250 EOS | New sentence-final | Style minus checkpoint 250 | New tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blog 2,008 | 4/4 | 4/4 | 2/4 | −0.114 | 634 |
| LinkedIn 551 | 4/4 | 3/4 | 4/4 | +0.454 | 125 |
| X 91 | 4/4 | 1/4 | 2/4 | +0.207 | 29 |
| X 160 | 4/4 | 2/4 | 3/4 | +0.338 | 41 |

The new blogs finish inside the ceiling and sit closer on this four-draft slice. Half of those endings still fail the sentence-final gate. LinkedIn now stops early, at about 125 tokens instead of checkpoint 250's longer posts, and the style distance jumps. X stops on its own because the posts are short, about 29 tokens at the 91 ceiling and 41 at the 160 ceiling. Topic-word overlap on the 91-token posts is about 0.04. Repeated 8-grams are absent. Trim did not apply, because every new draft stopped on EOS.

The longer budget does not repair the October style regression.
