# Sequence construction audit

The DPO packer is the same in the original run and in the later replays. It encodes the chat prompt, appends the end-of-turn token to the completion, and cuts the completion so the sum is at most 896. Prompt tokens are outside the loss. No padding is added.

The end-of-turn token `<|eot_id|>` is the tokenizer's end-of-sequence token, id 128009. `<|end_of_text|>` is a different token, id 128001, and it does not appear in these sequences. The pad id is 128004. It is not equal to the end-of-turn token, and it is not inserted. The beginning-of-text token is not in the supervised span. The user turn's end-of-turn token stays in the prompt and is masked.

Appending the stop token and then cutting means a truncated completion does not supervise that token. There are no cases where a stop token was left on the end of a cut. Counts of chosen sequences that still contain the stop token: original 8 of 12, dataset A 9 of 12, dataset B 9 of 12, content-matched 8 of 12. Every rejected sequence fits and keeps the stop token.

## Lengths without the 896 cut

Chosen token counts below include the prompt and the stop token.

| Set | Minimum | Median | Maximum | Chosen sequences cut at 896 | Sequences longer than 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 477 | 802 | 5,137 | 4 | 1 |
| Dataset A | 454 | 783 | 5,355 | 3 | 1 |
| Dataset B | 411 | 825 | 5,230 | 3 | 1 |
| Content-matched chosen | 477 | 802 | 5,137 | 4 | 1 |

Original chosen full lengths are 477, 509, 517, 723, 750, 753, 850, 874, 927, 1,070, 1,324, and 5,137. The stored base rejections are all shorter than 896. The longest original rejection sequence is 842 tokens. The content-matched paraphrases are shorter still, with a maximum of 730. The smallest ceiling that keeps every original chosen article is 5,137. Dataset A needs 5,355 and dataset B needs 5,230. A 2,048 ceiling would keep 11 of 12 chosen articles in each set. A 4,096 ceiling would still cut the one long article in each set.

## The six stop tokens after a non-sentence ending

These six original articles fit inside 896, so the stop token is real supervision, not a token glued onto a cut. The stored strings have no newline characters. After whitespace is collapsed, they match the cleaned source, so the words were not dropped. The classes below use the cleaned source's last line.

| Article | Source last line | Class | Uncertainty |
| --- | --- | ---: | --- |
| blog:679 | 10 words, ends with a colon, after a finished sentence | structural ending | low |
| blog:929 | sentence stop followed by U+FEFF | preprocessing character after a sentence stop | low |
| blog:1198 | 25 words, ends in a closing quote, previous line is a sentence | quoted line without sentence punctuation | high |
| blog:1565 | 8 words, ends in a letter, previous line is a sentence | short closer | medium |
| blog:2527 | 4 words, ends in a URL | link or formatting | low |
| blog:2850 | 6 words, ends in a closing parenthesis, previous line is a sentence | short closer | medium |

None of the six is a mid-word cut relative to the cleaned source. `blog:929` is the one that a sentence-final check misses only because a format character follows the period.

## Decode mismatch

Encoding the original string is stable. Decoding that token sequence with the default cleanup and encoding it again failed for 8 of the 12 supervised spans in the phase-4 check. Decoding with cleanup disabled reproduces the original string. The failure is the decoder's space cleanup, not a different training sequence. `blog:3146` is the case where the cleaned decode also changes the token count, by two tokens. Historical runs have to encode the stored string. The decoded span must not replace it.
