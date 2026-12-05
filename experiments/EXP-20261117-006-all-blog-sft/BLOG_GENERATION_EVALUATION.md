# Blog generation evaluation

Development diagnostic only. Eight new title instructions were frozen in `config/development_prompts.jsonl` before generation. None copies a training title. The closest title still shares 31 to 56 percent of the prompt's words, so the topics are not independent of the corpus.

Each arm wrote the same eight blogs under the one-line contract `Write a blog post in the style of Jason Lemkin about: {topic}`, with temperature 0.7, top_p 0.9, repetition penalty 1.15, and a 2,008-token ceiling. The generation window is 4,096. All 24 drafts stopped on an end-of-sequence token. None used the full token ceiling.

The style distance uses the existing blog reference profile. That profile is built from corpus text. This adapter trained on historical validation and test blogs, so a lower distance is not independent evidence. Lower means closer to that profile.

| Arm | EOS | Sentence-final | Mean words | Mean tokens | Full-draft style | First 200 words style | 8-word copies | Mean first person |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Instruct baseline | 8/8 | 7/8 | 437 | 560 | 1.623 | 1.428 | 0 | 2.1 |
| Checkpoint 250 | 8/8 | 3/8 | 427 | 564 | 0.693 | 0.747 | 2 | 2.6 |
| All-blog adapter | 8/8 | 6/8 | 559 | 715 | 0.628 | 0.698 | 7 | 4.3 |

Repetition of an 8-word span inside a draft was 0 for every arm. Topic-word overlap was 0.70 for the instruct baseline, 0.41 for checkpoint 250, and 0.43 for the all-blog adapter. The baseline restates the prompt more literally.

The all-blog drafts are closer to the reference than checkpoint 250 on both the full draft and the first 200 words. The gaps are 0.065 and 0.049 on eight prompts, with no interval. They also finish a sentence more often and run longer. They copy more 8-word training spans: five in draft 02 and two in draft 03. Draft 03 also emits a dated tweet, a t.co link, and an `@jasonlk` signature inside the blog. That is memorized social formatting, not a new essay. The instruct baseline does not do this, and the checkpoint-250 draft of the same prompt did not in this sample.

Reading three pairs, the all-blog voice uses the same stock openings as checkpoint 250 ("So one thing I've learned", "So when you have"). The baseline opens with "Hey there, fellow entrepreneurs" and signs the post. The all-blog NRR draft uses the Dear SaaStr question form and then ends in generic board advice ("Good luck"). Perspective is recognizable and still mixes author habits with unsupported specifics.

Fixed-length and full-draft distances move in the same direction. The full drafts are longer, so the full-draft number is not the same measurement as the first 200 words.
