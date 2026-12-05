# Identifier effect

The matched instruction does not change the identifier adapter’s full style. Against its own title prompt, the difference is +0.030 and the interval includes zero. Topic coverage falls, and that interval is below zero. The same instruction also leaves checkpoint 250’s full style unchanged: +0.009, interval including zero. The bracketed name is not a generic style improvement.

Under that same instruction, the identifier-trained adapter and the no-prefix adapter have the same full style. The difference is −0.005 and the interval includes zero. The identifier adapter is closer on the first 200 words, −0.188, with the interval below zero, and it covers more of the title, +0.105, with the interval above zero. Those two differences are specific to the adapter that saw the identifier in training. They do not remove the full-draft gap. Both adapters remain about +1.28 in full style from checkpoint 250 under this prompt, and both intervals are above zero.

The raw continuation is a different task. All 24 outputs received the label `begins_article`. None restarted with `Blog post written by`. Eighteen stopped on an end-of-sequence token and six hit the length cap. Relative to the same adapter’s chat title prompt, continuation style is −0.553 and perspective is −0.247, both intervals below zero, while topic coverage is −0.088, interval below zero. Relative to checkpoint 250 on the identifier instruction, continuation style is still +0.700, interval above zero.

## Frozen qualitative rows

`development:00`, the VP hiring test. The title prompt repeats the title as a heading. The identifier instruction replaces it with a different hiring headline. The continuation starts an article and substitutes a 12-to-18-month vision test for the title’s test. Checkpoint 250 stays on hiring a VP and finishes at 1,200 words.

`development:08`, Ben Chestnut and Mailchimp. The two chat arms keep a Mailchimp heading. The continuation opens as a conversation recap and uses the title’s “irrelevant” line. Checkpoint 250 stays with Chestnut and reaches the length cap.

`development:16`, the lost generation of SaaS. The identifier instruction keeps that claim and dates it to about 2015–2020. The continuation dates it to about 2008–2015. The no-prefix draft calls the speaker CEO of SaaStr Fund. Checkpoint 250 answers a different question, about how many former startup workers are unemployed.

These three rows illustrate prompt following. They are not an extra score.

## Qualification of EXP-20261122-008

The earlier negative result used a title prompt that did not contain `[[Jason Lemkin]]`. Putting that identifier into an instruction does not move full style. The negative instruction-generation result stands. The result now also has this boundary: a raw continuation from the training prefix is closer than the chat prompts and is still farther from checkpoint 250. That continuation was not the paper’s evaluation prompt, and it is not a reason to replace checkpoint 250.
