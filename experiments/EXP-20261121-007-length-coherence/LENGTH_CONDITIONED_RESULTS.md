# Length-conditioned results

Checkpoint 250 writes longer articles under the same 2,008 cap. On the 48-draft panel, base length runs from 242 to 751 tokens, median 552, and all 24 stop on EOS. Checkpoint 250 runs from 230 to 2,008, median 954. Twenty-two stop on EOS. Two hit the cap: panel 6 seed 260 and panel 9 seed 261, both checkpoint 250. Nineteen base drafts and 21 checkpoint drafts exceed 500 tokens, so a 500-token cut is not “the whole base article versus the start of checkpoint 250.” The base drafts are still shorter inside that range.

The four saved production drafts are more uneven: base 500–572 tokens, checkpoint 250 at 627, 947, 1,208, and 1,471. Those base drafts end before the checkpoint drafts’ later stories.

## What length does and does not explain

Length explains the second wave of problems. On the saved procurement draft, the conflicting $400K story starts at word 450, after an on-topic opening. On the saved second-product draft, the CEO-replacement story starts at word 235. On panel seed 260, the VP-of-Marketing anecdote, the Zoom/Slack detour, the life-advice list, and the extra podcast guest appear after word 400, in drafts of 900–2,008 tokens. The short checkpoint replies, panels 8 and 9 at 230 and 248 tokens, do not grow that second story.

Length does not explain the opening. The RevOps contradiction starts at word 291. The pricing register change starts at word 136. Panel 7 changes CEO to co-founder in the first lines. Panel 12’s tweet is in the opening. Panel 3’s substituted growth rates are in the opening. The base model’s false identities, Palantir, “Jason M. Lemkin,” Zoom-acquired-by-Facebook, are also in its openings, and those drafts are the shorter ones.

Matched prefixes still show the style shift. On the first 200 words, checkpoint 250 minus base style distance is −0.901, interval −1.130 to −0.677, 21 pairs. The full-draft style gap is −1.211, interval −1.384 to −1.042, 24 pairs. The author-like surface is already in the opening. It is not an artifact of scoring a 1,500-token draft against a 500-token draft.

## Answers

1. Yes. In the opening, checkpoint 250 uses the short reply voice. The base model uses headings, “hey it’s Jason,” and comment prompts. The first-200-word style distance agrees.
2. No single earlier drift. Some checkpoint arguments bend in the first 200–400 words. Others stay on the title until a later anecdote. Several base arguments are already generic or factually wrong in the first paragraph.
3. No. Incoherence is not primarily a post-500-token event. Extra unrelated stories do accumulate after the opening in the longer checkpoint drafts.
4. Yes, some of the apparent gap is length. The longer draft has more room for a second episode. The style difference remains after the length is matched.
5. Yes. Both models write unsupported first person in the opening and, for checkpoint 250, again later.
6. There is not clean evidence that fine-tuning reduces argument coherence apart from length. The opening is already different, and both models are unreliable there. The lexical local-coherence function is slightly higher for checkpoint 250, which is the wrong direction for a “fine-tuning broke coherence” claim. Argument breaks were read, not reduced to that function.
7. A shorter cap is a plausible demo control for the second-story problem. It would not repair an opening that already changes the question, invents a statistic, or inserts a tweet. The October cap of 768 is already the research default. Moving the production cap of 2,008 down is not justified as a new scientific setting from this panel.
8. Nobody rated these drafts for coherence. Seed 261 was scored and not read line by line. Twelve titles and two seeds are a diagnostic panel, not a causal experiment. One frozen title is a weekly roundup, which invites a list from either model.
