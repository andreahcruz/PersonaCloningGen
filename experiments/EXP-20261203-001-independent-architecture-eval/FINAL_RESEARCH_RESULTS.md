# Independent results so far

The reserved sample is frozen: 30 blogs, 30 X posts, and 30 LinkedIn posts. Arms A and B are complete. Pass 2 dense arm D is complete on the requests that had a frozen note. Step 735 X arm C is complete. LinkedIn, blogs, and the remaining architecture arms are still generating. No adapter was installed. No weights were trained.

Topic codes below are one agent-assisted reading. They are not independent human ratings. Coherence and perspective were not given numeric rates.

## X, no supplemental context

| Generator | Finished | Inside 280 characters | Direct topic | Joint |
| --- | ---: | ---: | ---: | ---: |
| Base | 0/30 | 0/30 | 28/30 | 0/30 |
| Pass 2 | 13/30 | 16/30 | 19/30 | 7/30 |
| Step 735 | 26/30 | 30/30 | 25/30 | 23/30 |

The base model wrote essays of roughly 1,000 to 2,000 characters, so every X draft failed the character cap. Step 735 wrote short posts. Twenty-three of thirty were finished, inside 280 characters, and directly about the named topic. Against pass 2, the joint discordant pairs were 17 for step 735 and 1 for pass 2.

Two base drafts and the label "startup competition" were coded partial because the base model treated it as a pitch contest. Pass 2 and step 735 more often wrote about market competition.

## Blogs and LinkedIn, base versus pass 2

Blog completion was 17/30 for the base model and 21/30 for pass 2. The paired exact test is p = 0.45. That does not establish a completion gain. The style distance does separate them: all-draft mean 2.016 for the base model and 0.638 for pass 2. Lower is closer to the train-blog profile. Three pass 2 blogs hit the token ceiling.

LinkedIn completion was 3/30 for the base model and 13/30 for pass 2 (paired p = 0.013). The base drafts were inside 3,000 characters and usually failed because they did not end as punctuated prose. Pass 2 exceeded 3,000 characters on 7 of 30.

## Dense note on pass 2

On the shared subset, adding the frozen dense note did not raise blog completion (7/10 with the note, 5/10 without, paired p = 0.69). On X it coincided with worse completion (0/9 with the note, 5/9 without, paired p = 0.0625). One X request and one LinkedIn request had no eligible dense note. Those cells are missing, not failures. This is a ten-request description, not a claim that retrieval never helps the base model or step 735. Those arms are still running.

## What this does not change

DEC-046 stays. Pass 2 remains the blog and provisional long-form adapter. Step 735 remains the X and LinkedIn adapter. The independent X result agrees with that social choice. It does not by itself re-decide the blog route, because the blog completion difference was small and step 735 blogs are not scored yet.
