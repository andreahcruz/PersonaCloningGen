# Medium and style

Style distance uses the train-blog profile that excludes the consumed panel. The three plain prompts are a first VP of Customer Success, raising prices after net retention is proven, and why usage-based pricing is hard to unwind. Pass 2 and joint step 40 both hit the 256-token ceiling on all three, so those distances are distances on truncated drafts.

| Adapter | Mean of the three plain blogs | Distance versus pass 2 |
|---|---:|---:|
| Base | 2.290 | 1.363 |
| Pass 2 | 0.927 | 0 |
| Persona step 20 | 3.473 | 2.546 |
| Persona step 40 | 1.666 | 0.739 |
| Joint step 20 | 1.865 | 0.938 |
| Joint step 40 | 1.282 | 0.355 |

The style gate was a mean no more than 0.15 worse than pass 2. Joint step 40 misses it by 0.355. It is closer than the base model and closer than the persona-only control. The individual drafts are 0.908, 1.241, and 1.698, against pass 2's 1.011, 0.861, and 0.910.

The fact blogs move the other way. Joint step 20 scores 2.330 and 2.528 on 197 and 147 characters. Joint step 40 scores 2.542 and 3.035 on 95 and 72 characters. Those are not medium-faithful blogs. They are the short capability target with a blog instruction in front of it.

X length is not solved. Joint step 40 writes 449 characters on annual contracts versus monthly billing and does not stay on that subject. The X post that includes $7.7 million is 180 characters. The LinkedIn post is 499 characters and ends before its token ceiling. The social gate asked for two of the three topic posts to finish before the ceiling and for the X posts to stay under 280 characters. The topic X post does not.

Persona step 20's plain blogs stop at 58 to 71 characters. Persona step 40 is uneven: 291 characters, then two drafts of 1,183 and 911. Its fact-bearing X post is a short URL and does not contain $7.7 million. Forty steps of persona and topic data do not produce a stable medium.
