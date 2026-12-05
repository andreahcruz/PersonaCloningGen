# Auxiliary-only blogs from checkpoint 250

Checkpoint 250’s training file is `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`. Of its 4,000 training rows, 30 blog documents appear as an opening, a continuation, or both, and never as a complete article. That is the same 9 + 12 + 9 split already counted in `EXP-20261114-005`. This audit reread those rows against `data/cleaned/jasonlemkin_blog.jsonl`. It did not rebuild any article from the fragments.

Every passage below is a character span of the cleaned article. Every span equals the training `output`. Every cleaned body hash equals the admitted document. Design A’s train file, `experiments/EXP-20261115-001-complete-document-sft/config/execution_dataset.jsonl`, includes all 30 as one `complete_article` each and as no opening or continuation.

Words are whitespace-separated, the same count as the length audit. Tokens are Llama 3.1 body tokens, `add_special_tokens=False`, tokenizer pin `6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b`.

“Unseen words” are words in the cleaned article that checkpoint 250 did not use as a target. For an opening-only row, that is the rest of the article. For a continuation-only row, that is the opening the sampler did not select. For a row that has both tasks, the two spans meet, and the unseen words are only the text after the last detected sentence boundary.

All 30 are `ordinary_source_record` under the user-attested blog rule `user_attested_blog_without_conflicting_marker`. That rule does not certify a byline. Four titles are session recaps of other people: `blog:277`, `blog:756`, `blog:1185`, and `blog:1675`.

## The 30 documents

| Source | Family | Title | Words | Tokens | Tasks in checkpoint 250 | Passage used | Unseen words | Design A complete | Concern |
|---|---|---|---:|---:|---|---|---:|---|---|
| `blog:262` | `24620db2ea3c7f6b9cae98aafc2b8822259707ad30a35a90de61d7564af80a98` | Dear SaaStr: Should Both Founders Come to VC Pitches? | 121 | 153 | opening | 0–295, 52 words, 73 tokens | 69 | yes | The answer is the unseen remainder |
| `blog:269` | `a80e5776630a727e3a61b960855b40dc266b8b1f807e25062036c4497e492de3` | Your B2B New Year’s Resolutions for 2026 | 1,786 | 2,381 | continuation | 1260–10582, 1,579 words, 2,073 tokens | 207 | yes | Target starts mid-argument |
| `blog:277` | `e6a1c10e5e4957b6c77408a2f07864f85971823e0c255e2c2141bc4ac3e54e1f` | How We Use 20+ AI Agents for Marketing & Go-to-Market with SaaStr’s CEO and Chief AI Officer | 2,449 | 3,191 | continuation | 1312–14152, 2,227 words, 2,899 tokens | 222 | yes | Session recap; other speakers in the title |
| `blog:620` | `92e56dff45001b88c15356072a3c3b895731c75e1c6528dcc29ffdc9acf6512d` | Half of Sales & Marketing Hires Will Leave Within 2½ Years. The Data Behind It. | 582 | 863 | opening | 0–984, 155 words, 244 tokens | 427 | yes | Most of the data section was not a target |
| `blog:748` | `6f2935b8b739224f9bd481bbe39e58da2a1847d36cd9ded58aa65a4f979d8134` | A Great VP of Sales Isn’t Great at Everything | 850 | 1,112 | continuation | 1295–4572, 628 words, 798 tokens | 222 | yes | Opening was not selected |
| `blog:756` | `63e20b82970cafaa4a490dd1fce2b0f4c61c53dad0871b2d51a704dcc3468954` | SaaStr Live: How Wiz’s CMO Built a $32B Marketing Machine (Without Any Marketing Experience) | 1,320 | 1,744 | opening and continuation | 0–1189, 199 words, 260 tokens; 1190–8302, 1,121 words, 1,484 tokens | 0 | yes | Recap of Raaz Herzberg, plus a SaaStr Live close |
| `blog:878` | `d273353d18526b14a60239dcfba6ab9038080ae9709ebab7847b06e3614de3ba` | In The Age of AI, Onboarding and Time-to-Value Should Be The #1 Goal for Customer Success | 719 | 939 | opening and continuation | 0–1174, 208 words, 265 tokens; 1175–4288, 511 words, 674 tokens | 0 | yes | None beyond the ordinary-source rule |
| `blog:944` | `94247ef23d7d4b127681323a281c2a90d83ca87843657a8988843211cdaaa9e7` | 10 Ways AI Will Change Sales Forever. It’s Already Happening, In Fact. | 2,398 | 3,112 | opening | 0–1139, 191 words, 279 tokens | 2,207 | yes | Checkpoint 250 saw the setup, not the list |
| `blog:1029` | `7e0202f3246b295995c0732c1f821d37d25a870b59dac9767425ed6d56a2d7ee` | There Are Now 3,000+ Billionaires. 100+ Are in B2B. | 597 | 1,228 | opening and continuation | 0–402, 78 words, 112 tokens; 403–3841, 519 words, 1,116 tokens | 0 | yes | None beyond the ordinary-source rule |
| `blog:1106` | `0790c4953e4911c5e75ea74abaa659d81e231692d7f35e4ca5d7ca548287834e` | Why I’m Scared to Buy New SaaS Apps Now | 915 | 1,296 | continuation | 1420–4848, 647 words, 917 tokens | 268 | yes | Opening was not selected |
| `blog:1156` | `1db9d0c654d4bc149d600067ceafae3e7942f9c5c134827400c3174b051adc61` | Carta: 62% of Start-Ups Fail. And 1.3% Become Unicorns. | 384 | 536 | opening and continuation | 0–1216, 228 words, 329 tokens; 1217–1986, 156 words, 207 tokens | 0 | yes | None beyond the ordinary-source rule |
| `blog:1185` | `f076b31030f6735760718d1368dc1da72eee2e574fa65bec89afb24dff7044db` | 5 Key Things You Need to Know About AI Data Privacy in 2025 (and Why It Matters) with Skyflow’s CPO | 703 | 925 | continuation | 1315–4430, 486 words, 646 tokens | 217 | yes | Session recap; another executive in the title |
| `blog:1236` | `cecc7e746742d395a678f0e2f5a9cb6900f51af01501d1fdf0aa762d048c728a` | Dear SaaStr: What’s The Top Early Sign a New Manager Won’t Work Out? | 279 | 352 | opening and continuation | 0–1035, 205 words, 252 tokens; 1036–1260, 45 words, 57 tokens | 29 | yes | The sharpest closing line is after the continuation cut |
| `blog:1284` | `ca7b92d84ad96f395e650f8c1fe1cf02ed781df5c00fc5ca6c9ae162b9e992f7` | Yes, You Need to Focus. But in 2025, Step Up or Step Aside. | 305 | 410 | opening | 0–1125, 208 words, 281 tokens | 97 | yes | Remainder was not a target |
| `blog:1346` | `39036be2108312ff53380e70ae16b06ab0ebf368b0bd8784588f08ce7894b96a` | 5 Interesting Learnings from ServiceTitan at $700,000,000 in ARR | 534 | 841 | continuation | 1268–3040, 301 words, 476 tokens | 233 | yes | Opening was not selected |
| `blog:1448` | `07ddc01f3ef9242e328b882486e3b21f42674c1145ae2ec3f829afe4d231d3e9` | 5 Interesting Learnings From HubSpot at $2.5 Billion in ARR | 537 | 793 | continuation | 1170–3072, 331 words, 487 tokens | 206 | yes | Opening was not selected |
| `blog:1675` | `251e73e39d9ec0a0fd4430e3ffae9dad9cada9a5e7ec6da278969be182782d69` | The Top Learnings From 15 CEOs of YCombinator’s Top Companies | 793 | 1,174 | opening | 0–1082, 188 words, 305 tokens | 605 | yes | Roundup of other CEOs |
| `blog:1706` | `13848a0f65c75979048a9bd3414b8698ce49d12dc5aca1a1ef9b6e2db01c196d` | Discounts, Expiring Deals, and Urgency: Understanding Human Behavior in Sales | 680 | 825 | continuation | 1108–3690, 473 words, 579 tokens | 207 | yes | Opening was not selected |
| `blog:2173` | `15b5e2d533a48b7b7a9483220aa7e5aa0167d0d66f05fb30502e2550502ff2df` | Thinking of Being a VP at a Venture-Backed Startup? Think Twice | 493 | 688 | opening and continuation | 0–1090, 189 words, 261 tokens; 1091–2621, 287 words, 401 tokens | 17 | yes | Trailing video note sits past the last sentence cut |
| `blog:2210` | `b637ddf45ccc946640d13d851ac3cb4e57fa50db8a98acc36e04e2e63fb84cab` | Sales Reps Really Do Have to Close 4x-5x What They Take Home, and More: Iconiq’s Sales Compensation Guide | 671 | 1,001 | opening | 0–1258, 230 words, 334 tokens | 441 | yes | Compensation detail was not a target |
| `blog:2282` | `e96ea1802d0e8237912d9ca386f9f6c98e6afd567f3224469f0fb6f167a80091` | Clawbacks and Tracking-to-Cash: Two Sales Management Tools to Be Thoughtful With | 848 | 1,124 | opening and continuation | 0–1141, 217 words, 290 tokens; 1142–4467, 610 words, 803 tokens | 21 | yes | Related-post note sits past the last sentence cut |
| `blog:2453` | `5ce88e1cdef0f6603cc3f77abb91c9605735b7266aa593b113e37304e5d543ab` | My Favorite Apps of 2022 (As an SMB): Gusto and Bill | 383 | 527 | continuation | 1246–1967, 142 words, 183 tokens | 241 | yes | Opening was not selected |
| `blog:2671` | `2869280998bd007388df62addc1fb3e0ba8598ceee2ceb02ea352a471776fabf` | If Your VP Sales Isn’t Going to Work Out — You’ll Know in 30 Days | 1,230 | 1,711 | continuation | 1028–6305, 1,023 words, 1,401 tokens | 193 prefix, plus a 14-word note | yes | Classic-post note sits past the continuation |
| `blog:2794` | `c5e8a62e016828f869a896e200d41891ea708479062c7a0957a458a26e9cc51c` | The Beauty and ROI in The Zero Voluntary Attrition Sales Team | 1,534 | 2,080 | opening | 0–1201, 216 words, 304 tokens | 1,318 | yes | Checkpoint 250 saw the opening only |
| `blog:2867` | `f8735447a90bf0511241bf582a9fff6e0d9fadabd0dc7bb3be3f88ffbe171b71` | How To Keep Your Customers For a Decade. Or Longer. | 1,281 | 1,839 | opening and continuation | 0–1147, 220 words, 291 tokens; 1148–6907, 1,044 words, 1,520 tokens | 17 | yes | Classic-post note sits past the last sentence cut |
| `blog:2915` | `d0e8fc6aa3c1867f7dfa618dd067993ca4a1f245a700e9a133626bdb67578859` | Dear SaaStr: VCs or Founders: Who Makes More? | 496 | 685 | continuation | 1196–2589, 267 words, 373 tokens | 221 prefix, plus 8 words | yes | “It’s complicated.” is outside the continuation |
| `blog:2920` | `71340311c1deb248977b63a6a3724cc6c0167cfa526afd1e4495b013e9c6ffdc` | CB Insights: There Are ~15 SaaS/Cloud Private Decacorns, And 337 Unicorns | 262 | 395 | opening | 0–1044, 192 words, 293 tokens | 70 | yes | Remainder was not a target |
| `blog:3036` | `8507a6090380ef0b39b4d9c7724034f9edb15b9ac0999e10cd006152ee8ef325` | 5 Interesting Learnings from Five9 at $550,000,000 in ARR | 602 | 914 | continuation | 1157–3390, 399 words, 590 tokens | 190 prefix, plus 13 words | yes | Closing “boom” line sits past the continuation |
| `blog:3100` | `d568102df954f32373e691c6d39b5b12fbc8ac86ccc75e32925513160c6547d8` | The Top 5 Things Everyone Should Know Before Starting a SaaS Company | 433 | 612 | opening and continuation | 0–1218, 227 words, 311 tokens; 1219–2198, 188 words, 270 tokens | 18 | yes | Classic-post note sits past the last sentence cut |
| `blog:3180` | `4b52cd91d0cbc2d7af31f7c55256db290025cf458f9efaf05d094f0f0321f173` | 5 Things That Change Once You Are a Founder-CEO | 316 | 403 | opening | 0–1244, 225 words, 291 tokens | 91 | yes | Remainder was not a target |

## Five examples

### 1. `blog:262` — the opening is the question, and the article already contains the answer

Checkpoint 250’s opening target, 52 words:

> Dear SaaStr: Should both founders be at investor pitches, or just one is one? Both own 50% BTW.
> The CEO should always be at every VC pitch.
> The other founder? It is nice to have them there, especially if she or he can answer certain questions (e.g., product, technology) with special authority.

The cleaned article continues, and this text was not an opening target:

> 1+1 definitely is more than 2 with a VC pitch if the +1 is part of the core value proposition — especially after the initial pitch. I always brought my co-founder. And I made sure we practiced, and she always spoke to the slides and points she was strongest at … and I took the rest.

Design A’s complete-article row is the full 121-word cleaned post, including that answer. Nothing was reconstructed.

### 2. `blog:944` — an opening-only row can be a small slice of a long article

The cleaned article is 2,398 words and 3,112 body tokens. Checkpoint 250 used the first 191 words, through the start of “Top 5 Takeaways.” The other 2,207 words, including the later sales-timeline section, are in `data/cleaned/jasonlemkin_blog.jsonl` at line 944. Design A trains that whole line once.

### 3. `blog:269` — a continuation-only row starts in the middle of an article that exists in full

The continuation target begins:

> That’s not incremental pricing. That’s 10x-100x expansion in TAM.

That sentence is not the start of “Your B2B New Year’s Resolutions for 2026.” The first 207 words of the cleaned article were a legal opening in the task pool and were not selected into checkpoint 250. The continuation then runs to the article’s close, “Go make 2026 count.” Design A trains the complete 1,786-word article.

### 4. `blog:1156` — both auxiliary tasks can cover the article without replacing it

Opening, first sentence of the cleaned Carta post:

> So Carta has some interesting new data from all of its start-ups from The Class of 2018 here.

Continuation, which starts at the next non-space character and runs through the last detected sentence:

> Now the 1.3% becoming unicorns actually sounds a smige high to me.

The two spans are 0–1216 and 1217–1986. Together they are the 384-word article. Checkpoint 250 also taught an end-of-turn after the opening alone. Design A teaches the same article once, as one complete post.

### 5. `blog:2915` — the continuation cut can drop the author’s last line

The continuation ends on the comparison of founder and VC outcomes. The cleaned article still has this after the span:

> It’s complicated.
> (note: an updated SaaStr Classic answer)

Those 8 words are in the source. They are in Design A’s complete document. They were not in checkpoint 250’s continuation target, because the cut stops at the last detected sentence boundary.

`blog:756` is the voice concern to keep separate from that cut. Its complete source exists, and both spans were trained, but the article is a recap of Wiz CMO Raaz Herzberg and closes with an invitation to SaaStr Live. Admission kept it as an ordinary blog. It is a weaker example of Lemkin’s own essay voice than `blog:262` or `blog:1156`.
