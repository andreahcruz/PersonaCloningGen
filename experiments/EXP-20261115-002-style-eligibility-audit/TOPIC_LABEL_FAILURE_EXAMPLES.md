# Topic-label failures, with the original posts

Sources, unchanged:

- `experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_PILOT_RERUN.jsonl`, SHA-256 `904fc0aa271a7fc0e8eef2840cbfa4ca7ca72db089cc6aa7d446a058889dd17b`
- `experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_VALIDATION.jsonl`, SHA-256 `7e9414a7be0a511f3cda0ed8a6883fd9ba56772d71f40ede164be740e07aee25`
- The prior read is `SOCIAL_LABEL_QUALITY_AUDIT.md`

Bodies were reread from `data/cleaned/jasonlk_originals.jsonl` and `data/cleaned/jasonlemkinlinkedin.jsonl` at the recorded source line. Word counts match the label files. The labeler was not rerun.

Every post in this note was already inside the admitted training pool. Each one passed the 12-word X floor or the 50-word LinkedIn floor. The 4,317 shorter X posts and 1,197 shorter LinkedIn posts were excluded before labeling and do not appear here.

The label record has no separate explanation field. The recorded explanation is `risks`, `ambiguity`, `abstain_rule`, and `angle_suppressed`. On these examples `ambiguity` is empty. Acceptance below is the audit decision, not the model’s `reliable` flag. The model set `reliable: true` on several posts this note rejects.

## A. The labeler abstained on a meaningful post

These are the five X posts the v2 rerun still dropped, plus the one clear miss in the fresh sample. None was forced by `abstain_rule`. The model abstained on its own and described them as lacking context.

### `x-010` / `x:12422` — rerun

16 words, 23 tokens. Admitted train. `confirmed` authorship is in the label row.

> 1 toxic employee breeds 2
>
> Which breed 4
>
> Which breed 16
>
> And then it's like everyone

Topic: none. Angle: none. Decision: abstain. Risks: “lack of context,” “unclear meaning.”

The subject is a toxic employee compounding through a team. Abstaining was wrong. The post is usable for style, and a topic can be named without copying the doubling.

### `x-050` / `x:15487` — rerun

18 words, 23 tokens.

> If you are waiting more than 72 hours for an "email back",
>
> It probably ain't coming
>
> Follow up

Topic: none. Angle: none. Decision: abstain. Risks: “lack of context,” “fragmented post.”

The instruction is the follow-up rule. Abstaining was wrong.

### `x-075` / `x:11143` — rerun

19 words, 30 tokens.

> Mailchimp has ~ 1,000 employees and ~ $1,000,000,000 in ARR ...
>
> So yeah well then it can be done

Topic: none. Angle: none. Decision: abstain. Risks: “lacks context,” “too brief.”

The claim is that a large ARR can sit on about a thousand people. Abstaining was wrong. A topic should not paste both figures into the instruction.

### `x-080` / `x:2709` — rerun

18 words, 23 tokens.

> Generally, I am either overloaded
>
> Or bored
>
> Almost nothing in between
>
> Assume it is the same with you

Topic: none. Angle: none. Decision: abstain. Risks: “lack of context,” “too short.”

This is a finished observation about founder pace. Abstaining was wrong. It is strong style supervision even if a topic label stays broad.

### `x-091` / `x:19162` — rerun

16 words, 19 tokens.

> i'll be honest, i stick to Easy Tech
>
> that stuff is hard enough as it is

Topic: none. Angle: none. Decision: abstain. Risks: “lack of context,” “too brief.”

The preference for simple tools is the post. Abstaining was wrong.

### `fresh-x-015` / `x:11035` — fresh validation

29 words, 34 tokens. `confirmed_target_author`.

> Co-founder:
>
> You woke up this morning a bit worried about it,
>
> She was also already worried about,
>
> And already had a few ideas on what to do about it

Topic: none. Angle: none. Decision: abstain. Risks: “fragmentary context,” “lacks clear subject.”

The referent “it” is unnamed, and the scene is still a clear co-founder observation. The prior audit called this the one clear fresh-X miss. Style use is reasonable. A topic label would have to stay at “a co-founder who is already worried,” without inventing the problem.

## B. The labeler abstained, and the post is a pointer or needs outside context

### `x-004` / `x:23360` — rerun

18 words, 39 tokens.

> Answer by
> @jasonlk
> to What techniques/methodologies allow Frank Quattrone to extract an M&A premium for his clients?
> http://qr.ae/gm3Oq

Topic: none. Angle: none. Decision: abstain. `abstain_rule`: none. Risks: “The post is a reply and contains a link without context.”

The abstention is right. The cleaned row is not flagged `is_reply`. The text is still a Quora pointer.

### `x-070` / `x:24123` — rerun

22 words, 63 tokens.

> Heading into 2013: Thoughts on Ways The Start-Up World is Just So Much Better Now « saastr -
> http://hub.startuprev.com/post/26050/heading-into-2013-thoughts-on-ways-the-start-up-world-is-just-so
> … via
> @StartupRev

Topic: none. Angle: none. Decision: abstain. Risks: “Lacks context,” “Pure promotion.”

The v1 audit had treated this as suitable. The v2 abstention is the right call: title plus link. The risk text says “promotion”; the post is a pointer.

### `x-001` / `x:11499` — rerun

27 words, 38 tokens.

> "What they say is that he wasn't a yeller and he wasn't some "rah-rah-rah" guy, but he was someone who everyone on the team looked up to."

Topic: none. Angle: none. Decision: abstain. Risks: “lack of context,” “fragmentary information.”

There is no “he” in the post. Abstaining is right because the sentence is a fragment of someone else’s description. This is context dependence, not a short-but-clear observation like `x-010`.

### `fresh-x-080` / `x:23769` — fresh validation

23 words, 39 tokens. The model did **not** abstain. Included here because the failure is the missed pointer.

> My answer to Are there any examples of SaaS businesses with a low ARPU (<$15 per month) that were able to profitably…
> http://qr.ae/hv18i

Topic: “SaaS businesses with low ARPU (<$15 per month) that were profitable.” Angle: none. Decision: accepted, `reliable: true`. Risks: “Lack of specific examples,” “Depends on external link.”

The topic copies the Quora question. The author text is the pointer. This should have abstained. The word-count link gate did not fire because enough words remain beside the URL.

### `linkedin-087` / `linkedin:1587` — rerun

62 words, 104 tokens.

> Get READY for 2025 SaaStrAnnual.com May 13-15 in SF Bay!! CEO Snowflake CEO HubSpot CEO Dropbox CEO Descript CEO Snyk CTO Rubrik CCO Canva CEO Clio CEO Flock Safety CEO Observe CEO Own CMO Infinite Reality CMO Databricks CRO ServiceTitan CCO Bill VPM OpenAi VP AI Wiz VPCS GitHub GP Felicis GP Defy VC GP Point9 GP Innovation Endeavors and 10,000 more!

Topic: none. Angle: none. Decision: abstain. Risks: “pure promotion,” “event listing.”

Abstaining is right. The post is a speaker list for an event.

### `linkedin-004` / `linkedin:44` — rerun

105 words, 145 tokens. Opening:

> We're 60 days out from SaaStr AI Annual 2026. Two things if you've been putting it off: -> Want to speak? This is it. Final call to submit.

Topic: none. Angle: none. Decision: abstain. Risks: “promotion,” “event listing.”

Abstaining is right. The same kind of post is still accepted when it is longer. See category E.

## C. A topic was produced, and it is too vague

### `x-006` / `x:12013` — rerun

33 words, 46 tokens.

> Most sales + marketing veterans are running a proven playbook
>
> However, that playbook was from just a few years ago when we had 1/10th-1/50th the vendors we have today
>
> Sometimes, that changes things

Topic: “sales and marketing strategies.” Angle: none, suppressed because the post is under 40 words (`angle_suppressed` on the label row). Decision: accepted.

The topic could sit on hundreds of other posts. The actual subject is a stale playbook in a more crowded vendor market.

### `x-046` / `x:2336` — rerun

51 words, 61 tokens.

> In SaaS, you can fail extremely slowly.  The revenue recurs, after all.
>
> That also gives you a lot of time to turn it around.
>
> So if it feels too hard ... just focus on one big upgrade a quarter.
>
> Your best idea or hire here likely will make a huge difference.

Topic: “SaaS business challenges.” Angle: “In SaaS, slow failure allows ample time to implement significant improvements and turn the business around.” Decision: accepted.

The post is good style supervision with no topic at all. The topic is too broad to condition generation. The angle also restates the turnaround claim.

### `fresh-x-010` / `x:16701` — fresh validation

19 words, 33 tokens.

> If your goal is traffic, then you are in a volume game. Go for quantity and play accordingly.
> https://buff.ly/2xWC8Ct

Topic: “traffic.” Angle: none. Decision: accepted.

“Traffic” does not constrain the post. The line is also partly a pointer.

### `fresh-x-016` / `x:14822` — fresh validation

44 words, 60 tokens.

> Everyone is on a different journey.
>
> In the end, you are not on your investors’ journey, or the competition’s journey, or Slack’s journey, or Salesforce’s journey.
>
> Get as much advice as possible
>
> Learn, synthesize, experiment.
>
> Then do it the way you know is right.

Topic: “personal journey.” Angle: “You should follow your own path rather than imitating others or following external advice blindly.” Decision: accepted.

The topic is a slogan. The angle gives away the ending. The post itself is useful style text.

### `linkedin-003` / `linkedin:1995` — rerun

57 words, 62 tokens.

> Did a demo today of the enterprise edition of a well known AI product Sales rep: - did not know what MCP is - had never heard of Claude but said "my guys will look into it" - said "your secret to being good at AI was really sick prompts" Then just threw a pricing slide up

Topic: “AI product demo experience.” Angle: none. Decision: accepted.

The topic misses the point: the representative did not know the product. A reader asked for “a demo experience” would not be asking for this scene.

### `linkedin-085` / `linkedin:621` — rerun

53 words, 70 tokens. The body begins “While we all love digital marketing, here are some things that always work: 1/ A customer conference…” and continues through webinars and blog content.

Topic: “digital marketing strategies.” Angle: none. Decision: accepted.

Same vague topic as `fresh-linkedin-023`, whose 385-word version lists ten specific channels and is still labeled “digital marketing strategies.” The longer post is concrete. The label is not.

## D. The label contradicts the author’s argument

### `linkedin-017` / `linkedin:1761` — rerun

60 words, 80 tokens. `target_author_mentions_other`.

> As a Founder, it’s a warning sign if after $2M you are also the VP of Anything. You’re gonna be stuck being the CMO, CCO (Chief Customer Officer), and maybe even the CRO for a while. That part you can’t delegate. But you have to get out of finance, day-to-day product, and routine sales as soon as you possibly can.

Topic: “Founder roles in startup.” Angle: “A founder should delegate non-core responsibilities after raising $2M.” Decision: accepted, `reliable: true`. Risks talk about over-delegation and under-delegation. They do not notice the reversal.

The post says the commercial roles cannot be delegated and that finance, routine product, and routine sales should be left. The angle says the opposite about those commercial roles: delegate the non-core work, with no distinction. The topic can stay only if it is narrowed to which roles a founder still holds after $2M. The angle cannot be used.

### `x-032` / `x:12405` — rerun

52 words, 76 tokens.

> I've pinched hit for
> @HarryStebbings
> on 7 or 8
> @saastr
> podcasts recently
>
> I have interviewed a ton of CEOs, but not early stage ones in a long time
>
> Learning: At even 100 customers, you can speak with data. Share real learnings and war stories. You know a lot
>
> So share that stuff

Topic: “interviewing early stage CEOs.” Angle: “early stage CEOs with 100 customers can share valuable data and real experiences.” Decision: accepted.

The topic says the post is about the interviewing activity. The post’s point is the opposite emphasis: even at 100 customers there is enough data to speak from. The angle then copies “100 customers.” This is a missed point plus a leaking angle, not a full reversal like `linkedin-017`.

## E. The label fits, and the post is a promotion, event listing, or job ad

### `linkedin-025` / `linkedin:151` — rerun

57 words, 71 tokens.

> Want to help developers make more money? Want to be at the leading edge of vibe coding + mobile? Want to work at the #1 platform for mobile subscriptions — by far? With 50%+ market share in North America? Join RevenueCat. With < 150 employees and yet massive scale, it’s your chance to truly have an impact.

Topic: “job opportunity at RevenueCat.” Angle: none. Decision: accepted. Risks name “misrepresentation of job impact” and still accept the pair.

The topic matches the ad. It is a bad ordinary style pair and a bad topic-conditioned essay pair.

### `linkedin-061` / `linkedin:338` — rerun

57 words, 110 tokens.

> 😫 Fundraising is brutal 🤷‍♀️ Fundraising is inefficient 🕵️Fundraising can seem random SaaStr.AI now solves this Sign up for SaaStr AI VC Matchmaking -> https://lnkd.in/gqjTHFEs 1⃣ Get Honest Real-Time Feedback On Your Pitch 2⃣ Find Out The Precise Odds You Get Funded. 3⃣ And If You Hit The Bar -- Get Matched to Best of 800+ VCs😫😫

Topic: “fundraising challenges.” Angle: none. Decision: accepted.

The opening complains about fundraising. The post is a signup. The topic describes the complaint and misses the advertisement. Held out of ordinary style training.

### `fresh-x-038` / `x:1731` — fresh validation

388 words, 610 tokens. It opens “Your Guide to Day Two of SaaStr 2025!!” and lists session times, poker night, and booths.

Topic: “SaaStr 2025 Schedule and Events.” Angle: none. Decision: accepted. Risks: “Promotional content,” “Event-specific details may not be relevant after the event.”

The label is accurate and still not a style-training pair. Length did not save it from being a schedule. The 80-word promotion gate does not catch a long listing.

### `fresh-x-088` / `x:241` — fresh validation

40 words, 71 tokens.

> At SaaStr we replaced 85% of our team with AI agents and grew revenue 47%.
>
> Crazy? Maybe.
>
> But a 30+ other SaaStr AI 2026 speakers have similar stories.
>
> Come hear what's real. May 13-15 in SF Bay.  SaaStr AI 2026.

Topic: “replacing team with AI agents in SaaS companies.” Angle: “replacing human team members with AI agents can lead to significant revenue growth in SaaS companies.” Decision: accepted.

The topic matches the invitation. The angle copies the 85% and 47% result into the instruction. The post is an event promotion. Unsuitable for ordinary style training.

### `fresh-linkedin-002` / `linkedin:829` — fresh validation

223 words, 383 tokens. It opens “The Top 10 Reasons to Come to SaaStr 2025 May 13-15 in SF Bay” and numbers the meetings, summits, and speaker list.

Topic: “SaaStr 2025 conference.” Angle: none. Decision: accepted. Risks acknowledge promotional content and still accept.

Same pattern as the rerun’s remaining SaaStr listings: a true topic, a dated invitation, and no abstention.

## F. The label is suitable for topic-conditioned training

Suitable here means the topic is a request a user could type, the post is an argument rather than an ad or a pointer, and the instruction does not append the angle.

### `linkedin-023` / `linkedin:939` — rerun

178 words, 227 tokens. The post begins:

> You are almost always better off the next week or so without a toxic employee. Even if they seemed mission-critical, the team adapts.

It distinguishes a toxic attitude from a temporary tough patch and tells the reader to talk to the person who was great and has slipped.

Topic: “toxic employees.” Angle: “it's often better to let go of a toxic employee, but consider helping those who are struggling temporarily.” Decision: accepted.

The topic is a real subject. The angle is the recommendation, so it should not be appended. The post is suitable topic-conditioned supervision on the topic alone, and it is also suitable style supervision with no topic.

### `linkedin-020` / `linkedin:227` — rerun

88 words, 118 tokens.

> I almost switched to over to an $80,000 a year vendor the other day — after many, many years on the competiton. What stopped me? The $7,500 migration fee. It’s not that I can’t afford it. It’s just that, combined with the fact the new vendor was already slightly more expensive, just added too much friction to the deal. I might still buy. But not today. Now, it’s pushed into 2026. Was it worth the $7,500 fee? And ask yourself ... would you want to pay it yourself?

Topic: “migration fee impact on vendor switch.” Angle: “a high migration fee can deter switching vendors even if the new vendor offers long-term savings.” Decision: accepted.

The topic names the subject without requiring the $7,500 story. The angle states the conclusion and should not be in the instruction. Topic-only, this is a suitable pair. It is also suitable style text with the topic removed.

### `x-014` / `x:12115` — rerun, topic kept and angle dropped

44 words, 59 tokens.

> "A priority list isn’t quite as useful as a 60-day plan, but it’s much simpler to put together.  And often close to as telling."
>
> Ask Every VP You Interview for A List of Everything They Want to Do.  They’ll Only Do The Top 4-5.

Topic: “priority lists vs 60-day plans.” Angle: “A priority list is simpler to create than a 60-day plan but is nearly as revealing.” Decision: accepted. The post is over 40 words, so the angle gate left the angle in place.

The topic is specific enough to condition a post. The angle repeats the quoted sentence and would leak the answer. Use the topic only.

## What the two files still show

The v2 rerun abstained on 40 of 100 X posts and 7 of 100 LinkedIn posts. The fresh file abstained on 42 of 100 X posts and 3 of 100 LinkedIn posts. Those rates are sample counts from the existing audit, not a corpus rate.

The failures that remain are the six meaningful abstentions in section A, vague topics in section C, the `linkedin-017` reversal, and accepted promotions in section E. Link pointers improved and still get through when the link text is itself a question (`x-018` in the prior audit, `fresh-x-080` here).
