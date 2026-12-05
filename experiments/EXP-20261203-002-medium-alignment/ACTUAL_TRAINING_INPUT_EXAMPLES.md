# Actual training input examples

Every excerpt below is copied from a stored training JSONL row. Truncation is marked in the excerpt. The complete selected rows are in `metrics/representative_rows.jsonl`.

Pass 2 directory hash matches the frozen value: True. Step 735 directory hash matches the frozen value: True.

Token masks use the later training contract: `apply_chat_template(..., add_generation_prompt=True)` on the prompt messages, then the answer tokens plus end-of-turn id 128009. Prompt tokens are the masked prefix. The historical Alpaca trainer instead rendered user and assistant together with `add_generation_prompt=False` and masked with `train_on_responses_only`. Where those two encodings were compared, the result is in the token block.

Interleaved SFT did not have its own JSONL. It visited the coverage curriculum in `experiments/EXP-20261202-001-writing-convergence/audit/PROPOSED_INTERLEAVED_ORDER.csv`.

Coverage packed rows: 14525. Supervised tokens: 3490389. Prompt tokens: 993656. Kinds: {'persona': 11372, 'guided': 702, 'style': 436, 'topic': 1518, 'dense': 379, 'realization': 118}.

## Original QLoRA

host_finetune/finetune.py formats instruction/input/output with apply_chat_template add_generation_prompt=False, then unsloth train_on_responses_only.

Path `host_finetune/data/dataset.jsonl`. Rows: 19321. SHA-256: `a4bfe637b9c178a29bb885ef8502ff45d348fe743d8d2938ba56f8ea3f71e4f5`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 0 |
| dear_saastr | 0 |
| qa | 0 |
| article_opening | 0 |
| article_continuation | 0 |
| context_free_x | 0 |
| context_free_linkedin | 0 |
| topic_conditioned_x | 0 |
| topic_conditioned_linkedin | 1 |
| persona_profile | 0 |
| medium_guidance | 0 |
| style_examples | 0 |
| dense_retrieval | 0 |
| content_realization | 0 |
| required_facts | 0 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 0 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 19320 |

### topic_conditioned_linkedin

Record `original_qlora:topic_conditioned_linkedin:6196`. Line 6196. Kind `None`. Medium `None`.

User message:

```text
Write in the style of Jason Lemkin about: Dear CMO:  Thanks again for offering me $800 to write 10 X and LinkedIn posts for you as a “B2B Influencer”!

I do think...
```

Supervised output:

```text
Dear CMO: Thanks again for offering me $800 to write 10 X and LinkedIn posts for you as a “B2B Influencer”!

I do think these programs make sense. (If and until algos kill them.)

Every B2B marketer seems to think this is the hot thing, hire 100 B2B “influencers” x $800 each (or so) = $80,000 mass campaign.

(B2C figured this out a decade ago, but still)

But offering everyone the exact same amount won’t get you the A-tier or S-tier
```

Direct-pack tokens: prompt 81, supervised 120, total 201, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 201, "prefix_tokens": 81, "supervised_tokens": 120, "prefix_matches": true, "equals_direct_plus_answer": true}.

### undifferentiated_style

Record `original_qlora:undifferentiated_style:1`. Line 1. Kind `None`. Medium `None`.

User message:

```text
Write in the style of Jason Lemkin about: VC Fundraising Workshop: What it Takes to Get Funded Today with SaaStr CEO Founder Jason Lemkin (part 1 of 51)
```

Supervised output:

```text
to this week's Workshop Wednesday how's everybody doing thanks for joining us I'm joining from South Lake Tahoe and one of the things I love about Workshop Wednesdays is you can literally join from anywhere so drop in the chat where you're tuning in from because Jason and I would love to know we've got a very exciting and special Workshop Wednesday this week with our very own Jason Lumpkin and one of the things he's going to be talking about we've had a couple VCS the last few weeks giving an overview of the land and what they've been seeing so we thought we'd bring Jason's perspective and he's going to talk about how it's the same but how it's also different so some great insights to share of course we love to get the interaction and our goal here is to get your questions answered so get them ready in the chat once he runs through his slides we will pull some people up to the stage to have some Q&A without further Ado Jason welcome and thanks for joining us thanks Caitlyn yeah put your put your questions in the chat we will if if people if people last I will try to answer almost all of them we can go a little bit longer today if folks wanted so this will be some of the stuff you'll know some of it you won't but this is a version of a presentation I was gonna put together at SAS Europa the other day in London but we ran out of time but I didn't said it and the idea was to kind 
...[truncated in the markdown view, 1594 characters in the JSONL record]
```

Direct-pack tokens: prompt 75, supervised 333, total 408, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 408, "prefix_tokens": 75, "supervised_tokens": 333, "prefix_matches": true, "equals_direct_plus_answer": true}.

Absent from this file: complete_blog, dear_saastr, qa, article_opening, article_continuation, context_free_x, context_free_linkedin, topic_conditioned_x, persona_profile, medium_guidance, style_examples, dense_retrieval, content_realization, required_facts, distractors, missing_information, graph_propositions, combined_context, counterfactual, context_exercise.

## Relabeled QLoRA

EXP-20261003-005 trained this file. Same Alpaca chat path as finetune.py.

Path `experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl`. Rows: 26545. SHA-256: `1231835ecc5dcb608fefa0357d325affb2afbdc3aeade2a63b1dc42b2920897b`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 426 |
| dear_saastr | 906 |
| qa | 0 |
| article_opening | 2490 |
| article_continuation | 8993 |
| context_free_x | 0 |
| context_free_linkedin | 0 |
| topic_conditioned_x | 13993 |
| topic_conditioned_linkedin | 958 |
| persona_profile | 0 |
| medium_guidance | 0 |
| style_examples | 0 |
| dense_retrieval | 0 |
| content_realization | 0 |
| required_facts | 0 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 0 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

Most common short social prompts in this file:

- 23 rows: Write an X post in the style of Jason Lemkin about: The Best of SaaS ... Come to LONDON! June 4-5 for http://SaaStrEuropa.com! CEO Gong CEO Synthesia CEO Snyk CEO Grafana L...
- 14 rows: Continue this X post in the style of Jason Lemkin about: How can startup founders identify "bad" investors before signing any term sheets with them? Or at least -- investors tha...
- 11 rows: Write an X post in the style of Jason Lemkin about: More on all our AI agents here: http://SaaStr.ai/agents Grab 20% OFF SaaStr AI 2026 (May 12-14) with my VIP pass here: h...
- 8 rows: Write an X post in the style of Jason Lemkin about: Subscribe to the SaaStr Weekly. All the cool kids are doing it. https://cards.twitter.com/cards/2id0x/g1ou …
- 8 rows: Write an X post in the style of Jason Lemkin about: How Brendon Cassidy Took EchoSign from 1MM to 50MMSalesLoft http://blog.salesloft.com/sales-leadership-webinar … via @Sa...
- 7 rows: Continue this X post in the style of Jason Lemkin about: So less than 70 days after launching our SaaStr AI we've had 35,000 conversations already. This has completely opened my...

### complete_blog

Record `relabel_qlora:complete_blog:145`. Line 145. Kind `unchanged`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Try the New Digital AI Jason 2.0 — For Free! Get All Your B2B + AI Questions Answered!
```

Supervised output:

```text
So the very first AI Agent we rolled out was “Digital Jason” on our websites and it has served us well, answering 100,000s of thousands of questions for founders and B2B execs.
But we are builders, so this week we decided to build our own.
It’s better, and you can try it free
here
.
It works a lot like our prior Digital Jason, which for now we are keeping up to learn.  It’s still there on the SaaStr.com website and on the far right of SaaStr.ai.
But if you click on the
“Digital Jason” on SaaStr.ai
it will bring up the new one:
Some advantages:
Better integrates with all our 10,000+ pieces of content
Has true memory if you sign in — will remember a ton about you, your startup, your challenges, and more
Can have better, longer conversations
Leverages very latest Claude models to power it (more expensive but it’s OK)
Linked to relevant SaaStr articles and videos much better
Far easier to customize and embed than the third party product we were using.
We’ll keep working on it.
But try
the New Digital Jason 2.0
and lmk your thoughts!
```

Direct-pack tokens: prompt 74, supervised 259, total 333, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 333, "prefix_tokens": 74, "supervised_tokens": 259, "prefix_matches": true, "equals_direct_plus_answer": true}.

### dear_saastr

Record `relabel_qlora:dear_saastr:9`. Line 9. Kind `continuation`. Medium `blog`.

User message:

```text
Continue this blog post in the style of Jason Lemkin about: Dear SaaStr: Our CFO Sounds Very Polished but We are Missing the Burn Rate Plan Almost Every Month. What Should I Do? — 2. Get specific about the misses. Previous section ending: "I check this every Monday morning first thing, before anything else."
```

Supervised output:

```text
#2. Get specific about the misses.
Is he missing burn because:
Expenses are running higher than planned and he’s not catching it?
He’s not tracking actual cash flow vs. accrual accounting (which lies to you)?
He’s not having hard conversations with other department heads about spending?
He genuinely doesn’t understand the cash position?
```

Direct-pack tokens: prompt 104, supervised 70, total 174, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 174, "prefix_tokens": 104, "supervised_tokens": 70, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_opening

Record `relabel_qlora:article_opening:1`. Line 1. Kind `opening`. Medium `blog`.

User message:

```text
Write only the opening section, in the style of Jason Lemkin, of a blog post about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO.
```

Supervised output:

```text
Shalin Jain built HappyFox to $20M+ ARR, bootstrapped, with about 100 employees. He went from 5 support reps at $1M ARR to 6 support reps at $20M ARR. Same story on sales: 6 sellers at $3M, still 6 sellers at $20M. He recently shared how his team did it by treating support data as their primary GTM engine. Here are the 5 most actionable takeaways.
```

Direct-pack tokens: prompt 75, supervised 98, total 173, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 173, "prefix_tokens": 75, "supervised_tokens": 98, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_continuation

Record `relabel_qlora:article_continuation:2`. Line 2. Kind `continuation`. Medium `blog`.

User message:

```text
Continue this blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO — 1. Your Support Queue Already Has the Expansion Signals. You Just Need Something Reading Them. Previous section ending: "Here are the 5 most actionable takeaways."
```

Supervised output:

```text
1. Your Support Queue Already Has the Expansion Signals. You Just Need Something Reading Them.
Most B2B companies treat expansion as a sales-led or CS-led motion. Shalin found the highest-ROI signals were already sitting in support tickets.
Customers mention needing more seats. They ask about features on a higher plan. They reference products they don’t have yet. Support reps see this every day, but they’re not incentivized (or trained) to route it to sales. And sales doesn’t have access to the ticket queue.
HappyFox built an AI agent that scans every incoming ticket for expansion language. Out of 5,000 tickets a month, it might flag 13 active opportunities. But those 13 are high-context, high-intent, and came from the person actually using the product. Not from a lead score. Not from a product-qualified signal that may or may not mean anything. From a customer who basically said “I want more.”
The cost to run that agent: about $8 to $10 total.
Do this now:
Even without AI, create a Slack channel where support can flag any ticket that mentions adding seats, upgrading, or asking about features the customer doesn’t have. You’ll be surprised how much pipeline is hiding in plain sight.
```

Direct-pack tokens: prompt 102, supervised 258, total 360, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 360, "prefix_tokens": 102, "supervised_tokens": 258, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_x

Record `relabel_qlora:topic_conditioned_x:12509`. Line 12509. Kind `unchanged`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: Everyone has an AI strategy. Almost nobody has agents in production. That's the gap. Get ahead of the pack. Take 1 day o...
```

Supervised output:

```text
Everyone has an AI strategy. Almost nobody has agents in production.

That's the gap.

Get ahead of the pack. Take 1 day our and join 
http://SaaStrDeploy.com '26 — our first-ever AI GTM Agent Summit inside of SaaStr AI 2026. May 12, SF.

One day. One mission. Deploy your AI agents.  No more excuses.
```

Direct-pack tokens: prompt 78, supervised 83, total 161, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 161, "prefix_tokens": 78, "supervised_tokens": 83, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_linkedin

Record `relabel_qlora:topic_conditioned_linkedin:11552`. Line 11552. Kind `unchanged`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: This year we churned off a vendor for SaaStr AI Annual that we’ve paid $500k+ a year to for 6+ years. 2 months after we
```

Supervised output:

```text
This year we churned off a vendor for SaaStr AI Annual that we’ve paid $500k+ a year to for 6+ years. 2 months after we let them know (and once it was way too late to switch back for May 2026), the CEO of the vendor reached out to us with a … $10,000 discount offer. That was it. I’m sure he didn’t really understand us or the business, or really want it. But if you want to win a customer back, you have to do more than offer a 2% discount after they’ve already churned. I think an AI Agent would do better.
```

Direct-pack tokens: prompt 84, supervised 136, total 220, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 220, "prefix_tokens": 84, "supervised_tokens": 136, "prefix_matches": true, "equals_direct_plus_answer": true}.

Absent from this file: qa, context_free_x, context_free_linkedin, persona_profile, medium_guidance, style_examples, dense_retrieval, content_realization, required_facts, distractors, missing_information, graph_propositions, combined_context, counterfactual, context_exercise, undifferentiated_style.

## Checkpoint 250

Execution dataset for the multitask run that reached global step 250.

Path `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`. Rows: 4016. SHA-256: `ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922`. Stored supervised-token field sums to 2993361 across 4016 rows.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 1520 |
| dear_saastr | 119 |
| qa | 0 |
| article_opening | 800 |
| article_continuation | 600 |
| context_free_x | 707 |
| context_free_linkedin | 300 |
| topic_conditioned_x | 0 |
| topic_conditioned_linkedin | 0 |
| persona_profile | 0 |
| medium_guidance | 0 |
| style_examples | 0 |
| dense_retrieval | 0 |
| content_realization | 0 |
| required_facts | 0 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 0 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

Most common short social prompts in this file:

- 700 rows: Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
- 300 rows: Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway

### complete_blog

Record `checkpoint_250:complete_blog:1`. Line 1. Kind `complete_article`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 63, supervised 528, total 591, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 591, "prefix_tokens": 63, "supervised_tokens": 528, "prefix_matches": true, "equals_direct_plus_answer": true}.

### dear_saastr

Record `checkpoint_250:dear_saastr:8`. Line 8. Kind `complete_article`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr: How Old is “Too Old” To Start a SaaS Startup?
```

Supervised output:

```text
Dear SaaStr: How old is too old to start a startup?
IMHE it’s about a state of mind.
Let me try to add some practical answers:
1. First, you need to give it a full 24 month commitment to hit Initial Traction. 6 months isn’t enough. 12 isn’t
.
It’s going to take you 9-12 months just to get the product right. And another 6-12 to get any material revenues.
>> Can you “afford” to commit for 24 months just to get to Something? If not, you are too “old”. Even if you are just 22.
Slack went from $0 to $12m in ’14. But it wasn’t founded on 1/1/14. It took them a year to get an MSP. And it was really founded as a very different company many years earlier:
​
And you might not be Slack.
In any event, 12 months won’t cut it.
More here:
If You’re Going to Do a SaaS Start-Up … You Have to Give it 24 Months – SaaStr
2. You have to be able to commit to 8,760 hours a year. 24 x 365. Not to being on Zoom / Slack or in the office 14-hour days.
That’s not really necessary. But to obsessively thinking, worrying, futzing, stressing about how to do The Impossible. Every. Single. Moment of the day.
> If you don’t have the mental bandwidth — you are too “old”.
3. You have to have Zero Optionality. At least, you do to go big. This is perhaps most important. If you maintain optionality, it never really scales
.
“I’ll try for a while and go back to Google if it doesn’t work.” or “I’ll do a lot of consulti
...[truncated in the markdown view, 2359 characters in the JSONL record]
```

Direct-pack tokens: prompt 67, supervised 638, total 705, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 705, "prefix_tokens": 67, "supervised_tokens": 638, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_opening

Record `checkpoint_250:article_opening:6`. Line 6. Kind `opening`. Medium `blog`.

User message:

```text
Write only the opening section, in the style of Jason Lemkin, of a blog post about: 10 Learnings from Anjali Sud, CEO of Vimeo on How to Do Self-Service and Enterprise Right.
```

Supervised output:

```text
We recently had a chance to catch up with Anjali Sud, CEO of Vimeo.  After a 16 year journey, Vimeo recently IPO’d at $330m+ in ARR, growing a stunning 56%! (!).  More on that
here
.
The conversation was great, and we went especially deep on how to run a business that has both a large self-serve component, and a free edition … and a fast-growing enterprise business as well.  Vimeo just hired their first sales rep 3 years ago to spearhead $20k+ deals … and now they have 100 reps, and are on track to double that headcount.
My Top 10 Learnings:
#1.  Lean In Early With a Strong Lead on International Expansion — Even Now
.  50% of Vimeo’s revenue is international.  Anjali’s top learning on going global is to lead in with a great GM and a small team in each key geo.  Even in this distributed age, it’s critical to have local leaders tailoring the product and owning the customer relationship.  That’s as important now as ever.
#2.  If You Want to Do Free, Self-Serve, and Enterprise Well — You Have to Leave Some Money on the Table
.  Those of us who have run companies that do free, self-serve, and sales-driven all get this tension.  Sales wants to monetize accounts fast.  But if you do so, you cut off part of your long tail, and your pool of advocates.  Anjali is staying patient here.
```

Direct-pack tokens: prompt 79, supervised 325, total 404, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 404, "prefix_tokens": 79, "supervised_tokens": 325, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_continuation

Record `checkpoint_250:article_continuation:2`. Line 2. Kind `continuation`. Medium `blog`.

User message:

```text
Continue this blog post in the style of Jason Lemkin about: Why 95% of Sales Reps Won’t Do What You Want Them to Do.  And What To Do About It. Previous section ending: "They just don’t want to do it, or see it as a good use of their time."
```

Supervised output:

```text
Why? Because inbound reps have been conditioned to work leads that are already warm. They’ve never developed the muscle memory for cold outreach, and more importantly, they’ve never built the emotional fortitude for it. When you’ve spent years closing deals from demo requests, the leap to interrupting someone’s day with a cold call feels impossible.
Rippling’s CRO Matt Plank learned this lesson the hard way during their transformation from programmatic outbound to human-driven outbound. When they had programmatic sequences hitting thousands of accounts, they were getting 1% conversion rates. But when they built a team of 150
dedicated
outbound SDRs and had them work those same accounts, conversion jumped to 3-7%.
Same accounts. Same market. The only difference? They hired people who were wired for outbound instead of trying to convert their existing team. As Matt puts it, 50% of Rippling’s demos are still booked over the phone—the old-fashioned way.
The Fix
:
Don’t try to convert them. If you need outbound, hire outbound specialists. Period.
The Feast-or-Famine Cycle
Here’s another pattern that’ll drive you crazy:
95% of sales reps who will actually do outbound stop once they have enough inbound leads to hit their comp goals.
This one burned me personally when we scaled from $2M to $10M ARR. Our best outbound rep suddenly went dark on prospecting the moment our content marketin
...[truncated in the markdown view, 11647 characters in the JSONL record]
```

Direct-pack tokens: prompt 99, supervised 2409, total 2508, inside 2048: False, BOS count 1.
Historical full-string comparison: {"full_tokens": 2508, "prefix_tokens": 99, "supervised_tokens": 2409, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_x

Record `checkpoint_250:context_free_x:10`. Line 10. Kind `complete_short`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

Supervised output:

```text
Assume that the person on the other side is good, smart, well meaning, and hard working.-- 
@crazyfoo
 (Video) 
http://buff.ly/2cIHZ6U
```

Direct-pack tokens: prompt 53, supervised 42, total 95, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 95, "prefix_tokens": 53, "supervised_tokens": 42, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_linkedin

Record `checkpoint_250:context_free_linkedin:12`. Line 12. Kind `complete_short`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway
```

Supervised output:

```text
"The SaaS of 2021 isn't dead ... but it's dying. It's geriatric. But B2B software is on fire. It's growing faster than ever. There is huge budget for AI efficiency, for replacing humans in roles. They are conflicting currents. It can seem to some like the worst time in B2B, and to others, the best of times -- by far."
```

Direct-pack tokens: prompt 53, supervised 83, total 136, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 136, "prefix_tokens": 53, "supervised_tokens": 83, "prefix_matches": true, "equals_direct_plus_answer": true}.

Absent from this file: qa, topic_conditioned_x, topic_conditioned_linkedin, persona_profile, medium_guidance, style_examples, dense_retrieval, content_realization, required_facts, distractors, missing_information, graph_propositions, combined_context, counterfactual, context_exercise, undifferentiated_style.

## All-blog specialist

Frozen manifest for EXP-20261117-006. Chat rendering is recorded only when the row has messages or an instruction.

Path `experiments/EXP-20261117-006-all-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl`. Rows: 5102. SHA-256: `91376bc3dd215f1996732a10db807dc8ffd361519bc743ca565dd4ed3e234d6e`. Stored supervised-token field sums to 3843024 across 5102 rows.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 2492 |
| dear_saastr | 316 |
| qa | 0 |
| article_opening | 1361 |
| article_continuation | 1020 |
| context_free_x | 0 |
| context_free_linkedin | 0 |
| topic_conditioned_x | 0 |
| topic_conditioned_linkedin | 0 |
| persona_profile | 0 |
| medium_guidance | 0 |
| style_examples | 0 |
| dense_retrieval | 0 |
| content_realization | 0 |
| required_facts | 0 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 0 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

### complete_blog

Record `all_blog:complete_blog:1`. Line 1. Kind `complete_article`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO
```

Supervised output:

```text
Shalin Jain built HappyFox to $20M+ ARR, bootstrapped, with about 100 employees. He went from 5 support reps at $1M ARR to 6 support reps at $20M ARR. Same story on sales: 6 sellers at $3M, still 6 sellers at $20M. He recently shared how his team did it by treating support data as their primary GTM engine. Here are the 5 most actionable takeaways.
1. Your Support Queue Already Has the Expansion Signals. You Just Need Something Reading Them.
Most B2B companies treat expansion as a sales-led or CS-led motion. Shalin found the highest-ROI signals were already sitting in support tickets.
Customers mention needing more seats. They ask about features on a higher plan. They reference products they don’t have yet. Support reps see this every day, but they’re not incentivized (or trained) to route it to sales. And sales doesn’t have access to the ticket queue.
HappyFox built an AI agent that scans every incoming ticket for expansion language. Out of 5,000 tickets a month, it might flag 13 active opportunities. But those 13 are high-context, high-intent, and came from the person actually using the product. Not from a lead score. Not from a product-qualified signal that may or may not mean anything. From a customer who basically said “I want more.”
The cost to run that agent: about $8 to $10 total.
Do this now:
Even without AI, create a Slack channel where support can flag any ticket that
...[truncated in the markdown view, 6676 characters in the JSONL record]
```

Direct-pack tokens: prompt 67, supervised 1413, total 1480, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1480, "prefix_tokens": 67, "supervised_tokens": 1413, "prefix_matches": true, "equals_direct_plus_answer": true}.

### dear_saastr

Record `all_blog:dear_saastr:25`. Line 25. Kind `complete_article`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr:  How Do I Become a Better SDR?
```

Supervised output:

```text
Dear SaaStr: How Do I Become a Better SDR?
To become a better SDR, you need to focus on a few key areas that separate the great from the average:
Master Your Product and Market
:
Too many SDRs fail because they don’t understand how their product solves the prospect’s top problems.  Very few do.  You may be judged on meeting set in the short term, but you will in the end by becoming a true trusted advisor and product expert for the prospects you generate.  You need to know your product inside and out—how it works, how it solves specific pain points, and why it’s better than alternatives. Understand your target personas
deeply
. What keeps them up at night? What are their top 3 problems? If you can’t explain how your product solves those problems in a clear, compelling way, you’re not ready to sell.
Learn to Write Truly Killer Cold Emails.  No Dumb Games or Generic Copy
:
Be honest?  Would you take a meeting based on your own emails?
Great cold emails are short, personalized, and solve a real problem for the prospect. Forget generic templates or asking to “pick their brain.” Instead, focus on crafting subject lines and messages that grab attention and offer immediate value. For example, if you know a prospect is struggling with scaling their outbound efforts, lead with how your solution directly addresses that. Amazing outbound works because it’s specific and relevant.
Focus on O
...[truncated in the markdown view, 3695 characters in the JSONL record]
```

Direct-pack tokens: prompt 63, supervised 807, total 870, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 870, "prefix_tokens": 63, "supervised_tokens": 807, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_opening

Record `all_blog:article_opening:3`. Line 3. Kind `opening`. Medium `blog`.

User message:

```text
Write only the opening section, in the style of Jason Lemkin, of a blog post about: The #1 Thing That Makes Enterprise Customers See Value: A Great Dashboard.
```

Supervised output:

```text
At the heart of almost every great piece of software with an ACV of >$50k is a great dashboard
How good is yours?

Sales still gets all the attention in SaaS, but the best investment you can make today is in your existing customers. The vast majority aren’t going anywhere, and may even upgrade to more seats.
So what’s my #1 bit of advice for a product feature to build for your existing customers?
A dashboard. A really good one.
I’ve done three different customer calls in three different contexts recently and heard variants of the same thing. The #1 thing they wanted was a dashboard, a better dashboard, and/or a way to show higher-ups in the org progress and ROI made using the app.
If you haven’t built a true enterprise app yet, you likely won’t intuitively get why a dashboard matters.  You may even think they are a side feature or at least, low priority.  After all, how often do you check dashboards yourself?  And even when you do check “dashboards” from SMB-y apps, they often don’t even look like dashboards.  They often look like summary pages.
But a true enterprise dashboard is something different, and magical.  It’s much more than a summary page.
```

Direct-pack tokens: prompt 70, supervised 260, total 330, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 330, "prefix_tokens": 70, "supervised_tokens": 260, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_continuation

Record `all_blog:article_continuation:5`. Line 5. Kind `continuation`. Medium `blog`.

User message:

```text
Continue this blog post in the style of Jason Lemkin about: Iconiq:  Top Quartile B2B Companies Are Growing 100% at $25m ARR — And Are Planning to Grow 35% Faster in 2025. Previous section ending: "First, what’s the bar for top quartile growth among venture-backed B2B start-ups?"
```

Supervised output:

```text
At $25m ARR, the answer is:
100% growth
110% NRR
0.9x Net Magic Number (pretty efficient)
$230,000 in revenue per employee (again pretty efficient)
Second, in the age of AI, how much faster are start-ups saying they are going to grow?  About 35% faster (!) this year:
Finally, and you knew this, the “average” AI-first B2B startups at $100m+ ARR are projecting 51% Growth Vs. 30% for “Traditional” SaaS
This ties to what I’m seeing as well.
```

Direct-pack tokens: prompt 109, supervised 127, total 236, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 236, "prefix_tokens": 109, "supervised_tokens": 127, "prefix_matches": true, "equals_direct_plus_answer": true}.

Absent from this file: qa, context_free_x, context_free_linkedin, topic_conditioned_x, topic_conditioned_linkedin, persona_profile, medium_guidance, style_examples, dense_retrieval, content_realization, required_facts, distractors, missing_information, graph_propositions, combined_context, counterfactual, context_exercise, undifferentiated_style.

## Continued SFT from pass 2

EXP-20261201-003 authentic mixture. The run started from a copy of pass 2 and was not promoted.

Path `experiments/EXP-20261201-003-mixed-sft/raw/authentic.jsonl`. Rows: 1916. SHA-256: `9959d7f205a687c42cd8b36e3e5596e044810eba29b79a5772f2ceba2e3fdb54`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 112 |
| dear_saastr | 12 |
| qa | 0 |
| article_opening | 160 |
| article_continuation | 80 |
| context_free_x | 834 |
| context_free_linkedin | 366 |
| topic_conditioned_x | 205 |
| topic_conditioned_linkedin | 151 |
| persona_profile | 0 |
| medium_guidance | 0 |
| style_examples | 0 |
| dense_retrieval | 0 |
| content_realization | 0 |
| required_facts | 0 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 0 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

Most common short social prompts in this file:

- 834 rows: Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
- 366 rows: Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway
- 94 rows: Write an X post in the style of Jason Lemkin about: founder-led sales
- 47 rows: Write a LinkedIn post in the style of Jason Lemkin about: AI in B2B software
- 45 rows: Write an X post in the style of Jason Lemkin about: hiring a VP
- 44 rows: Write a LinkedIn post in the style of Jason Lemkin about: hiring a VP

### complete_blog

Record `continued_sft_pass2:complete_blog:1`. Line 1. Kind `complete_article`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: To Really Scale, You Need $1M on Your Balance Sheet for Every $2M in ARR
```

Supervised output:

```text
A ways back, I met with a sales leader I’ve known for years, and he told me The Most Curious Story.  His SaaS CEO asked him to stop selling so much.
“Slow down.  You are doing too good of a job,” the CEO said.  “We can’t afford it.”
Now … how could this be?  Well, it does make sense, when you understand the scenario, a combination of two things:
First, this SaaS company has a mix of freemium customers and sales-driven customers (with higher ACV, lower churn).  The freemium ones really have no acquisition costs at this point (the main lead source is mini-brand).  The sales-driven customers are very profitable on a CAC basis, since their lead cost is $0, and so the ‘Magic Number’ or CAC/CLTV ratio is very favorable.  But … still … the sales team’s commissions consume cash in the very, very short term.
and
Second, this SaaS company had a very tight balance sheet.  About $1m in cash for a $5m ARR business.
And here, they just couldn’t safely invest.  Because every $10k, $20k, $50k customer they closed … Hooray!! … but … that sales commission, just put them into Danger mode on the balance sheet.  Even though in 4 months, they’d be in the Black here … for years to come …
A crying shame, really.
We get that, but what’s the “right” answer?  Many of us can’t raise a $50m Series Seed, and many others of us don’t want to get diluted to 0.0001% ownership.
I think in SaaS, and I learned thi
...[truncated in the markdown view, 5001 characters in the JSONL record]
```

Direct-pack tokens: prompt 68, supervised 1328, total 1396, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1396, "prefix_tokens": 68, "supervised_tokens": 1328, "prefix_matches": true, "equals_direct_plus_answer": true}.

### dear_saastr

Record `continued_sft_pass2:dear_saastr:25`. Line 25. Kind `complete_article`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr:  What Was Your First Meeting Pitching a VC Like?
```

Supervised output:

```text
Dear SaaStr: What was your first meeting with a VC like?
My first meeting with a VC …
It went really well. In fact the very first VC I ever pitched as a founder offered to fund us tentatively with $5m — by the end of the first meeting!
Yes, it was a strong pitch with a strong albeit first-time team.  But still, it seemed pretty easy, all things being considered. A $5m term sheet from my first VC pitch ever as a founder!
And … then I blew it
.
What happened? Well, first the intro was from an ex-boss, so I had a strong warm referral. I also had a pretty good deck and presentation and team. Market timing was also on our side. We had 2 strong early reference customers. And … we were a pretty good duo pitching, my co-founder and me. Bear in mind, I’d done a
lot
of VC pitching as a VP at start-ups before. I knew what a good pitch was, and what good metrics were, and what VCs were interested in. I was new as a founder — but not new to fundraising.
We fairly quickly got a draft term sheet for $5m on something like a $10m pre. Not a very good today given the early traction we had, but fair enough for the time.
I went and asked some more seasoned folks what to do. I was advised by an angel investor to push back and ask for a significantly higher price. So … I did. Without even thinking about it. I asked for something like $7m-$8m at a significantly higher price. The details I sort of for
...[truncated in the markdown view, 2432 characters in the JSONL record]
```

Direct-pack tokens: prompt 65, supervised 607, total 672, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 672, "prefix_tokens": 65, "supervised_tokens": 607, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_opening

Record `continued_sft_pass2:article_opening:121`. Line 121. Kind `opening`. Medium `blog`.

User message:

```text
Write only the opening section, in the style of Jason Lemkin, of a blog post about: SaaS Multiples Are At a 3+ Year Low.  Where It Goes From Here.
```

Supervised output:

```text
So the public markets are in tumult.  Many SaaS and Cloud leaders are down more than 50% from their all-time highs. But Covid did create a lot of artificial demand for Cloud products, especially the lockdown phase.  The boosts Zoom (can’t go to the office anymore), Shopify (can’t go to a store anymore) were real, but could never be sustained.  It makes sense the “Covid Boost” is over, and that there would be a hangover.  And indeed there is today!   A Covid Hangover in SaaS stocks.
It’s been a rough day – and 6 months – in public tech land.
This is just starting to roll through the private markets and is going to make a bumpy rest of the year. Buckle up.
pic.twitter.com/JNnzizB82v
— Byron Deeter (@bdeeter)
May 5, 2022
But what matters most for founders? Ultimately — revenue multiples.
```

Direct-pack tokens: prompt 75, supervised 202, total 277, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 277, "prefix_tokens": 75, "supervised_tokens": 202, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_continuation

Record `continued_sft_pass2:article_continuation:1637`. Line 1637. Kind `continuation`. Medium `blog`.

User message:

```text
Continue this blog post in the style of Jason Lemkin about: The First 2000 Attendees for SaaStr Europa are Coming From 70+ Countries!. Previous section ending: "70+ Countries!"
```

Supervised output:

```text
The list is below.  U.K. is #1 (and #1 in SaaS in Europe), Spain–the host country–is #2, and the Netherlands at #4 is overperforming!
And 25 are already coming from Ukraine!
We’re proud to already have donated $50k as part of the 1K Pledge and look forward to donating about another $50k from ticket sales.
```

Direct-pack tokens: prompt 77, supervised 86, total 163, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 163, "prefix_tokens": 77, "supervised_tokens": 86, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_x

Record `continued_sft_pass2:context_free_x:281`. Line 281. Kind `complete_short`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

Supervised output:

```text
"While VC investment was up dramatically, the VC market saw a continued decline in the volume of deals"
```

Direct-pack tokens: prompt 53, supervised 21, total 74, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 74, "prefix_tokens": 53, "supervised_tokens": 21, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_linkedin

Record `continued_sft_pass2:context_free_linkedin:291`. Line 291. Kind `complete_short`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway
```

Supervised output:

```text
Palantir just posted 39% YoY growth in Q1 2025 - a stunning turnaround from the 13% growth trough of 2023. The greatest turn-around in the history of B2B. #1: The deceleration was brutal: From 49% growth in early 2021 to just 13% in Q2 2023. For a company that spent 20 years building sophisticated data analytics, hitting the low teens felt existential. The market questioned if their complex approach could scale. #2. Then came the AI awakening: Starting late 2023, consistent reacceleration: 19% → 21% → 27% → 30% → 36% → 39%. What changed? While everyone built ChatGPT wrappers, Palantir became the infrastructure layer that makes AI actually useful in large orgs. #3: The numbers are staggering: ➡️ U.S. commercial revenue: +71% YoY ➡️ $1B annual run rate in commercial ➡️ 769 customers (+39% YoY) ➡️ $810M commercial TCV (+239% YoY) ➡️ Rule of 40 score: 83% (39% growth + 44% margin) This is stunning B2B performance at scale. #4: Why this reacceleration is different: 1️⃣ Product-market fit 2.0 - their "over-engineered" complexity became a feature in the AI era 2️⃣ Commercial breakthrough after years as gov contractor 3️⃣ 5x faster deployments (some customers up in "mere hours") 4️⃣ Network effects finally kicking in 5/7 #5: Key lesson: Platform thinking pays off. Palantir spent 15+ years building capabilities that seemed ahead of their time. When AI made those capabilities essential, 
...[truncated in the markdown view, 1792 characters in the JSONL record]
```

Direct-pack tokens: prompt 53, supervised 469, total 522, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 522, "prefix_tokens": 53, "supervised_tokens": 469, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_x

Record `continued_sft_pass2:topic_conditioned_x:284`. Line 284. Kind `complete_short`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: AI in B2B software
```

Supervised output:

```text
Want to know all of our AI Agents?

Check them all out here -> 
http://SaaStr.ai/agents
```

Direct-pack tokens: prompt 54, supervised 25, total 79, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 79, "prefix_tokens": 54, "supervised_tokens": 25, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_linkedin

Record `continued_sft_pass2:topic_conditioned_linkedin:292`. Line 292. Kind `complete_short`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: AI in B2B software
```

Supervised output:

```text
Palantir just posted 39% YoY growth in Q1 2025 - a stunning turnaround from the 13% growth trough of 2023. The greatest turn-around in the history of B2B. #1: The deceleration was brutal: From 49% growth in early 2021 to just 13% in Q2 2023. For a company that spent 20 years building sophisticated data analytics, hitting the low teens felt existential. The market questioned if their complex approach could scale. #2. Then came the AI awakening: Starting late 2023, consistent reacceleration: 19% → 21% → 27% → 30% → 36% → 39%. What changed? While everyone built ChatGPT wrappers, Palantir became the infrastructure layer that makes AI actually useful in large orgs. #3: The numbers are staggering: ➡️ U.S. commercial revenue: +71% YoY ➡️ $1B annual run rate in commercial ➡️ 769 customers (+39% YoY) ➡️ $810M commercial TCV (+239% YoY) ➡️ Rule of 40 score: 83% (39% growth + 44% margin) This is stunning B2B performance at scale. #4: Why this reacceleration is different: 1️⃣ Product-market fit 2.0 - their "over-engineered" complexity became a feature in the AI era 2️⃣ Commercial breakthrough after years as gov contractor 3️⃣ 5x faster deployments (some customers up in "mere hours") 4️⃣ Network effects finally kicking in 5/7 #5: Key lesson: Platform thinking pays off. Palantir spent 15+ years building capabilities that seemed ahead of their time. When AI made those capabilities essential, 
...[truncated in the markdown view, 1792 characters in the JSONL record]
```

Direct-pack tokens: prompt 54, supervised 469, total 523, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 523, "prefix_tokens": 54, "supervised_tokens": 469, "prefix_matches": true, "equals_direct_plus_answer": true}.

Absent from this file: qa, persona_profile, medium_guidance, style_examples, dense_retrieval, content_realization, required_facts, distractors, missing_information, graph_propositions, combined_context, counterfactual, context_exercise, undifferentiated_style.

## Fresh joint SFT, first curriculum

EXP-20261201-005. New LoRA from the pinned base. Not promoted.

Path `experiments/EXP-20261201-005-joint-curriculum/raw/joint.jsonl`. Rows: 6266. SHA-256: `f70f8dc2bbe81a08d891961576b2c46afa93898c9dbf92c44edfc1740a372b81`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 2999 |
| dear_saastr | 0 |
| qa | 0 |
| article_opening | 0 |
| article_continuation | 0 |
| context_free_x | 845 |
| context_free_linkedin | 457 |
| topic_conditioned_x | 205 |
| topic_conditioned_linkedin | 151 |
| persona_profile | 0 |
| medium_guidance | 0 |
| style_examples | 0 |
| dense_retrieval | 0 |
| content_realization | 1728 |
| required_facts | 0 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 0 |
| counterfactual | 144 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

Rows whose output string equals the context-free persona row with the same group id and medium: {"realization": {"identical": 1106, "compared": 1728}}

### complete_blog

Record `fresh_joint_005:complete_blog:1`. Line 1. Kind `persona`. Medium `None`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 63, supervised 528, total 591, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 591, "prefix_tokens": 63, "supervised_tokens": 528, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_x

Record `fresh_joint_005:context_free_x:16`. Line 16. Kind `persona`. Medium `None`.

User message:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

Supervised output:

```text
Assume that the person on the other side is good, smart, well meaning, and hard working.-- 
@crazyfoo
 (Video) 
http://buff.ly/2cIHZ6U
```

Direct-pack tokens: prompt 53, supervised 42, total 95, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 95, "prefix_tokens": 53, "supervised_tokens": 42, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_linkedin

Record `fresh_joint_005:context_free_linkedin:19`. Line 19. Kind `persona`. Medium `None`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway
```

Supervised output:

```text
"The SaaS of 2021 isn't dead ... but it's dying. It's geriatric. But B2B software is on fire. It's growing faster than ever. There is huge budget for AI efficiency, for replacing humans in roles. They are conflicting currents. It can seem to some like the worst time in B2B, and to others, the best of times -- by far."
```

Direct-pack tokens: prompt 53, supervised 83, total 136, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 136, "prefix_tokens": 53, "supervised_tokens": 83, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_x

Record `fresh_joint_005:topic_conditioned_x:29`. Line 29. Kind `topic`. Medium `None`.

User message:

```text
Write an X post in the style of Jason Lemkin about: fundraising
```

Supervised output:

```text
I constantly underestimate the damage a bad investor syndicate can do

The damage can seem subtle, and even invisible at first

If nothing else, if you can, try to find investors your prior investors are proud to work with

It only helps

And you need all the help you can get
```

Direct-pack tokens: prompt 49, supervised 60, total 109, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 109, "prefix_tokens": 49, "supervised_tokens": 60, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_linkedin

Record `fresh_joint_005:topic_conditioned_linkedin:20`. Line 20. Kind `topic`. Medium `None`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: AI in B2B software
```

Supervised output:

```text
"The SaaS of 2021 isn't dead ... but it's dying. It's geriatric. But B2B software is on fire. It's growing faster than ever. There is huge budget for AI efficiency, for replacing humans in roles. They are conflicting currents. It can seem to some like the worst time in B2B, and to others, the best of times -- by far."
```

Direct-pack tokens: prompt 54, supervised 83, total 137, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 137, "prefix_tokens": 54, "supervised_tokens": 83, "prefix_matches": true, "equals_direct_plus_answer": true}.

### content_realization

Record `fresh_joint_005:content_realization:2`. Line 2. Kind `realization`. Medium `None`.

System message:

```text
Target-derived content realization. These figures were read from the training post. They are not independent retrieval.
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air Required figures, which the post must contain: 100%.
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 95, supervised 528, total 623, inside 2048: True, BOS count 1.

### counterfactual

Record `fresh_joint_005:counterfactual:6051`. Line 6051. Kind `counterfactual`. Medium `None`.

System message:

```text
Capability exercise. This is not Jason Lemkin's writing.
```

User message:

```text
Write the capability answer, not a blog post. Use only this record: Halden Meter; ARR $3 million; customers 20; month March 2020. Skeleton: brief.
```

Supervised output:

```text
Halden Meter closed the period at $3 million ARR with 20 customers.
```

Direct-pack tokens: prompt 86, supervised 18, total 104, inside 2048: True, BOS count 1.

Absent from this file: dear_saastr, qa, article_opening, article_continuation, persona_profile, medium_guidance, style_examples, dense_retrieval, required_facts, distractors, missing_information, graph_propositions, combined_context, context_exercise, undifferentiated_style.

## Fresh joint SFT, targeted curriculum

EXP-20261201-006. New LoRA from the pinned base. Step 120 is the parent of the later coverage runs.

Path `experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl`. Rows: 5778. SHA-256: `00d1bb8b840b3f37d2c1654350ff2f493a52ee965de354c6880bdcefd1238c31`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 2246 |
| dear_saastr | 277 |
| qa | 37 |
| article_opening | 1024 |
| article_continuation | 658 |
| context_free_x | 977 |
| context_free_linkedin | 457 |
| topic_conditioned_x | 1 |
| topic_conditioned_linkedin | 53 |
| persona_profile | 0 |
| medium_guidance | 950 |
| style_examples | 436 |
| dense_retrieval | 0 |
| content_realization | 950 |
| required_facts | 996 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 1244 |
| counterfactual | 46 |
| context_exercise | 48 |
| undifferentiated_style | 0 |

Rows whose output string equals the context-free persona row with the same group id and medium: {"counterfactual": {"identical": 0, "compared": 46}, "guided": {"identical": 681, "compared": 702}, "realization": {"identical": 915, "compared": 950}, "style": {"identical": 420, "compared": 436}}

Most common short social prompts in this file:

- 682 rows: Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
- 290 rows: Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway

### complete_blog

Record `fresh_joint_006:complete_blog:1`. Line 1. Kind `persona`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 63, supervised 528, total 591, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 591, "prefix_tokens": 63, "supervised_tokens": 528, "prefix_matches": true, "equals_direct_plus_answer": true}.

### dear_saastr

Record `fresh_joint_006:dear_saastr:9`. Line 9. Kind `persona`. Medium `dear_saastr`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr: How Old is “Too Old” To Start a SaaS Startup?
```

Supervised output:

```text
Dear SaaStr: How old is too old to start a startup?
IMHE it’s about a state of mind.
Let me try to add some practical answers:
1. First, you need to give it a full 24 month commitment to hit Initial Traction. 6 months isn’t enough. 12 isn’t
.
It’s going to take you 9-12 months just to get the product right. And another 6-12 to get any material revenues.
>> Can you “afford” to commit for 24 months just to get to Something? If not, you are too “old”. Even if you are just 22.
Slack went from $0 to $12m in ’14. But it wasn’t founded on 1/1/14. It took them a year to get an MSP. And it was really founded as a very different company many years earlier:
​
And you might not be Slack.
In any event, 12 months won’t cut it.
More here:
If You’re Going to Do a SaaS Start-Up … You Have to Give it 24 Months – SaaStr
2. You have to be able to commit to 8,760 hours a year. 24 x 365. Not to being on Zoom / Slack or in the office 14-hour days.
That’s not really necessary. But to obsessively thinking, worrying, futzing, stressing about how to do The Impossible. Every. Single. Moment of the day.
> If you don’t have the mental bandwidth — you are too “old”.
3. You have to have Zero Optionality. At least, you do to go big. This is perhaps most important. If you maintain optionality, it never really scales
.
“I’ll try for a while and go back to Google if it doesn’t work.” or “I’ll do a lot of consulti
...[truncated in the markdown view, 2359 characters in the JSONL record]
```

Direct-pack tokens: prompt 67, supervised 638, total 705, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 705, "prefix_tokens": 67, "supervised_tokens": 638, "prefix_matches": true, "equals_direct_plus_answer": true}.

### qa

Record `fresh_joint_006:qa:274`. Line 274. Kind `persona`. Medium `qa`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: One Reason to Maybe Run Office 365, Not Google Workplace
```

Supervised output:

```text
Q: Do a sizable number of startups use Microsoft 365?
Most startups I work with run on Google Workplace / GSuite. It’s truly Cloud-native, it integrates slickly with the rest of their Google life, and most startups tend to use Gmail already in general and in their personal lives.
But … perhaps they should be running Microsoft 365 instead. Not because it’s better. But because most of their customers are probably running it:
Okta Businesses @ Work 2021
Google Workplace is big, but 365 is much, much bigger.
If you want to understand your customers, it helps to walk a mile in their shoes.
```

Direct-pack tokens: prompt 60, supervised 131, total 191, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 191, "prefix_tokens": 60, "supervised_tokens": 131, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_opening

Record `fresh_joint_006:article_opening:7`. Line 7. Kind `persona`. Medium `opening`.

User message:

```text
Write only the opening section, in the style of Jason Lemkin, of a blog post about: 10 Learnings from Anjali Sud, CEO of Vimeo on How to Do Self-Service and Enterprise Right.
```

Supervised output:

```text
We recently had a chance to catch up with Anjali Sud, CEO of Vimeo.  After a 16 year journey, Vimeo recently IPO’d at $330m+ in ARR, growing a stunning 56%! (!).  More on that
here
.
The conversation was great, and we went especially deep on how to run a business that has both a large self-serve component, and a free edition … and a fast-growing enterprise business as well.  Vimeo just hired their first sales rep 3 years ago to spearhead $20k+ deals … and now they have 100 reps, and are on track to double that headcount.
My Top 10 Learnings:
#1.  Lean In Early With a Strong Lead on International Expansion — Even Now
.  50% of Vimeo’s revenue is international.  Anjali’s top learning on going global is to lead in with a great GM and a small team in each key geo.  Even in this distributed age, it’s critical to have local leaders tailoring the product and owning the customer relationship.  That’s as important now as ever.
#2.  If You Want to Do Free, Self-Serve, and Enterprise Well — You Have to Leave Some Money on the Table
.  Those of us who have run companies that do free, self-serve, and sales-driven all get this tension.  Sales wants to monetize accounts fast.  But if you do so, you cut off part of your long tail, and your pool of advocates.  Anjali is staying patient here.
```

Direct-pack tokens: prompt 79, supervised 325, total 404, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 404, "prefix_tokens": 79, "supervised_tokens": 325, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_continuation

Record `fresh_joint_006:article_continuation:30`. Line 30. Kind `persona`. Medium `continuation`.

User message:

```text
Continue this blog post in the style of Jason Lemkin about: Why Some of the Worst Fundraising Advice Comes From Your Existing Investors. Previous section ending: "Maybe less so."
```

Supervised output:

```text
You can even get conflicting advice from VCs in the exact same board meeting.  You might hear keep the burn rate low, but if they also want to increase your ownership, they may push for you to raise more from the insiders … at the exact same board meeting.  Which is it?  Spend less?  Or spend more?
The biases creep up in many places:  What terms are fair? How much should you raise? When?
I recently coached a founder of a rocketship raising the capital they needed at a $700m valuation where the seed investors told them to turn down all the term sheets they got because of a liquidation preference.  Was this right for the company?  Or right for the seed investors?  Or even right for anyone?  Just an example.
Yes, get tons of fundraising advice from your existing VCs and investors. They all have great experience.
Just realize 100% of it will be … biased.
```

Direct-pack tokens: prompt 71, supervised 204, total 275, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 275, "prefix_tokens": 71, "supervised_tokens": 204, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_x

Record `fresh_joint_006:context_free_x:14`. Line 14. Kind `persona`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

Supervised output:

```text
Assume that the person on the other side is good, smart, well meaning, and hard working.-- 
@crazyfoo
 (Video) 
http://buff.ly/2cIHZ6U
```

Direct-pack tokens: prompt 53, supervised 42, total 95, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 95, "prefix_tokens": 53, "supervised_tokens": 42, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_linkedin

Record `fresh_joint_006:context_free_linkedin:15`. Line 15. Kind `persona`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway
```

Supervised output:

```text
"The SaaS of 2021 isn't dead ... but it's dying. It's geriatric. But B2B software is on fire. It's growing faster than ever. There is huge budget for AI efficiency, for replacing humans in roles. They are conflicting currents. It can seem to some like the worst time in B2B, and to others, the best of times -- by far."
```

Direct-pack tokens: prompt 53, supervised 83, total 136, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 136, "prefix_tokens": 53, "supervised_tokens": 83, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_x

Record `fresh_joint_006:topic_conditioned_x:1054`. Line 1054. Kind `topic`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: differences in price negotiation approaches between financial-first VCs and seed/operator-first VCs
```

Supervised output:

```text
Financial-first VCs often feel a strong need now to get a low price

Many seed and operator-first VCs feel a strong need instead to just feel good about the price

It is OK to not play games and just ask what they would feel good about
```

Direct-pack tokens: prompt 64, supervised 53, total 117, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 117, "prefix_tokens": 64, "supervised_tokens": 53, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_linkedin

Record `fresh_joint_006:topic_conditioned_linkedin:38`. Line 38. Kind `topic`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: effectiveness of classic B2B GTM playbooks in AI companies
```

Supervised output:

```text
So many folks think the “Old 2021 GTM Playbook is Dead”. Email is dead. Outbound is dead. Etc. Well, actually it’s not. In fact — it’s more than Alive and Well. All the top AI companies are using those same playbooks. The problem is You. What the fastest growing start-ups are still doing today: - Events (their own, & third party) - Webinars - Outbound (yes, if anyone wants to buy your product, it works) - Brand (lots of it. Why are the CEOs of top AI start-ups … everywhere?) - Inside Sales. Many top AI companies have a strong PLG motion, so they don’t need as big of a sales team. But almost all of them have one. Often run by B2B veterans. It’s not that the classic B2B GTM playbook doesn’t work anymore. It’s that folks don’t really want to buy your product anymore. Those AI native companies growing at insane rates >do< have insane inbound demand. In many cases, at a scale we’ve never seen before. That is different. But they are supporting that demand with variants of the classic GTM playbooks, often run by the same folks that have run them before. Tough but True. It’s not the playbook. It’s You. Time to make big changes.
```

Direct-pack tokens: prompt 61, supervised 280, total 341, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 341, "prefix_tokens": 61, "supervised_tokens": 280, "prefix_matches": true, "equals_direct_plus_answer": true}.

### medium_guidance

Record `fresh_joint_006:medium_guidance:2`. Line 2. Kind `guided`. Medium `blog`.

System message:

```text
Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.
Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 129, supervised 528, total 657, inside 2048: True, BOS count 1.

### style_examples

Record `fresh_joint_006:style_examples:3`. Line 3. Kind `style`. Medium `blog`.

System message:

```text
Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.
Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.

Optional style example from a different post. Do not copy its sentences or its subject.

Example:
Top Posts: #1. 10+ Signs of a Mediocre Hire #2. Has Quitting Culture Now Crossed Into Founder CEOs? #3. Is SaaS Back? (TL;DR: It Sure Feels Like It) #4. Stay Longer. But Also — Quit Faster. #5. 83% Percent of You Haven’t Gotten AI SDRs to Work … Yet Top Vids and Pods: #1: “How to Successfully Bring AI Products to Market at Scale with GitHub’s CRO” #2. How to
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 261, supervised 528, total 789, inside 2048: True, BOS count 1.

### content_realization

Record `fresh_joint_006:content_realization:5`. Line 5. Kind `realization`. Medium `blog`.

System message:

```text
Target-derived content realization. These figures were read from the training post. They are not independently retrieved evidence.
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: The Virtues and Opportunities in Being #2

The post must include these figures from the source note: $2B; $5 billion; $1b.
```

Supervised output:

```text
If you are #2 in a space,
Keep the burn rate down.
Sometimes, the best M&A is for #2.
They can't afford #1.  Or #1 isn't for sale.

I used to hate the idea of “power laws”. That the advantages of being #1 compound over time. It seemed to turn all startups into just numbers on a graph.
But has time has gone on, I’ve learned it’s often right. Just look at Zoom’s incredible run to dominate an existing category. Being #1 in a category often takes 80%-90% of the value and benefits. Ditto with Shopify.
Except … except when it doesn’t:
Except, e.g., where Squarespace and Wix are both billion+ companies
. Doing sort of kind of the exact same thing.
Except when Salesloft and Outreach both are winning in the same space
, each with dominant market share, and Salesloft already with a $2B+ partial exit.
Except when Asana and Monday and Smartsheet are all worth $5 billion+
Except when Mailchimp can do $1b in ARR and be worth $10 billion+ , but you turn around and Klaviyo is also worth almost $10 billion doing an e-commerce specific version of email marketing.
When in a large space, segments alone can be huge.
And in fact, it turns out, in some cases, there are some advantages to being #2. At least, there is a playbook that you can run that #1 can’t.
And if you’re #2
and
growing faster than #1, then that’s still a pretty strong place to be. Given enough time, you just might catch them. Or at 
...[truncated in the markdown view, 5345 characters in the JSONL record]
```

Direct-pack tokens: prompt 102, supervised 1368, total 1470, inside 2048: True, BOS count 1.

### required_facts

Record `fresh_joint_006:required_facts:5`. Line 5. Kind `realization`. Medium `blog`.

System message:

```text
Target-derived content realization. These figures were read from the training post. They are not independently retrieved evidence.
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: The Virtues and Opportunities in Being #2

The post must include these figures from the source note: $2B; $5 billion; $1b.
```

Supervised output:

```text
If you are #2 in a space,
Keep the burn rate down.
Sometimes, the best M&A is for #2.
They can't afford #1.  Or #1 isn't for sale.

I used to hate the idea of “power laws”. That the advantages of being #1 compound over time. It seemed to turn all startups into just numbers on a graph.
But has time has gone on, I’ve learned it’s often right. Just look at Zoom’s incredible run to dominate an existing category. Being #1 in a category often takes 80%-90% of the value and benefits. Ditto with Shopify.
Except … except when it doesn’t:
Except, e.g., where Squarespace and Wix are both billion+ companies
. Doing sort of kind of the exact same thing.
Except when Salesloft and Outreach both are winning in the same space
, each with dominant market share, and Salesloft already with a $2B+ partial exit.
Except when Asana and Monday and Smartsheet are all worth $5 billion+
Except when Mailchimp can do $1b in ARR and be worth $10 billion+ , but you turn around and Klaviyo is also worth almost $10 billion doing an e-commerce specific version of email marketing.
When in a large space, segments alone can be huge.
And in fact, it turns out, in some cases, there are some advantages to being #2. At least, there is a playbook that you can run that #1 can’t.
And if you’re #2
and
growing faster than #1, then that’s still a pretty strong place to be. Given enough time, you just might catch them. Or at 
...[truncated in the markdown view, 5345 characters in the JSONL record]
```

Direct-pack tokens: prompt 102, supervised 1368, total 1470, inside 2048: True, BOS count 1.

### combined_context

Record `fresh_joint_006:combined_context:3`. Line 3. Kind `style`. Medium `blog`.

System message:

```text
Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.
Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.

Optional style example from a different post. Do not copy its sentences or its subject.

Example:
Top Posts: #1. 10+ Signs of a Mediocre Hire #2. Has Quitting Culture Now Crossed Into Founder CEOs? #3. Is SaaS Back? (TL;DR: It Sure Feels Like It) #4. Stay Longer. But Also — Quit Faster. #5. 83% Percent of You Haven’t Gotten AI SDRs to Work … Yet Top Vids and Pods: #1: “How to Successfully Bring AI Products to Market at Scale with GitHub’s CRO” #2. How to
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 261, supervised 528, total 789, inside 2048: True, BOS count 1.

### counterfactual

Record `fresh_joint_006:counterfactual:5685`. Line 5685. Kind `counterfactual`. Medium `blog`.

System message:

```text
Counterfactual edit of a training post. The required figure replaces the original figure. This is not retrieved evidence and the target is no longer an unedited author post.
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: How Cheap a Product Can You Have And Still Have Salespeople?

Use this supplied figure, not the original figure: $246m.
```

Supervised output:

```text
One question I struggled with a lot in the early days was what price points supported inside sales reps.  It was clear to me that our freemium offering, priced at from $0 to $19/month, couldn’t really support a traditional inside sales team.  And it became clear to me that five-figure or larger ACV deals could clearly support an inside sales team, once I handed those off to sales.
But how low can you go?  Can you really sustain a sales team around a $299/mo product?  A $2000 ACV?  What about a $199 or even a $99/mo price point?
Different companies will have different experiences.  But here’s what I learned.  And do it right, and you can go pretty low.
First, at the low end of the market, there are 2 types of sales:  “Real” sales with demos, leads, a sales process … and 1-Call-To-Close.
And sometimes even, chat-driven sales.
The latter is basically sophisticated customer support IMHO, but done by revenue-focused professionals.  Customer calls in, willing to buy on that call, with a few questions.  Switch out a support-focused CSR and put in an entry-level sales rep, and assuming you have enough of these 1-Calls-To-Close, this rep will become profitable.  But this is a minor case in my experience, though worth doing once you have the volume.
The more interesting question is how low a price point you can go with True Inside Sales.  I.e., the customer inbounds as a lead.  They may 
...[truncated in the markdown view, 6440 characters in the JSONL record]
```

Direct-pack tokens: prompt 109, supervised 1661, total 1770, inside 2048: True, BOS count 1.

### context_exercise

Record `fresh_joint_006:context_exercise:5731`. Line 5731. Kind `capability`. Medium `record`.

System message:

```text
Context exercise. Not Jason Lemkin's writing. Follow only the supplied record.
```

User message:

```text
Record the ARR only. Moth Lane finished at $4 million ARR. Office: Boise.
```

Supervised output:

```text
Moth Lane: $4 million ARR.
```

Direct-pack tokens: prompt 70, supervised 10, total 80, inside 2048: True, BOS count 1.

Absent from this file: persona_profile, dense_retrieval, distractors, missing_information, graph_propositions, undifferentiated_style.

## Full coverage SFT

Packed to 14,525 rows at 2,048 tokens. Interleaved SFT reused this curriculum and did not write a second JSONL.

Path `experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl`. Rows: 14547. SHA-256: `bf25b2f203d78be2e857fbfd78bbe625393b49c9cd11af9eeb9a6542420351bc`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 1968 |
| dear_saastr | 220 |
| qa | 29 |
| article_opening | 1024 |
| article_continuation | 658 |
| context_free_x | 8591 |
| context_free_linkedin | 539 |
| topic_conditioned_x | 1318 |
| topic_conditioned_linkedin | 200 |
| persona_profile | 0 |
| medium_guidance | 950 |
| style_examples | 436 |
| dense_retrieval | 399 |
| content_realization | 120 |
| required_facts | 120 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 368 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

Rows whose output string equals the context-free persona row with the same group id and medium: {"dense": {"identical": 380, "compared": 399}, "guided": {"identical": 670, "compared": 702}, "realization": {"identical": 113, "compared": 120}, "style": {"identical": 412, "compared": 436}}

Most common short social prompts in this file:

- 8356 rows: Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
- 446 rows: Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway

### complete_blog

Record `coverage_sft:complete_blog:1`. Line 1. Kind `persona`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 63, supervised 528, total 591, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 591, "prefix_tokens": 63, "supervised_tokens": 528, "prefix_matches": true, "equals_direct_plus_answer": true}.

### dear_saastr

Record `coverage_sft:dear_saastr:8`. Line 8. Kind `persona`. Medium `dear_saastr`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr: How Old is “Too Old” To Start a SaaS Startup?
```

Supervised output:

```text
Dear SaaStr: How old is too old to start a startup?
IMHE it’s about a state of mind.
Let me try to add some practical answers:
1. First, you need to give it a full 24 month commitment to hit Initial Traction. 6 months isn’t enough. 12 isn’t
.
It’s going to take you 9-12 months just to get the product right. And another 6-12 to get any material revenues.
>> Can you “afford” to commit for 24 months just to get to Something? If not, you are too “old”. Even if you are just 22.
Slack went from $0 to $12m in ’14. But it wasn’t founded on 1/1/14. It took them a year to get an MSP. And it was really founded as a very different company many years earlier:
​
And you might not be Slack.
In any event, 12 months won’t cut it.
More here:
If You’re Going to Do a SaaS Start-Up … You Have to Give it 24 Months – SaaStr
2. You have to be able to commit to 8,760 hours a year. 24 x 365. Not to being on Zoom / Slack or in the office 14-hour days.
That’s not really necessary. But to obsessively thinking, worrying, futzing, stressing about how to do The Impossible. Every. Single. Moment of the day.
> If you don’t have the mental bandwidth — you are too “old”.
3. You have to have Zero Optionality. At least, you do to go big. This is perhaps most important. If you maintain optionality, it never really scales
.
“I’ll try for a while and go back to Google if it doesn’t work.” or “I’ll do a lot of consulti
...[truncated in the markdown view, 2359 characters in the JSONL record]
```

Direct-pack tokens: prompt 67, supervised 638, total 705, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 705, "prefix_tokens": 67, "supervised_tokens": 638, "prefix_matches": true, "equals_direct_plus_answer": true}.

### qa

Record `coverage_sft:qa:227`. Line 227. Kind `persona`. Medium `qa`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: One Reason to Maybe Run Office 365, Not Google Workplace
```

Supervised output:

```text
Q: Do a sizable number of startups use Microsoft 365?
Most startups I work with run on Google Workplace / GSuite. It’s truly Cloud-native, it integrates slickly with the rest of their Google life, and most startups tend to use Gmail already in general and in their personal lives.
But … perhaps they should be running Microsoft 365 instead. Not because it’s better. But because most of their customers are probably running it:
Okta Businesses @ Work 2021
Google Workplace is big, but 365 is much, much bigger.
If you want to understand your customers, it helps to walk a mile in their shoes.
```

Direct-pack tokens: prompt 60, supervised 131, total 191, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 191, "prefix_tokens": 60, "supervised_tokens": 131, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_opening

Record `coverage_sft:article_opening:6`. Line 6. Kind `persona`. Medium `opening`.

User message:

```text
Write only the opening section, in the style of Jason Lemkin, of a blog post about: 10 Learnings from Anjali Sud, CEO of Vimeo on How to Do Self-Service and Enterprise Right.
```

Supervised output:

```text
We recently had a chance to catch up with Anjali Sud, CEO of Vimeo.  After a 16 year journey, Vimeo recently IPO’d at $330m+ in ARR, growing a stunning 56%! (!).  More on that
here
.
The conversation was great, and we went especially deep on how to run a business that has both a large self-serve component, and a free edition … and a fast-growing enterprise business as well.  Vimeo just hired their first sales rep 3 years ago to spearhead $20k+ deals … and now they have 100 reps, and are on track to double that headcount.
My Top 10 Learnings:
#1.  Lean In Early With a Strong Lead on International Expansion — Even Now
.  50% of Vimeo’s revenue is international.  Anjali’s top learning on going global is to lead in with a great GM and a small team in each key geo.  Even in this distributed age, it’s critical to have local leaders tailoring the product and owning the customer relationship.  That’s as important now as ever.
#2.  If You Want to Do Free, Self-Serve, and Enterprise Well — You Have to Leave Some Money on the Table
.  Those of us who have run companies that do free, self-serve, and sales-driven all get this tension.  Sales wants to monetize accounts fast.  But if you do so, you cut off part of your long tail, and your pool of advocates.  Anjali is staying patient here.
```

Direct-pack tokens: prompt 79, supervised 325, total 404, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 404, "prefix_tokens": 79, "supervised_tokens": 325, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_continuation

Record `coverage_sft:article_continuation:25`. Line 25. Kind `persona`. Medium `continuation`.

User message:

```text
Continue this blog post in the style of Jason Lemkin about: Why Some of the Worst Fundraising Advice Comes From Your Existing Investors. Previous section ending: "Maybe less so."
```

Supervised output:

```text
You can even get conflicting advice from VCs in the exact same board meeting.  You might hear keep the burn rate low, but if they also want to increase your ownership, they may push for you to raise more from the insiders … at the exact same board meeting.  Which is it?  Spend less?  Or spend more?
The biases creep up in many places:  What terms are fair? How much should you raise? When?
I recently coached a founder of a rocketship raising the capital they needed at a $700m valuation where the seed investors told them to turn down all the term sheets they got because of a liquidation preference.  Was this right for the company?  Or right for the seed investors?  Or even right for anyone?  Just an example.
Yes, get tons of fundraising advice from your existing VCs and investors. They all have great experience.
Just realize 100% of it will be … biased.
```

Direct-pack tokens: prompt 71, supervised 204, total 275, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 275, "prefix_tokens": 71, "supervised_tokens": 204, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_x

Record `coverage_sft:context_free_x:11`. Line 11. Kind `persona`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

Supervised output:

```text
Assume that the person on the other side is good, smart, well meaning, and hard working.-- 
@crazyfoo
 (Video) 
http://buff.ly/2cIHZ6U
```

Direct-pack tokens: prompt 53, supervised 42, total 95, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 95, "prefix_tokens": 53, "supervised_tokens": 42, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_linkedin

Record `coverage_sft:context_free_linkedin:12`. Line 12. Kind `persona`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway
```

Supervised output:

```text
"The SaaS of 2021 isn't dead ... but it's dying. It's geriatric. But B2B software is on fire. It's growing faster than ever. There is huge budget for AI efficiency, for replacing humans in roles. They are conflicting currents. It can seem to some like the worst time in B2B, and to others, the best of times -- by far."
```

Direct-pack tokens: prompt 53, supervised 83, total 136, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 136, "prefix_tokens": 53, "supervised_tokens": 83, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_x

Record `coverage_sft:topic_conditioned_x:4903`. Line 4903. Kind `topic`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: AI adoption
```

Supervised output:

```text
Everyone has an AI strategy. Almost nobody has agents in production. 

That's the gap. 

Get ahead of the pack. Take 1 day our and join 
http://SaaStrDeploy.com '26 — our first-ever AI GTM Agent Summit inside of SaaStr AI 2026. May 12, SF. 

One day. One mission. Deploy your AI agents.  No more excuses.
```

Direct-pack tokens: prompt 50, supervised 86, total 136, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 136, "prefix_tokens": 50, "supervised_tokens": 86, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_linkedin

Record `coverage_sft:topic_conditioned_linkedin:4682`. Line 4682. Kind `topic`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: AI adoption
```

Supervised output:

```text
Not every sponsor should man a booth for three days. If your goal is relationships — not badge scans — the lounge is the better play. The best conversations at SaaStr AI 2026 happen between sessions, not inside the booth footprint. We tripled 1-on-1 meeting space this year because that was the #1 complaint from sponsors. They wanted to close deals, not collect business cards.
```

Direct-pack tokens: prompt 50, supervised 83, total 133, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 133, "prefix_tokens": 50, "supervised_tokens": 83, "prefix_matches": true, "equals_direct_plus_answer": true}.

### medium_guidance

Record `coverage_sft:medium_guidance:2`. Line 2. Kind `guided`. Medium `blog`.

System message:

```text
Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.
Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 129, supervised 528, total 657, inside 2048: True, BOS count 1.

### style_examples

Record `coverage_sft:style_examples:3`. Line 3. Kind `style`. Medium `blog`.

System message:

```text
Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.
Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.

Optional style example from a different post. Do not copy its sentences or its subject.

Example:
Top Posts: #1. 10+ Signs of a Mediocre Hire #2. Has Quitting Culture Now Crossed Into Founder CEOs? #3. Is SaaS Back? (TL;DR: It Sure Feels Like It) #4. Stay Longer. But Also — Quit Faster. #5. 83% Percent of You Haven’t Gotten AI SDRs to Work … Yet Top Vids and Pods: #1: “How to Successfully Bring AI Products to Market at Scale with GitHub’s CRO” #2. How to
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 261, supervised 528, total 789, inside 2048: True, BOS count 1.

### dense_retrieval

Record `coverage_sft:dense_retrieval:14029`. Line 14029. Kind `dense`. Medium `blog`.

System message:

```text
Train-only retrieved note from a different post. Use it only where it agrees with the requested post. Provenance: lemkin_train_only, not target-derived.
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air

Retrieved note:
We’re back!! The first major B2B tech event since … well … since Feb 2020 is here! The 7th SaaStr Annual!! Sep 27-29 in SF Bay Area!! What can we expect? A lot of what has made SaaStr Annual great since 2015. A bunch that is new. As things have changed. All outside + open air. Festival style . The event will be an outdoor event at the San Mateo County Fairgrounds instead of inside a convention center. We’ll take advantage of the incredible SF Peninsula weather in September to leverage the 40+ acres of the fairgrounds for our first-ever festival-style Annual. The main stages will all be outside in giant tents with LED screens, and the limited number of indoor activities (all non-core, e.g. co
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 268, supervised 528, total 796, inside 2048: True, BOS count 1.

### content_realization

Record `coverage_sft:content_realization:14428`. Line 14428. Kind `realization`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: The Virtues and Opportunities in Being #2

Use these supplied figures. Do not invent different figures: $2B; $5 b; $1b; $10 b; $50m; $100m; $1000m; $200m
```

Supervised output:

```text
If you are #2 in a space,
Keep the burn rate down.
Sometimes, the best M&A is for #2.
They can't afford #1.  Or #1 isn't for sale.

I used to hate the idea of “power laws”. That the advantages of being #1 compound over time. It seemed to turn all startups into just numbers on a graph.
But has time has gone on, I’ve learned it’s often right. Just look at Zoom’s incredible run to dominate an existing category. Being #1 in a category often takes 80%-90% of the value and benefits. Ditto with Shopify.
Except … except when it doesn’t:
Except, e.g., where Squarespace and Wix are both billion+ companies
. Doing sort of kind of the exact same thing.
Except when Salesloft and Outreach both are winning in the same space
, each with dominant market share, and Salesloft already with a $2B+ partial exit.
Except when Asana and Monday and Smartsheet are all worth $5 billion+
Except when Mailchimp can do $1b in ARR and be worth $10 billion+ , but you turn around and Klaviyo is also worth almost $10 billion doing an e-commerce specific version of email marketing.
When in a large space, segments alone can be huge.
And in fact, it turns out, in some cases, there are some advantages to being #2. At least, there is a playbook that you can run that #1 can’t.
And if you’re #2
and
growing faster than #1, then that’s still a pretty strong place to be. Given enough time, you just might catch them. Or at 
...[truncated in the markdown view, 5345 characters in the JSONL record]
```

Direct-pack tokens: prompt 101, supervised 1368, total 1469, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1469, "prefix_tokens": 101, "supervised_tokens": 1368, "prefix_matches": true, "equals_direct_plus_answer": true}.

### required_facts

Record `coverage_sft:required_facts:14428`. Line 14428. Kind `realization`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: The Virtues and Opportunities in Being #2

Use these supplied figures. Do not invent different figures: $2B; $5 b; $1b; $10 b; $50m; $100m; $1000m; $200m
```

Supervised output:

```text
If you are #2 in a space,
Keep the burn rate down.
Sometimes, the best M&A is for #2.
They can't afford #1.  Or #1 isn't for sale.

I used to hate the idea of “power laws”. That the advantages of being #1 compound over time. It seemed to turn all startups into just numbers on a graph.
But has time has gone on, I’ve learned it’s often right. Just look at Zoom’s incredible run to dominate an existing category. Being #1 in a category often takes 80%-90% of the value and benefits. Ditto with Shopify.
Except … except when it doesn’t:
Except, e.g., where Squarespace and Wix are both billion+ companies
. Doing sort of kind of the exact same thing.
Except when Salesloft and Outreach both are winning in the same space
, each with dominant market share, and Salesloft already with a $2B+ partial exit.
Except when Asana and Monday and Smartsheet are all worth $5 billion+
Except when Mailchimp can do $1b in ARR and be worth $10 billion+ , but you turn around and Klaviyo is also worth almost $10 billion doing an e-commerce specific version of email marketing.
When in a large space, segments alone can be huge.
And in fact, it turns out, in some cases, there are some advantages to being #2. At least, there is a playbook that you can run that #1 can’t.
And if you’re #2
and
growing faster than #1, then that’s still a pretty strong place to be. Given enough time, you just might catch them. Or at 
...[truncated in the markdown view, 5345 characters in the JSONL record]
```

Direct-pack tokens: prompt 101, supervised 1368, total 1469, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1469, "prefix_tokens": 101, "supervised_tokens": 1368, "prefix_matches": true, "equals_direct_plus_answer": true}.

### combined_context

Record `coverage_sft:combined_context:3`. Line 3. Kind `style`. Medium `blog`.

System message:

```text
Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.
Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.

Optional style example from a different post. Do not copy its sentences or its subject.

Example:
Top Posts: #1. 10+ Signs of a Mediocre Hire #2. Has Quitting Culture Now Crossed Into Founder CEOs? #3. Is SaaS Back? (TL;DR: It Sure Feels Like It) #4. Stay Longer. But Also — Quit Faster. #5. 83% Percent of You Haven’t Gotten AI SDRs to Work … Yet Top Vids and Pods: #1: “How to Successfully Bring AI Products to Market at Scale with GitHub’s CRO” #2. How to
```

User message:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Supervised output:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival style and open air.  SaaStr Annual 2022 will again be on the 40 acre outdoor San Mateo County Fairgrounds, and SaaStr Europa 2022 will have the balance of its activities outside or outside adjacent in open-air spaces.  If you want to stay 100% outdoors and experience both events, you will be able to.
* Temperature scanning — and in general, Don’t Come Sick
.  We’ll do temperature checks of every atte
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Direct-pack tokens: prompt 261, supervised 528, total 789, inside 2048: True, BOS count 1.

Absent from this file: persona_profile, distractors, missing_information, graph_propositions, counterfactual, context_exercise, undifferentiated_style.

## DPO step 579

Beta 0.1, learning rate 5e-7, started from coverage step 3632. Reference log-probabilities were computed on that start checkpoint before the update.

Path `experiments/EXP-20261202-001-writing-convergence/raw/preference_pairs.jsonl`. Rows: 580. SHA-256: `d63190b8e42ebb01fe39ff5923ee60705d016c8d30ae6cd73610c6495576698a`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 340 |
| dear_saastr | 0 |
| qa | 0 |
| article_opening | 0 |
| article_continuation | 0 |
| context_free_x | 141 |
| context_free_linkedin | 58 |
| topic_conditioned_x | 19 |
| topic_conditioned_linkedin | 22 |
| persona_profile | 0 |
| medium_guidance | 0 |
| style_examples | 0 |
| dense_retrieval | 0 |
| content_realization | 40 |
| required_facts | 40 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 40 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

Most common short social prompts in this file:

- 141 rows: Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
- 58 rows: Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway

### complete_blog

Record `dpo_579:complete_blog:4`. Line 4. Kind `persona`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: A 9 Point Checklist for Sales Reps Looking at a New Role
```

Supervised output:

```text
Folks that have only sold with a big brand behind them really struggle without one
Perhaps the #1 reason to not hire sales folks for a while without start-up experience

Strong salespeople fail all the time in new roles.  Good reps, really good reps, that could otherwise do well, and have in the past.
And it feels like it’s happening more often these days, when in tech at least, frictional unemployment approaches 0%.
Why do good reps fail at a new role? Often, they simply pick wrong. And the faster people jump to new roles, and jump around, the higher the odds they may mis-jump.
So here’s a quick 9 point checklist to help you as a sales exec pick better:
It’s important first to understand, do you need to be in an environment with lots of training, systems, process, and micromanagement?
Big Companies, at least some of them, are generally very good at this. Larger, fast-growing start-ups often become excellent at it. Small start-ups are almost always terrible at it. Don’t join a company of less than 100 or maybe even 200 employees if you need this infrastructure. Most of us do.
Pick a price point you know how to sell at
. I’ve seen sales reps great at $20k deals join a start-up with tons of leads but at a $2k price point and fail. And vice-versa.
Pick a sales process you are comfortable with
. Are you good at in-bound? Out-bound? Farming? Account management?
Can you do truly comp
...[truncated in the markdown view, 3606 characters in the JSONL record]
```

Direct-pack tokens: prompt 62, supervised 822, total 884, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 884, "prefix_tokens": 62, "supervised_tokens": 822, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_x

Record `dpo_579:context_free_x:1`. Line 1. Kind `persona`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

Supervised output:

```text
My answer to After signing a term sheet with a startup accelerator, I would like to refuse giving up equity in excha… 
http://qr.ae/NjyMp
```

Direct-pack tokens: prompt 53, supervised 36, total 89, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 89, "prefix_tokens": 53, "supervised_tokens": 36, "prefix_matches": true, "equals_direct_plus_answer": true}.

### context_free_linkedin

Record `dpo_579:context_free_linkedin:53`. Line 53. Kind `persona`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway
```

Supervised output:

```text
The CEO in a startup probably won't ask you to do many things if you aren't their direct report When they do though, try to do what they ask you to do They probably won't say anything if you don't. But they won't forget. It is sort of a mini-test to see if you can be an owner.
```

Direct-pack tokens: prompt 53, supervised 69, total 122, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 122, "prefix_tokens": 53, "supervised_tokens": 69, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_x

Record `dpo_579:topic_conditioned_x:10`. Line 10. Kind `topic`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: startup hiring
```

Supervised output:

```text
Hiring anyone in 2020??

Grab a 
http://SaaStrAnnual.com Recruiting Sponsorship!!

2020 Annual Recruiting Faire in partnership with @Hired_HQ
```

Direct-pack tokens: prompt 50, supervised 39, total 89, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 89, "prefix_tokens": 50, "supervised_tokens": 39, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_linkedin

Record `dpo_579:topic_conditioned_linkedin:2`. Line 2. Kind `topic`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: AI adoption
```

Supervised output:

```text
New!! Perplexity CBO Dmitry Shevelenko + Sam Blond on AI in Sales: 🏃‍♀️You Must Move Much Faster 🚀 - No excuse to not be moving much faster than 12 months ago - Every question you'd ask in a meeting you can just ask an AI in advance. No excuses. - No excuses to be doing discovery in real-time. You should know well before the meeting how to close them. - You should know all the challenges your customers are facing >before< the first meeting. - Your competitors are also moving much faster. - Time you save with AI should let you go much, much deeper with customers. Much deeper. - Transparency is everything today. Can't hide with AI.
```

Direct-pack tokens: prompt 50, supervised 151, total 201, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 201, "prefix_tokens": 50, "supervised_tokens": 151, "prefix_matches": true, "equals_direct_plus_answer": true}.

### content_realization

Record `dpo_579:content_realization:40`. Line 40. Kind `realization`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Shopify is Growing 30% at $11.6 Billion. The Stock is Down -28%. Is Nothing Good Enough Right Now?

Use these supplied figures. Do not invent different figures: $11.6 b; $2 b; $12 b; $378 b; $378 B; $292 b; $248 B; $54 b
```

Supervised output:

```text
Shopify remains on a total tear.  The company just posted:
30% revenue growth at $11.6 billion
$2 billion in free cash flow
GMV accelerating to +29%, and guided Q1 to grow in the low 30s — above what Wall Street expected.
They even announced a $2 billion buyback.
And yet … it’s stock is down 28% so far in 2026. Down 38% from its 52-week high
So what exactly do the markets want here? 30% growth at nearly $12 billion in revenue with 17% free cash flow margins isn’t enough? Accelerating GMV growth at $378 billion isn’t enough? A B2B business nearly doubling isn’t enough?
The honest answer is that Shopify still trades at ~100x earnings and ~73x forward. At some point, even a great business has to grow into its valuation. But the disconnect between the stock and the underlying business has rarely been wider. The numbers below tell the story of one of the strongest businesses in all of B2B + commerce right now — regardless of what the stock does on any given Tuesday.
Let’s pull out the numbers that actually matter for founders:
1. $378 Billion in GMV, Up 29%. And Shopify Now Has Over 14% of US Ecommerce.
This is the number that should stop you in your tracks. Shopify processed $378 billion in gross merchandise volume in 2025, up 29% from $292 billion the year before. And they now command more than 14% of all US ecommerce — and expect further penetration.
That’s not a platform. That’s
...[truncated in the markdown view, 6921 characters in the JSONL record]
```

Direct-pack tokens: prompt 119, supervised 1678, total 1797, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1797, "prefix_tokens": 119, "supervised_tokens": 1678, "prefix_matches": true, "equals_direct_plus_answer": true}.

### required_facts

Record `dpo_579:required_facts:40`. Line 40. Kind `realization`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Shopify is Growing 30% at $11.6 Billion. The Stock is Down -28%. Is Nothing Good Enough Right Now?

Use these supplied figures. Do not invent different figures: $11.6 b; $2 b; $12 b; $378 b; $378 B; $292 b; $248 B; $54 b
```

Supervised output:

```text
Shopify remains on a total tear.  The company just posted:
30% revenue growth at $11.6 billion
$2 billion in free cash flow
GMV accelerating to +29%, and guided Q1 to grow in the low 30s — above what Wall Street expected.
They even announced a $2 billion buyback.
And yet … it’s stock is down 28% so far in 2026. Down 38% from its 52-week high
So what exactly do the markets want here? 30% growth at nearly $12 billion in revenue with 17% free cash flow margins isn’t enough? Accelerating GMV growth at $378 billion isn’t enough? A B2B business nearly doubling isn’t enough?
The honest answer is that Shopify still trades at ~100x earnings and ~73x forward. At some point, even a great business has to grow into its valuation. But the disconnect between the stock and the underlying business has rarely been wider. The numbers below tell the story of one of the strongest businesses in all of B2B + commerce right now — regardless of what the stock does on any given Tuesday.
Let’s pull out the numbers that actually matter for founders:
1. $378 Billion in GMV, Up 29%. And Shopify Now Has Over 14% of US Ecommerce.
This is the number that should stop you in your tracks. Shopify processed $378 billion in gross merchandise volume in 2025, up 29% from $292 billion the year before. And they now command more than 14% of all US ecommerce — and expect further penetration.
That’s not a platform. That’s
...[truncated in the markdown view, 6921 characters in the JSONL record]
```

Direct-pack tokens: prompt 119, supervised 1678, total 1797, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1797, "prefix_tokens": 119, "supervised_tokens": 1678, "prefix_matches": true, "equals_direct_plus_answer": true}.

### combined_context

Record `dpo_579:combined_context:40`. Line 40. Kind `realization`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: Shopify is Growing 30% at $11.6 Billion. The Stock is Down -28%. Is Nothing Good Enough Right Now?

Use these supplied figures. Do not invent different figures: $11.6 b; $2 b; $12 b; $378 b; $378 B; $292 b; $248 B; $54 b
```

Supervised output:

```text
Shopify remains on a total tear.  The company just posted:
30% revenue growth at $11.6 billion
$2 billion in free cash flow
GMV accelerating to +29%, and guided Q1 to grow in the low 30s — above what Wall Street expected.
They even announced a $2 billion buyback.
And yet … it’s stock is down 28% so far in 2026. Down 38% from its 52-week high
So what exactly do the markets want here? 30% growth at nearly $12 billion in revenue with 17% free cash flow margins isn’t enough? Accelerating GMV growth at $378 billion isn’t enough? A B2B business nearly doubling isn’t enough?
The honest answer is that Shopify still trades at ~100x earnings and ~73x forward. At some point, even a great business has to grow into its valuation. But the disconnect between the stock and the underlying business has rarely been wider. The numbers below tell the story of one of the strongest businesses in all of B2B + commerce right now — regardless of what the stock does on any given Tuesday.
Let’s pull out the numbers that actually matter for founders:
1. $378 Billion in GMV, Up 29%. And Shopify Now Has Over 14% of US Ecommerce.
This is the number that should stop you in your tracks. Shopify processed $378 billion in gross merchandise volume in 2025, up 29% from $292 billion the year before. And they now command more than 14% of all US ecommerce — and expect further penetration.
That’s not a platform. That’s
...[truncated in the markdown view, 6921 characters in the JSONL record]
```

Direct-pack tokens: prompt 119, supervised 1678, total 1797, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1797, "prefix_tokens": 119, "supervised_tokens": 1678, "prefix_matches": true, "equals_direct_plus_answer": true}.

Absent from this file: dear_saastr, qa, article_opening, article_continuation, persona_profile, medium_guidance, style_examples, dense_retrieval, distractors, missing_information, graph_propositions, counterfactual, context_exercise, undifferentiated_style.

## DPO step 735

Beta 0.1, learning rate 5e-7, started from interleaved step 3632. Reference log-probabilities were computed on that start checkpoint.

Path `experiments/EXP-20261202-002-interleaved-sft/raw/preference_pairs.jsonl`. Rows: 740. SHA-256: `72a64da981c50197c4c7e8da4fa8d10aaa387879a5134ede455eee8778f1c155`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 320 |
| dear_saastr | 0 |
| qa | 0 |
| article_opening | 40 |
| article_continuation | 0 |
| context_free_x | 0 |
| context_free_linkedin | 0 |
| topic_conditioned_x | 200 |
| topic_conditioned_linkedin | 180 |
| persona_profile | 0 |
| medium_guidance | 5 |
| style_examples | 4 |
| dense_retrieval | 0 |
| content_realization | 40 |
| required_facts | 40 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 40 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

### complete_blog

Record `dpo_735:complete_blog:1`. Line 1. Kind `persona`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: 5 Interesting Learnings from Workday at $6 Billion in ARR
```

Supervised output:

```text
So we’ve done a lot with Workday over the years at SaaStr but haven’t done a deep 5 Interesting Learnings dive.  But we should have.  Workday is one of the iconic enterprise SaaS leaders.
It’s scaling efficiently and impressively.
At a $6 Billion revenue run ($4.5B in SaaS revenue), it’s growing an impressive 22%
with fairly epic operating cash flows of 30% (more on that below).
#1.  9,500 customers at $6B in ARR, so about $600,000 ACV per customer.
That’s enterprise!  And that’s what happens when 50%+ of the Fortune 500 are your customers.
#2.  95% GRR
.  It’s again nice to see a SaaS leader break out GRR, not just NRR.  GRR is revenue retention from existing accounts, including churn but excluding any account expansion.  Workday’s NRR is relatively low, which is probably why it highlights GRR over NRR / NDR.  But in any event, it shows you should aim for 95%+ GRR in your enterprise accounts as well.
#3.  Generating epic free cash flow at 30% of revenues, and $1.6B+ Billion a year in operating cash flow
.  Workday has become a cash engine at scale, as all top SaaS companies should.  Of course, a $6B run-rate is pretty mature.  But it’s still good to see confirmation that 30% of revenue should drop to free-cash flow at scale.  Workday is another example of hitting that goal at scale.
Qualtrics, for example, has 35% margin on its professional services
.  More on that
here
.
#4. 
...[truncated in the markdown view, 3167 characters in the JSONL record]
```

Direct-pack tokens: prompt 62, supervised 803, total 865, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 865, "prefix_tokens": 62, "supervised_tokens": 803, "prefix_matches": true, "equals_direct_plus_answer": true}.

### article_opening

Record `dpo_735:article_opening:9`. Line 9. Kind `persona`. Medium `opening`.

User message:

```text
Write only the opening section, in the style of Jason Lemkin, of a blog post about: Pitchbook:  The Number of Active VCs is Down 62% From Its Peak.  And Down Again in 2024.
```

Supervised output:

```text
Per
@PitchBook
, "25% of the VC investors active last year have paused new investments."
pic.twitter.com/zfEVdPHsNE

So it’s truly strange times in Venture Capital.  Boom and Quiet Bust … at the same time.
On the one hand:
AI is fueling a massive boom in venture investing
,
and a massive resurgence in unicorn and decacorn investing.  From OpenAI to Anthropic to and more, massive amounts of venture capital are flowing into AI.
The top funds keep raising more funds, and investing in many cases quickly
.  The top funds are still “going back to market” and deploying quickly.
YCombinator valuations are higher than ever, and rounds are filled faster than ever
.  Even as they move to 4 batches a year.  YCombinator is just a slice of the startup world.  But it’s such a prominent one, that the fever and fervor to fund YC startups makes everything seem fast and furious.
On the other hand:
IPOs have almost ground to a halt and M&A is way, way down
.  More on that
here
.
Revenue multiples are way down, even as revenues themselves continue to grow
.  The average public SaaS company only trades at around 5x ARR.   It’s hard for VCs to make money at those multiples.  Not impossible, but hard.
```

Direct-pack tokens: prompt 83, supervised 295, total 378, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 378, "prefix_tokens": 83, "supervised_tokens": 295, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_x

Record `dpo_735:topic_conditioned_x:2`. Line 2. Kind `topic`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: sales leadership
```

Supervised output:

```text
"What do you think of a remote VP of Sales?"

"I don't think a remote VPS matters anymore after Covid-19"
```

Direct-pack tokens: prompt 50, supervised 27, total 77, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 77, "prefix_tokens": 50, "supervised_tokens": 27, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_linkedin

Record `dpo_735:topic_conditioned_linkedin:6`. Line 6. Kind `topic`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: AI adoption
```

Supervised output:

```text
This week I did a talk at SaaStr Fund portfolio company Mangomint on what we've learned putting 20+ AI Agents into production for real at SaaStr itself. I was asked "What's the #1 thing I can do to get smart about AI today?" 👉 My answer: Go build a clone of your own app on Replit (or Lovable etc). Literally go into Replit, and try it out. Tell it to build a clone of your own app. "Build me a version of MangoMint that ..." Any B2B app, any SaaS app especially. Of course it won't work 100%. That's OK. But you quickly learn what AI can do in code today this way. See what works, what doesn't, ask the AI agent in Replit to iterate and do more. Watch what you learn. Stop trying to “learn AI”. And start just doing it. This is my best, fastest tip on how to do just that.
```

Direct-pack tokens: prompt 50, supervised 206, total 256, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 256, "prefix_tokens": 50, "supervised_tokens": 206, "prefix_matches": true, "equals_direct_plus_answer": true}.

### medium_guidance

Record `dpo_735:medium_guidance:46`. Line 46. Kind `guided`. Medium `opening`.

User message:

```text
Direct SaaS operator voice in the opening section only.
Write only the opening section, a few hundred words, and end that section cleanly.
Write only the opening section, in the style of Jason Lemkin, of a blog post about: 5 Interesting Learnings from Doximity at $450,000,000 in ARR.
```

Supervised output:

```text
Did you know there is a “LinkedIn for Doctors”?  That is doing $450,000,000 in ARR … growing a fairly mature 18%, but at an insane profitabilty level with a 43% (!) adjusted EBIDTA margin?
Well, there is.
It’s called Doximity and it’s worth $6.5 Billion Dollars
.  That’s 12x ARR even with fairly mature growth.  Why?  Profits.  Lots and lots of profits.
5 Interesting Learnings:
#1.  80% of All U.S. Physicians in Their Network.
This turbocharged Doximity’s growth, but truly hitting 80% of your ecosystem has lead to slowing growth as they approach $500m in ARR.
#2.  290 $100,000+ Customers
.  That’s how they’ve built up to something big.
#3.  Insanely Profitable — At Scale
.  While Doximity was EBITDA positive back in 2019, it really exploded as the business scaled.  Today, it’s on track to generate $181,000,000 in EBITDA in 2023.  Boom!
#4.  The company sells Marketing Solutions and Hiring Solutions — just like LinkedIn, but just for Doctors
.  Marketing contracts are short, typically less than 1 year.  Hiring Solutions deals are usually 1 year at a time.
#5.  NRR has Gone from Insane to Merely Very Good
.   NRR has dropped to a still strong 119% — from an insane 171% in 2021.
```

Direct-pack tokens: prompt 101, supervised 336, total 437, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 437, "prefix_tokens": 101, "supervised_tokens": 336, "prefix_matches": true, "equals_direct_plus_answer": true}.

### style_examples

Record `dpo_735:style_examples:285`. Line 285. Kind `style`. Medium `opening`.

User message:

```text
Direct SaaS operator voice in the opening section only.
Write only the opening section, a few hundred words, and end that section cleanly.

Optional style example from a different post. Do not copy its sentences or its subject.

Example:
And Raised $30 Billion at a $380 Billion Valuation To Boot. So this week Anthropic officially closed its $30 billion Series G — the second-largest private tech round ever, behind only OpenAI’s $40 billion raise — at a $380 billion post-money valuation. That’s up from $183 billion just five months ago in the Series F. But the metrics Anthropic disclosed alongside the raise are what really matter here. Because this
Write only the opening section, in the style of Jason Lemkin, of a blog post about: Only 23% of You Would Pick The Same VCs Again.
```

Supervised output:

```text
So we recently did a SaaStr survey on if folks would pick the same VCs if they have to do it all over again.
The learnings aren’t surprising, but they are interesting:  only 23% would pick the same VCs for sure.
Now there is a lot of nuance beyond this poll.  The relationship between investor and founders should be supportive.  Interests truly are aligned, at least 90% of the time.  But there are frictions.
Many are natural, e.g.:
Some founders are way too wasteful and spend too much, too quickly.
This became commonplace in 2020-2021 and is having an AI fueled renaissance today.
AI startups in fact burn 2x as much as non-AI start-ups, even with smaller teams
.  The “go down with the ship and spend it all” mentality can lead to a lot of friction.
Some founders expect their VCs to bail them out
.  It doesn’t work that way.  A second (and third) check has to be earned.
Some VCs just are way too patronizing
.  Many.  This rubs almost everyone the wrong way.
Some VCs are too manipulative around outcomes
.  Pushing founders to sell, or not sell, or raise more, or not raise more.
Many VCs now are grinfrackers
.  They tell you everything is great, or fine.  No VC wants to be labeled un-founder friendly now.  This leads to tough conversations happening far later than they need to.
```

Direct-pack tokens: prompt 206, supervised 335, total 541, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 541, "prefix_tokens": 206, "supervised_tokens": 335, "prefix_matches": true, "equals_direct_plus_answer": true}.

### content_realization

Record `dpo_735:content_realization:12`. Line 12. Kind `realization`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: 5 Interesting Learnings from WalkMe at $200,000,000 in ARR

Use these supplied figures. Do not invent different figures: $200m; $1m; $1.5m; $100k; $18m; $20m; $200k; $1B
```

Supervised output:

```text
The IPOs sure are a-flyin’ these days in SaaS and Cloud. One of the latest was WalkMe, a tool so many leaders use to help make navigating websites easier and reduce user friction.  WalkMe CEO Dan Adika has also been part of several SaaStr Annuals, and we’re proud to see the IPO now!!
I wanted to do a deeper dive on WalkMe not just because it has IPO’d and hit $200m ARR, but because more than many in this 5 Interesting Learnings series, WalkMe is like “us”.  What I mean is, it looks a lot like many leading SaaS companies.  It’s going upmarket.  Its growth is strong, but it was never crazy Clubhouse strong, just consistently strong, and it took a little while to hit the first $1m in ARR.  Today, at almost $200m ARR, it’s growing 29%+.  And it sells to the same classic customer base most of us do.
So we are all WalkMe. 🙂
5 Interesting Lessons:
#1.  1.5 years to first $1m in ARR
.  Again, like a lot of us.  WalkMe became a $200m+ leader over 10 years, but it took 1.5 years to get to the first $1.5m in ARR.
#2.  Going upmarket is key to growth — customer count is flat
.  WalkMe’s new customer growth is low at $200m ARR, relatively flat at 2,000 customers paying a bit less than $100k each on average.  This is fairly unusual to not see customer count growing at least at half the rate of ARR growth: ” As of December 31, 2019, and 2020 and the three months ended March 31, 2021, we had 1
...[truncated in the markdown view, 5024 characters in the JSONL record]
```

Direct-pack tokens: prompt 110, supervised 1352, total 1462, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1462, "prefix_tokens": 110, "supervised_tokens": 1352, "prefix_matches": true, "equals_direct_plus_answer": true}.

### required_facts

Record `dpo_735:required_facts:12`. Line 12. Kind `realization`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: 5 Interesting Learnings from WalkMe at $200,000,000 in ARR

Use these supplied figures. Do not invent different figures: $200m; $1m; $1.5m; $100k; $18m; $20m; $200k; $1B
```

Supervised output:

```text
The IPOs sure are a-flyin’ these days in SaaS and Cloud. One of the latest was WalkMe, a tool so many leaders use to help make navigating websites easier and reduce user friction.  WalkMe CEO Dan Adika has also been part of several SaaStr Annuals, and we’re proud to see the IPO now!!
I wanted to do a deeper dive on WalkMe not just because it has IPO’d and hit $200m ARR, but because more than many in this 5 Interesting Learnings series, WalkMe is like “us”.  What I mean is, it looks a lot like many leading SaaS companies.  It’s going upmarket.  Its growth is strong, but it was never crazy Clubhouse strong, just consistently strong, and it took a little while to hit the first $1m in ARR.  Today, at almost $200m ARR, it’s growing 29%+.  And it sells to the same classic customer base most of us do.
So we are all WalkMe. 🙂
5 Interesting Lessons:
#1.  1.5 years to first $1m in ARR
.  Again, like a lot of us.  WalkMe became a $200m+ leader over 10 years, but it took 1.5 years to get to the first $1.5m in ARR.
#2.  Going upmarket is key to growth — customer count is flat
.  WalkMe’s new customer growth is low at $200m ARR, relatively flat at 2,000 customers paying a bit less than $100k each on average.  This is fairly unusual to not see customer count growing at least at half the rate of ARR growth: ” As of December 31, 2019, and 2020 and the three months ended March 31, 2021, we had 1
...[truncated in the markdown view, 5024 characters in the JSONL record]
```

Direct-pack tokens: prompt 110, supervised 1352, total 1462, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1462, "prefix_tokens": 110, "supervised_tokens": 1352, "prefix_matches": true, "equals_direct_plus_answer": true}.

### combined_context

Record `dpo_735:combined_context:12`. Line 12. Kind `realization`. Medium `blog`.

User message:

```text
Write a blog post in the style of Jason Lemkin about: 5 Interesting Learnings from WalkMe at $200,000,000 in ARR

Use these supplied figures. Do not invent different figures: $200m; $1m; $1.5m; $100k; $18m; $20m; $200k; $1B
```

Supervised output:

```text
The IPOs sure are a-flyin’ these days in SaaS and Cloud. One of the latest was WalkMe, a tool so many leaders use to help make navigating websites easier and reduce user friction.  WalkMe CEO Dan Adika has also been part of several SaaStr Annuals, and we’re proud to see the IPO now!!
I wanted to do a deeper dive on WalkMe not just because it has IPO’d and hit $200m ARR, but because more than many in this 5 Interesting Learnings series, WalkMe is like “us”.  What I mean is, it looks a lot like many leading SaaS companies.  It’s going upmarket.  Its growth is strong, but it was never crazy Clubhouse strong, just consistently strong, and it took a little while to hit the first $1m in ARR.  Today, at almost $200m ARR, it’s growing 29%+.  And it sells to the same classic customer base most of us do.
So we are all WalkMe. 🙂
5 Interesting Lessons:
#1.  1.5 years to first $1m in ARR
.  Again, like a lot of us.  WalkMe became a $200m+ leader over 10 years, but it took 1.5 years to get to the first $1.5m in ARR.
#2.  Going upmarket is key to growth — customer count is flat
.  WalkMe’s new customer growth is low at $200m ARR, relatively flat at 2,000 customers paying a bit less than $100k each on average.  This is fairly unusual to not see customer count growing at least at half the rate of ARR growth: ” As of December 31, 2019, and 2020 and the three months ended March 31, 2021, we had 1
...[truncated in the markdown view, 5024 characters in the JSONL record]
```

Direct-pack tokens: prompt 110, supervised 1352, total 1462, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 1462, "prefix_tokens": 110, "supervised_tokens": 1352, "prefix_matches": true, "equals_direct_plus_answer": true}.

Absent from this file: dear_saastr, qa, article_continuation, context_free_x, context_free_linkedin, persona_profile, dense_retrieval, distractors, missing_information, graph_propositions, counterfactual, context_exercise, undifferentiated_style.

## Targeted 114-pair social DPO

Beta 0.1, learning rate 2e-7, started from a copy of step 735. The frozen reference is step 735. The original step 735 directory was not the write target.

Path `experiments/EXP-20261202-005-social-topic-dpo/SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl`. Rows: 114. SHA-256: `226ec23bbc301dda970562ec2b110f6bbb5f67676d1ea36de62b2ef07f0b6cd1`.

Category counts. Zero means that category was absent from this file.

| Category | Rows |
|---|---:|
| complete_blog | 0 |
| dear_saastr | 0 |
| qa | 0 |
| article_opening | 0 |
| article_continuation | 0 |
| context_free_x | 0 |
| context_free_linkedin | 0 |
| topic_conditioned_x | 80 |
| topic_conditioned_linkedin | 34 |
| persona_profile | 0 |
| medium_guidance | 0 |
| style_examples | 0 |
| dense_retrieval | 0 |
| content_realization | 0 |
| required_facts | 0 |
| distractors | 0 |
| missing_information | 0 |
| graph_propositions | 0 |
| combined_context | 0 |
| counterfactual | 0 |
| context_exercise | 0 |
| undifferentiated_style | 0 |

Most common short social prompts in this file:

- 1 rows: Write a LinkedIn post in the style of Jason Lemkin about: which decisions a CEO still owns after the board gives advice
- 1 rows: Write a LinkedIn post in the style of Jason Lemkin about: why advice from people already on the cap table can be biased
- 1 rows: Write a LinkedIn post in the style of Jason Lemkin about: why buyers doing the work inside a general model is the risk
- 1 rows: Write an X post in the style of Jason Lemkin about: what a success team is for when growth is the goal
- 1 rows: Write an X post in the style of Jason Lemkin about: what a sales leader owes the board instead of a performance
- 1 rows: Write an X post in the style of Jason Lemkin about: what strong net retention from small customers is worth

### topic_conditioned_x

Record `dpo_114:topic_conditioned_x:4`. Line 4. Kind `None`. Medium `x`.

User message:

```text
Write an X post in the style of Jason Lemkin about: what a success team is for when growth is the goal
```

Supervised output:

```text
"To try grow at top tier rates, your Customer Success team has to make your customers super happy.

Not push them to buy more stuff they aren't ready to buy.  And don't want to buy." with 
@Kellblog
```

Direct-pack tokens: prompt 59, supervised 49, total 108, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 108, "prefix_tokens": 59, "supervised_tokens": 49, "prefix_matches": true, "equals_direct_plus_answer": true}.

### topic_conditioned_linkedin

Record `dpo_114:topic_conditioned_linkedin:1`. Line 1. Kind `None`. Medium `linkedin`.

User message:

```text
Write a LinkedIn post in the style of Jason Lemkin about: which decisions a CEO still owns after the board gives advice
```

Supervised output:

```text
Your board will give you a lot of advice. Some of it right, some of it right later, some of it right never. But the mistakes you will 100% own all by yourself. Never look back and say you did something important just because the board said so ... that you didn't want to do. With one exception: money. If you need more money from your existing investors, they will be 100% right on that. On when they will choose to give you more money.
```

Direct-pack tokens: prompt 59, supervised 102, total 161, inside 2048: True, BOS count 1.
Historical full-string comparison: {"full_tokens": 161, "prefix_tokens": 59, "supervised_tokens": 102, "prefix_matches": true, "equals_direct_plus_answer": true}.

Absent from this file: complete_blog, dear_saastr, qa, article_opening, article_continuation, context_free_x, context_free_linkedin, persona_profile, medium_guidance, style_examples, dense_retrieval, content_realization, required_facts, distractors, missing_information, graph_propositions, combined_context, counterfactual, context_exercise, undifferentiated_style.

## Historical DPO files

### dpo_authentic_base

EXP-20261124 authentic DPO, base-model reference arm.

Path `experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl`. Pairs: 12. SHA-256: `2f5a61a7d9ec07f10838ad233c1f79d8d444b26570ec49412acb209e9fd026ce`. Context-marker rows: 0.

Media: {"(none)": 12}.

Labels: {"(none)": 12}.

Stored kind counts: {"(none)": 12}.

prompt_has_supplied_figures: {"None": 12}.

Context markers inside the prompt string: {}.

Prompt:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr: Can I Convert My Customer Success Managers into Forward Deployed Engineers?
```

Chosen:

```text
Short answer: Only in very specific cases, and it usually means you need to hire a different type of person. Most CSMs aren’t built for FDE work. That’s not a knock on them — they’re doing a completely different job. A CSM manages relationships, mitigates renewal risk, and drives expansion across a portfolio of 8–12 accounts. An FDE embeds with 1–3 customers, writes and debugs workflows, clears deployment blockers daily, and owns whether the AI actually works in production. Those are not the same skill set. They’re barely the same profession. When it can work: You’ve got CSMs with actual engineering backgrounds or deep technical AI domain expertise. These folks can sometimes make the transition into embedded implementation roles. But they’re rare. And even then, you’re usually better off hiring purpose-built FDEs than trying to retrain relationship managers into builders. The economic reality: FDE work is expensive and slow by nature. A single customer deployment can take 30–60+ days o
...[truncated in the markdown view, 2001 characters in the JSONL record]
```

Rejected:

```text
**Dear SaaS Str,**

As we continue to scale our customer success teams, one question that keeps popping up is whether it's possible (and desirable) to convert our customer success managers (CSMs) into forward-deployed engineers. Today, I'll dive into this topic and provide some insights on both sides.

First off, let me acknowledge that there are pros to making this transition:

*   **Improved technical expertise**: By moving CSMs closer to engineering, they gain hands-on experience with your product, deepening their understanding of its inner workings.
*   **Enhanced empathy**: As they're now more familiar with the intricacies of your technology, they can better empathize with customers who encounter issues.
*   **Reducing escalations**: When CSMs have a deeper grasp of the tech, they can troubleshoot problems earlier, reducing the likelihood of customer frustration and escalations to higher-level support channels.

However, converting CSMs into forward-deployed engineers also comes w
...[truncated in the markdown view, 2661 characters in the JSONL record]
```

Reference-related fields stored on the row: {}.

### dpo_authentic_cp250

EXP-20261124 authentic DPO, checkpoint-250 reference arm.

Path `experiments/EXP-20261124-001-authentic-dpo/raw/pairs_checkpoint250.jsonl`. Pairs: 12. SHA-256: `601fff86700be1c67eeb19e80bf7696ba5c32d0ae4d9d21cf872e24af9eb3fa8`. Context-marker rows: 0.

Media: {"(none)": 12}.

Labels: {"(none)": 12}.

Stored kind counts: {"(none)": 12}.

prompt_has_supplied_figures: {"None": 12}.

Context markers inside the prompt string: {}.

Prompt:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr: Can I Convert My Customer Success Managers into Forward Deployed Engineers?
```

Chosen:

```text
Short answer: Only in very specific cases, and it usually means you need to hire a different type of person. Most CSMs aren’t built for FDE work. That’s not a knock on them — they’re doing a completely different job. A CSM manages relationships, mitigates renewal risk, and drives expansion across a portfolio of 8–12 accounts. An FDE embeds with 1–3 customers, writes and debugs workflows, clears deployment blockers daily, and owns whether the AI actually works in production. Those are not the same skill set. They’re barely the same profession. When it can work: You’ve got CSMs with actual engineering backgrounds or deep technical AI domain expertise. These folks can sometimes make the transition into embedded implementation roles. But they’re rare. And even then, you’re usually better off hiring purpose-built FDEs than trying to retrain relationship managers into builders. The economic reality: FDE work is expensive and slow by nature. A single customer deployment can take 30–60+ days o
...[truncated in the markdown view, 2001 characters in the JSONL record]
```

Rejected:

```text
Dear SaaStr: Can I Convert Your CS Team Into Forward-Deployed Engineers?
The short answer is yes.
But not all CS teams are ready for this conversion.  But most can be.
Here’s how to do it right:
First, ask yourself if you really need forward-deployed engineers or just better customer success
I’ve seen founders make two common mistakes here:
They hire “forward-deployed” CSMs who aren’t actually engineers and end up being mediocre at both engineering and CS
This doesn’t work because they’re spread too thin between product knowledge and support
Or they try to convert their existing CSM team directly without building any infrastructure first
This creates chaos when customers start asking technical questions that no one on the CS team knows how to answer
To succeed with forward-deployed engineers, you need three things working together:
A deep understanding of your product architecture
Enough scale where each engineer has dedicated time (at least part-time) focused on deployment
Engineering
...[truncated in the markdown view, 4237 characters in the JSONL record]
```

Reference-related fields stored on the row: {}.

### dpo_content_matched

EXP-20261126 content-matched DPO.

Path `experiments/EXP-20261126-004-dpo-content-matched/raw/pairs.jsonl`. Pairs: 12. SHA-256: `7b06454ed946c3835029b08caa97affd7dd18aa9f31fa18a5361e14931c0c15a`. Context-marker rows: 0.

Media: {"(none)": 12}.

Labels: {"(none)": 12}.

Stored kind counts: {"(none)": 12}.

prompt_has_supplied_figures: {"None": 12}.

Context markers inside the prompt string: {}.

Prompt:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr: Can I Convert My Customer Success Managers into Forward Deployed Engineers?
```

Chosen:

```text
Short answer: Only in very specific cases, and it usually means you need to hire a different type of person. Most CSMs aren’t built for FDE work. That’s not a knock on them — they’re doing a completely different job. A CSM manages relationships, mitigates renewal risk, and drives expansion across a portfolio of 8–12 accounts. An FDE embeds with 1–3 customers, writes and debugs workflows, clears deployment blockers daily, and owns whether the AI actually works in production. Those are not the same skill set. They’re barely the same profession. When it can work: You’ve got CSMs with actual engineering backgrounds or deep technical AI domain expertise. These folks can sometimes make the transition into embedded implementation roles. But they’re rare. And even then, you’re usually better off hiring purpose-built FDEs than trying to retrain relationship managers into builders. The economic reality: FDE work is expensive and slow by nature. A single customer deployment can take 30–60+ days o
...[truncated in the markdown view, 2001 characters in the JSONL record]
```

Rejected:

```text
In most cases, Customer Success Managers (CSMs) are not suited for Full-Deployment Engineers (FDEs) work, as they require different skill sets. CSMs manage relationships, mitigate renewal risk, and drive expansion across a portfolio of accounts, whereas FDEs embed with customers, write and debug workflows, clear deployment blockers daily, and ensure the successful deployment of AI solutions. These roles are distinct and require different expertise.

There are exceptions, however, where CSMs with engineering backgrounds or deep technical AI domain expertise can transition into embedded implementation roles. These individuals are rare, and even then, it is often more effective to hire purpose-built FDEs rather than retraining relationship managers.

The economics of FDE work are such that it is typically expensive and time-consuming, requiring a significant investment of daily embedded time for each customer deployment, which can take 30-60 days or more. Most CSMs cannot dedicate this le
...[truncated in the markdown view, 1846 characters in the JSONL record]
```

Reference-related fields stored on the row: {}.

### dpo_full_blog

EXP-20261127 full-blog DPO.

Path `experiments/EXP-20261127-007-dpo-full-blog/raw/pairs.jsonl`. Pairs: 1577. SHA-256: `77887f0e1da4cf17f8b72c434d2ad55bf4f2d0e50658c78a008d15611e7d3671`. Context-marker rows: 0.

Media: {"(none)": 1577}.

Labels: {"(none)": 1577}.

Stored kind counts: {"(none)": 1577}.

prompt_has_supplied_figures: {"None": 1577}.

Context markers inside the prompt string: {}.

Prompt:

```text
Write a blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO
```

Chosen:

```text
Shalin Jain built HappyFox to $20M+ ARR, bootstrapped, with about 100 employees. He went from 5 support reps at $1M ARR to 6 support reps at $20M ARR. Same story on sales: 6 sellers at $3M, still 6 sellers at $20M. He recently shared how his team did it by treating support data as their primary GTM engine. Here are the 5 most actionable takeaways.
1. Your Support Queue Already Has the Expansion Signals. You Just Need Something Reading Them.
Most B2B companies treat expansion as a sales-led or CS-led motion. Shalin found the highest-ROI signals were already sitting in support tickets.
Customers mention needing more seats. They ask about features on a higher plan. They reference products they don’t have yet. Support reps see this every day, but they’re not incentivized (or trained) to route it to sales. And sales doesn’t have access to the ticket queue.
HappyFox built an AI agent that scans every incoming ticket for expansion language. Out of 5,000 tickets a month, it might flag 13 activ
...[truncated in the markdown view, 6676 characters in the JSONL record]
```

Rejected:

```text
**Unlocking the Power of Support Data: How to Convert it into a Customer Acquisition Machine**

Hey there, fellow entrepreneurs and growth hackers! It's Jason M. Lemkin here, founder of SaaStr, and I'm excited to collaborate with Prashanth Ranganathan, the brilliant founder and CEO of HappyFox, on this crucial topic.

As we all know, customer support is no longer just about fixing issues; it's also an incredible opportunity for businesses to turn their existing customers into brand advocates, upsell/cross-sell new products or services, and acquire new customers through word-of-mouth marketing. In today's competitive landscape, having a robust support strategy that drives business outcomes can make all the difference between success and stagnation.

In this article, we'll explore five innovative ways to transform your support data into a potent customer acquisition channel using HappyFox as our go-to platform.

### **1. Proactive Support: Anticipate Issues Before They Happen**

Imagine 
...[truncated in the markdown view, 4312 characters in the JSONL record]
```

Reference-related fields stored on the row: {}.

### dpo_multitask_pass2

Pairs for the multitask DPO run whose step 8000 adapter is pass 2.

Path `experiments/EXP-20261128-001-dpo-cp250-multitask/raw/pairs.jsonl`. Pairs: 4000. SHA-256: `e30fd167d8c89edc56618a234fab530683b9310b154c1fc3cee20760e4f5d691`. Context-marker rows: 600.

Media: {"blog": 3000, "x": 700, "linkedin": 300}.

Labels: {"(none)": 4000}.

Stored kind counts: {"(none)": 4000}.

prompt_has_supplied_figures: {"None": 4000}.

Context markers inside the prompt string: {"previous_section": 600}.

Prompt:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Chosen:

```text
We learned a lot from having the only major tech event in 2021 at SaaStr Annual.
That it was possible to have a large-scale event that was 100% tested, vax’d, and primarily open air and outdoors.
We’re continuing that in 2022, even as others aren’t.
The rules in 2022 will be a bit different at SaaStr Europa on June 7-8 in Barcelona and SaaStr Annual on Sept 13-15 in the SF Bay Area due to local regulations, but the general requirements will be the same:
* Everyone Vax’d and boosted
.  Everyone attending must show proof of having been vaccinated and boosted.
* Everyone Tested prior to event
.  Everyone must either provide evidence of a negative Covid test taken with 48 hours of the event, or can be rapid tested on site.  We’ll continue to provide on-test rapid testing in both Barcelona and the SF Bay Area.  Note it will take you 20-30 minutes longer to get in if you test on-site.
* Primarly outdoors and open-air
.  We’ll continue to maintain an environment that is primarily festival sty
...[truncated in the markdown view, 2180 characters in the JSONL record]
```

Rejected:

```text
**SaaStr 2022: The Ultimate B2B Sales and Marketing Experience**

Hey everyone,

It's your boy Jason again, back from an incredible week at SaaStr Annual. I'm still buzzing with excitement after attending one of the best conferences in our industry.

As always, the energy was electric, and the community was in full force. But this year felt different – it was like the entire SaaS ecosystem came together to celebrate growth, innovation, and collaboration.

In this post, I'll give you the lowdown on my top takeaways from SaaStr 2022. We've got insights from tested strategies that are working now, boosts for your sales teams, and some wild open-air conversations (more on those later).

### Tested Strategies That Are Working Now:

1. **Customer Success is King**: It's no secret that customer success has become a key driver of revenue growth. This year, more than ever, we saw how crucial CS is in delivering value to customers and building long-term relationships.
2. **Personalization Reigns
...[truncated in the markdown view, 3434 characters in the JSONL record]
```

Reference-related fields stored on the row: {}.

### dpo_scale_128

EXP-20261127 128-pair scale run.

Path `experiments/EXP-20261127-005-dpo-scale-128/raw/pairs.jsonl`. Pairs: 128. SHA-256: `f582045323c119ddd4523275c282d458f52b3379d160203070f702d324659d6d`. Context-marker rows: 0.

Media: {"(none)": 128}.

Labels: {"(none)": 128}.

Stored kind counts: {"(none)": 128}.

prompt_has_supplied_figures: {"None": 128}.

Context markers inside the prompt string: {}.

Prompt:

```text
Write a blog post in the style of Jason Lemkin about: Dear SaaStr: Can I Convert My Customer Success Managers into Forward Deployed Engineers?
```

Chosen:

```text
Short answer: Only in very specific cases, and it usually means you need to hire a different type of person.
Most CSMs aren’t built for FDE work. That’s not a knock on them — they’re doing a completely different job.
A CSM manages relationships, mitigates renewal risk, and drives expansion across a portfolio of 8–12 accounts. An FDE embeds with 1–3 customers, writes and debugs workflows, clears deployment blockers daily, and owns whether the AI actually works in production. Those are not the same skill set. They’re barely the same profession.
When it can work:
You’ve got CSMs with actual engineering backgrounds or deep technical AI domain expertise. These folks can sometimes make the transition into embedded implementation roles. But they’re rare. And even then, you’re usually better off hiring purpose-built FDEs than trying to retrain relationship managers into builders.
The economic reality:
FDE work is expensive and slow by nature. A single customer deployment can take 30–60+ days o
...[truncated in the markdown view, 2001 characters in the JSONL record]
```

Rejected:

```text
**Dear SaaS Str,**

As we continue to scale our customer success teams, one question that keeps popping up is whether it's possible (and desirable) to convert our customer success managers (CSMs) into forward-deployed engineers. Today, I'll dive into this topic and provide some insights on both sides.

First off, let me acknowledge that there are pros to making this transition:

*   **Improved technical expertise**: By moving CSMs closer to engineering, they gain hands-on experience with your product, deepening their understanding of its inner workings.
*   **Enhanced empathy**: As they're now more familiar with the intricacies of your technology, they can better empathize with customers who encounter issues.
*   **Reducing escalations**: When CSMs have a deeper grasp of the tech, they can troubleshoot problems earlier, reducing the likelihood of customer frustration and escalations to higher-level support channels.

However, converting CSMs into forward-deployed engineers also comes w
...[truncated in the markdown view, 2661 characters in the JSONL record]
```

Reference-related fields stored on the row: {}.

### dpo_579

Beta 0.1, learning rate 5e-7, started from coverage step 3632. Reference log-probabilities were computed on that start checkpoint before the update.

Path `experiments/EXP-20261202-001-writing-convergence/raw/preference_pairs.jsonl`. Pairs: 580. SHA-256: `d63190b8e42ebb01fe39ff5923ee60705d016c8d30ae6cd73610c6495576698a`. Context-marker rows: 40.

Media: {"x": 160, "linkedin": 80, "blog": 340}.

Labels: {"x_overlong": 160, "linkedin_unfinished": 80, "blog_unfinished": 200, "figures_changed": 40, "blog_repetitive": 100}.

Stored kind counts: {"persona": 499, "topic": 41, "realization": 40}.

prompt_has_supplied_figures: {"None": 580}.

Context markers inside the prompt string: {"required_facts": 40}.

The file contains 580 constructed pairs. The EXP-20261202-001 ledger records 579 trained pairs.

Prompt:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

Chosen:

```text
My answer to After signing a term sheet with a startup accelerator, I would like to refuse giving up equity in excha… 
http://qr.ae/NjyMp
```

Rejected:

```text
My answer to After signing a term sheet with a startup accelerator, I would like to refuse giving up equity in excha… 
http://qr.ae/NjyMp My answer to After signing a term sheet with a startup accelerator, I would like to refuse giving up equity in excha… 
http://qr.ae/NjyMp My answer to After signing a term sheet with a startup accelerator, I would like to refuse giving up equity in excha… 
http://qr.ae/NjyMp
```

Reference-related fields stored on the row: {}.

### dpo_735

Beta 0.1, learning rate 5e-7, started from interleaved step 3632. Reference log-probabilities were computed on that start checkpoint.

Path `experiments/EXP-20261202-002-interleaved-sft/raw/preference_pairs.jsonl`. Pairs: 740. SHA-256: `72a64da981c50197c4c7e8da4fa8d10aaa387879a5134ede455eee8778f1c155`. Context-marker rows: 44.

Media: {"blog": 320, "x": 200, "linkedin": 180, "opening": 40}.

Labels: {"blog_unfinished": 120, "x_overlong": 120, "blog_repetitive": 80, "blog_topic_drift": 80, "x_topic_drift": 80, "linkedin_unfinished": 60, "linkedin_overlong": 60, "linkedin_topic_drift": 60, "opening_unfinished": 40, "figures_changed": 40}.

Stored kind counts: {"persona": 311, "topic": 380, "realization": 40, "guided": 5, "style": 4}.

prompt_has_supplied_figures: {"False": 700, "True": 40}.

Context markers inside the prompt string: {"required_facts": 40, "style_example": 4}.

Prompt:

```text
Write a blog post in the style of Jason Lemkin about: 5 Interesting Learnings from Workday at $6 Billion in ARR
```

Chosen:

```text
So we’ve done a lot with Workday over the years at SaaStr but haven’t done a deep 5 Interesting Learnings dive.  But we should have.  Workday is one of the iconic enterprise SaaS leaders.
It’s scaling efficiently and impressively.
At a $6 Billion revenue run ($4.5B in SaaS revenue), it’s growing an impressive 22%
with fairly epic operating cash flows of 30% (more on that below).
#1.  9,500 customers at $6B in ARR, so about $600,000 ACV per customer.
That’s enterprise!  And that’s what happens when 50%+ of the Fortune 500 are your customers.
#2.  95% GRR
.  It’s again nice to see a SaaS leader break out GRR, not just NRR.  GRR is revenue retention from existing accounts, including churn but excluding any account expansion.  Workday’s NRR is relatively low, which is probably why it highlights GRR over NRR / NDR.  But in any event, it shows you should aim for 95%+ GRR in your enterprise accounts as well.
#3.  Generating epic free cash flow at 30% of revenues, and $1.6B+ Billion a year in 
...[truncated in the markdown view, 3167 characters in the JSONL record]
```

Rejected:

```text
So we’ve done a lot with Workday over the years at SaaStr but haven’t done a deep 5 Interesting Learnings dive. But we should have. Workday is one of the iconic enterprise SaaS leaders. It’s scaling efficiently and impressively. At a $6 Billion revenue run ($4.5B in SaaS revenue), it’s growing an impressive 22% with fairly epic operating cash flows of 30% (more on that below). #1. 9,500 customers at $6B in ARR, so about $600,000 ACV per customer. That’s enterprise! And that’s what happens when 50%+ of the Fortune 500 are your customers. #2. 95% GRR . It’s again nice to see a SaaS leader break out GRR, not just NRR. GRR is revenue retention from existing accounts, including churn but excluding any account expansion. Workday’s NRR is relatively low, which is probably why it highlights GRR over NRR / NDR. But in any event, it shows you should aim for 95%+ GRR in your enterprise accounts as well. #3. Generating epic free cash flow at 30% of revenues, and $1.6B+ Billion a year in operating 
...[truncated in the markdown view, 1065 characters in the JSONL record]
```

Reference-related fields stored on the row: {}.

### dpo_114

Beta 0.1, learning rate 2e-7, started from a copy of step 735. The frozen reference is step 735. The original step 735 directory was not the write target.

Path `experiments/EXP-20261202-005-social-topic-dpo/SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl`. Pairs: 114. SHA-256: `226ec23bbc301dda970562ec2b110f6bbb5f67676d1ea36de62b2ef07f0b6cd1`. Context-marker rows: 0.

Media: {"linkedin": 34, "x": 80}.

Labels: {"A": 32, "C": 31, "D": 32, "B": 16, "F": 3}.

Stored kind counts: {"(none)": 114}.

prompt_has_supplied_figures: {"None": 114}.

Context markers inside the prompt string: {}.

Prompt:

```text
Write a LinkedIn post in the style of Jason Lemkin about: which decisions a CEO still owns after the board gives advice
```

Chosen:

```text
Your board will give you a lot of advice. Some of it right, some of it right later, some of it right never. But the mistakes you will 100% own all by yourself. Never look back and say you did something important just because the board said so ... that you didn't want to do. With one exception: money. If you need more money from your existing investors, they will be 100% right on that. On when they will choose to give you more money.
```

Rejected:

```text
"We’re back!! Jason M. Lemkin Lemkin, Harry Stebbings, and Rory O'Driscoll diving into the startup and venture capital conversations that actually matter—from Benchmark’s masterclass in talent acquisition to why billion-dollar ARR companies are “still early” in today’s elongated exit environment. This week’s discussion gets refreshingly honest about stage specialization, the anxiety economy of modern VC, and whether Deal or Rippling represents the better bet at scale."
```

Reference-related fields stored on the row: {}.
