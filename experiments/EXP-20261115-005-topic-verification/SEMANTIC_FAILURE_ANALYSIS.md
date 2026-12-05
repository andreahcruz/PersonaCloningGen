# Semantic failure analysis

The four unsuitable topics are from `experiments/EXP-20261115-004-social-label-readiness/FRESH_V4_LABELS.jsonl`. Each post is admitted train. The failures are general polarity and answer-copy errors. None of the repairs is an exception for that document id.

## 1. Comparison direction

`x:10201`. Topic: "growing faster than a larger competitor."

The post says that growing more slowly than a larger competitor means falling behind, and that a smaller company can still move faster. The topic reverses the comparison from slower to faster.

General failure: a comparative topic that points the opposite way from the post.

## 2. Dropped negation

`x:675`. Topic: "hiring a strategist in startups."

The post says the one hire that is not needed is a strategist. The topic drops "not" and makes hiring the strategist the subject.

General failure: a topic that turns a prohibition, or a claim that something is unnecessary, into the action itself.

## 3. Answer copied into the topic

`x:17486`. Topic: "requiring VCs to be nominated by woman founders at SaaStrAnnual."

The post floats that requirement as the thing it is proposing. The topic repeats the proposal. A user given that instruction is being told the conclusion.

General failure: the topic is the post's specific recommendation rather than the subject a user would type first.

## 4. Wrong measure

`linkedin:1756`. Topic: "maintaining ARR at Initial Scale."

The post says that at initial scale you should keep about half of ARR as cash on the balance sheet. The topic names maintaining the revenue, which is a different claim.

General failure: a nearby business word is substituted for the measure the post is actually about.

## Advice posts marked as job ads

`linkedin:962` and `x:2087` are the same kind of post: a list of changes that includes filling an open role. `content-class-v1` treated the phrase "open role" as a job advertisement. There is no hiring invitation. "We're hiring," "apply now," and "Join {Company}" are the actual job signals.

`content-class-v1.1` drops the bare phrase "open role." On the development check, both advice posts become `original_argument`. The RevenueCat ad `linkedin:151` and the "We're hiring a Director of Sales" post `x:2664` stay `job_ad`. That is one general rule, not an id exception. The frozen v1 classifier in EXP-20261115-004 was not edited.
