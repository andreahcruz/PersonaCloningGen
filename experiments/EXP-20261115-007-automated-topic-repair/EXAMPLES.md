# Examples

Full posts stay in the source files and in `raw/batch_outcomes.jsonl`. These lines are the decision and the topic only.

## Accepted, original topic kept

`review-linkedin-002`, `linkedin:1153`. "common mistakes of first-time founders."

`review-linkedin-009`, `linkedin:761`. "AI Slow Roll in B2B and SaaS." This topic was also in the earlier audit.

## Accepted only after a rewrite

These are not audited.

`review-linkedin-006`, `linkedin:1331`. Original "making up for slow sales quarters." Rewrite "sales teams struggle to recover from slow quarters." The first check said `causal_reversal`.

`review-linkedin-008`, `linkedin:789`. Original "vendor migration requests." Rewrite "vendor responses to migration requests."

## Rejected for content, with no repair

`review-linkedin-041`, `linkedin:730`. "SaaStr 2025 VIP Summits for CRO, CMO, CCO, and CFO." `event_listing`.

`review-linkedin-046`, `linkedin:1749`. "Joining an early-stage high-growth company." `job_listing`.

`review-linkedin-016`, `linkedin:1049`. "personalized experience in SaaS." `third_party_quotation`.

`review-x-017`, `x:22096`. "ADP cutting off Zenefits' access to their system." `link_pointer`.

## Rejected for the topic

`review-x-019`, `x:10049`. "Stretch VP vs Didn't Really Do it VP." The copy check fired, the rewrite became "Hiring a Vice President," and that rewrite was rejected as a job listing.

`review-linkedin-149`, `linkedin:875`. "Networking opportunities for B2B CEOs and founders at SaaStr Annual." `event_listing`.

## Abstained after two repairs

`review-linkedin-019`, `linkedin:378`. "adding value before upselling." `answer_leak`.

`review-linkedin-001`, `linkedin:275`. "AI BDR for inbound qualification." `stance_stronger_than_post`.

`review-linkedin-018`, `linkedin:1260`. "Zscaler's Growth and Efficiency." `unsupported_fact` and `causal_reversal`.

The abstained posts stay in the corpus. They do not get a replacement instruction.
