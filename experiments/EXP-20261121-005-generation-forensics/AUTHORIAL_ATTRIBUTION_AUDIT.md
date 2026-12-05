# Authorial attribution audit

Checkpoint 250, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The four drafts are the unique production-length blogs already saved. Seed 250 was repeated and the repeat is the same text as article 1. This audit does not add a score.

Authorship labels come from the train ledger field `authorship`. The two exact 8-word hits are `ordinary_source_record`, not `confirmed_third_party` and not `collaborative_or_mixed`. No matched passage is an attributed guest post.

## Article 1 — RevOps before a VP of Sales

The draft speaks as Jason Lemkin answering a reader. The reader letter, the AE-manager recommendation, and the later “hire 2–3 reps” list have no identified source passage. The first-person sales experience (“I’ve seen guys at Salesforce.com…”) is also unidentified in the train blog, X, and LinkedIn text that was searched.

The note “(note: an updated version of here )” is the one place a corpus habit is visible. Ten admitted posts contain “an updated version of,” and the intact form names a classic SaaStr post. The draft drops that object and writes “here,” then starts a second essay. That second essay is not a second identified source. It disagrees with the first essay: the first says a VP can wait until about $5M ARR and 15–20 reps, and the second says not to hire a VP before $1M ARR.

## Article 2 — usage-based pricing

The opening is a first-person answer and has no identified source. The seven numbered points switch into a generic advisory register (“Key considerations include,” “Competitive Landscape Analysis,” “Market Perception”) that does not match the surrounding contractions and asides. Those headings and the Twilio, Datadog, and “base + usage” sentences were not found as phrases. Nothing in the match set marks this section as a guest author. The closer returns to the first-person “I’m not saying” voice. The section boundary is a voice change inside one draft, not a documented stitch of two source articles.

## Article 3 — procurement and the $400K story

The draft uses “I recently met” and then “we closed a $400K deal,” and later “we lost the deal.” The company is described as a $20M ARR startup that had never done procurement, and also as the vendor whose customer refused an NDA package. Those roles are not separated cleanly. The dollar amounts and the meeting sentence have no hit in the searched train corpus. No `confirmed_third_party` row supplied the story. The sales vocabulary around demos is shared with many train posts at the level of three- and four-word clauses. That does not attribute the anecdote to Jason Lemkin or to a guest.

## Article 4 — second product and the replaced CEO

The opening is on a subject the corpus does contain: admitted posts such as `blog:2179` (“When Should You Add a Second Product?”) and `blog:1527` (a second-product discussion with Dharmesh Shah). None of those posts contributed an 8-word span.

Two first-person formulas do have exact 8-word sources, and both are ordinary Lemkin posts about other subjects. “Here’s what I’ve learned over time” is from a VP-sales compensation post. “There are only so many times you can” is from a Dropbox pricing note. In both cases the draft’s next sentence leaves the source. The marketing-automation investment, the Series A bridge, the CEO being replaced, and the title “When To Give Up On Your First Startup” have no identified train source. The closing “SaaStr Classic” note is a frequent label, not a citation that resolves to one file.

## Attribution rule used here

An exact source match requires a contiguous token span of at least 8 words, and this file says how far it extends. A strong near-verbatim match would require a long ordered overlap that is not just a stock clause. None of the four drafts produced one. A thematic neighbor is a train document on the same subject, or a repeated label such as “SaaStr Classic,” without a copied passage. No source identified means the probes and the n-gram scan did not find the passage in the train slices above. It does not mean the sentence is false, and it does not mean the model created a fact with no basis anywhere outside those files.
