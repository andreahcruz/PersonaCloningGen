# Supplemental full-text blog reassessment

Version: fulltext-blog.v1. This file does not replace EXP-20261203-001. The original semantic CSV, quality CSV, and 495 generations are unchanged. These codes were not used to select a checkpoint or to install an adapter.

Reader: one agent-assisted pass. This is not a human rating and it is not a second independent rater.

## What was read

Every saved blog draft, 150 of 150, was split into three equal word sections. Title content-word hits were counted in each section, and every draft was scanned for a repeated-token run. That is section coverage, not a topic code.

The full text was then read for every no-context blog whose original topic code was not `direct`, whose middle section had zero title-content hits, or whose repeated-token scan fired. That set is 29 drafts, saved at `metrics/fulltext_read_packet.md`.

Every architecture-arm blog that already had a non-default topic exception was read in three windows: opening, middle, and ending. That set is 25 drafts, saved at `metrics/architecture_blog_windows.md`. A window that left the original code was read through.

Blogs originally coded `direct` that did not trip those flags were not reread word for word. Their three sections still received the coverage check. Middle-section title drift was 2 drafts, and both are in the full-read set.

## Procedure difference from the original

The original topic file says blog main arms and architecture arms were read from the opening and, for step 735 blogs, the close. X and LinkedIn main arms were already read in full and are not reassessed here. No draft was regenerated.

Joint success in the original ledger is `finished` and `platform_ok` and topic code `direct`. A supplemental code below is a separate reading. It does not edit that ledger.

## Changed classifications

| Draft | Original | Supplemental | Why the full text changes the code |
|---|---|---|---|
| base A blog-2987619 | topic direct | topic partial | The draft is a shutdown letter for “[Product Name]”. Notion is never named. The opening, middle, and ending all stay on that letter. Joint success was already false. |
| dpo735 C blog-2987604 | topic direct; joint success true | topic partial | The body is a Canva session attributed to Melissa Perovic. Loyalty, vendor choice, and a $2 billion offer appear as Canva anecdotes. The requested 20VC takes are not the article. If this code replaced the original, no-context step 735 blog joint success would be 18/30 rather than 19/30. The original 19/30 stands as the recorded independent result. |
| pass2 B blog-2987620 | topic neighboring | topic partial | After an opening that calls Harvey a coding tool, the rest of the draft stays on putting lawyers inside deployments. Headcount figures contradict one another (about 100, 115, 120, and 180). That is partial adherence, not a neighboring subject, and it is not direct. The draft is finished and platform-compliant, so joint success stays false. The original joint-including-partial flag is false because neighboring is outside that set. This supplemental partial code would make that flag true. The original CSV is not edited. |
| dpo735 E blog-2987603 | topic neighboring | topic partial | The opening is a Synthesia recap. The middle and the ending answer what an independent Slack might be worth against the $27 billion figure. The draft is finished and platform-compliant. Joint success stays false. Joint-including-partial would become true under this supplemental code. The original CSV is not edited. |
| base A blog-2987628 | topic partial | topic direct | The opening, middle, and ending take pro rata, an AI price drop, and the $500 million ARR claim in turn, and the letter signs off. The guests are Fred Wilson and Garry Tan, which is a factual error and does not remove the three requested angles. The completion rule still marks the draft unfinished, so joint success stays false. |
| pass2 B blog-2987606 | coherence partial because unfinished | same success outcome; failure mode is token collapse | The opening discusses Pylon and AI-native B2B support. The draft then repeats the token “Toast” for 1,614 words and stops on the length budget. `finished` is already false, so joint success stays false. An opening-only read could not see the collapse. |

## Closed endings that the length floor still rejects

base A blog-2987601 (283 words) and base A blog-2987621 (442 words) end with a sign-off. The registered completion rule marks both unfinished because they are under the blog length floor. The supplemental reading does not treat a sign-off as passing that rule. Their topic codes stay partial and direct, respectively. Joint success stays false.

## Codes that the full text leaves in place

The other non-direct no-context drafts in the 29-draft packet stay partial or neighboring. Recurrent pattern: the opening names the title, and the middle moves to a different episode, a different guest, or a list of unrelated posts. Examples that stay partial are pass2 B blog-2987604 (a fundraising playbook with the title themes late), dpo735 C blog-2987601 (a different 20VC episode until items 8–10), and pass2 B blog-2987615 (a Netflix line, then an Andreessen Horowitz fund essay).

pass2 D blog-2987603 stays neighboring. All three windows discuss Zoom, not an independent Slack.

Architecture-arm partial codes hold on the three-window read. base F blog-2987610 still expands FDE as “Free Demonstration Evaluation,” which is not the requested role. dpo735 E blog-2987602 stays on the Canva cancellation warning after an app-list opening. No second token-collapse was found in the 150 drafts.

## What this does not change

The original blog ranking is not reversed. Pass 2 still has the collapsed Pylon draft and several partial long posts. Step 735 still has the one joint-success draft whose full text does not stay on the requested 20VC takes. Base still has placeholder and wrong-guest letters. No human rater checked these codes. The 90-request set remains a consumed evaluation of the frozen system, not a test of the adapters training in EXP-20261203-002.
