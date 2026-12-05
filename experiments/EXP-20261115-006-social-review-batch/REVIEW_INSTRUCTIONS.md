# How to review

Counts, length ranges, and the rows to watch are in `REVIEW_BATCH.md`. The batch is 150 LinkedIn posts and 100 X posts. Nothing is sent off this machine. No row is approved because the verifier accepted it. Your decision is the only approval. The candidate file leaves style suitability, topic suitability, and final verification unset until you save.

## Start

From the repository root:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261115-006-social-review-batch/review_server.py
```

Open `http://127.0.0.1:8765`. The server listens on this computer only.

## What you see

Each card is one admitted train post. The post text is the original. The topic is a proposed subject, not a rewrite. The verifier line is the automated check that let the row into this batch. It is not a grade.

The pills show platform, content class, word count, supervised tokens, topic length, source id, family id, authorship, date when the source file has one, and whether the row was reused from the last verification sample or generated for this batch.

## Decisions

Choose one:

| Button | Use it when |
| --- | --- |
| Accept topic | A person could ask for a post on that subject, and the post answers that subject without flipping the point. |
| Reject incorrect topic | The topic misses the point, reverses a comparison or a "not," or names the wrong measure. |
| Reject unsuitable content type | The post is a job ad, an event list, a signup, a speaker roll, or a link with no argument. |
| Reject answer leakage | The topic states the advice, the number, or the punch line. |
| Reject insufficient context | The post depends on a missing reply, a pronoun with no referent, or a page you cannot see. |
| Needs further review | You are not ready to decide. |

An optional note is stored with the decision. Save writes one line to `human_decisions.jsonl`. Previous, Next, and Next undecided move through the batch. Closing the page does not lose saved rows. Export downloads the latest decision for each review id.

A rejection does not delete the post from the corpus and does not replace the topic with a generic instruction. A wrong topic can still leave the post usable as style text. The export records that split: content-type rejections clear style suitability; a wrong topic or a leaked answer keeps style suitability and clears topic suitability.

## What to watch for

The last audit still found event announcements, a hiring pitch, and "my answer to" links inside verifier accepts. Those belong in this batch so you can reject them. Short posts are included on purpose when the classifier called them observations or questions. Length is not a reason to reject.
