# Bulk-labeling plan

Do not run this plan. The fresh sample failed the pass rule in `FRESH_VALIDATION.md`. The plan is here so a later labeler that does pass can be launched without inventing the bookkeeping.

## Candidates

Only admitted train rows with `topic_eligible` true. From `metrics/class_counts.json`:

| Platform | Topic-eligible posts | Supervised tokens if every one were accepted |
| --- | ---: | ---: |
| LinkedIn | 427 | 104,039 |
| X | 7,379 | 340,970 |
| Total | 7,806 | 445,009 |

Posts classed as promotion, job ad, event schedule, link pointer, repost, or ambiguous are not candidates. There are 1,393 of those. They must not be given a generic topic.

This fresh labeler accepted 23 of 26 topic attempts and 4 of those 23 were unsafe. That is not a yield to multiply by 7,806. No expected accepted-label count is claimed.

## If a later prompt passes a new fresh sample

- Model `qwen2.5:32b`, temperature 0, unless the passing run records a different model.
- Prompt and classifier hashes recorded in that run's protocol before the sample.
- Resume by appending `jsonl` and skipping `pilot_id`s already written, as `label_social_v4.py` does.
- Write two outputs: accepted topic-only instructions, and style-eligible posts whose topic was refused. Do not promote either file into a training set until an audit sample of the bulk output is read.
- Audit at least one stratified sample drawn with a new seed, disjoint from the sample that justified the run.
- Reject a row by leaving `topic_accept` false. Do not backfill a generic instruction.
- Rollback is deleting or ignoring the output file. Source posts and the split file are not modified.
- Before any training use, confirm every accepted id has `split: train` and that its `group_id` is not a validation or test family.

## Runtime

The fresh run labeled 26 posts in about four minutes, roughly 9 seconds each, on the local Ollama model. At that rate, 7,806 posts are about 20 hours. That estimate is not a reason to start the job.
