# Supported task capability

Development panel only. Evaluator `completion-assessment.v2`. Style distance uses the train profile for the medium. For Dear SaaStr, openings, and continuations the tournament scored style against the blog profile, so a short opening is expected to sit farther from a full blog. Lower is closer. Platform length is not the finished flag. n=2 does not establish a task.

QA was not generated. The written contracts differ. Dear SaaStr is a second-person reply to a founder and is shorter than a blog. QA is a question-and-answer article that keeps the question visible. Sharing one route would be a hypothesis. It is not a result. QA is unsupported.

## Routed confirmation cells

| Task | Adapter | n | Finished | Platform ok | Style, all drafts | Style, finished only |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Conventional blog | Pass 2 | 10 | 9 | 10 | 0.639 (n=10) | 0.639 (n=9) |
| X | DPO step 735 | 10 | 10 | 10 | 0.654 (n=10) | 0.654 (n=10) |
| LinkedIn | DPO step 735 | 10 | 7 | 9 | 0.591 (n=10) | 0.534 (n=7) |

The LinkedIn finished-only distance is closer than the all-draft distance. The three unfinished drafts pull the mean from 0.534 to 0.591. A ranking that keeps only the finished drafts overstates the set. X has no such gap because all ten finished. The blog means match after rounding. One blog was unfinished and still inside the platform check. That is the distinction between completion and length.

Semantic topic, from the separate reading of the same social confirmation drafts:

| Task | Direct | Partial | Joint, finished and in limit and direct | Joint, finished and in limit and direct or partial |
| --- | ---: | ---: | ---: | ---: |
| X, DPO step 735 | 4/10 | 3/10 | 4/10 | 7/10 |
| LinkedIn, DPO step 735 | 8/10 | 0/10 | 6/10 | 6/10 |

Lexical topic hits were 5/10 on that X set and 8/10 on that LinkedIn set. They are not the semantic counts.

## Limited task types

n=2, stage `tasks`, direct template. Style is the blog profile.

| Task | Adapter | Finished | Style, all drafts | Style, finished only |
| --- | --- | ---: | --- | --- |
| Dear SaaStr | Pass 2 | 1/2 | 0.744 (n=2) | 0.589 (n=1) |
| Opening | Pass 2 | 1/2 | 0.682 (n=2) | 0.616 (n=1) |
| Continuation | Pass 2 | 2/2 | 0.680 (n=2) | 0.680 (n=2) |
| Dear SaaStr | DPO step 735 | 2/2 | 0.825 (n=2) | 0.825 (n=2) |
| Opening | DPO step 735 | 2/2 | 0.891 (n=2) | 0.891 (n=2) |
| Continuation | DPO step 735 | 1/2 | 1.113 (n=2) | 1.191 (n=1) |

Pass 2's Dear SaaStr and opening look closer if only the finished draft is kept. The other draft in each pair is unfinished and farther. Continuation is the only one of these three that pass 2 finished twice, and both drafts are in the style mean. That is still two prompts. The route may include these tasks as a development proposal. It may not describe them as confirmed task support.

DPO step 735 is not the continuation writer. Its one finished continuation is farther than pass 2's pair, and the all-draft mean is also farther.

## Grounded writing

Not a supported task. On the matched 7-prompt probe the base instruction model passed 5 of 7 and failed the distractor. Pass 2, interleaved step 3632, and DPO step 735 passed 0 of 7. The base model is a stronger factual fallback. An application must not send a factual request to the base model and present the answer as persona writing.

## Intended supported list for the proposed route

Supported as a development result, with the sample named above: conventional blogs on pass 2, X length and completion on DPO step 735, and LinkedIn completion on DPO step 735. Semantic topic adherence on those social drafts is partial and is reported in the social audit.

Included in the route and not established: Dear SaaStr, openings, and continuations. Each has two prompts.

Unsupported: QA, grounded persona writing, a single adapter for every medium, and automatic context as a default.
