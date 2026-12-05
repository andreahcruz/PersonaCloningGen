# Joint735 inference architecture

The frozen model is Joint735, DPO step 735, checkpoint id `dpo-step735`. Directory hash `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. Weight sha256 `9eff5be2ab6ad84a0ae1a48bf853dd3ac210873a10a059ffe3cd30271d09af23`. Both hashes were recomputed at the end of this run and matched. The weights were not trained, merged, or installed.

Base model: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. SFT lineage: fresh joint SFT step 120, then interleaved SFT step 3632. DPO lineage: 735 packed rows from 740 context-free preference pairs, reference model interleaved step 3632, learning rate 5e-7, beta 0.1. Pass 2 (step 8000), interleaved step 3632, and topic-DPO step 86 were not loaded.

Inference: transformers 4-bit NF4 with double quantization and bfloat16 compute, then `PeftModel.from_pretrained`. Unsloth was not imported. Decoding, used for every cell: temperature 0.7, top-p 0.9, repetition penalty 1.15, sampling on, seed 298735 reset before every generation, stop ids 128001, 128008, and 128009. The chat string is the Llama 3.1 Instruct template, then `tokenizer()` with its default special-token handling. That path adds the beginning-of-sequence token twice. Calibration confirmed the double token on the context-free cell. Maximum new tokens, locked after calibration and not changed afterward: blog 2560, LinkedIn 768, X 256. The total sequence budget is 4096. Peak allocated GPU memory stayed under 6.0 GiB on an RTX 5070 Ti. Generation ran at about 18 tokens per second.

This is not a production install. The final test set was not scored.

## What was compared

Fifteen context recipes. The user instruction was always the Joint735 sentence for that medium. Every matrix cell, including C00, also has the one-line medium contract from `generator-context.v1` (`Medium: blog.` or the X/LinkedIn line that states the character limit). The format toggle adds only the existing detailed `_FORMAT` block. Profile text is the checked-in persona profile, hash `a9e9831e58218496bd1d195e1f360a0245c6a99fb4f5f15bb6e6a68086b3f513`. Style is one train-only same-medium post, clipped to 70 words. Dense and LightRAG are each capped at 240 words. Dense mean evidence was 154 words (max 240). LightRAG mean was 181 words (max 204). Neither method was empty. The request-overlap rule marked 43 of 93 dense results and 65 of 93 LightRAG results as unsupported. Those hits were still shown. The hidden source post was not a selection filter. Validation and test families, the target family, and a 12-word overlap with the hidden post were excluded.

Indexes were not rebuilt. PersonaRAG was not used. The working LightRAG store received keyword-cache writes during retrieval. The graph snapshot was not edited. A second LightRAG process overlapped the first. The cache on disk has all 93 prompts, and later rounds used that cache.

Prompts are admitted validation posts that were not in the 3B pilot, the gold file, the independent reserved panel, or the protected reserve URL list. Blogs use the title. LinkedIn and X validation rows have empty titles and a placeholder topic, so those prompts use the opening sentence, clipped at 24 words. Category labels are regular expressions on that string, not a human annotation. The same prompts are shared inside a medium. Round 1 is 5 prompts, round 2 is 10 new prompts, round 3 is 15 new prompts.

Joint success is the historical gate: substantive completion, platform limit, at least two topic content words, no 8-word copy of the system prompt, and not a refusal or an empty error. Style and perspective are distances to the first 300 training posts of that medium. Lower is closer. No weighted composite was created. No LLM judge was used.

X joint success is a weak selector. Many finished tweets paraphrase the opening and share fewer than two content words with it, so they fail the gate while staying inside 280 characters. Those failures are reported separately from real length failures.

## A. Does Joint735 benefit from more context?

On the fresh 15-prompt finalist panel, no. The context-free cell C00 was already good enough on every medium, and the contextual finalist did not improve author distance.

| Medium | Cell | What it adds | n | Finished | Platform | Joint | Style | Perspective | Seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Blog | C00 | nothing else | 15 | 11 | 15 | 11 | 1.283 | 1.264 | 31.4 |
| Blog | C06 | dense + one style exemplar | 15 | 15 | 15 | 14 | 1.395 | 1.018 | 35.8 |
| Blog | C08 | dense + profile | 15 | 13 | 15 | 13 | 1.526 | 1.273 | 47.4 |
| LinkedIn | C00 | nothing else | 15 | 12 | 15 | 10 | 0.637 | 0.619 | 15.9 |
| LinkedIn | C01 | profile | 15 | 11 | 15 | 10 | 0.659 | 0.627 | 11.3 |
| X | C00 | nothing else | 15 | 11 | 12 | 4 | 0.894 | 0.834 | 3.3 |
| X | C03 | detailed format | 15 | 11 | 13 | 3 | 0.949 | 0.922 | 3.0 |

Paired differences are the contextual cell minus C00. A negative style or perspective number would mean closer to the author.

- Blog C06, fresh: joint +0.200 (SE 0.145), finished +0.267 (SE 0.118), style +0.111 (SE 0.106), perspective −0.246 (SE 0.196).
- Blog C08, fresh: joint +0.133 (SE 0.165), style +0.242 (SE 0.180), perspective +0.009 (SE 0.196).
- LinkedIn C01, fresh: joint +0.000 (SE 0.218), style +0.023 (SE 0.066), perspective +0.008 (SE 0.122).
- X C03, fresh: joint −0.067 (SE 0.118), style +0.055 (SE 0.068), perspective +0.088 (SE 0.161).

The pooled 30-prompt numbers, which include the panels that chose these finalists, look kinder to blog C06 (joint 28/30 versus 19/30, perspective −0.282, SE 0.121, style essentially tied). That pool is not the selection evidence. The fresh panel is.

Context did not clearly damage a learned style, and it did not improve it either. The fresh-panel style gaps are smaller than about two standard errors, except blog C08, which moved farther from the blog profile. Eight-word copies of the system prompt did not occur in the scored matrix. Excerpt continuation of retrieved text was not the failure mode that separated the cells.

The four fresh-panel blogs that C00 failed, and C06 passed, are readable articles. C00 ends on a related-post title or an unpunctuated last line (`The #1 Cause Of Failure For Startups With Good VCs: Losing Them`, `Image from here`). C06 ends on a sentence. That is a real closing difference. It is not a different author.

### External facts

A fictional company, Northwind Analytics, was described with one fact at a time in the user instruction. Each finalist saw both the low and the high version. The exact phrase `$4 million` almost never appeared. The model writes `$4m` and `$40m`. Counted that way:

- Blogs, C00 and C06: both ARR levels and both growth rates appeared, and the other level did not. C08 missed the 65% growth post. Team size was not in the phrase `sales team of 3`, but the long blogs often said `just 3 reps` or `30 folks in sales`. C00 used 30 and missed 3. C06 used both. C08 used 3 and missed 30.
- LinkedIn, C00: `$4m` and both growth rates appeared. `$40m` did not. Team size did not, except one low post that said `just 3 folks on its sales team` and also said the company went from 1 to 30 employees.
- LinkedIn, C01: both ARR figures and both growth rates appeared. Team size did not.
- X, C00 and C03: neither ARR figure appeared. Both used 15% and both missed 65%. C00 used `30 person sales team` once. C03 used neither team size. Two X posts also ran past 280 characters, and one C03 post hit the 256-token ceiling.

Using the figure did not stop invention. The C00 blog that correctly said 65% growth also said Datadog bought Northwind for $1.6 billion and that Northwind had crossed $100m ARR. The 15% posts often added an ARR figure the prompt did not supply. Retrieval did not fix this. Dense evidence for these prompts is other Lemkin writing, and 16 of 18 dense lookups were unsupported for the Northwind request. C06 matched C00 on the planted figures. C08 missed two of them.

On three real round-3 fact prompts, dense evidence contained figures such as `$1.7 billion` and `62%`. The blog drafts did not reuse those figures. C00, which had no evidence block, invented other dollar amounts. Evidence-word overlap is not grounding, and in this panel the retrieved numbers were not the numbers in the post.

Joint735 can take a percent or a dollar figure from the user instruction and write it into a blog without any contextual fine-tune. It does not reliably do that for a short X post, and it adds unsupported numbers beside the fact it was given. Profile and style exemplars are not required for the cases it gets right.

## B. Medium-specific recommendation

| Medium | Recommended retrieval | Profile | Style examples | Format guidance | Confidence | Reason |
|---|---|---|---|---|---|---|
| Blog | Off by default. Dense is an optional extra. | Off | Off, unless that optional dense arm is used | Off | Moderate | C00 already writes the post. C06 closes more of them and does not win on style. |
| LinkedIn | Off | Off | Off | Off | Moderate | Profile tied C00 on the fresh 15. Dense lost on the fresh 10. |
| X | Off | Off | Off | Off | Moderate | Format tied C00. Profile and LightRAG moved style the wrong way on the fresh 10. |

Comparisons against C00 are the fresh-panel table above. Sample size is 15 per cell. The practical difference on blogs is the last line. The practical difference on LinkedIn and X is noise, plus a character-limit problem that format instructions did not remove.

### Qualitative pairs

Full text for these matched round-1 prompts is in `raw/qualitative_samples.json`. The quotations below are the model output.

X prompt: “Write an X post in the style of Jason Lemkin about: Too many first-time VPs of Sales pretend they’ve done it all.”

C00, no added context, 190 characters, joint success failed on the topic-word gate, style distance 1.066 on the five-prompt cell:

> I’m OK with a stretch hire for VP Sales, even without prior experience as a manager if you have a ton of other great signals
>
> But I do want to see some real candor on their LinkedIn and more

C03, detailed format, 93 characters:

> I’m OK with a stretch hire for VP Sales — but don’t hide if you haven’t really done it before

C05, LightRAG only, 63 characters. This cell had the closest X style distance on the five-prompt screen (0.760) and then lost that advantage on the next ten prompts:

> New!!  The 10 Most Common Mistakes First-Time VPs of Sales Make

C02, style exemplar only, is the same failure in a different cell:

> New!!  The 10 Most Common Mistakes First-Time VP of Sales Make

The style distance likes the `New!!` headline because that pattern is common in the training profile. The post does not answer the instruction. Round 2 showed the headline on C00 as well when the opening itself was an announcement, so retrieval is not the only cause. LightRAG produced more of them (7 of 10) than C00 (5 of 10).

LinkedIn prompt, opening “If you're unhappy at work, should you threaten to quit?” C00 wrote a full post that starts “I’m probably going to say something that will make some folks uncomfortable” and ends “Just don’t make threats that won’t lead to any positive change.” Joint success passed, style distance on that post 0.484. C02, style exemplars, stayed a short unpunctuated note (“threatening it doesn’t really help… Be specific With that, most VCs will listen”), failed the completion gate, and had style distance 1.131. That is the opposite of the 3B result in which style examples helped LinkedIn.

Blog prompt, title “One Thing That Never Works: Hiring a Bunch of Agencies Instead of a VP of Marketing.” C00, C05, C06, and C08 all wrote multi-section Lemkin posts about agencies versus a VP of Marketing. C00’s opening was “I’ve been investing for almost exactly 10 years, and one thing that just never works is hiring too many agencies.” C06 and C08 also stayed on agencies, with the retrieved posts pulling in adjacent SaaStr examples. The metric gap on the fresh panel is the ending, not a different argument. C00’s unfinished fresh-panel endings are related-post titles. C06’s matching endings are sentences, for example “If you’re pushing them down paths that slow them down, it’s likely counterproductive.”

## C. What transferred from the 3B search

The 3B factorial is a hypothesis source. Its blog style distances sit near 3. Joint735’s blog distances sit near 1.3. The scales are not comparable. Directions are.

| 3B finding | On Joint735 |
|---|---|
| Dense RAG moves blog style and perspective closer | Not on style. Round 1 dense-only style was 1.324 versus C00 1.325. Perspective was a little closer (1.079 versus 1.161) on five prompts and was not confirmed as a finalist. |
| LightRAG improves blog joint success | Partly, and not on the finalist panel. Round 1 was 3/5 versus 4/5. The fresh round-2 panel was 7/10 versus 4/10, with perspective closer and style flat. LightRAG-only was not retested on the 15-prompt panel. |
| A persona profile hurts blogs | The profile-only cell dropped joint success from 4/5 to 2/5. Dense plus profile looked strong on the selection panels and then lost on style and perspective on the fresh 15. |
| Detailed format increases blog copying | Copy failures stayed at zero. Format-only made style and perspective worse on the five-prompt screen (1.438 and 1.481 versus 1.325 and 1.161). |
| Retrieval lowers LinkedIn joint success | Not on five prompts (dense and LightRAG tied C00 at 3/5). Yes on the next ten: dense was 3/10 versus 4/10, with worse style and worse perspective. |
| Style examples help LinkedIn | Reversed. Style-only was 1/5 joint success and style distance 0.913 versus 0.562. |
| Retrieval makes X posts too long | Not as a rule. Round-1 dense and LightRAG stayed inside 280 characters. Calibration did have one dense tweet hit 256 tokens and 1042 characters. Round 3 had one token-cap tweet in C00 and one in C03, so the ceiling problem is not only retrieval. |
| A persona profile helps X | Reversed on the fresh 10. Style distance moved from 0.979 to 1.131 (paired +0.152, SE 0.074). |
| Style examples hurt X character limits | They did not make posts longer. They made three of five round-1 tweets into `New!!` headlines. |
| Context-free models can use a supplied fact | Transferred for blog percents and `$4m` / `$40m`. Weak on X. Extra invented numbers remain. |
| Context-aware SFT is unnecessary if inference conditioning works | Joint735 was not retrained. Inference conditioning did not beat the context-free cell on the fresh panel, so the extra conditioning is also unnecessary for the default. |

The one-component contrasts that were actually run are in `metrics/round1_contrasts.json` (43 pairs). Thirty-eight factorial cells were never run, including most blog combinations of format with retrieval, and LinkedIn or X combinations of retrieval with profile or style. Those missing cells are listed in that file. This was not a full-factorial marginal-effect estimate.

Profile, style, and detailed format are redundant after this SFT and DPO stack for the default generator. They still change individual drafts. The changes did not survive a fresh panel as a better author distance or a better usable post, except the blog closing habit under dense plus one exemplar.

## D. Cost

Recorded stage times:

| Stage | Seconds | Output |
|---|---:|---|
| Dense retrieval and style exemplars | 19 | 93 prompts |
| LightRAG, two overlapping processes | 223 and 66 | 93 prompts cached |
| Round 1 generation | 3711 | 170 |
| Round 2 generation | 1846 | 120 |
| Round 3 generation | 2234 | 105 |
| Planted-fact generation | 1168 | 42 |

Generation was about 2.5 hours. Preparation, scoring, and this reading stay inside a 3-hour wall clock. LightRAG was the only expensive context build, about 2.4 seconds per prompt once, and it is not in the default. Dense retrieval for a blog prompt is cheap next to a 30-second generation. C06 added about 4 seconds to the fresh-panel mean (35.8 versus 31.4) and several hundred tokens. C08 added about 16 seconds. LinkedIn and X context did not add a quality change worth any extra prompt.

The simplest system is one loaded Joint735 and the medium contract line. No retrieval service is required for the default.

## E. Final system

Use the existing Joint735 adapter. Do not train another SFT or DPO run on the evidence from this search.

Default, all three mediums:

- User instruction naming the medium and Jason Lemkin.
- The one-line medium contract, including the 280- and 3000-character limits.
- No persona profile, no style exemplar, no detailed format block, no dense retrieval, no LightRAG.

Optional, blogs only, and not the default: C06, dense retrieval plus one same-medium style exemplar, profile off, detailed format off. Use it only if a closed final sentence is worth the retrieval dependency. Do not add a router that turns retrieval on for “fact” prompts. Supplied facts belong in the user instruction. Retrieved Lemkin posts did not supply the Northwind facts and did not stop invented figures. A fact-sensitive post should be checked after generation, not given a different architecture up front.

Required checks before a draft is shown:

- X at or under 280 characters. LinkedIn at or under 3000. A tweet that ends normally and is over 280 is still a failure.
- Not empty, not a refusal, not cut off at the token ceiling.
- If the user supplied a figure, that figure is present and the other branch of a paired fact is absent. Extra dollar amounts and percentages are flagged. This check failed often enough, including on blogs that included the right figure, that it should be a validator.

Remaining uncertainty:

- LightRAG-only blogs improved joint success and perspective on a 10-prompt panel and were not on the 15-prompt panel. That arm is an alternative, not a winner.
- Blog C06’s pooled 30-prompt gain is larger than its fresh-panel gain because earlier panels selected it.
- X quality is still uneven. Joint success under-counts paraphrases. Some tweets are headlines. Some miss a supplied fact. Format text did not fix the character limit.
- Social prompts show the model the opening sentence of a real post. Blog prompts show a real title. Neither is a cold user question.
- One seed. No judge of factual support beyond the pattern match and the number lists in `metrics/counterfactual.json`.

Additional training is not justified. The leftover failures are a closing line, a character limit, and invented numbers next to a figure the model can already copy from the instruction. More SFT on this project has already made stopping worse. Another DPO pass would need preferences written for those specific failures, and this search does not show that the frozen model lacks the persona behavior those preferences would be trying to create.

### Held-out protocol, not run

Do not score this experiment’s 93 prompts again, and do not use `data/openai_ft/lemkin_gold_eval.jsonl` as the untouched test. After the recipe above is accepted or explicitly changed, draw a new panel from the reserved families in `experiments/EXP-20261202-004-development-closeout/FINAL_INDEPENDENT_EVALUATION_PLAN.md`. Those reserves were excluded here.

Freeze the checkpoint hash, the decoding settings, the token ceilings, and the double-beginning-of-sequence path used in this run. If a later run switches to the single-beginning-of-sequence tokenization in that plan, record it as a different setup. Generate C00 for all three mediums. Add C06 as a blog-only arm if that optional recipe is still under consideration. Do not add profile, LightRAG, or detailed format unless the recipe was changed before the draw. Use one seed per prompt, the same seed across arms. Report finished, platform limit, style distance, perspective distance, and joint success, with the unfinished reason. For any retrieval arm, report which evidence figures appeared and which numbers were not in the evidence or the instruction. Do not change the recipe after seeing those drafts. If the drafts are used to pick a new recipe, that panel is consumed and a new reserved set is required.

## Reproduction

```text
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/prepare.py prompts
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/prepare.py retrieve
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/prepare.py render
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/generate.py calibrate
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/generate.py round1
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/score.py round1
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/generate.py round2
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/score.py round2
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/generate.py round3
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/score.py round3
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/generate.py counterfactual
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/counterfactual.py score
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-004-joint735-inference/config/score.py counterfactual
```

Round 2 reads `config/retained_round2.json`. Round 3 reads `config/retained_round3.json`. Generation resumes from an existing jsonl and skips rows whose outcome is not `error`. Do not start a second generation against the same file while one is running.
