# Three ways to learn the author, and what each one actually fits

Sources for the paper claims are `docs/research_audit/FT_RESEARCH_REVIEW.md` and `docs/research_audit/RECOMMENDED_ROADMAP.md`. Those pages checked the local PDFs. This note does not add a new paper reading. Nothing here was trained.

Checkpoint 250 is token-mean QLoRA on the instruct model: a user line that already contains a topic, and loss on the assistant tokens. Articles were 68.6 percent of those tokens. That is supervised instruction tuning. It is not the same objective as next-token training on a raw article with no instruction.

## What each method can use

| Method | Unlabeled X and LinkedIn text | Needs a topic prompt aligned with the document |
| --- | --- | --- |
| Continued topic-to-document SFT | No. A missing or generic topic pairs the wrong instruction with the post. | Yes. Blogs already have publication titles. Social posts do not, and the repair pass did not create trusted ones. |
| Style adaptation on raw author text | Yes. The loss sees the document, not a topic. | No topic is required for the style stage. A later instruction stage still needs real instructions where the format must be followed. |
| Preference optimization | Only after both sides answer the same prompt. This pilot did not produce usable blog pairs. Social pairs would need the same missing topics. | Yes. The prompt is the match. An unmatched authentic post is not a preference. |

## 1. Continued topic-to-document supervised fine-tuning

This is the objective checkpoint 250 already optimized: cross-entropy on the assistant tokens, prompt tokens masked, as Llama 3's own SFT stage does (their PDF page 16, per the audit). QLoRA with NF4 and LoRA on all linear layers is the efficiency method Dettmers et al. found necessary to match 16-bit finetuning on their benchmarks. Rank was not the lever. The practical recipe here is rank 16, alpha 32, AdamW 8-bit, learning rate 1e-4, batch 1, accumulation 16.

A fresh run initializes a new adapter on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`. Continuing checkpoint 250 would keep moving the same adapter. Either way the loss still teaches "given this title, reproduce this article," which includes the article's facts.

The staged reorder of the same 4,000 rows, `EXP-20261114-003`, is the schedule the audit recommended from StyleAdaptedLM and CharacterBot. It did not replace checkpoint 250. Distinct-prompt task adherence moved by −0.049, and the interval included zero. Article length stayed long. Another pass over the same topic-to-document file is the experiment we have already run, plus a schedule variant that also did not win.

Instruction risk: the social lines in that file are still the two generic placeholders. The model has already answered an underspecified social prompt with an autobiographical opening. More of the same mixture does not give those posts a topic. Short-only SFT is a separate risk. Llama 3 reports that short-only supervised data regressed long-context ability (PDF page 24). Our square-root reweight raised the short-token share and moved opening perspective the wrong way.

Memory is the measured article run: peak 15,623 MiB of 16,303, and about 4,207 seconds for 2,986,457 supervised tokens. Host available RAM fell to 386 MB in segment-006. A longer unique-source expansion is about 5 percent more tokens. It remains a confounded add-on, and it still needs social topics the frozen labeling pass did not supply.

Copying: one pass, no extra repeats of the EchoSign articles, and the existing copy check as a guardrail. This pilot's drafts did not paste the paired article, including articles the adapter had been trained on. The memorized behavior we have actually measured is the amplified anecdote under a vague prompt, which is the StyleTunedLM pattern, not a verbatim dump of one blog.

## 2. Style adaptation on raw author text

StyleAdaptedLM trains a LoRA on a base model with unstructured style text, then adds that delta to a separate instruction model's weights. Their direct baseline finetunes the instruction model on the same text with an empty instruction and the corpus as the output. The paper says that baseline weakens instruction following, and it states an 18.55 percent drop for LLaMA (PDF page 6). The merge keeps instruction-following accuracy and raises an authorship classifier. Their style tag is a source label such as `[[BBC]]`, not a topic.

StyleTunedLM next-token-finetunes on author text and sees generations move toward surface style while memorizing names. Masking names reduces copying and also changes the text, because the next tokens depend on the name. They then merge the style LoRA with an instruction LoRA. Their chunks were 256 tokens for a continuation task. That is not evidence for cutting our articles. The audit already says the cleaned tail is part of the document.

CharacterBot pretrains on the author's essays and then finetunes tasks. The transferable piece is that order. The mechanism they add, third-person paraphrases that say "Lu Xun discusses," fights a first-person writer. CharLoRA's extra factors are a small gain on a different benchmark. Neither is the method to copy.

What this optimizes, if the style stage is next-token loss on the article with no topic line: the document's own word sequence. It does not optimize "follow this title." Instruction following has to be preserved by the merge, or by a later stage whose prompts are real. Doing the raw-text stage on the instruct checkpoint is the baseline the paper reports as the instruction-following failure. Our paired chat SFT is not that baseline, and we have not measured the merge.

The unlabeled X and LinkedIn corpus can enter a raw-text stage. It should not be the first stage. Short-only data is the long-context regression in the Llama 3 report, and our own social tokens are a small share that already dominates vague prompts. The first stage that matches the evidence is the admitted train blogs, one pass, no synthetic topic. Social text can wait until that stage has been scored.

Initialization: a new LoRA on the non-instruct Llama 3.1 8B base, not a resume of checkpoint 250. Checkpoint 250 is already an instruct-model adapter. Stacking a raw-text update on it would mix the two objectives. Target modules stay the seven projections, rank 16, alpha 32, because that is the QLoRA configuration this project has actually trained. StyleAdaptedLM and ASTRAPOP do not use that full target set. Changing targets would make the run a second experiment.

Memory and cost are not measured for a base-model load. The article sequences are the same class as the run that peaked at 15,623 MiB. Budget that class, and the same RAM floor, and do not assume a second full model fits beside it. One pass over the 1,642 admitted train blogs is on the order of the 2.1 million blog tokens already counted for that pool, so the wall time is in the same hour as the 4,207-second full pass if throughput stays near 700 supervised tokens per second. That is an extrapolation, not a measurement of this stage.

Overfitting and copying: one pass, train split only, the gold-overlap URLs stay excluded if a later join finds them in a file this study did not, and the October copy check remains the guardrail. Do not mask names as the first control. The audit says that also removes authorial content.

## 3. Preference optimization

Llama 3 chooses SFT, rejection sampling, and DPO over PPO for stability, then runs DPO on human preference batches (PDF pages 2 and 16). ASTRAPOP builds pseudo-parallel paraphrases, finetunes a reference, and then applies PPO, DPO, or contrastive preference optimization against an authorship reward. DPO and CPO beat PPO on their joint score. Low-resource authors stay weaker. Their LoRA is rank 16 on query and value only, and the reward pipeline is extra. The audit's recommendation was not to start DPO here, because no Lemkin preference pairs existed and DEC-007 records that this user cannot choose which draft sounds more like the author.

This pilot asked whether title-matched articles could stand in for those preferences. They cannot. The generated draft usually shares the title and does not copy the article, and it also uses different numbers and a different length. A loss that prefers the authentic completion would be supervised toward those facts and that length. ASTRAPOP's reward is a rewrite score that is supposed to keep meaning fixed. Our pairs do not keep meaning fixed. ORPO and SimPO are not in the local papers as methods we could implement from a primary source.

A DPO step would initialize the policy from a supervised model, normally checkpoint 250, and keep a frozen reference. That is two forwards. The single 8B article run already used 15.6 GiB. This study did not measure a reference-plus-policy fit, and ASTRAPOP's reported times are hours to tens of hours on A40s before counting a reward model. Do not assume it fits on this GPU.

## Which one is a new experiment

Continued topic-to-document SFT is the current adapter, and the staged version of it has been scored. Preference optimization needs pairs this pilot did not produce. The method that uses authentic writing without a synthetic topic, and that the audit distinguishes from instruction SFT, is a base-model style LoRA followed by a merge into the instruct weights. That merge has not been run.
