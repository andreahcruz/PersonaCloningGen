# Development model tournament

Question: which existing checkpoint and context setting is the strongest practical persona writer on a broader development panel?

Held fixed: pass 2, every saved checkpoint, the reserved evaluation sets, the pinned base model, the 4,096-token total budget, and decoding 0.7 / 0.9 / 1.15 unless a later decoding stage says otherwise. No weight training. No adapter installation.

The common prompt is one user turn through the direct Llama-3 chat template. Pass 2 is also screened on the historical closeout template, which tokenizes the rendered chat string with default special tokens and can add a second beginning-of-sequence token. Newer adapters were trained with the direct template.

Tournament evaluator: completion-assessment.v2. Reconstructed v1 is preserved in this experiment and is not installed over v2. Style distance is medium-specific and lower means closer. Lexical topic hits are exploratory. They are not a semantic judge. The Qwen judge is not used. There is no aggregate score.

Screen advancement, registered before the new generations: on each primary medium, keep a direct-template candidate whose finished count is within one of the best, whose finished drafts are not over the platform limit, and whose finished style mean is among the closer results. Advance two to four candidates per medium. Always carry pass 2 onto the confirmation panel as the operational baseline. Do not advance a checkpoint only because it is the newest. Epoch 2 step 1816 and DPO step 368 are included because the earlier four-prompt trajectory left them competitive or unresolved. Coverage steps 908 and 1816, the other interleaved intermediates, and the other second-epoch checkpoints were farther on that earlier blog screen and are not regenerated here.

The panel is development material. It is not an independent final test.

## Result

Pass 2 remains the blog and continuation writer. DPO step 735 is the X and LinkedIn writer on length and completion. Interleaved step 3632's four-prompt blog advantage did not appear on the 10-blog confirmation. Epoch 2 step 1816 tied pass 2 on those blogs and failed the 10-post X panel by length. No context arm beat fine-tuning only on the fresh requests. Temperature 0.5 and repetition penalty 1.25 lengthened the pass 2 X post that baseline had kept inside 280 characters. Grounded persona writing failed every prompt on the three persona adapters. The base model passed 5 of 7 and failed the distractor. No adapter was installed. The proposal is `PROPOSED_FINAL_PIPELINE_CONFIG.json`. DEC-046 records it.

Warnings: lexical topic hits are exploratory. Architecture and decoding cells are one draft. Arm H was not generated. QA was not a separate task. v2's authentic false-negative rate is 0.0762. The SaaS-pricing dense excerpt was 16 words. The pass 2 hiring blog with a style example hit the shared token ceiling.
