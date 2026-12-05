# Semantic validation

The span-copying pipeline ran on the same eight ids. It did not call a language model. Eight statements were kept for every document because the sentences were copied, so the old truncation and invented-year failures did not recur.

Copying is not style-neutral supervision, and the sentence cut still changes meaning.

## Meaning changes

- `blog:1389` splits "$2.7 Billion" so one kept statement says "7 Billion in ARR". The subject of "295 Today" is missing, so the number is no longer tied to commercial customers.
- `blog:1` keeps "Your Support Queue Already Has the Expansion Signals." Shalin Jain remains the subject of the HappyFox quantities. That attribution is intact. The second-person heading is not a neutral statement.
- `blog:3036` keeps "Zoom buying Five9 for $15B ... is smart" as a bare assertion. The judgment is the writer's, and the pipeline does not mark it as the writer's judgment.
- `blog:2657` keeps the signup line as a question. The question mark is preserved. The line is an invitation, not a content claim.
- `blog:3441` and `blog:656` keep first person, "Sky is Falling", "Debbie Downerisms", and "vibe code".

## Style

The rhetoric flag, which only catches `I`, `we`, `folks`, `gonna`, `wanna`, and exclamation marks, is already set on 20 of the 64 kept statements. Statements it does not flag still use the author's cadence: "on fire", "is smart", "Same story on sales". A diagnostic LoRA trained on these lines would see authorial wording as content.

## Decision

The frozen audit does not pass. No independent sample was drawn. No neutral corpus was accepted. No diagnostic adapter and no style adapter were trained. The four-arm ablation was not run. The copied statements are not a hand-corrected corpus.
