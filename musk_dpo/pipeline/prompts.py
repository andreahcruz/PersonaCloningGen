"""Prompt templates for the Musk DPO pilot (one place, imported by the notebook builder and the QA code).

Generator = the unadapted base model (Llama 3.1 8B Instruct), so the negatives come from the same starting point the
DPO model will be trained from. Judge = a different model family (Qwen 2.5 7B Instruct), so it does not grade its own
writing. The worked examples are invented (not Musk tweets), so no real post leaks into any prompt.

v4: neutral rewrites were 1.3x longer than the tweet in 85% of accepted pairs (DPO could learn "shorter wins"
instead of style); the rewrite prompt now gives the word count and a maximum, with same-length examples.
v3: briefs copied his distinctive phrases ("in two weeks or so", "using the phrase 'almost done'"), which would hand the
model his wording; the brief prompt now says "describe, do not quote", and the notebook writes two briefs per tweet so
QA can keep one that passes.
v2 after a smoke test: the model kept writing "with no opinion", added stances, dropped facts, missed jokes and
softened certainty. Fixes: worked examples, explicit "keep hedges and absolutes as they are", and the length/format
line is appended by code instead of being written by the model.
"""

# Task 2: neutral content brief (the DPO prompt). Carries the content, not the wording.
BRIEF = """You are preparing a writing dataset. Read a social media post and describe its content as an instruction for a writer, so that the writer could produce a post that says the same thing.

Include: the topic; every factual claim, name, date and number; the opinion or stance only if the post has one, at the same strength; certainty words as they are (probably, definitely, maybe, doomed); the purpose (announce, argue, joke, ask, praise, criticize, warn, recommend, update). If the post is a joke, sarcasm or a pun, say so and explain the joke's idea plainly.

Describe, do not quote: say every idea in different words from the post. Never copy a run of 4 or more words from it (names and numbers are fine), never put the post's words in quotation marks, and never tell the writer which words or phrases to use.

Do not: add any fact, reason or background that is not in the post; mention things the post does not have (never write "no opinion" or "no context"); mention length or format.

If the post cannot be understood without missing context (it replies to someone, depends on an image or link, or refers to something it does not explain), output exactly: UNCLEAR

Examples (invented posts):

Post: The cost of getting to orbit needs to drop by 100x. Otherwise we're not going anywhere.
Instruction: Write a post arguing firmly that the cost of reaching orbit must fall by a factor of 100, because without that there will be no real progress in space.

Post: Prototype engine test went well today. Probably flying next month!
Instruction: Write a post announcing that today's prototype engine test was successful and that a flight will probably happen next month, sounding excited.

Post: My coffee machine has a firmware update. We are living in the future, apparently.
Instruction: Write a joking post noting that the author's coffee machine received a firmware update, sarcastically calling this proof that we now live in the future.

Now the real post. Output only the instruction, starting with "Write a".

Post: {tweet}
Instruction:"""

# Appended by code, so the model cannot get the format wrong.
BRIEF_FORMAT = " Make it a single social media post of about {n_words} words."

# Task 6 comparison: a synthetic title, used like the Lemkin blog titles.
TITLE = """Give the social media post below a short, plain title of 3 to 10 words that names its topic. Do not copy the post's wording. Output only the title, with no quotation marks.

Post: {tweet}
Title:"""

TITLE_PROMPT = "Write a social media post about: {title}"

# Task 3: neutral paraphrase (the rejected answer). Same content, plain style, competent writing.
PARAPHRASE = """Rewrite a social media post in a plain, neutral, standard style, the way a careful corporate communications writer would put it.

Keep exactly the same: the meaning; every fact, name, number and date; the opinion and its strength; certainty words (keep "probably" as probably, "doomed" as doomed, never add "may" or "might"); the sentiment; the point of view (first person stays first person). If it is a joke, keep the joke's content but state it plainly.

Length: the post has {n_words} words. Use about {n_words} words and never more than {max_words}. Formal does not mean longer: cut filler instead of adding words.

Change the style: complete standard sentences, standard capitalization and punctuation, formal everyday vocabulary, no slang, no emojis, no hashtags, no exclamation marks, and use different wording from the original wherever you can. Do not add explanations, context or hedges.

Examples (invented posts):

Post (17 words): The cost of getting to orbit needs to drop by 100x. Otherwise we're not going anywhere.
Rewrite (16 words): Orbital launch costs must decrease by a factor of 100, or space progress will not happen.

Post (12 words): Prototype engine test went well today. Probably flying next month!
Rewrite (12 words): Today's prototype engine test was successful. A flight will probably occur next month.

Post (14 words): My coffee machine has a firmware update. We are living in the future, apparently.
Rewrite (14 words): My coffee machine received a firmware update, which apparently means we now live in the future.

Now the real post. Output only the rewrite.

Post: {tweet}
Rewrite:"""

# Task 6 comparison: a negative written by the base model from the prompt alone (it never sees the tweet).
BASE_FROM_PROMPT = "{prompt}\n\nOutput only the post."

# Task 4: LLM validation of a (tweet, rejected) pair. The judge is not told which one is authentic.
PAIR_JUDGE = """Compare two short social media posts, A and B. Answer in JSON only, no other text.

A: {a}

B: {b}

Return exactly these keys:
{{"same_meaning": true or false, "b_adds_facts": true or false, "b_drops_facts": true or false, "same_stance": true or false, "stance_strength": "same" or "softer" or "stronger", "same_sentiment": true or false, "b_is_fluent_and_coherent": true or false, "b_is_plainer_than_a": true or false, "problem": "short reason, or empty"}}"""

# Task 4: LLM validation of a brief against its tweet.
BRIEF_JUDGE = """A writing instruction was created from a social media post. Check the instruction against the post. Answer in JSON only, no other text.

Post: {tweet}

Instruction: {brief}

Return exactly these keys:
{{"covers_main_content": true or false, "adds_information_not_in_post": true or false, "keeps_stance_and_strength": true or false, "standalone_for_a_writer": true or false, "problem": "short reason, or empty"}}"""
