# Qualitative audit of EXP-20261201-001

The stored file has 105 rows. Ninety-eight were newly generated. Four reuse EOS drafts from EXP-20261130-001 (`smoke|blog|development:06|A|A` and the three ablation blog A rows). Three blog combination-H rows copy the matching task-note drafts, because H selected only that component. The first capacity process failed after load while parsing the chat template and wrote no measurements. The rerun wrote `metrics/capacity.json`. No quality call aborted for memory. The Qwen judge was not used.

Counts by stage: smoke 18, historical social controls 6, ablation 63, combination I 9, combination H 9. That is 17 new smoke drafts, 6 historical, 60 new ablation drafts, 9 full stacks, and 6 new H drafts.

Labels below mean three different things. A measurable finding is a count, length, stop reason, or string overlap. An automated proxy is style distance, topic coverage, or the ending classifier. A qualitative judgment is a reading of the text and is not a validated semantic score.

## Blog

`ablation|blog|development:00|A|A` is the reused closeout draft. Measurable: 1,001 tokens, 790 words, EOS. The post is readable. It uses the short sentence, the repeated “the best,” and a concrete hiring test. Qualitative judgment: it answers a VP-hiring question, then slides from product and customer success into a CRO and net-retention sermon, and closes with three “Dear SaaStr” links. That related-post ending is an author habit. It also leaves the advertised “one simple test” only partly delivered.

`combo|blog|development:00|I|A` is 1,710 tokens, EOS, prompt 562. Factual excerpts and LightRAG were dropped to fit the 768-token budget, so this is not a full stack. Qualitative judgment: it is a four-test list with a SaaStr London promotion at the end. One automated 8-word overlap with the retained context was recorded. The list is coherent and more template-like than the fine-tuning-only post.

`ablation|blog|development:00|G|A` is the style-example condition, 853 tokens, EOS, and it ends by pointing at `http://buff.ly/2wTgK0W`. Qualitative judgment: the examples pulled the draft toward other hiring posts, including “read the rest here,” which is a continuation gesture rather than a finished answer to the title.

`ablation|blog|development:04|C|A` is the format-profile condition, 735 tokens, EOS. Qualitative judgment: it invents a chart (“as you can see above”), a numbered forecast, and an interview with a person named Mohan. Those are generic newsletter moves and unsupported claims. The automated style distance also moved away from the author.

`ablation|blog|development:06|A|A` is the Dear SaaStr control, 473 tokens, EOS. It keeps the question-and-answer shape and gives five concrete tactics. Qualitative judgment: the ending jumps to a related EchoSign story and a link. The post is on topic and readable. It is the cleanest short blog in this sample.

## X

`historical|x|development:00|historical|A` is 61 tokens, 230 characters, EOS. Measurable and on the trained placeholder. Qualitative judgment: it is a recognizable short SaaStr post with a link. It does not mention the VP-hiring title, because the instruction does not contain that title.

`ablation|x|development:00|A|A` is the topic-conditioned instruction, 256 tokens, stop reason length, 1,105 characters. The tail stops at “aren’t lea”. Qualitative judgment: this is the opening of a blog, with “more on that below,” not an X post. Hard truncation is not medium compliance.

`combo|x|development:00|H|A` is 95 tokens, 265 characters, EOS. Qualitative judgment: the length is closer to an X post, and the topic is missed. The text advertises a December 14 CMO event with Gorgias and Algolia. Those details are not in the request. Stopping was bought by changing the subject.

`combo|x|development:00|I|A` is 256 tokens, stop reason length, prompt 812. Qualitative judgment: it stays on the hiring test and then invents a “CEO Blind Spot Effect” and a four-test list. The cap cuts the first test mid-sentence. Long context did not make it an X post.

`ablation|x|development:06|A|A` did end on EOS at 239 tokens and 1,007 characters. Qualitative judgment: the first-customers advice is relevant and concrete, and it is still many times longer than the training median of about 21 words.

## LinkedIn

`historical|linkedin|development:04|historical|A` is 298 tokens, EOS. Qualitative judgment: fluent late-stage-growth advice in the author’s cadence. It is not about the Thoma Bravo title.

`ablation|linkedin|development:04|A|A` hit 768 tokens. Qualitative judgment: it mixes G2 and CB Insights into the Thoma Bravo topic and states growth rates, including “22%+” and “14% vs 12%,” that the request does not supply. The tail is cut off at a heading.

`ablation|linkedin|development:04|B|A` is the task note, 231 tokens, EOS, 1,025 characters. Qualitative judgment: this is the most LinkedIn-shaped of the Thoma drafts, and it still invents “23%” versus “22%” and a “Chief AI Agent” role. Shorter did not mean sourced.

`combo|linkedin|development:04|I|A` is 733 tokens, EOS, prompt 1,293, 3,108 characters. Qualitative judgment: it stays nearer the Thoma Bravo topic than fine-tuning alone, then says spend will grow 19% a year and that almost no additional spend is going into traditional SaaS, and then advises cutting prices. Those claims fight each other. The automated topic score was high because the title words are present. That proxy does not catch the contradiction.

`ablation|linkedin|development:06|A|A` hit 768 tokens in the middle of a tenth tip. Qualitative judgment: the advice is relevant to first customers and reads as a numbered blog forced into the LinkedIn ceiling.

`combo|linkedin|development:00|I|A` is 338 tokens, EOS. Qualitative judgment: a four-point hiring test, readable, on the title, with a podcast link. This is one of the better LinkedIn drafts. It is still one example.

## What the proxies missed

Repetition stayed near zero, so the repetition penalty is doing that job. Topic coverage is high when the title words appear, including in posts that change the subject halfway or contradict themselves. Style distance did not flag the invented interview, the invented event, or the unsupported percentages. Seventeen drafts contained a URL. The author uses short links, so a URL is not itself a failure. No special-token leak was in the matches that were inspected.

The reading supports three separate gaps. Topic-conditioned X usually fails length and stopping, and the one short stop missed the topic. LinkedIn can be on topic and still invent or contradict figures. Blog fine-tuning alone is readable, and the added blocks in this sample pushed the posts toward lists, promotions, or other posts. Those are qualitative judgments plus the measured stop reasons and lengths. They are not a semantic benchmark.
