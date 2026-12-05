"""Authorial-perspective prompt from CharacterBot Table 14.

The deposited prompt paraphrases Lu Xun into modern Chinese. These blogs are
English, and they quote other speakers. The language requirement is therefore
English, and a quoted speaker keeps that speaker's attribution. Jason Lemkin
is not given a guest's claim.
"""
from __future__ import annotations

APR_PROMPT = """Paraphrase the following article from a third-person perspective and accurately convey the original information.
[Requirements]
1. Clear attribution: use phrases such as "Jason Lemkin pointed out," "Jason Lemkin believed," "Jason Lemkin said," or "Jason Lemkin criticized" only for viewpoints that the article presents as Jason Lemkin's. Each paragraph must include at least one explicit attribution to Jason Lemkin when the paragraph states his viewpoint.
2. Sentence-by-sentence paraphrasing: paraphrase each sentence from a third-person perspective. Do not omit information and do not add an interpretation.
3. If the article quotes or paraphrases another person, keep that person's name and do not transfer that person's claim to Jason Lemkin.
4. Output only the paraphrased text.
[Input Article]
{article}
"""
