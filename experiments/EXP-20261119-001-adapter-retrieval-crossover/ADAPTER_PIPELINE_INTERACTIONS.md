# Adapter × pipeline interactions

The question was whether a previously weaker adapter would pass checkpoint 250 once both saw the same evidence. On these topics, retrieval changes the level of every adapter in the same direction. It does not produce a demonstrated change in who is closest to the author.

## Same direction, different size

On the 24 confirmation topics, dense retrieval increases October style distance for checkpoint 250 (+0.45), seed 43 (+0.46), and blog-only step 215 (+0.30). All three intervals exclude zero. Perspective moves the same way for all three, and those intervals also exclude zero. There is no arm that style-improves when another style-worsens.

The screening set had shown seed 43 and blog 215 with slightly better dense means than checkpoint 250, intervals from about −0.70 to +0.40. Confirmation puts blog 215’s dense mean 0.125 closer and seed 43 0.019 farther, both intervals including zero. The screening sign change was a 12-topic observation. It is not a ranking reversal.

## Where the arms do differ

Blog 215 was the heavy copier on the screening dense condition (mean 34 shared 12-grams, and one sales-commission draft opened with a different Dear SaaStr question taken from the notes). On confirmation the copying is a minority event for every arm: 4 or 5 drafts out of 24, medians zero, maxima 93 to 214. Checkpoint 250 is in that minority too. A dense style mean that looks better can be one of those drafts. That is why blog 215 is not selected over checkpoint 250.

Seed 43’s retrieval-off style is statistically indistinguishable from checkpoint 250 on both the 12- and 24-topic sets. Its style-excerpt condition is the one contrast whose interval versus checkpoint 250 excludes zero, and it is in the worse direction (+0.108, [+0.003, +0.229]). Seed 43 also has the highest retrieval-off URL-draft rate on confirmation (0.33 versus 0.17).

The base model was only in the screen. Retrieval moved its style from 1.84 to 1.49 and left it well behind the adapters. The base model’s paired dense gap versus checkpoint 250 still includes zero because checkpoint 250 also gets worse. The base model’s retrieval-off gap does not.

## What this does not support

It does not support turning dense retrieval on for the default persona path. It does not support promoting seed 43 or step 215. It does not support the claim that the adapters ignore evidence: URL-draft rates drop, and a minority of drafts copy the notes at length. It does support the narrower claim that the notes are a poor fit for the October style and perspective features, including when the model does not copy them. Most dense drafts have zero 12-gram overlap and still sit farther from the author profile.
