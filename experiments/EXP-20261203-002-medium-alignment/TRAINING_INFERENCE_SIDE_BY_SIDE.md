# Training and inference side by side

Inference strings are the blocks used by EXP-20261203-001 `system_blocks`. Training strings are the stored rows.

## complete_blog

Training system:

```text
(no system message)
```

Training user:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Inference system for the corresponding arm:

```text
(no system message; chat template inserts the default Llama system block)
```

Inference user:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

## context_free_x

Training system:

```text
(no system message)
```

Training user:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

Inference system for the corresponding arm:

```text
(no system message; chat template inserts the default Llama system block)
```

Inference user:

```text
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

## medium_guidance

Training system:

```text
Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.
Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.
```

Training user:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

Inference system for the corresponding arm:

```text
Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.
Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.
```

Inference user:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air
```

## dense_retrieval

Training system:

```text
Train-only retrieved note from a different post. Use it only where it agrees with the requested post. Provenance: lemkin_train_only, not target-derived.
```

Training user:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air

Retrieved note:
We’re back!! The first major B2B tech event since … well … since Feb 2020 is here! The 7th SaaStr Annual!! Sep 27-29 in SF Bay Area!! What can we expect? A lot of what has made SaaStr Annual great since 2015. A bunch that is new. As things have changed. All outside + open air. Festival style . The event will be an outdoor event at the San Mateo County Fairgrounds instead of inside a convention center. We’ll take advantage of the incredible SF Peninsula weather in September to leverage the 40+ acres of the fairgrounds for our first-ever festival-style Annual. The main stages will all be outside in giant tents with LED screens, and the limited number of indoor activities (all non-core, e.g. co
```

Inference system for the corresponding arm:

```text
Train-only retrieved note. Use it as evidence, not as wording to copy.

[retrieved note]
```

Inference user:

```text
Write a blog post in the style of Jason Lemkin about: SaaStr 2022 Events: Tested, Boosted and Open Air

Retrieved note:
We’re back!! The first major B2B tech event since … well … since Feb 2020 is here! The 7th SaaStr Annual!! Sep 27-29 in SF Bay Area!! What can we expect? A lot of what has made SaaStr Annual great since 2015. A bunch that is new. As things have changed. All outside + open air. Festival style . The event will be an outdoor event at the San Mateo County Fairgrounds instead of inside a convention center. We’ll take advantage of the incredible SF Peninsula weather in September to leverage the 40+ acres of the fairgrounds for our first-ever festival-style Annual. The main stages will all be outside in giant tents with LED screens, and the limited number of indoor activities (all non-core, e.g. co
```

## counterfactual from the targeted joint file

This row is in EXP-20261201-006. It is not in the coverage census unless that census counted it.

```text
Counterfactual edit of a training post. The required figure replaces the original figure. This is not retrieved evidence and the target is no longer an unedited author post.
```

```text
Write a blog post in the style of Jason Lemkin about: How Cheap a Product Can You Have And Still Have Salespeople?

Use this supplied figure, not the original figure: $246m.
```

```text
One question I struggled with a lot in the early days was what price points supported inside sales reps.  It was clear to me that our freemium offering, priced at from $0 to $19/month, couldn’t really support a traditional inside sales team.  And it became clear to me that five-figure or larger ACV deals could clearly support an inside sales team, once I handed those off to sales.
But how low can you go?  Can you really sustain a sales team around a $299/mo product?  A $2000 ACV?  What about a $199 or even a $99/mo price point?
Different companies will have different experiences.  But here’s what I learned.  And do it right, and you can go pretty low.
First, at the low end of the market, there are 2 types of sales:  “Real” sales with demos, leads, a sales process … and 1-Call-To-Close.
And
...[truncated in the markdown view, 6440 characters in the JSONL record]
```
