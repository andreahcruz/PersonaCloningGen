# Model selection

No configuration is promoted. Checkpoint 250 stays the reference. Its adapter hash is still `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Retrieval stays off. The one-line title prompt stays the generation prompt. The style vector is not an inference default.

The next direction to design, and not to launch from this run, is CharacterBot-style perspective supervision. The adapter already holds most of the October style the vector was asked to add. The perspective movement that appeared under strong steering arrived with longer drafts, more first person, more questions, and more citation artifacts. A perspective objective would have to be trained from a human-audited, non-leaking opinion key. That key does not exist yet, and CharLoRA is a different adapter layout from checkpoint 250.

TinyStyler is a meaning-preserving rewrite of an existing draft. It does not generate a post from a title, which is the task these panels measure. It is the weaker next step for this gap.
