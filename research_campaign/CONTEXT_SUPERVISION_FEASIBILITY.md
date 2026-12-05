# Context supervision feasibility

Authentic context that is both independent of the target and actually present in the target is not available here. Pulling a sentence from another train document and attaching it to a post that never states that sentence would teach the model to ignore the sentence or to insert a fact the author did not write. Mining the target for a sentence and calling it retrieval would not be independent evidence. Neither was done.

What the authentic file does contain is an optional system note on 200 historical social rows. The note tells the model not to quote it. The target does not contain the note. That is selective-context supervision, not numerical following.

The numerical failure in EXP-20261201-002 is therefore still a supervision gap. A separate synthetic file has 12 rows: three invented companies, two ARR figures each, and an X and a LinkedIn target that repeat that figure. The targets are templates. They are marked `synthetic` and are not described as Jason Lemkin's writing. They stay out of the authentic candidate. A later branch may add them only from a fresh copy of pass 2, and only if the authentic candidate still misses a supplied figure.

Missing-information targets were not invented. The application check that a required string is absent remains the control for that case. The training file does not reward a refusal on an ordinary persona request.
