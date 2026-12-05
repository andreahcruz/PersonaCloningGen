# Model selection

Keep checkpoint 250.

The new train-only blog trajectory did not produce a checkpoint with a convincing gain in authorial style or perspective on unseen validation families. The closest snapshot, step 215 (`2f1fa7001d63e3a13affcc1150201572a04209c2a2feaa48cd0dd9d6b8869702`), differs from checkpoint 250 by −0.008 style and −0.024 perspective, and both intervals include zero. It also copies more 8-grams from the prompted Dear SaaStr articles.

This run does not separate corpus coverage, removal of social tasks, and step count. It does not establish an optimal step count. The lower training loss at later steps did not become a held-out style win.

Do not promote the new adapter. Do not start another training run from this result. Do not treat the unused test sample as permission to keep searching.
