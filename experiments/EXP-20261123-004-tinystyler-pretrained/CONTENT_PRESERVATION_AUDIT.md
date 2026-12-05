# Content preservation audit

Automatic flags are in `metrics/preservation_ledger.json`. A missing flag is not acceptance. Sentence-initial words such as "And" and "Ah" are flagged as capitalized tokens even when they are not names. The reading below uses the source sentence, not those token flags.

Every TinyStyler output adds material that the source does not state.

- Input 01 gains "20-24 months" and drops 2024. The similarity checkpoint keeps $12 million, 2024, and 18 months, then adds "a year — perhaps two."
- Input 02 gains a two-day hospital effect and a wish about treatment. The similarity checkpoint adds "a slew of complications" and calls an article misleading. Neither sentence is in the source.
- Input 03 gains an Art Museum comparison. The similarity checkpoint also places the museum in New York City.
- Input 04 gains an eight-second departure. The similarity checkpoint adds trucks and distances.
- Input 05 adds the year 2013. The similarity checkpoint adds an oven-shopping claim.
- Input 06 no longer says the count fell because the water rose. It asks why the water is higher and says the marsh will die.

The prompt baseline also changes the passages. On input 01 it drops 2024, adds "huge win," and adds a negation that is not in the source.

No arm preserved all six passages. Embedding similarity was not used as a preservation score. The title-to-passage pipeline was not run.
