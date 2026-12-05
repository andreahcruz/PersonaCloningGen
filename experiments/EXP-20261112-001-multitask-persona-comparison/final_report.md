# Multi-task persona comparison

Experiment: EXP-20261112-001-multitask-persona-comparison.
Suite sha256: 632736d2248130bbd5d46a85e597b1e3c6e873287270ec0b2854a90b6a1b381d.
Checkpoint 250 sha256: 11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed.
Historical relabel sha256: 850e9aa88d04fa4e7c9490d5d974715c8a1018c47c7ada340d642b4b2afea530.
Base model: unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit revision f15c379fb32bb402fa06a7ae9aecb1febf4b79ec. Pretraining exposure is not claimed to be independent.
Prompts: 24 ({'x': 6, 'linkedin': 6, 'blog_article': 6, 'blog_opening': 6}).

## Recommendation

B. Overall style distance is lower for the multi-task adapter than the historical relabel, and the interval excludes zero. Lower is closer to the held-out author profile.

## Means

- base: style 1.1821, task 0.7749, completion 0.4583, format 1.0, requested-range 0.875, copy-fail 0.0, first-person prompts 2, stops {'n': 24, 'stop_metadata_available': 24, 'early_eos_rate': 0.7083333333333334, 'length_limit_rate': 0.0, 'interpretation': 'Early EOS and absent final punctuation are not semantic incompleteness.'}.
- relabel: style 1.0061, task 0.8096, completion 1.0, format 0.75, requested-range 0.0, copy-fail 0.0, first-person prompts 0, stops {'n': 24, 'stop_metadata_available': 24, 'early_eos_rate': 0.75, 'length_limit_rate': 0.0, 'interpretation': 'Early EOS and absent final punctuation are not semantic incompleteness.'}.
- multitask: style 0.7192, task 0.6037, completion 0.8333, format 0.8333, requested-range 0.2917, copy-fail 0.0, first-person prompts 1, stops {'n': 24, 'stop_metadata_available': 24, 'early_eos_rate': 0.25, 'length_limit_rate': 0.125, 'interpretation': 'Early EOS and absent final punctuation are not semantic incompleteness.'}.

Writing quality: calibration_failed.

Paired intervals are in metrics/summary.json. Category slices have six families and are exploratory.
Validation loss was not used as evidence of better writing.
