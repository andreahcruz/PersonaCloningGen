# EXP-20261125-017-popp-eval

WAVE-C-23 has prepared Popp steering calibration and has not saved a result. This manifest registers the script. It is not a finished result.

`config/evaluate.py` loads the EXP-20261125-015 Popp store, calibrates lambdas 0.0, 0.05, 0.1, 0.2, and 0.4 on Lemkin train text, then plans 192-token greedy development drafts. The script writes `metrics/evaluation.json` only at the end. That file is absent. The script does not set a random seed. Gold evaluation and Chroma retrieval do not apply. A Twain sentence is used only as an embedding comparison, which the script itself says is not a second trained author.
