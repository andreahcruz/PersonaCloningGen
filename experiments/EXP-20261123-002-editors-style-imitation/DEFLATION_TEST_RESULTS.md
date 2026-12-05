# Deflation tests

`config/test_editors_math.py` passed seven deterministic checks on a CPU tensor module. No language-model weights were changed.

- The low-rank basis matches a dense SVD of `B A`.
- Strength 0 leaves the module output unchanged.
- Deflated activations are orthogonal to the basis within `1e-5`.
- The forward hook replaces the input seen by both the base weight and the LoRA branch.
- Gradients reach the base weight and both LoRA factors.
- Token-at-a-time forwards match one full forward, which is the cache behavior of a stateless projection.
- A saved basis restores the same projection. A zero style adapter is not the nonzero diagnostic adapter.

These tests do not replace a trained EDITORS run.
