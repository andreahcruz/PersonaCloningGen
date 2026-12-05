# AuthorMix pilot

Project Gutenberg returned HTTP 503 for both the files URL and the cache URL of the Twain and Austen texts. No public-domain source text was saved. No source adapter was trained, and the signed mixing weights were not optimized.

The local paper trains ten disjoint Gutenberg adapters, then learns signed per-layer coefficients. Those coefficients multiply each adapter's low-rank update while the base model and the adapters stay frozen. This two-author attempt did not reach that step. It is not a reproduction and not a negative result for the mixing rule.
