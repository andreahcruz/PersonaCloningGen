# Subspace validation

The diagnostic basis is computed from the LoRA factors. `ΔW = B A` is not formed as a dense matrix. `Q_B` is the surviving column space of `Bᵀ`. `A_eff = Q_Bᵀ A`. The basis is the leading left singular vectors of `A_effᵀ`, which are the right singular vectors of `A_eff`.

On a fixed random rank-4 update, the low-rank basis matched the dense SVD subspace. The singular-vector overlap was identity within `1e-4`, and the basis was orthonormal within `1e-5`. The test is `config/test_editors_math.py`, function `test_basis_matches_dense_svd`.

No content adapter has been trained, so there is no persisted model subspace yet. The operator used by a future run is `P⊥ = I − V Vᵀ` with `k = 8` on query, key, and value inputs.
