# Not checked

Everything flagged as unverified or unknown in stages 1–10, and in the reviews, that is still open. The source is in brackets: a stage, whose details are in DESIGN.md → Status, or "review", meaning NOT_CHECKED_ACTIONS.md, ALGEBRA_ISSUES.md or SOLVER_ISSUES.md. Remove an item once it has been checked.

Items that start with the word ATTENTION followed by a colon need a decision or an action from the owner before Claude works on them. Search for that word and colon to find them; HANDOFF.md §0 lists every one across all documents. Measurements and prototyped fixes for most items are in NOT_CHECKED_ACTIONS.md (2026-12-01).

## Numerics and correctness

- **Pure-state fidelity precision.** The eigh route is accurate only to 2.5e-8 for pure states given as density states. Computing the singular values of √ρ√σ instead was prototyped, and gives 2e-15. Not yet applied or tested in the repo. [stage 5, review]
- **`fidelity` raises in backward at rank-deficient ρ.** With a pure first argument, the backward pass raises "linalg_eigh_backward: … ill-defined" rather than returning an unstable gradient. The SVD form above gives NaN instead. `entropy` at a pure state gives a NaN gradient. Both need a docstring note and tests pinning the behaviour. [stage 5, review]
- **ATTENTION: Realness tolerance scale.** Confirmed: `REAL_RTOL` uses one maximum over all rows and batch members, so `[1e15, 1]·Z₀ + [0, 1j]·X₀` counts as Hermitian, and `expect` drops member 1's imaginary part. The proposed fix uses a per-member maximum. It changes the D6 realness test the owner chose in stage 5, so it needs approval. [stage 5, review]
- **ATTENTION: Non-Hermitian H.** Measured: the ket path gives e^{−iHT}ψ, and the density path gives Uρ₀U⁻¹, not Uρ₀U†. `DensityState.rotate` is exact for any complex θ, so the claim in the `evolve` docstring that it "assumes real θ" is wrong. The owner should choose between rejecting non-Hermitian H for density states and documenting both behaviours (SOLVER_ISSUES #4). Not measured: a time-dependent non-Hermitian H. [stages 7, 8, 9, review]
- **Non-normalised initial kets** in `evolve` have not been tried. The solver is linear, so they are expected to work, but no test exists. [review]
- **Gradients through `fidelity`, `trace_distance` or `entropy` of a state produced by `evolve`** have not been tried. They are expected to hit the backward failure above for pure density states. [review]

## Devices and versions

- **MPS cannot work.** PyTorch's MPS backend has no float64 or complex128 (PyTorch MPS notes), and magpy needs both. This comes from the documentation, not a run. `set_default_device('mps')` is accepted today and fails later; it should raise a clear ValueError. [stages 1–10, review]
- **CUDA for `qinfo`.** Verified correct on CUDA against the CPU (≤ 1e-10, batched) by a scratchpad script during the review, but `tests/test_qinfo.py` has no CUDA test. [stage 5, review]
- **ATTENTION: torch's unbatched `matrix_exp`.** Reproduced on torch 2.10. Inputs with a 1-norm between about 0.014 and 0.045 give errors up to 5e-11, at every size from 2 to 8. Real float64 and CUDA are affected too, which corrects DESIGN Status (stage 6), where it says complex128 only. No upstream issue was found. Searching `pytorch/pytorch` issues and filing a report is the owner's call. magpy's library code does not use `matrix_exp`, and tests must keep using the batched path or `eigh`. [stage 6, review]
- **ATTENTION: `Coeff.__torch_function__` on torch versions other than 2.10.** `tests/test_coeff.py` already covers every Tensor dunder, so a torch-version matrix in CI would detect a change. That needs CI working (Tooling) and a push to GitHub. [stage 3]

## Performance and memory

- **Operator product** materialises every K₁K₂ pair and M₁M₂ function columns before collecting: a 7.7 GB CUDA peak for one 12-qubit product (ALGEBRA_ISSUES #4). Canonical ordering in `Coeff._mul` and `_add` (ALGEBRA_ISSUES #1) shrinks M first. Chunking the pair axis comes after that. [stage 4, review]
- **Commuted function products** (`g*h` and `h*g`) get separate columns: M = 405 for `H**4` of a 2-qubit H. The fix is the same canonical ordering. [stage 4, review]
- **`Operator.dense`** builds `[K, D, D]`: 1.2 s and 4.3 GB at N = 8 with K = 4096, and at N = 10 it tries to allocate 69 GB and fails. A prototyped scatter into `[D, D]` gives identical results in 39 ms. `qinfo._dense` has the same problem. [stage 4, review]
- **`Coeff.key()`** walks the tree on every call and takes 68% of the time in `H**4`. Caching it in `__post_init__` is a one-line change. [stage 3, review]
- **`popcount` and `_i_pow`** copy their tables to the device on every call, on CUDA only (on the CPU `.to` is a no-op). Cache the tables per device. [stage 2, review]
- **ATTENTION: Exactly-zero Θ rows.** Pairs of static rows give commutator rows with coefficient exactly 0, for example `0·Z0` in Θ for `sin(t)*Z(1) + X(0) + Y(0)`, which costs 10 extra rotations per S4 step. Dropping them needs a detached test of "this row is static", which is a question of how rule 4 applies. The pair memory itself is negligible at realistic K. [stage 7, review]
- **`DensityState.rotate`** runs a `collect` on every call (1300 `torch.unique` calls in 50 one-qubit steps). The remedy is one rotation per group of commuting Θ rows (DESIGN Later). [stage 8, review]
- **Kets at larger N.** `Ket.expect` peaks at 6 GB for a 17 MB ket (N = 20, K = 40) and runs out of memory at N = 22 on a 12 GB card, because `_paulis_on` materialises `[B', K, D]`. It needs chunking over rows, and so does `Operator * Ket`. `Ket.rotate` uses about 10× the ket's size (byte-table `popcount` on `[D, 8]`). `Ket.to_density` is O(4^N·2^N). [stage 10, review]
- **ATTENTION: Autograd memory in `evolve`** grows linearly with the steps: 154 kB per step for a 1-qubit ket and 1.18 MB per step for a 3-qubit density state, so 10⁵ steps would need about 118 GB. Remedies are checkpointing over blocks of steps (a new `evolve` argument), an adjoint method, or documenting the limit. Owner's choice. Not measured beyond 3 qubits (density) or 12 (kets, cost only). [stage 9, review]
- **CUDA is slower than the CPU** for `evolve` at every size measured, up to 12-qubit kets: synchronisations in `torch.unique` and in structural reads, and per-rotation kernel overhead (SOLVER_ISSUES #5). [review]

## Display

- Nothing open. Complex batched coefficients print correctly, apart from ALGEBRA_ISSUES #12.

## Documentation

- **Small corrections found by the review:**
  - DESIGN Status (stage 3) says coefficient singularities give "inf or nan". Complex `0**-1` is NaN in torch.
  - DESIGN Status (stage 6) says the `matrix_exp` problem is complex128 only.
  - `tests/reference.py` `propagator` should state its accuracy rule: h_fine·‖H‖ ≲ 0.025 gives ≲ 1e-12 (measured up to ‖H‖T ≈ 200 against QuTiP).
  - The "real θ" sentence in `evolve` (`solver.py:65`).

  [review]

## Tooling

- **The GitHub Actions workflow** would fail at test collection: `test_coeff`, `test_operators`, `test_magnus` and `test_evolution` import numpy, torch does not depend on numpy, and `.[test]` installs only pytest. Adding numpy to the `test` extra in `pyproject.toml` should fix it. Claude can make this change. This is inferred from the imports and package metadata, not run. [stage 0b, review]
- **ATTENTION: Running CI on GitHub.** The workflow has never run there, and confirming that it passes, with or without the numpy fix, needs a push. [stage 0b]
- **ATTENTION: `expsolve`** is still installed in `.venv`. Nothing imports or depends on it. Uninstalling it needs approval. [stage 0b]
- **ATTENTION: `requirements/*.txt`** duplicate `pyproject.toml`, are used by neither workflow, and miss numpy. Deleting them needs approval. [stage 0b]

## Resolved since first flagged

- *Order of the Magnus-4 GL3 Θ* [stage 1]: measured in stage 7 on `sin(t)*X(0) + Y(0)`. The global error falls 16.0× per halving (slope 4.00), the same as GL2, so the HANDOFF §5.7 fallback is not needed.
- *Kets in `qinfo`* [stage 5]: implemented in stage 10 (closed forms for `inner`, `fidelity`, `purity`, `entropy`; `to_density` otherwise) and tested against dense values.
- *Order after splitting and end to end* [stage 7]: S2 and S4 measured at slopes 2.004 and 4.000 for a fixed Θ (stage 8). `evolve` measured at 4.0× (midpoint) and 16.0× (Magnus-4) per halving on every standard Hamiltonian that is not exact, GL3 at 64× (order 6) on the commuting time-dependent H, and `2*Z(0) + 3*Z(0)*Z(1)` exact to 4e-13 (stage 9).
- *Tiny imaginary parts after algebra* [stage 1]: they do occur (up to ~2e-16 relative for `a*b*a`; stage 4). Resolved by the owner's decision to test realness with `REAL_RTOL = 1e-14` (stage 5).
- *Baldwin–Jones fidelity formula* [stage 1]: not used in the code, but used as an independent test reference in stage 5; it agrees with the eigh form to 1e-10 on random mixed states on 1–3 qubits.
- *CUDA* [stage 1]: checked for `pauli`, `coeff` and `operators` (stages 2–4), and for `magnus`, splitting and `evolve` (stages 7–9); `qinfo` is still open (above).
