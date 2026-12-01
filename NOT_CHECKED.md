# Not checked

Everything flagged as unverified or unknown in stages 1–6 that is still open. The source stage is in brackets; details are in DESIGN.md → Status under that stage. Remove an item once it has been checked.

## Numerics and correctness

- **Order of the Magnus-4 GL3 Θ.** Θ = F + (i/h)[F, G] with 3-point quadrature is not printed in Blanes et al.; its order must be measured on `sin(t)*X(0) + Y(0)`. If it is not 4, fall back to the HANDOFF §5.7 pairwise form. [stage 1; due in stage 7]
- **Pure-state fidelity precision.** The dense eigh route is only accurate to about 1e-7 for pure states, because √ρ has eigenvalues near zero. Kets should use closed forms in stage 10. [stage 5]
- **Gradients at degenerate or zero eigenvalues** of `fidelity`, `trace_distance` and `entropy` are untested; they are expected to be unstable (rule 6). [stage 5]
- **Gradients at singular points of coefficients**, such as `t**-1` at t = 0 or `sqrt` at 0. Expected to give inf or nan, as in torch; untested. [stage 3]
- **`Pow` accuracy.** Coefficient powers use torch's complex `**`, which is accurate to rounding but not exact repeated multiplication. Not measured. [stage 3]
- **Realness tolerance scale.** `REAL_RTOL` is relative to the largest coefficient across all rows and batch members, so a batch member with much smaller coefficients could keep a relatively large imaginary part and still count as real. [stage 5]
- **Reference solver at large ‖H‖·T.** Checked only on the standard Hamiltonians over [0, 2]; its error scales roughly as h_fine⁴‖H‖⁵T, so stronger fields need a smaller `h_fine`. [stage 6]
- **Masks ≥ 2^62.** Only `to_index_bits` rejects them; `mul`, `commutes` and `collect` assume callers respect D10. [stage 2]

## Devices and versions

- **MPS.** Nothing has been run on MPS (not available on the development machine), including the int64 bitwise ops in `pauli`. [stages 1, 2, 4]
- **CUDA for `qinfo` and `DensityState.expect`.** `pauli`, `coeff` and `operators` have CUDA tests; the stage 5 functions do not. [stage 5]
- **torch's unbatched `matrix_exp`.** On torch 2.10 (CPU and CUDA), unbatched or batch-of-one complex128 `matrix_exp` is inaccurate at small norms (2e-11 at norm 3e-2); the batched path is accurate. Not yet checked: whether this is a known torch issue, and the full range of inputs that trigger it. Stages 7–8 must use the batched path or `eigh` (see `expm` in `tests/test_reference.py`). [stage 6]
- **`Coeff.__torch_function__` on torch versions other than 2.10.** The passthrough set (`Tensor.add`, `sub`, `mul`, `div`, `eq`, `ne`, `__pow__`) depends on what torch passes for the arithmetic dunders. [stage 3]

## Performance and memory

- **Operator product** materialises every K₁K₂ pair (and M₁M₂ function columns) before collecting. [stage 4]
- **`Operator.dense`** builds `[K, D, D]` before summing. [stage 4]
- **`Coeff.key()`** walks the tree on every call; caching it in `__post_init__` is a one-line change if it shows up in profiles. [stage 3]
- **Reference solver on long trajectories.** It loops in Python over output intervals. [stage 6]
- **`popcount`** copies its 256-entry table to the device on every call (a small host-to-device copy on CUDA). [stage 2]
- **Commuted function products** (`g*h` and `h*g`) get separate columns because their keys differ. Correct, but costs columns. [stage 4]

## Comparisons not done

- **QuTiP.** Not installed in `.venv`, so no cross-check against it (remember QuTiP's `fidelity` returns √F). [stage 5]

## Display

- **Printing of complex batched coefficients** beyond the cases in `test_repr`. [stage 4]

## Tooling

- **The GitHub Actions workflow** `.github/workflows/test.yml` has never run on GitHub. [stage 0b]
- **`expsolve`** is still installed in `.venv` (not uninstalled). [stage 0b]
- **`requirements/*.txt`** were left as they were. [stage 0b]

## Resolved since first flagged

- *Tiny imaginary parts after algebra* [stage 1]: they do occur (up to ~2e-16 relative for `a*b*a`; stage 4). Resolved by the owner's decision to test realness with `REAL_RTOL = 1e-14` (stage 5).
- *Baldwin–Jones fidelity formula* [stage 1]: not used in the code, but used as an independent test reference in stage 5; it agrees with the eigh form to 1e-10 on random mixed states on 1–3 qubits.
- *CUDA* [stage 1]: checked for `pauli`, `coeff` and `operators` (stages 2–4); `qinfo` is still open (above).
