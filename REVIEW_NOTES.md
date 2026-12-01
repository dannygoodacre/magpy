# Review notes

Notes for reviewing stages 2–10 of REWRITE_PLAN.md:

- the algebra (stages 2–5)
- the dense reference and convergence harness (stage 6)
- Magnus Θ (stage 7)
- splitting (stage 8)
- the LvN solver (stage 9)
- kets and the Schrödinger solver (stage 10)

Written 2026-12-01. Updated the same day after stage 7, after the solver review that followed stage 10, and after both issue lists were re-verified and NOT_CHECKED.md was worked through.

## Scope

Complete and tested. The full suite has 405 tests: 400 pass and 5 are strict xfails that pin known bugs (SOLVER_ISSUES.md #1 and #2).

| Stage | Module(s) | Tests |
|---|---|---|
| 2 | `magpy/pauli.py`, `magpy/_config.py` | `tests/test_pauli.py` (37) |
| 3 | `magpy/coeff.py` | `tests/test_coeff.py` (73) |
| 4 | `magpy/operators.py` | `tests/test_operators.py` (38) |
| 5 | `magpy/qinfo.py`, plus `DensityState.expect` and `as_state` in `magpy/states.py`, and `pauli.overlap` | `tests/test_qinfo.py` (30) |
| 6 | `tests/reference.py` (test code, not part of the package) | `tests/test_reference.py` (18) |
| 7 | `magpy/magnus.py` | `tests/test_magnus.py` (50) |
| 8 | `DensityState.rotate` in `magpy/states.py`; `magpy/splitting.py` | `tests/test_splitting.py` (17) |
| 9 | `magpy/solver.py` | `tests/test_solver.py` (35) |
| 10 | `Ket`, `ket`, `basis` in `magpy/states.py`; the Ket branches of `magpy/qinfo.py` | `tests/test_ket.py` (59) |
| review | the solver side, against references that share no code with magpy | `tests/test_evolution.py` (37, 5 of them strict xfails) |

`tests/test_import.py` (11) is the stage 1 smoke test.

No module has an unfinished stub. The remaining `NotImplementedError`s are the abstract base `Coeff._eval`, which every node class overrides, and the two method bodies of the `State` protocol.

**Not done yet: stage 11.** That covers the convergence study in `convergence/`, the README, docs, and tidying old files (`scratch/`, `testing/`, `docs (out of date)/`, the `../magpy-old` worktree). Example scripts and notebooks already exist (see "Where to look").

## State of the branch

- Stages 2–5 are committed on `rewrite` (`cc8cd16`), and so is stage 6 (`73755b0`).
- **Stages 7–10 and both reviews are uncommitted.**
  - Modified:
    - `magpy/magnus.py`, `magpy/splitting.py`, `magpy/solver.py` and `magpy/states.py` (previously stubs)
    - `magpy/qinfo.py` (the Ket branches)
    - DESIGN.md, NOT_CHECKED.md, REWRITE_PLAN.md and REVIEW_NOTES.md
  - New:
    - the tests `tests/test_magnus.py`, `test_splitting.py`, `test_solver.py`, `test_ket.py` and `test_evolution.py`
    - ALGEBRA_ISSUES.md and SOLVER_ISSUES.md
    - `examples/` and `examples_jupyter/`
- **Reviews.**
  - Two review documents exist: ALGEBRA_ISSUES.md (stages 2–7) and SOLVER_ISSUES.md (stages 7–10).
  - Neither is the plan's per-stage `/code-review high` in a fresh Opus 5.5 session, and **no such review is recorded for any stage**.
  - **None of the issues in either document has been fixed.** The fixes for SOLVER_ISSUES #1 and #2 were tried on a copy of the repository: every test passes with both applied, but they are not in the code.

## Where to look

- **DESIGN.md → Status, stages 2–10.** Each entry lists what was done, departures from the plan, how it was tested (including a mutation check), and what was not verified.
- **ALGEBRA_ISSUES.md.** 16 issues in the algebra (#14–#16 were added when it was re-verified).
  - The worst are:
    - `allclose` false negatives for equal time-dependent operators (#1)
    - algebraic zeros that never vanish (#2)
    - invisible zero rows that raise the inferred N (#3)
  - It also records that batching and CUDA were checked for the algebra and `qinfo`. That check was a script, not a test in the repo.
- **SOLVER_ISSUES.md.** 9 issues on the solver side, and the evidence that the numerical methods are correct.
- **NOT_CHECKED.md.** The live list of open questions from stages 1–10 and the reviews. It is up to date: answered items have been removed, and items that need the owner first are marked **ATTENTION**.
- **NOT_CHECKED_ACTIONS.md.** A snapshot of the investigation that updated NOT_CHECKED.md. It has the measurements behind each answer, and the fixes prototyped for fidelity, `dense`, `Ket.expect` and `Coeff.key()`.
- **The one design change.** D6 realness is now a relative tolerance, |imag| ≤ `REAL_RTOL` · max|c| with `REAL_RTOL = 1e-14`, instead of the exact `imag == 0` test.
  - This was the owner's decision on 2026-12-01, after stage 4 measured imaginary parts of about 1e-16 left by products such as `a*b*a`.
  - `Operator.is_hermitian` is the single implementation.
  - DESIGN §1, §3 and §8 are updated.
- **Stage 7 derivation.** The module docstring of `magpy/magnus.py` derives Θ = F + (i/h)[F, G] from Blanes et al. eqs. (243), (246) and (249)–(250). The factors of i and 1/h appear only in `_theta_magnus4`.
- **Examples.** Every script checks its results against exact or independent values and ends with "all checks passed".
  - **Algebra:** `examples/01`–`05`.
  - **Solver:** `examples/06_lvn_solver`, `07_schrodinger`, `08_spin_chain` and `09_batches_gradients_control`.
  - **Notebooks:** matching ones are in `examples_jupyter/`, saved without outputs. The 06–09 notebooks are generated from the scripts' sections and were executed cell by cell in a Jupyter kernel.
  - **Stale text:** examples 01 and 04, and their notebooks, still say that kets and `mp.evolve` do not exist yet (SOLVER_ISSUES #9).

## Departures and choices worth a second look

**Stage 2: Pauli core**

- `from_label('')` returns the identity.
- `to_label` raises instead of truncating.
- `to_index_bits` also rejects negative masks and `n_qubits` outside [0, 62].

**Stage 3: coefficients**

- **`__torch_function__` passthrough.** It returns NotImplemented for `Tensor.add`, `sub`, `mul`, `div`, `eq`, `ne` and `__pow__`, which are the functions torch 2.10 actually passes, not the dunders the design names.
- **Lists and tuples** are converted element by element. This keeps float64 precision and the autograd graph of any tensors in the list. Operators reuse this through `coeff._lift`.
- **Folding** goes beyond DESIGN §4.5:
  - numbers move to the left of a product
  - nested numeric products and nested powers fold
  - `t/0` raises at construction
  - `x**0` and `x*0` are deliberately **not** folded, because folding would drop the batch shape
- **`_eval` shape.** It returns a time axis of 1 for subtrees without a time dependence, and `__call__` expands it.
- **Shape checks.** A plain callable that returns the wrong shape raises ValueError.

**Stage 4: operators**

- **Invariant:** `coeffs.shape[2] == (batch_size or 1)`.
- **One column-layout helper, `_layout`, and one product, `_product`.**
- **A `Const` Coeff is treated as a scalar,** so it never becomes a time-function column.
- **Zero-row operators.** `comm` of commuting operators gives an operator with K = 0, which prints as `0`.
- **`A**0`** returns the unbatched `I`.
- **Division by a zero tensor** gives inf, as in torch, while Coeff division by the Python number 0 raises. ALGEBRA_ISSUES #6 found that `X(0)/0` actually gives NaN.
- **Printing** shows a batched coefficient once when all its entries are equal.
- **`g*h` and `h*g`** are kept as separate function columns. The result is correct; it only costs extra columns.

**Stage 5: quantum information**

- **N inference (D5)** lives in one helper, `qinfo._system`. A state's own N takes precedence over `n_qubits`.
- **`fidelity` uses the eigh form,** not Baldwin–Jones. The tests use Baldwin–Jones as an independent cross-check, and the two agree to 1e-10.
- **`purity`** uses re² + im², so its gradient is smooth at zero coefficients.
- **`ptrace`** accepts time-dependent operators, renumbers kept qubits in `keep` order, and rejects an empty `keep`.
- **`DensityState`** validates its operator and `n_qubits` in `__post_init__`.

**Stage 6: dense reference and harness**

- **The reference is Richardson-extrapolated midpoint**, (4U_{h/2} − U_h)/3, rather than the plan's plain midpoint at fine steps.
  - Plain midpoint stalls near 1e-11.
  - With `h_fine = 1e-3` the reference is accurate to about 1e-12 on the standard Hamiltonians over [0, 2].
  - The solver review found that it agrees with QuTiP to 7e-14 (kets) and 9e-14 (density matrices) on a 2-qubit H over [0, 2].
- **Steps are exponentiated with `eigh`, not `matrix_exp`.** As a result the reference requires a Hermitian H.
- **torch 2.10's unbatched `matrix_exp` is inaccurate at small norms**, with errors up to 2e-11 at norm 3e-2; the batched path is accurate. `test_unbatched_matrix_exp_is_inaccurate` pins this.
- **The convergence fit floor is 1e-10**, not the plan's 1e-12.
- **`EXACT_TOL = 5e-12`**, with the reason written in the test.

**Stage 7: Magnus**

- **`_comm_same_rows` returns uncollected rows `(x, z, c)`**, not an Operator, so Θ is collected once.
- **Zero commutator rows are kept.** Two anticommuting static rows give a Θ row with coefficient exactly 0. Dropping it would need a value test (rules 2 and 4).
- **Blanes eq. (253) has a typo:** α₂ carries an extra factor 1/12. The code does not use (253); it matches (254). This was checked against the page image of the PDF.
- **The global order was measured with each Θ exponentiated exactly through `eigh`.** Measured ratios per halving: 4.00 for midpoint, and 16.00 for both Magnus-4 methods (GL3 needs no fallback).
- **Test helpers to read closely.** `logm_unitary` in `tests/test_magnus.py` (the dense Θ used as the local reference) and `expm_herm` are written in the test, through `eigh`.
- **Tolerances.**
  - The order tests require every error ratio to be within 10% of 2^p. Measured ratios were within 5%. The reason is written in the test.
  - The closed-form checks use 1e-14. Measured differences were ≤ 1e-16.
- **A weak spot in the mutation check, by design.** Weighting `first_moment` by c_j instead of c_j − ½ is caught only by the quadrature tests. That mutation adds (h/2)F to G, and [F, F] = 0, so Θ does not change.
- **Θ divides by h**, so a zero-length step gives NaN (SOLVER_ISSUES #2).

**Stage 8: rotation and splitting**

- **θ passed to `rotate`** is `[]` when unbatched and `[B]` when batched; `[1]` counts as batched with B = 1. `s2` passes `static_coeffs[k, 0]` for an unbatched Θ so that a batch size of None survives the step. DESIGN §6 and the `State` docstring were updated to match.
- **Identity rows of Θ need no branch.** On the density path, every row of ρ commutes with I, so the rotation is a no-op. On the ket path, it applies the global phase.
- **No assertion that θ is real,** because that would be a value test. The review found that `rotate` is in fact exact for complex θ: it is a similarity transform. That makes the density path solve dρ/dt = −i[H, ρ] literally for non-Hermitian H, which disagrees with the ket path (SOLVER_ISSUES #4).
- **Pruning** drops rows with 2^N·max_b|ρ_P| ≤ `prune_tol`, and only when nothing requires gradients. The comparison is `> tol`, which drops NaN rows silently (SOLVER_ISSUES #1).
- **Measured** for a fixed Θ: S2 slope 2.004, S4 slope 4.000.
- **Mutation note.** Not merging the middle half-steps is caught only by the exact-sequence tests, because the operator is the same.

**Stage 9: LvN solver**

- **Static H** builds no Θ. `split(state, H, h)` uses h as the splitting scale, so `s2` and `s4` accept a 0-d tensor scale. This handles non-uniform grids.
- **Padding to the batch.** An unbatched value (the initial state under a batched H, or a callable returning `[]`) is repeated for every member, so every `expect` entry is `[B, T]` in a batched run.
- **`Result.states`** includes the initial state, so it has T entries, and `states[-1] is final`.
- **Hermitian H is not checked.** That would be a value test.
- **Measured.** Every method matches its order on every standard Hamiltonian. GL3 is order 6 on the commuting time-dependent H, where only quadrature error remains.

**Stage 10: kets**

- **One helper, `states._paulis_on`,** applies K Pauli rows to a batch of kets as a gather, giving `[B', K, D]`. `rotate`, `expect`, `Operator * Ket` and `to_density` all use it.
- **`qinfo` on kets:**
  - closed forms for `inner` (two kets), `fidelity`, `purity` and `entropy`
  - everything else goes through `to_density()`, which keeps all 4^N rows and costs O(4^N·2^N)
- **`ket` uses the correctly rounded 1/√2.** A computed norm was 1 ulp low.
- **`from_dense` does not normalise.**
- **Measured.** The ket path matches the reference including the global phase. It agrees with the density path to 1e-12.

**Solver review (`tests/test_evolution.py`, SOLVER_ISSUES.md)**

- **Why the new tests exist.** The stage 9–10 tests measure against `tests/reference.py`, which builds its dense H from magpy's own `H.at` and `pauli.dense`. The new tests use:
  - an exact closed form (a circularly driven qubit coupled to a second qubit, solved in the rotating frame, ‖H‖T ≈ 10)
  - QuTiP's `sesolve` and `mesolve`, skipped if QuTiP is absent
  - a 3-qubit chain
  - d⟨O⟩/dT by autograd against the Heisenberg equation
- **Results.** Every method lands within 1.3% of its claimed ratio per halving (4× midpoint, 16× Magnus-4) on all of these, for both paths.
- **Properties also tested:**
  - time reversal, exact to 7e-16, which shows that decreasing grids work
  - gradients with respect to the time grid and the initial state (gradcheck)
  - conservation of trace, purity and norm
  - mismatched batches raise
- **Strict xfails.** `test_nan_in_H_reaches_a_density_state` and four cases of `test_repeated_time_is_a_zero_length_step` pin SOLVER_ISSUES #1 and #2. A fix turns them into failures until the marks are removed.
- **Mutation check.** A bug in what the reference shares with the solver (t evaluated as −t in `Coeff`) fails 8 of the new tests but only 2 of the stage 7–10 tests. The algebra tests catch that particular mutation directly.
- **Tolerances.** Order assertions follow `test_solver.py`: slope within 0.1, last ratio within 5%. Measured ratios are written next to each assertion.

## Known open items

Details are in SOLVER_ISSUES.md, ALGEBRA_ISSUES.md and NOT_CHECKED.md.

**Bugs found and not fixed**

- **Silent NaN on the density path.** NaN rows are pruned, so a corrupted run returns a plausible trace-1 state (SOLVER_ISSUES #1).
- **Zero-length steps.** A repeated time in the grid gives NaN in Magnus-4 (SOLVER_ISSUES #2).
- **Algebra:** `allclose` false negatives, zeros that never vanish, and zero rows that raise N (ALGEBRA_ISSUES #1–#3). The rest of that document is medium or low severity.

**Owner decisions needed**

- **An initial density operator on fewer qubits than H** is silently renormalised under D5: ⟨Z₀⟩(0) = 2 in the example. The ket path raises for the same mistake (SOLVER_ISSUES #3; related to ALGEBRA_ISSUES #3).
- **Non-Hermitian H.** Either reject it on the density path, or document both paths' behaviour (SOLVER_ISSUES #4).
- **GL3 as the default.** It was never more accurate than GL2 on non-commuting H; its advantage is order 6 on commuting H (SOLVER_ISSUES #8).
- **Everything marked ATTENTION in NOT_CHECKED.md.** HANDOFF.md §0 collects all the owner decisions in one list.

**Performance**

- **Cost per step** is dominated by a fixed overhead per Pauli rotation: 9–12 ms per step for one qubit on the density path, 5–6 ms on the ket path. The higher figures include the zero identity row that `sum(...)` leaves in H.
- **CUDA was slower than the CPU** at every size measured, up to 12-qubit kets. Batching is nearly free (SOLVER_ISSUES #5).
- **Algebra:**
  - the operator product materialises every K₁K₂·M₁M₂ pair
  - `dense` builds `[K, D, D]`
  - `Coeff.key()` is not cached

**Numerics and devices**

- **Pure-state fidelity.** Kets use closed forms, but a pure state given as an Operator or DensityState still goes through eigh. That is accurate only to about 2.5e-8, and the backward pass **raises** at a rank-deficient first argument. An `svdvals` fix is prototyped (ALGEBRA_ISSUES #15, NOT_CHECKED_ACTIONS N1–N2).
- **Large ‖H‖·T.**
  - The solver was checked against a closed form at ‖H‖T ≈ 10.
  - The reference itself was cross-checked only over [0, 2].
  - Nothing warns when h‖H‖ exceeds the Magnus radius (SOLVER_ISSUES #6).
- **The `REAL_RTOL` scale** is shared across batch members (ALGEBRA_ISSUES #16).
- **CUDA tests.** There is no CUDA test for `qinfo`; it was checked only by ALGEBRA_ISSUES's script.
- **MPS cannot run magpy.** PyTorch's MPS backend has no float64 or complex128. This comes from PyTorch's documentation, not a run.
- **Autograd memory** grows linearly with the steps: 154 kB per step for a 1-qubit ket and 1.18 MB per step for a 3-qubit density state (NOT_CHECKED_ACTIONS P10).
- **Kets at large N.** `Ket.expect` peaks at 6 GB for a 20-qubit ket and runs out of memory at 22 qubits (P9).
- **Not measured:**
  - density states beyond 5 qubits
  - non-normalised initial kets
  - time-dependent non-Hermitian H

**Tooling**

- **CI would fail at collection.** Four test modules import numpy, and the `test` extra installs only pytest. The workflow has never run on GitHub.

**Docs**

- Examples 01 and 04, and their notebooks, still say that kets and `evolve` do not exist yet (SOLVER_ISSUES #9).
- The `evolve` docstring says the times must be increasing, but any grid with nonzero steps works. It also says `rotate` "assumes real theta", which is wrong.
