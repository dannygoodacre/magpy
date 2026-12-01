# Algebra review notes

Notes for reviewing the algebra half of the rewrite: stages 2–5 of REWRITE_PLAN.md. Written 2026-12-01.

## Scope

Complete and tested:

| Stage | Module(s) | Tests |
|---|---|---|
| 2 | `magpy/pauli.py`, `magpy/_config.py` | `tests/test_pauli.py` |
| 3 | `magpy/coeff.py` | `tests/test_coeff.py` |
| 4 | `magpy/operators.py` | `tests/test_operators.py` |
| 5 | `magpy/qinfo.py`, plus `DensityState.expect` and `as_state` in `magpy/states.py`, and `pauli.overlap` | `tests/test_qinfo.py` |

None of these modules has an unfinished stub. The one `NotImplementedError` in `coeff.py` is the abstract base `Coeff._eval`, which every node class overrides.

Out of scope for this review, because later stages do it:

- **Kets (stage 10).** `Ket`, `ket()` and `basis()` are stubs, and every `qinfo` function raises NotImplementedError for Ket inputs.
- **`DensityState.rotate` (stage 8).** It lives in `states.py` but belongs with splitting.
- **`magnus.py`, `splitting.py` and `solver.py` (stages 7–9).** These still hold stage 1's stubs.
- **Stage 6 (`tests/reference.py`, `tests/test_reference.py`).** This is test infrastructure for the solver stages, not algebra.

## State of the branch

- Stages 2–5 are committed on `rewrite`.
- Stage 6 and the 2026-12-01 doc edits are **uncommitted**: DESIGN.md, NOT_CHECKED.md, REWRITE_PLAN.md and REVIEW_NOTES.md.
- **No code reviews have been run yet.** The plan asks for `/code-review high` in a fresh Opus 5.5 session after each stage, reading the tests as closely as the code. None has been run for stages 2–6.

## Where to look

- **DESIGN.md → Status, stages 2–5.** Each entry lists what was done, departures from the plan, how it was tested (including a mutation check), and what was not verified.
- **The one design change.** D6 realness is now a relative tolerance, |imag| ≤ `REAL_RTOL` · max|c| with `REAL_RTOL = 1e-14`, instead of the exact `imag == 0` test. This was the owner's decision on 2026-12-01, after stage 4 measured imaginary parts of about 1e-16 left by products such as `a*b*a`.
  - `Operator.is_hermitian` is the single implementation.
  - DESIGN §1, §3 and §8 are updated.
- **NOT_CHECKED.md.** This lists every open question across stages 1–6.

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
- **Division by a zero tensor** gives inf, as in torch, while Coeff division by the Python number 0 raises.
- **Printing** shows a batched coefficient once when all its entries are equal.
- **`g*h` and `h*g`** are kept as separate function columns. The result is correct; it only costs extra columns.

**Stage 5: quantum information**

- **N inference (D5)** lives in one helper, `qinfo._system`. A state's own N takes precedence over `n_qubits`.
- **`fidelity` uses the eigh form,** not Baldwin–Jones. The tests use Baldwin–Jones as an independent cross-check, and the two agree to 1e-10.
- **`purity`** uses re² + im², so its gradient is smooth at zero coefficients.
- **`ptrace`** accepts time-dependent operators, renumbers kept qubits in `keep` order, and rejects an empty `keep`.
- **`DensityState`** validates its operator and `n_qubits` in `__post_init__`.

## Known open items most relevant to the algebra

The full list is in NOT_CHECKED.md.

- **Pure-state fidelity** is accurate only to about 1e-7 through the dense eigh route. Kets will use closed forms in stage 10.
- **The `REAL_RTOL` scale** is shared across batch members.
- **No CUDA test for the stage 5 functions.**
- **Performance:**
  - the operator product materialises every K₁K₂ pair
  - `dense` builds `[K, D, D]`
  - `Coeff.key()` is not cached
- **Nothing has been run on MPS.**
