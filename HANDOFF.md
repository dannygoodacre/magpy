# MagPy rewrite — handoff

§1–§8 of this document describe the operator algebra and numerical methods in the **old** MagPy codebase (as of commit `c290b9c` on `main`, 2026-11-30), so a rewrite can reproduce the intended behaviour without re-reading the old code. It also lists the bugs found in the current implementation and some extensions that are cheap to add.

How the claims were checked:

- **[verified]**: checked in this session by running code against dense-matrix references (scripts were run ad hoc and not committed).
- **[from code]**: read directly from the source but not executed.
- **[recalled]**: taken from the literature from memory. Check it against the cited reference, or with a convergence test, before relying on it.

The existing test suite (`tests/core/test_pauli_string.py`, 64 tests) passes. It only covers `PauliString` and misses several of the bugs below.

**§0 is new and describes the rewrite as it stands. §1–§8 are the original handoff and describe the old code.** For example, "Schrödinger (not implemented)" and the §7 bug ledger refer to the old code, not to the rewrite.

---

## 0. Current state of the rewrite (read this first)

Updated 2026-12-01. This section summarises other documents and points to them. Where it disagrees with DESIGN.md or an issue document, they win.

### Where things stand

- **Branch `rewrite`.** Stages 0a, 1 and 2–10 of REWRITE_PLAN.md are done; stage 0b is partly done; stage 11 has not started.
- **Commits.** Stages 2–5 are in `cc8cd16` and stage 6 in `73755b0`. Stages 7–10, the reviews, the tests they added, `examples/`, `examples_jupyter/` and every document edit since are **uncommitted**. Commit only when the owner asks.
- **Tests.** `.venv/bin/python -m pytest` gives 400 passed and 5 xfailed, in about 65 s. The xfails are strict and pin SOLVER_ISSUES #1 and #2. CUDA tests run when a GPU is present.
- **Examples.** All of `examples/01`–`09` run and pass their asserts. Example 04 ends with its convergence line; the others end with "all checks passed". The text in 01 and 04 is stale (SOLVER_ISSUES #9).
- **The numerical methods are verified correct.** Every method reaches its order against references that share no code with magpy (SOLVER_ISSUES, "Verified"). The open problems are:
  - edge cases (NaN, zero-length steps, D5 normalisation)
  - precision (pure-state fidelity)
  - performance and memory
  - tooling and docs

### Document map

| Document | What it is | Use it for |
|---|---|---|
| CLAUDE.md | Rules for every session | Always |
| REWRITE_PLAN.md | Stages, decisions D1–D13, autograd rules, gotchas | Settled decisions. Don't relitigate |
| DESIGN.md | The authoritative design. Its Status section logs each stage and the reviews; "Later" holds deferred ideas | What the code should do, and why |
| HANDOFF.md | §0: this summary. §1–§8: the maths and the old code | Orientation; behaviour of the old code |
| REVIEW_NOTES.md | Reviewer's guide to stages 2–10: departures, choices, open items | Reviewing or changing a stage's code |
| ALGEBRA_ISSUES.md | 16 issues in stages 2–7, re-verified, **none fixed** | Algebra and `qinfo` bugs, with suggested fixes |
| SOLVER_ISSUES.md | 9 issues in stages 7–10, plus the evidence that the methods are correct, **none fixed** | Solver bugs, with suggested fixes |
| NOT_CHECKED.md | **Live list** of open questions, with ATTENTION flags | What is still unknown or unfixed |
| NOT_CHECKED_ACTIONS.md | Snapshot of the investigation behind NOT_CHECKED.md, with measurements and prototyped fixes | The numbers and code behind an item |
| README.md, CONTRIBUTING.md | Pre-rewrite; stage 11 replaces them | Nothing yet |

### Open work, roughly by priority

Fixing the issues is not a stage of REWRITE_PLAN.md, so the owner chooses what comes next. Claude may start any item here that is not in the owner-decisions list below. For each fix, follow the CLAUDE.md rules: expected values must be independent, and every tolerance change needs a written reason.

1. **CI:** add numpy to the `test` extra in `pyproject.toml`. The workflow would currently fail at collection.
2. **Silent NaN and zero-length steps:**
   - SOLVER_ISSUES #1 and #2. Both fixes are one-liners that were tried on a copy of the repo with the full suite passing. Remove the strict xfail marks in `tests/test_evolution.py` as part of the fix.
   - ALGEBRA_ISSUES #14 has the same NaN mistake in `Operator.prune`.
3. **Fidelity:** the `svdvals` form (ALGEBRA_ISSUES #15; NOT_CHECKED_ACTIONS N1–N2). It fixes pure-state precision and the backward-pass RuntimeError.
4. **Canonical ordering in `Coeff._mul` and `_add`** (ALGEBRA_ISSUES #1, #2). It fixes `allclose` false negatives, zeros that never cancel, and the growth in function columns. Do it before stage 11 writes docs and examples. Its interaction with `_layout` is not yet checked.
5. **Performance, each fix measured:**
   - cache `Coeff.key()`
   - scatter in `Operator.dense` and `qinfo._dense`
   - process `Ket.expect` and `Operator * Ket` in chunks of rows
   - cache the `popcount` table per device

   Details are in NOT_CHECKED_ACTIONS P2, P3, P5 and P9.
6. **Smaller items:**
   - ALGEBRA_ISSUES #6, #10–#13, and #8's docstring notes
   - SOLVER_ISSUES #7
   - make `set_default_device('mps')` raise
   - a CUDA test for `qinfo`
   - the doc corrections listed under "Documentation" in NOT_CHECKED.md
7. **Stage 11** of REWRITE_PLAN.md.

### Owner decisions pending

Don't act on any of these without the owner. Every item that needs the owner starts with the word ATTENTION followed by a colon, in the document that holds its detail. Searching all `*.md` files for that word and colon finds them, and this list is the index. The first two block all fix sessions.

- **ATTENTION: Commit the current state before any fix session.** Stages 7–10, the review tests, the examples and every document edit are uncommitted. Without a commit, a fix session has no baseline, and `/code-review` would mix the fix with the stage 7–10 code. The owner should also choose a branch strategy, for example one branch per fix.
- **ATTENTION: No protocol for fix sessions yet.** REWRITE_PLAN stages each have a model and effort, acceptance tests and a Status entry; the fixes have none of these. Before the first fix session, decide:
  - the scope of a session (one issue, or one tight group)
  - the model and effort
  - the acceptance criteria (a failing test with an independent expected value first, the full suite green, and the issue's reproduction giving the right answer)
  - how a fix is recorded: marked *Fixed* in its issues document, removed from NOT_CHECKED.md, and logged in DESIGN Status
  - that sessions touching the same file (for example `coeff.py`) run one after another, not in parallel
- **ATTENTION: D5 normalisation.** Zero rows raise the inferred N, and `ptrace` on an Operator can lower it (ALGEBRA_ISSUES #3). An initial ρ on fewer qubits than H is silently renormalised (SOLVER_ISSUES #3). Both documents list options.
- **ATTENTION: Non-Hermitian H.** Either reject it on the density path, or document both paths (SOLVER_ISSUES #4; NOT_CHECKED.md).
- **ATTENTION: The realness tolerance per batch member.** This changes the owner's D6 test (ALGEBRA_ISSUES #16; NOT_CHECKED.md).
- **ATTENTION: Tensors in coefficients.** They are live references in function coefficients and snapshots in static ones. Document this or unify the two (ALGEBRA_ISSUES #5).
- **ATTENTION: float32 input.** Warn or raise (ALGEBRA_ISSUES #7).
- **ATTENTION: A `real=True` flag on plain callables.** This is new API (ALGEBRA_ISSUES #9).
- **ATTENTION: Step-size guidance.** A docstring rule alone, or also a warning (SOLVER_ISSUES #6).
- **ATTENTION: GL3 as the default.** For information only; D12 chose it (SOLVER_ISSUES #8).
- **ATTENTION: Exactly-zero Θ rows.** Whether dropping them is allowed under rule 4 (NOT_CHECKED.md).
- **ATTENTION: Autograd memory over long runs.** Checkpointing (a new `evolve` argument), an adjoint method, or documentation only (NOT_CHECKED.md).
- **ATTENTION: `matrix_exp` upstream report.** Posting it publicly is the owner's call (NOT_CHECKED.md).
- **ATTENTION: CI on GitHub.** A push is needed to run the workflow at all (NOT_CHECKED.md, Tooling).
- **ATTENTION: A torch-version matrix in CI.** It also needs a push (NOT_CHECKED.md).
- **ATTENTION: Uninstall `expsolve`** from `.venv` (NOT_CHECKED.md).
- **ATTENTION: Delete `requirements/*.txt`** (NOT_CHECKED.md).
- **ATTENTION: Stage 11 deletions.** `scratch/`, `testing/`, `docs (out of date)/` and `../magpy-old` (REWRITE_PLAN stage 11).

### Traps for a new session

- **§1–§8 describe the old code.** The §7 bug ledger is the list of old bugs that the rewrite tests against, not a list of current bugs. Current bugs are in ALGEBRA_ISSUES.md and SOLVER_ISSUES.md.
- **Strict xfails.** Fixing SOLVER_ISSUES #1 or #2 makes `tests/test_evolution.py` report XPASS(strict) failures until the marks are removed. That is expected.
- **Review measurements come from scratch scripts that were not kept.** Each document gives enough detail to reproduce them. A number counts as tested only if a test in `tests/` checks it.
- **Suggested fixes in the issue documents are proposals, not design.** Prototyped fixes were tested only in scratch scripts. The exception is SOLVER_ISSUES #1 and #2, which were tried on a copy of the repo with the full suite passing.
- **`matrix_exp`.** Never use unbatched `torch.linalg.matrix_exp` in tests. Use a batch of two or more, or `eigh` (DESIGN §12).
- **The reference PDFs** in `references/` are named after their authors (CLAUDE.md lists them).
- **Timings and memory figures** come from one machine (RTX 4070, torch 2.10.0+cu128, Python 3.14).

---

## 1. Physics and conventions

- Units: ħ = 1.
- **Liouville–von Neumann (LvN)**, which is what `evolve` solves:
  `dρ/dt = −i [H(t), ρ]`, so `ρ(t) = U(t) ρ₀ U(t)†`.
- **Propagator**: `dU/dt = −i H(t) U` with `U(t₀) = I`. Over one step `[t, t+h]`, `U_step = exp(−i Θ)`, where Θ is Hermitian when H is Hermitian.
- **Schrödinger** (not implemented, see §6.1): `dψ/dt = −i H(t) ψ`, so `ψ(t) = U(t) ψ₀`.
- The Hamiltonian is a linear combination of Pauli strings with scalar coefficients, which may be constant, time-dependent, or batched:
  `H(t) = Σ_k f_k(t) P_k`. The f_k are complex in general but real for a physical (Hermitian) H.
- The state ρ is also stored as a Pauli sum: `ρ = Σ_P ρ_P P`. Evolution happens entirely in the Pauli basis. Dense matrices are only built on demand through `.tensor()`.
- All numerical values are `torch.complex128`. A global device context (`magpy._context`) holds the default torch device.

---

## 2. Current code map

| File | Contents |
|---|---|
| `magpy/core/pauli_string.py` | `PauliString` (a single Pauli string times a coefficient), factories `X(i)`, `Y(i)`, `Z(i)`, `I()` |
| `magpy/core/hamiltonian_operator.py` | `HamOp`: a sum of Pauli strings with constant or function coefficients |
| `magpy/core/function_product.py` | `FunctionProduct`: a scalar times a product of callables raised to integer powers |
| `magpy/core/function_composition.py` | empty |
| `magpy/_registry.py` | `register`/`is_type`, which avoid circular imports when doing type checks by class name |
| `magpy/_glq.py` | 3-point Gauss–Legendre nodes and weights on [−1, 1] |
| `magpy/_integrate.py` | GL3 sampling, single integral, antisymmetric double integral |
| `magpy/_splitting.py` | Strang (S2) and Suzuki fourth-order (S4) splitting steps |
| `magpy/system.py` | `evolve()`: chooses a stepper and runs `expsolve.solvediffeq` |
| `magpy/linalg.py` | `commutes`, `expected` (unused duplicate), `frob`, `msqrt_herm`, `timegrid`, `uhlmann` |
| `magpy/_utils.py` | `format_number`, `tensorize` (casts anything to a complex128 tensor) |
| `convergence/` | Convergence study. It only uses a static H, so it never exercises the commutator term (see §5.6). |
| `testing/`, `scratch/` | Example scripts. Several call `u.matrix()`, which no longer exists. |

External dependency: `expsolve` (0.1.7, installed in `.venv`). It is used for `solvediffeq`, a time-stepping loop described in §5.1. Neither `expsolve` nor `torch` is declared in `pyproject.toml`.

Public API (`magpy/__init__.py`): `FunctionProduct`, `HamOp`, `PauliString`, `X`, `Y`, `Z`, `I`, `commutes`, `frob`, `msqrt_herm`, `timegrid`, `uhlmann`, `evolve`, `set_default_device`, `set_print_precision`, `set_print_identities`, and the type alias `Operator = PauliString | HamOp`.

---

## 3. Pauli string algebra

### 3.1 Representation (symplectic / bitmask)

A Pauli string on qubits 0..n−1 is stored as two Python ints, `x_mask` and `z_mask`, plus a complex coefficient `c`. **Bit i of each mask refers to qubit i.**

| (x_i, z_i) | single-qubit operator on qubit i |
|---|---|
| (0, 0) | I |
| (1, 0) | X |
| (0, 1) | Z |
| (1, 1) | **Y**, stored as Y itself, *not* as `iXZ`. The phase is handled in the product rule. |

- Factories: `X(i) = (1<<i, 0)`, `Z(i) = (0, 1<<i)`, `Y(i) = (1<<i, 1<<i)`, `I() = (0, 0)`. The default index is 0.
- `n_qubits = max(x.bit_length(), z.bit_length(), 1)`: the highest active qubit plus one, and at least 1. **This is a property of the operator, not of the system.** See §3.9 for why that matters.
- `weight = popcount(x | z)`: the number of non-identity sites.
- `qubit_map`: `{qubit_index: 'X' | 'Y' | 'Z'}` for each non-identity site.
- Coefficient: always a complex128 tensor, either 0-dimensional (scalar) or shape `(B,)` (batched, see §4.4).

### 3.2 Product rule [verified against dense matrices for all 16×16 two-qubit pairs]

`(c₁ P₁)(c₂ P₂) = c₁ c₂ · φ(P₁, P₂) · P₃`, where

- `x₃ = x₁ ⊕ x₂` and `z₃ = z₁ ⊕ z₂` (bitwise XOR)
- `φ = i^((pos − neg) mod 4)`, with pos and neg counting per-qubit phases:

```
pos = popcount( x1&~z1 & x2&z2 )      # X·Y = +iZ
    + popcount( x1&z1 & ~x2&z2 )      # Y·Z = +iX
    + popcount( ~x1&z1 & x2&~z2 )     # Z·X = +iY
neg = popcount( x1&z1 & x2&~z2 )      # Y·X = −iZ
    + popcount( ~x1&z1 & x2&z2 )      # Z·Y = −iX
    + popcount( x1&~z1 & ~x2&z2 )     # X·Z = −iY
```

Per-qubit table: `XX = YY = ZZ = I`, `XY = iZ`, `YZ = iX`, `ZX = iY`, `YX = −iZ`, `ZY = −iX`, `XZ = −iY`. The identity is neutral.

Python ints are unbounded and `~` produces negative ints, but `&` with a non-negative mask keeps the result non-negative, so these popcounts are correct for any n. Masks in the rewrite must stay non-negative.

### 3.3 Commutation [verified]

Any two Pauli strings either commute or anticommute.

`commutes(a, b) ⟺ popcount((z_a & x_b) ⊕ (x_a & z_b)) is even`

This is the symplectic inner product mod 2. Consequences used throughout:

- `[P, Q] = 0` if they commute, otherwise `[P, Q] = 2PQ`.
- `{P, Q} = 2PQ` if they commute, otherwise `0`.
- For anticommuting Hermitian P and Q, `PQ = ±i·R` for some Pauli string R, so `[P, Q]` is anti-Hermitian.

### 3.4 Powers

`P² = I`, so `(cP)^n = c^n · I` for even n and `c^n · P` for odd n. `n = 0` gives `I`.
**Bug [verified]:** the current code returns `P` with the coefficient c instead of c^n for odd n ≥ 3. For example, `(2X)**3` gives `2*X0` instead of `8*X0`.

### 3.5 Adjoint, scalars, negation

- Unit Pauli strings are Hermitian, so `(cP)† = c̄ P`.
- `s·(cP) = (s c) P`. Scalars can be int, float, complex, tensor, list, or tuple, and are cast to complex128. Lists and tuples become batched coefficients.
- `−(cP) = (−c) P`.
- `(cP)(t)` returns `cP`, because a Pauli string has no time dependence.

### 3.6 Exponential (propagator) [from code, formula exact]

Because `P² = I`: `exp(−i θ P) = cos θ · I − i sin θ · P`.
This holds for any complex θ, including batched tensors. The code computes θ as `h · c`, using the unit Pauli. It returns a `HamOp`.

### 3.7 Equality and hashing

`PauliString.__eq__` and `__hash__` use **only the masks and ignore the coefficient**, because the unit Pauli is the dict key inside `HamOp`. This is confusing: `PauliString(1,0,1.0) == PauliString(1,0,2.0)` is `True`, and a test asserts it. In the rewrite, separate the key (masks only) from the term (coefficient × key).

### 3.8 Dense matrix and qubit ordering [verified]

`tensor(n_qubits)` builds `kron(M_0, M_1, …, M_{n−1})`, so **qubit 0 is the leftmost (most significant) Kronecker factor.** For example, `X(0).tensor(n_qubits=2) == kron(X, I)`. The Pauli matrices are the standard ones, with `Y = [[0, −i], [i, 0]]`. A batched coefficient produces shape `(B, 2ⁿ, 2ⁿ)`.

`from_label('XIYZ')` maps the **last** character to qubit 0, which contradicts the tensor ordering. It is also broken: it passes 4 arguments to a 3-argument constructor, so it raises `TypeError` [verified]. The rewrite must choose one convention and use it for labels, display, tensors, and state-vector indexing.

### 3.9 Display

`format_number` prints `1` as nothing, shows reals and imaginaries compactly, and shows batches as `(a, b)`. Terms are joined like `2*X0*Z1 - 0.5*Y2`. Identities are hidden unless `set_print_identities(True)` is set, and an empty string prints as `I`.

---

## 4. HamOp (Pauli sum) and coefficient algebra

### 4.1 Representation

`HamOp._data: dict[unit PauliString → coefficient]`. A coefficient is either:

- **static**: a complex128 tensor, scalar or `(B,)`, or
- **dynamic**: a callable, always wrapped as a `FunctionProduct` (see §4.3).

When a term is added (`_add_term`), the Pauli string's own coefficient is folded into the stored coefficient, and the key is the unit string.

### 4.2 Rules [from code; behaviour verified where marked]

- **Construction:** `HamOp(*args)`, where each argument is a `PauliString`, a `HamOp`, or a tuple `(scale_or_callable, PauliString)`.
- **Sum:** like terms merge by adding coefficients. A 0-dimensional coefficient that becomes exactly 0 removes the term. A batched zero coefficient is **not** removed. Sums return the result of `.simplify()`.
- **Adding a scalar is silently ignored [verified]:** `X() + 1` gives `X0`. In the rewrite, either treat a scalar s as `s·I` or raise an error.
- **Difference:** `a − b = a + (−b)`.
- **Scalar product:** multiply every coefficient by the scalar.
- **Operator product:** distributive. `(Σ a_i P_i)(Σ b_j Q_j) = Σ_ij a_i b_j φ(P_i, Q_j) (P_i Q_j)`, then collect like terms. Coefficient products work for tensor×tensor, FP×tensor, and FP×FP.
- **Power:** binary exponentiation. `n = 0` returns `I()`.
- **Callable × Pauli:** `torch.sin * X()` works because `PauliString.__rmul__` turns a callable into `HamOp((f, P))`. Likewise `(lambda t: …) * Y(1)`.
- **Evaluation:** `H(t, **kwargs)` calls every callable coefficient with `(t, **kwargs)` and returns a static operator, simplified.
- **simplify():** a `HamOp` with exactly one static term becomes a `PauliString`. These type switches spread through the code. **In the rewrite, use a single operator type.**
- **Adjoint `.H`:** conjugates each static coefficient. It **raises an error for function coefficients [verified]** because `FunctionProduct` has no `conj`.
- **Dense matrix:** `tensor(t, n_qubits) = Σ c_k · dense(P_k)`, with batching broadcast over a leading dimension.
- **Predicates:**
  - `is_static`: no callable coefficients.
  - `is_commuting`: all pairs of terms commute, checked with an O(K²) loop.
  - `is_local`: every term has weight ≤ 1.
  - `is_disjoint`: `is_local` holds and each qubit is acted on by at most one Pauli type. Indentation bug [from code]: `active_axes[...] = ...` sits outside the inner loop. This is harmless only because `is_local` limits each term to one site, and a pure-identity term would hit a stale or undefined variable.
- **Accessors:** `batch_count`, `n_qubits`, `pauli_strings`, `coeffs`, `terms`.

### 4.3 FunctionProduct (coefficient functions)

`FP = scale × Π_i f_i^{p_i}`, where `scale` is a complex128 tensor (possibly batched), `f_i` are callables, and `p_i` are positive ints. Functions are keyed by **object identity**: `FP(sin) != FP(lambda t: sin(t))`.

- **Product:** multiply the scales and add the exponents of identical functions. Multiplying by a Pauli string or `HamOp` defers to the operator.
- **Call:** `scale · Π f_i(t)^{p_i}`.
- **Negation:** negate the scale.
- **Addition is missing [verified].** As a result:
  - `sin*X() + cos*X()` raises `TypeError`.
  - `sin*X() + X()` (function plus constant on the same Pauli string) raises `TypeError`.
  - The old `hamiltonian_operator` notebook shows `H + G` merging `cos·Y` terms, which the current code cannot do.
- **No conjugation**, so `.H` fails for dynamic operators.
- `__hash__` hashes the scale tensor, which is identity-based, so equal FPs can hash differently [from code].

**Recommendation for the rewrite:** make the coefficient ring explicit. Coefficients should be sums of products, `Σ_m s_m Π f^p`, closed under `+`, `×`, scalar multiplication, `conj`, and evaluation at a time tensor. A static coefficient is the special case with no functions. A simpler alternative is opaque callables built from closures, which gives up display and equality checks. Either way, `+` must work.

### 4.4 Batching semantics

- A coefficient tensor of shape `(B,)` means B independent Hamiltonians simulated in parallel. `batch_count` is the maximum leading dimension across all coefficients and FP scales.
- `evolve` broadcasts ρ₀ to the batch: `torch.ones(B) * rho0`.
- Inside a Magnus step, a callable is sampled at the three GL nodes, giving shape `(3,)`, which is expanded to `(B, 3)`. A static coefficient of shape `(B,)` becomes `(B, 3)` through `view(-1, 1).expand`.
- **Mixing a batched scale with a function fails [verified]:** `((1,2)*(sin*X()))(t3)` raises a broadcast error. The scale `(B,)` meets `f(knots)` of shape `(3,)`, and there is no batch axis convention. In the rewrite, coefficient evaluation should return shape `(B, T)` for a time tensor of length T.
- The old `batching.ipynb` describes more permissive semantics, such as tensor-valued functions that stack batch entries and broadcasting by repetition. The rewrite should not assume those semantics are required.

### 4.5 Expectation values and inner products

`tr(P Q) = 2ⁿ δ_{PQ}` for unit Pauli strings on n qubits. Hence:

- `tr(ρ O) = 2ⁿ Σ_P ρ_P O_P`. This is what `expected` computes, without conjugation, which is correct when ρ and O are Hermitian.
- The Hilbert–Schmidt inner product is `⟨A, B⟩ = tr(A†B) = 2ⁿ Σ_P conj(a_P) b_P`.
- Purity is `tr ρ² = 2ⁿ Σ_P |ρ_P|²`. This is not implemented but follows immediately.
- **Bug [verified]:** `PauliString.expected` uses `self._data = {self: 1}` and so ignores its own coefficient. `(0.5X).expected(X)` returns 2 instead of 1. `HamOp.expected` is correct.
- **Convention hazard:** n is taken as `max(rho.n_qubits, obs.n_qubits)`, the highest index *the two operators touch*, rather than the system size. Consistent normalisation (`tr ρ = 1`) requires a fixed system size N. Make N an explicit property of the system or state in the rewrite.

---

## 5. Numerical methods (current)

### 5.1 Time stepping driver (`expsolve.solvediffeq`)

```
u = u0; record observables at t0
for n in 0..len(tlist)-2:
    t = tlist[n]; h = tlist[n+1] - tlist[n]
    u = stepper(t, h, u)
    record observables at t + h
```

- Observables have the form `{name: f(state, t) → tensor(B,)}`. They are stored in a **float64** tensor of shape `(N_t, B)`, then transposed to `(B, N_t)`. Complex values lose their imaginary part.
- `store_intermediate=True` keeps every state in a list.
- `evolve` returns `(final_state, obsvalues, states_or_None)`. When B = 1, each observable is sliced to shape `(1, N_t)`.
- `timegrid(a, b, h) = torch.arange(a, b + h, h)`. This returns **float32** [verified], and floating-point endpoint inclusion can be fragile. The rewrite should use float64 and `linspace`, or an integer step count, so that convergence studies at small h are not limited by time-grid precision.

### 5.2 Gauss–Legendre 3-point quadrature (GL3)

- Nodes on [−1, 1]: `c = (−√(3/5), 0, +√(3/5))`. Weights: `w = (5/9, 8/9, 5/9)`.
- On a step `[t, t+h]`, the nodes are `τ_k = t + (h/2)(1 + c_k)` and `∫ f ≈ (h/2) Σ_k w_k f(τ_k)`. This is exact for polynomials of degree ≤ 5.

### 5.3 Antisymmetric double integral (`antisymmetric_double_integral_from_sample`)

Given GL3 samples `f_i = (f0, f1, f2)` and `f_j = (g0, g1, g2)`, the function returns

```
D = (√15 / 108) · h² · [ 2(f0 g1 − f1 g0) + (f0 g2 − f2 g0) + 2(f1 g2 − f2 g1) ]
```

**Its comment says it computes**
`E_ij = ∫_t^{t+h} dτ₁ ∫_t^{τ₁} dτ₂ [f_i(τ₁) f_j(τ₂) − f_j(τ₁) f_i(τ₂)]`,
**but it actually returns `D = −E/2` [verified].**

- Analytically: with f = 1 and g = τ − t, the exact value is `E = −h³/6`, while the formula gives `+h³/12`.
- Numerically, with sin and τ², the formula gives 0.001790 against an exact value of −0.003580.

The quadrature itself is accurate. Only the normalisation and sign differ from the comment.

### 5.4 Pauli exponential and conjugation

- Each exponential is `exp(−iθP) = cos θ I − i sin θ P`, as in §3.6.
- A state update is `ρ ← u ρ u†`, computed with full `HamOp` products: 2 terms × |ρ| terms × 2 terms. Near-zero coefficients are never pruned, so the term count only ever grows, up to 4ⁿ.
- A cheaper closed form is available (§6.4).

### 5.5 Splitting methods (`_splitting.py`) [from code; standard]

Given terms `{(P_k, c_k)}` of a Hermitian Θ and a scale s:

- **S2 (Strang, symmetric):** apply `exp(−i (s/2) c_k P_k)` for k = 1..K, then for k = K..1, each as a conjugation of ρ. The overall operator is the palindrome `e₁ … e_K e_K … e₁`, which is second order.
  Cheap optimisation: the two middle half-steps on term K can be merged into one full step.
- **S4 (Suzuki fractal):** `p = 1/(4 − 4^{1/3})`, then S2 at scales `p, p, 1−4p, p, p`. This is fourth order. Note that `1 − 4p < 0`, so one sub-step goes backward.
- General recursion (an easy extension, §6.6):
  `S_{2k}(s) = S_{2k−2}(p_k s)² · S_{2k−2}((1−4p_k) s) · S_{2k−2}(p_k s)²`, with `p_k = 1/(4 − 4^{1/(2k−1)})`.

### 5.6 `evolve()` stepper dispatch [from code; behaviour verified]

| Branch | Condition | Method | Status |
|---|---|---|---|
| a | `H` is a `PauliString` | `U = exp(−i h c P)`, precomputed once | **Crashes [verified]**: the next branch is `if` rather than `elif`, so it calls `PauliString.is_static`, which does not exist. |
| b | `H.is_static and H.is_commuting` | `U = Π_k exp(−i h c_k P_k)`, precomputed once | Correct and exact [verified, error 1e−15] |
| c | `H.is_disjoint` | per step: `F_k = ∫ f_k` by GL3, `U = Π_k exp(−i F_k P_k)` | **Wrong [verified]**: `first_term_pauli` already includes h, then `.propagator(h)` multiplies by h again, so the error stays at about 1.4 and does not converge. Removing the extra h gives an error of about 1e−12. The branch also **crashes if any coefficient is static** (`'Tensor' object is not callable`) [verified]. |
| d | otherwise | Two-term Magnus with GL3 (§5.7), then exponentiate Θ with S4 over its Pauli terms | **Commutator term wrong [verified]**: the method converges at order 2 instead of 4 (details below). |

### 5.7 Two-term Magnus step: correct derivation and the bug

Magnus expansion for `U̇ = A U` with `A = −iH`, over one step:

```
Ω₁ = ∫ A = −i ∫ H
Ω₂ = ½ ∫_t^{t+h} dτ₁ ∫_t^{τ₁} dτ₂ [A(τ₁), A(τ₂)] = −½ ∫∫ [H(τ₁), H(τ₂)]
U_step ≈ exp(Ω₁ + Ω₂) = exp(−iΘ),  Θ = i(Ω₁ + Ω₂) = ∫H − (i/2) ∫∫ [H(τ₁), H(τ₂)]
```

With `H = Σ_k f_k P_k`:

```
Θ = Σ_k F_k P_k − (i/2) Σ_{i<j, P_i,P_j anticommute} E_ij [P_i, P_j]
F_k  = ∫ f_k                    (GL3)
E_ij = defined in §5.3,  [P_i, P_j] = 2 P_i P_j  for anticommuting pairs
```

- In terms of the helper's output `D_ij = −E_ij/2`, the correction is `+i · D_ij · [P_i, P_j]`.
- Since `P_i P_j = ±i R`, this coefficient is real, so Θ is Hermitian for real f.
- **The current code uses `−0.5 · D_ij · [P_i, P_j]`, which is wrong.**

Test: `H = sin(t)·X + Y`, ρ₀ = X, T = 2, compared with a 20 000-step dense exponential-midpoint reference. Error is the Frobenius norm of the final ρ.

| h | current code | with coefficient `1j` |
|---|---|---|
| 2⁻³ | 3.81e−3 | 9.56e−6 |
| 2⁻⁴ | 9.54e−4 | 5.99e−7 |
| 2⁻⁵ | 2.39e−4 | 3.76e−8 |
| 2⁻⁶ | 5.96e−5 | 2.64e−9 |
| ratio per halving | 4.0 (order 2) | 16 (order 4) |

- This bug went unnoticed because `convergence/convergence.py` uses a static `H = X + Y`. With constant coefficients, `E_ij = 0`, so only the S4 splitting is tested.
- In the rewrite, define the quadrature helpers so they return exactly the integrals they document, and add a time-dependent, non-commuting convergence test.
- Overall order: two-term Magnus is order 4 (it needs a quadrature of order ≥ 4; GL2 is enough). Splitting Θ with S4 has local error O(‖Θ‖⁵) = O(h⁵), so the scheme is order 4 overall.
- Inefficiency: Θ is recomputed every step even when H is static. It can be cached.

### 5.8 Matrix utilities (`linalg.py`)

- `frob(a, b) = Σ conj(a) ⊙ b` over the last two dimensions, batched. This is the Hilbert–Schmidt inner product on dense matrices.
- `msqrt_herm(a)`: square root of a Hermitian PSD matrix via `eigh`, with negative eigenvalues clamped to 0. Batched.
- `uhlmann(a, b)` is **wrong [verified]**. It returns the squared *diagonal entries* of `√(√a b √a)` as a vector, where the fidelity is the **squared trace**: `F = (tr √(√a b √a))²`.
  - Example: `uhlmann(a, a)` returns `[0.64, 0.04]` instead of 1.
  - The cited paper (Baldwin & Jones, PRA 107, 012427, 2023) gives a cheaper formula, `F = (Σ_i √λ_i(a b))²`, using eigenvalues of the non-Hermitian product `ab` [recalled]. Clamp tiny negative or complex parts.
- `linalg.expected` is an unused duplicate of `HamOp.expected`.

---

## 6. Extensions that are cheap to add

Each item below reuses the algebra above and needs little new machinery.

### 6.1 Schrödinger equation (pure states)

The state is a dense vector `ψ ∈ ℂ^{2ⁿ}`, batched as `(B, 2ⁿ)`. The same Θ and the same splitting apply. Only the action of each exponential changes:

```
exp(−iθP) ψ = cos θ · ψ − i sin θ · (Pψ)
```

Pauli action on a computational basis state, with no matrices needed. Let `b` be a basis label with bit i = qubit i in the **same** convention as the masks:

```
P |b⟩ = i^{popcount(x & z)} · (−1)^{popcount(b & z)} · |b ⊕ x⟩
```

This applies Z first, then X, with the i per Y: Y = iXZ. Checks: `Y|0⟩ = i|1⟩` and `Y|1⟩ = −i|0⟩`.

On the vector this is a permutation of indices (`idx ^ x`) times a sign vector, which is O(2ⁿ) per term. **Index mapping:** with the current `tensor()` convention (qubit 0 most significant), the dense index is `bit-reverse(b)` over n bits. Choose one convention in the rewrite (§3.8) and test it against `P.tensor() @ ψ`.

Observables: `⟨ψ|O|ψ⟩ = Σ_P o_P ⟨ψ|Pψ⟩`. Converting to a density matrix: `ρ_P = ⟨ψ|P|ψ⟩ / 2ⁿ`.

### 6.2 Unitary propagator mode

Evolve U itself: `U ← U_step U`, starting from I, as a Pauli sum (or dense). This is useful for gate synthesis and for checking unitarity: `U†U = I`. Be aware that the Pauli-sum representation of U can fill out all 4ⁿ terms.

### 6.3 Time-dependent commuting H (generalise branch c)

If `H.is_commuting`, all E_ij are zero, so Θ = `Σ F_k P_k` exactly and `U = Π_k exp(−i F_k P_k)` exactly, up to quadrature error. This covers the "disjoint" case and more. The static terms use `F_k = h c_k`. With the double-h bug fixed, it reached an error of about 1e−12 at h = 2⁻³ for `sin·Z0 + e^{−t}·Z1` [verified].

### 6.4 Closed-form Pauli conjugation (performance)

For a single term Q of ρ and real θ:

```
e^{−iθP} Q e^{+iθP} = Q                                  if [P, Q] = 0
                    = cos(2θ) Q + i sin(2θ) Q P            if {P, Q} = 0
```

`QP = ±i R`, so the second term is Hermitian. This replaces two full `HamOp` products per exponential. It needs only a commutation check (§3.3) and one product (§3.2) per term. Add a threshold to drop near-zero coefficients, so ρ does not accumulate negligible terms.

### 6.5 Exact exponential for pairwise-anticommuting sums

If Θ = `Σ c_k P_k` and all pairs of P_k anticommute, then `Θ² = (Σ c_k²) I`. Hence:

```
exp(−iΘ) = cos r · I − i (sin r / r) · Θ,   r = √(Σ c_k²)
```

Use the series `sinc` near r = 0. Only even functions of r appear, so this also holds for complex c_k. Identity terms in Θ only contribute a global phase, which cancels in `uρu†`, so drop them.

This makes every single-qubit step exact, with no splitting error, because X, Y, and Z pairwise anticommute. More generally, partition Θ into anticommuting cliques, or into commuting groups, and split over the groups.

### 6.6 Higher-order splitting

Implement the Suzuki recursion from §5.5 to get S6, S8, and so on. Optionally merge adjacent identical half-steps (first-same-as-last).

### 6.7 Alternative Magnus integrators

- **Exponential midpoint (order 2):** `Θ = h · H(t + h/2)`. A cheap baseline and test oracle.
- **4th order with GL2 (fewer function evaluations)** [derived and checked analytically in this session against the linear-H case]:
  - nodes `τ_{1,2} = t + h(½ ∓ √3/6)`, with `H_k = H(τ_k)`
  - `Θ = (h/2)(H₁ + H₂) + i (√3 h² / 12) [H₁, H₂]`
- **Commutator-free 4th order (Blanes–Moan)** [recalled; verify the coefficients and factor ordering with a convergence test]:
  - `U ≈ exp(−i h (α₁H₁ + α₂H₂)) · exp(−i h (α₂H₁ + α₁H₂))`
  - `α₁ = 1/4 + √3/6`, `α₂ = 1/4 − √3/6`, with GL2 nodes as above.
  - This avoids commutators. Each factor is still a Pauli sum that must be split.
- **6th-order Magnus with GL3** [recalled from Blanes, Casas, Oteo & Ros, *Phys. Rep.* 470 (2009); verify]. With `A_k = −iH(τ_k)` at the GL3 nodes:
  ```
  α₁ = h A₂,   α₂ = (√15 h / 3)(A₃ − A₁),   α₃ = (10 h / 3)(A₃ − 2A₂ + A₁)
  C₁ = [α₁, α₂],   C₂ = −(1/60) [α₁, 2α₃ + C₁]
  Ω  = α₁ + α₃/12 + (1/240) [−20α₁ − α₃ + C₁, α₂ + C₂]
  ```
  This needs nested commutators, which are just more Pauli products. It also needs an S6 or better splitting (§6.6) to keep order 6.

### 6.8 Dense backend / reference oracle

For small n, build dense H, take `torch.linalg.matrix_exp(−i h Θ_dense)`, and conjugate. This gives a slow but trustworthy oracle for every test, and a fallback when the Pauli sum is dense anyway.

### 6.9 Out of scope (not cheap)

Lindblad / open-system dynamics would need a superoperator or vectorised Liouvillian, plus non-unitary integrators. Adaptive step size would need an error estimator, such as embedded Magnus or comparing S2 with S4. Neither is a small addition.

---

## 7. Bug ledger (current code)

All 19 bugs below are relevant to the rewrite as regression tests. None of the old code carries over, but each bug marks a mistake a rewrite could easily repeat. `REWRITE_PLAN.md`, section "Old bugs as regression tests", explains why each one matters and which stage tests it.

| # | Location | Defect | Status |
|---|---|---|---|
| 1 | `system.py` `two_term_magnus_step` | Commutator coefficient is `-0.5`; it should be `+1j` given the helper's convention. The method is order 2 instead of 4. | verified |
| 2 | `system.py` disjoint branch | h is applied twice, so the method does not converge | verified |
| 3 | `system.py` disjoint branch | crashes on static coefficients | verified |
| 4 | `system.py` `evolve` | `PauliString` H crashes because of `if`/`if` instead of `if`/`elif` | verified |
| 5 | `_integrate.py` | double-integral helper returns −½ × the integral its comment describes | verified |
| 6 | `pauli_string.py` `power` | odd n drops `c^n` | verified |
| 7 | `pauli_string.py` `expected` | ignores its own coefficient | verified |
| 8 | `pauli_string.py` `shape` | uses `n_qubits**2`; should be `2**n_qubits` | verified (`X(2).shape == (1, 9, 9)`) |
| 9 | `pauli_string.py` `from_label` | passes 4 arguments to a 3-argument constructor; label order contradicts tensor order | verified |
| 10 | `function_product.py` | no `+`, so functions on the same Pauli string cannot be summed | verified |
| 11 | `function_product.py` | no `conj`, so `.H` fails on dynamic operators | verified |
| 12 | coefficient batching | batched scale × function fails to broadcast | verified |
| 13 | `HamOp.__add__` | scalar operands are silently dropped | verified |
| 14 | `linalg.uhlmann` | returns squared diagonal entries instead of squared trace | verified |
| 15 | `linalg.timegrid` | float32 grid | verified |
| 16 | `HamOp.is_disjoint` | assignment outside the inner loop; a pure-identity term gives an undefined variable | from code |
| 17 | expectation values | n inferred per operator instead of from system size | from code (design issue) |
| 18 | `expsolve` storage | observables cast to float64, so imaginary parts are lost | from code |
| 19 | packaging | `torch` and `expsolve` are not declared as dependencies | from code |

---

## 8. Recommendations for the rewrite

1. **One operator type.** Use a Pauli sum with a fixed system size N, an optional batch dimension, and coefficients from a closed coefficient algebra (§4.3). Keep Pauli keys (masks only) separate from terms.
2. **Pin the conventions** and write them at the top of the core module:
   - ħ = 1 and `U̇ = −iHU`
   - qubit i ↔ bit i of the masks
   - one ordering rule for labels, display, dense matrices, and state vectors
   - observables return complex or real explicitly
3. **Quadrature helpers return exactly the integral they document.** Put the physics factors (`−i/2`, etc.) only in the Magnus assembly.
4. **Test oracles:**
   - Brute-force check of the product rule and commutation against dense matrices for all pairs on 2–3 qubits (as done here).
   - Every integrator against a dense fine-step reference.
   - Measured convergence order: fit the slope of log-error against log-h over at least 4 halvings, and check the error ratio ≈ 2^order.
   - Include a time-dependent, non-commuting H (for example `sin(t)·X + Y`), a commuting time-dependent H, a static H, batched H, and multi-qubit coupling (for example `Z0·Z1`).
5. **Stepper selection:** choose by H's structure (static, commuting, anticommuting clique, general) and cache everything that does not depend on t.
6. **Replace `expsolve`** with an internal loop of about 15 lines (§5.1), which also fixes the dtype issue. Alternatively, keep it and declare it as a dependency.

The scripts used for verification are not saved. Their checks are described inline above and are simple to reproduce.
