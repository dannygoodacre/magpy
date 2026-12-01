# MagPy rewrite: plan of action

This is the companion to `HANDOFF.md`. HANDOFF describes what the old code does, the maths behind it, and what was checked. This file sets out the order of work for the rewrite: one stage per Claude session, each with a recommended model and effort, acceptance tests, and the mistakes Claude is most likely to make at that stage.

What the rewrite covers, in order of priority:

1. An operator algebra for constant and time-dependent Pauli operators, with an interface that reads like the maths, plus quantum-information functions such as the Uhlmann fidelity.
2. Numerical solvers for the Liouville–von Neumann (LvN) equation, differentiable with autograd.
3. Later, the Schrödinger equation. Stage 1 designs the state representation for it up front, so that stage 10 only adds a new state type.

> **Progress (2026-12-01).**
> - Stages 0a, 1, 0b and 2–10 are done. Stages 2–6 are committed; stages 7–10 and the reviews are uncommitted.
> - Stage 0b is only partly done: `expsolve` is still installed, and CI is missing numpy.
> - Stage 11 has not started.
> - Reviews after stage 10 found issues that are not yet fixed. Their fixes are not a stage of this plan.
>
> For the current state, the open work and the owner decisions pending, read **HANDOFF.md §0** first. A few gotchas below were later found to be wrong; they are marked *Corrected*.

---

## Decisions (answered by the project owner, 2026-11-30)

These are settled. Stage 1 writes them into `DESIGN.md` as given. A stage that finds one of them unworkable stops and asks; it does not decide on its own.

| # | Question | Decision |
|---|---|---|
| D1 | Qubit ordering | **MSB / textbook.** Qubit 0 is the **leftmost** Kronecker factor and the most significant bit of a basis index. Labels read left to right as qubit 0, 1, …, so `ket('01')` means qubit 0 is in \|0⟩ and qubit 1 in \|1⟩, and `from_label('XZ')` means X on qubit 0 and Z on qubit 1. This matches the old `.tensor()`, QuTiP and Nielsen & Chuang. |
| D2 | Time-dependent syntax | **A time symbol `t`.** `from magpy import t, sin, cos, exp`, then `H = sin(t)*X(0) + t**2*Y(1)`. Plain callables are still accepted, e.g. `(lambda t: pulse(t))*X(0)`. |
| D3 | Operator product | **`*` for everything**: `X(0)*Z(1)`, `2*X(0)`, `sin(t)*X(0)`. |
| D4 | Operator + scalar | **The scalar s means s·I**, so `X(0) + 1 == X(0) + I`. |
| D5 | System size N | **Inferred, can be overridden.** The default is the highest qubit index touched by H, the state and the observables, plus one. `trace`, `expect`, `dense` and the other functions take an optional `n_qubits`. A state stores its N once it is created. |
| D6 | Type of expectation values | **Real for Hermitian observables.** If every coefficient of the observable is real, the result is real float64; otherwise it is complex128. |
| D7 | Fidelity | **The squared form, F ∈ [0, 1]**: F = (tr√(√ρ σ √ρ))². For pure states this is \|⟨ψ\|φ⟩\|². |
| D8 | Autograd | **Required.** Gradients must flow from any tensor parameter in the coefficients, through the Magnus step, the splitting and the state, to the observables. Each numerical stage includes a `gradcheck` test (see "Autograd rules"). |
| D9 | Batching | **One leading batch dimension B**, broadcast across H, the state and the observables. |
| D10 | Storage backend | **Vectorised from the start.** Pauli masks are int64 tensors and coefficients are dense tensors, so operations run as batched torch ops on whichever device is selected. At most 62 qubits. |
| D11 | Global phase in Schrödinger | **Keep identity terms in the ket path**, so ψ(t) = Uψ₀ exactly, including the global phase. The density-matrix path drops identity terms. |
| D12 | Integrators in scope | **Magnus-4 with 3-point Gauss–Legendre (GL3) and S4 splitting; Magnus-4 with 2-point Gauss–Legendre (GL2); exponential midpoint** (order 2, also used as a test reference). Splitting S2 and S4 only. |
| D13 | Where the code lives | **A `rewrite` branch that replaces `magpy/` in place.** The import name stays `magpy`. The old code stays readable from `main` (see stage 0a). |

**Deferred to the "Later" list**, not in scope:

- exact steps for commuting H and for pairwise-anticommuting Θ (HANDOFF §6.3, §6.5)
- 6th-order Magnus, S6 and higher-order splitting, and the commutator-free CF4 scheme
- arbitrary batch shapes
- making `torch.sin(t)` work through `__torch_function__`
- Lindblad dynamics and adaptive step sizes

Without the exact shortcuts every H still works, because splitting a set of commuting terms is exact anyway. It is only slower.

---

## How to run each stage

- **Start a new Claude Code session for each stage.** Set its model and effort with `/model` and `/effort`. Give it this file, `HANDOFF.md` and `DESIGN.md` (written in stage 1), and name the stage: *"Run stage 3 of REWRITE_PLAN.md."*
- **The old code is not the specification.** A stage looks at it only when it needs to know what the old code did; it is checked out at `../magpy-old` (stage 0a). It must not be copied, because about half of its numerical paths are wrong (HANDOFF §7). Where the old code and HANDOFF disagree, HANDOFF is right.
- A stage is finished when its acceptance tests pass and the session states what it did not verify. The session also adds a short entry to `DESIGN.md` → "Status": decisions made, departures from the plan, and anything left unchecked.
- After each stage, run a review in a new session with **Opus 5.5 at high effort** (`/code-review high`). The review should read the tests as closely as the code.

### Model and effort guide

Fable is excluded at the owner's request. Prices are per million tokens, input/output, from the claude-api skill's model table (cached 2026-10-06).

| Model | Price (in / out) | Use it for |
|---|---|---|
| **Opus 5.5** (`claude-opus-5-5`) | $4 / $20 | Design, derivations where a sign or a factor of *i* matters, the vectorised core, and reviews |
| **Sonnet 5.5** (`claude-sonnet-5-5`) | $2 / $10 | Implementing stages whose maths is already written down |
| **Haiku 5.5** (`claude-haiku-5-5`) | $0.10 / $0.50 | Mechanical work only (renames, docstring formatting, porting examples). Not for numerical code. |

Effort levels are `low`, `medium`, `high`, `xhigh` and `max`. The Claude Code default is now `medium`, so **set `/effort` explicitly at the start of every stage**. Otherwise a stage meant to run at `high` or `xhigh` will run at `medium`. Use `xhigh` only for design (stage 1) and Magnus (stage 7), the two places where the old code went wrong. `max` should never be needed: if a stage stalls at `xhigh`, the specification needs fixing.

---

## Stage overview

| # | Stage | Model | Effort | Depends on |
|---|---|---|---|---|
| 0a | Branch and reference checkout (a few commands; the owner can run them by hand) | Sonnet 5.5 | low | — |
| 1 | Design: write `DESIGN.md` and typed stubs from the decisions above (**owner approves before stage 2**) | Opus 5.5 | xhigh | 0a |
| 0b | Tooling: `pyproject.toml`, dependencies, CI | Sonnet 5.5 | low | 0a; any time before stage 2 |
| 2 | Vectorised Pauli core: masks, popcount, products, commutation, collecting like terms | **Opus 5.5** | high | 1 |
| 3 | Coefficient algebra: the `t` symbol, functions, callables, batching, autograd | Opus 5.5 | high | 1 |
| 4 | Operator algebra and user interface | Sonnet 5.5 | high | 2, 3 |
| 5 | Quantum-information functions: trace, expect, purity, fidelity, trace distance, partial trace | Sonnet 5.5 | high | 4 |
| 6 | Dense reference solver and convergence-test harness | Sonnet 5.5 | medium | 4 |
| 7 | Quadrature and Magnus (midpoint, Magnus-4 GL2, Magnus-4 GL3) | **Opus 5.5** | **xhigh** | 4, 6 |
| 8 | Density-state `rotate` and S2/S4 splitting | Opus 5.5 | high | 4, 6 |
| 9 | LvN solver (`evolve`) | Sonnet 5.5 | high | 5, 7, 8 |
| 10 | Schrödinger: the `Ket` state and solver | Sonnet 5.5 to implement, Opus 5.5 to review | high | 9 |
| 11 | Convergence study, benchmarks, docs, examples, tidying old files | Sonnet 5.5 (Haiku 5.5 for mechanical parts) | medium | 9, 10 |

Order of work: 0a → 1 → 0b → 2 onwards. Stage 0b only has to be done before stage 2, so it can also run alongside stage 1. Stages 2 and 3 can run in parallel, and so can stages 7 and 8.

---

## Autograd rules (apply from stage 3 on)

These implement D8. They go in `DESIGN.md` and are checked in every review.

1. **No in-place updates** (`+=`, `x[i] = …`, `.add_()`) on tensors that may need gradients. Use `index_add` or `scatter_add` out of place, or `torch.where`.
2. **No `.item()`, `float(tensor)` or Python `if` on tensor values** in numerical code paths. Branch on structure (masks, shapes, `is_static`), never on values.
3. **Don't detach.** Turn user inputs into tensors with `torch.as_tensor(x).to(complex128)`, which keeps the autograd graph. `torch.tensor(existing_tensor)` copies the tensor and drops the graph.
4. **Pruning drops gradients.** Removing a term because |c| < tol also removes its gradient, and a term that is small now can still have a non-zero gradient. Prune only tensors with `requires_grad=False`, or disable pruning when any input needs gradients. Document which.
5. **Every stage from 3 on includes a `torch.autograd.gradcheck` test** on a small complex128 problem with a real-valued output, e.g. an expectation value at time T. Use 1–2 qubits and a few steps, because gradcheck is expensive.
6. **Gradients through `eigh`** (fidelity, trace distance, entropy) are unstable when eigenvalues are degenerate, as they are for pure states. Document this. For pure states, use closed forms where they exist.

---

## Stage 0a: Branch and reference checkout (before stage 1)

This comes first so that stage 1's typed stubs are written on the `rewrite` branch, not on `main` on top of the old code.

- The working tree on `main` has uncommitted changes (`convergence/plot.py`, `magpy/system.py`, untracked plot files, and the docs `HANDOFF.md` and `REWRITE_PLAN.md`). **Ask the owner whether to commit or stash them before branching.** CLAUDE.md says not to commit without asking. The two docs must be visible on `rewrite`.
- Create the `rewrite` branch.
- Add a read-only checkout of the old code with `git worktree add ../magpy-old main`. Later stages can read the old code there without it being importable as `magpy`.

## Stage 0b: Tooling (after stage 1, before stage 2; Sonnet 5.5, low)

- Update `pyproject.toml`:
  - declare `torch` as a dependency (old bug 19)
  - add pytest configuration
  - pin the Python version to the one in `.venv` (3.14), since the old code already uses 3.12+ syntax
- Remove `expsolve`. Its loop is about 15 lines and becomes part of stage 9; it also stored observables as float64 (old bug 18).
- Change CI so it runs pytest on every push. Today it only builds, and only when run by hand.
- **Gotcha:** install only into `.venv`, and say what is being installed (CLAUDE.md).
- *Partly done (2026-11-30).* `pyproject.toml` and the test workflow exist. `expsolve` is still installed in `.venv`, and the workflow would fail because the tests need numpy (NOT_CHECKED.md, Tooling).

## Stage 1: Design (Opus 5.5, xhigh), then owner approval

Output: `DESIGN.md` and typed stub modules (signatures and docstrings, no implementations). **Stop for owner approval.** The decisions D1–D13 are given; this stage turns them into concrete types and layouts.

### What DESIGN.md must specify

1. **Conventions block:**
   - ħ = 1; dU/dt = −iHU; complex128 for all values and float64 for times
   - D1 ordering
   - D6 expectation-value type
   - D7 fidelity convention
   - the default pruning tolerance (1e-14) and how it interacts with autograd (rule 4)
2. **Pauli table layout (D10).**
   - An operator with K terms stores `x: int64[K]`, `z: int64[K]` and coefficients.
   - Under D1 the masks need a fixed bit order that does not depend on N. Recommended: **bit i of a mask is qubit i**. The MSB ordering then applies only where N is known (dense matrices, kets, labels, printing), via `bit i ↔ index bit N−1−i`. Write this mapping down once in `DESIGN.md`, so later stages don't each work it out again.
   - Masks stay below 2^62, so the sign bit is never set.
3. **Operator coefficients.**
   - A *static* operator has coefficients `complex128[K]` or `[K, B]`.
   - A *time-dependent* operator also holds K `Coeff` trees.
   - `H.at(times)` evaluates to a tensor of shape `[K, B, T]`. From that point everything is a tensor and runs vectorised.
   - Decide whether static and time-dependent terms are stored separately or together, and justify the choice.
4. **The `Coeff` tree (D2).**
   - Node types: constant (scalar or `[B]` tensor, possibly requiring gradients), `Time`, `Func(name, torch_fn, child)` for `sin`, `cos`, `exp`, `sqrt` and similar, `Callable(user_fn)`, `Add`, `Mul`, `Pow(int)`, `Conj`, `Neg`.
   - Evaluating on a float64 `T`-vector gives shape `[B, T]` or `[T]`.
   - Specify which functions `magpy` exports (`sin`, `cos`, `exp`, `sqrt`, `tanh`, …) and how they behave on numbers, tensors and `Coeff`s. `mp.sin(2.0)` should return a plain value.
5. **The interface, as code.** Start from this and refine it:

```python
import magpy as mp
from magpy import X, Y, Z, I, t, sin, exp

H = sin(t)*X(0) + 0.5*Z(0)*Z(1) + t**2*Y(1)
amp = torch.tensor(0.3, requires_grad=True)     # gradients flow (D8)
H2 = amp*exp(-t)*X(0) + torch.tensor([1., 2.])*Z(0)   # batch B=2 (D9)
H(1.3)                       # evaluate at a time → static Operator
H.H; mp.comm(A, B); mp.acomm(A, B); A**3; -A; A - B; X(0) + 1   # D4
A.dense(n_qubits=2)          # qubit 0 leftmost (D1)
A.allclose(B)                # no numerical ==

rho0 = 0.25*(1 + Z(0))*(1 + Z(1))
mp.trace(rho0); mp.expect(rho0, X(0)); mp.purity(rho0)       # N inferred (D5)
mp.fidelity(rho, sigma); mp.trace_distance(rho, sigma); mp.ptrace(rho, keep=[0])

res = mp.evolve(H, rho0, mp.timegrid(0, 10, steps=1000),
                observables={'x0': X(0)}, method='magnus4')   # method choices from D12
res.times; res.final; res.expect['x0']; res.states          # states only if requested

psi0 = mp.ket('01')          # stage 10
res = mp.evolve(H, psi0, tlist, observables={'x0': X(0)})   # dispatched on the state's type
```

6. **State protocol.** This is what makes stage 10 cheap. Solvers never touch a state's internals; they only call these methods:
   - `state.rotate(P, theta)`: applies exp(−iθP) for a batch of Pauli rotations given as masks plus θ of shape `[B]`.
     - For a density state: conjugation, using the closed form in HANDOFF §6.4.
     - For a ket: `cos θ·ψ − i sin θ·Pψ`.
   - `state.expect(O)`
   - `state.n_qubits`, `state.batch_size`

   `DensityState` (operator data plus N) and `Ket` both implement it. Magnus, splitting and the time-stepping loop are written once.
7. **Status section**, initially empty, for later stages to fill in.

**Gotchas:**
- Don't add design beyond D1–D13. Ideas go in a "Later" list.
- If a decision looks wrong once worked through in detail (for example, rule 4 versus pruning), raise it with the owner. Don't quietly work around it.

## Stage 2: Vectorised Pauli core (Opus 5.5, high)

Implement the tensor-level primitives on mask tensors:

- `popcount` on int64.
- The phase of a product (HANDOFF §3.2), computed elementwise over `[K1, K2]` broadcasts.
- `commutes`, computed elementwise.
- `collect`: merge equal (x, z) pairs and add their coefficients.
- Conversion to dense matrices under D1.
- `from_label` and `to_label` under D1.
- Pauli action on basis indices (HANDOFF §6.1, with the D1 index mapping).

Acceptance tests:

- **Every pair of Pauli strings on 2 and 3 qubits**: the phase and the commutation result agree with independently built dense Pauli matrices.
- `popcount` agrees with Python's `int.bit_count` on random masks up to 2^62.
- `collect` agrees with a Python dict reference on random inputs with duplicates, and the gradient flows through the coefficients (gradcheck).
- `from_label('XZ').dense() == kron(X, Z)`, and labels round-trip (old bug 9).
- Dense shape is (2^N, 2^N) (old bug 8).
- **Ket action:** for every Pauli string P and basis index b on 3 qubits, `P·|b⟩ == P.dense() @ e_b`.

**Gotchas:**

- **torch has no popcount.** Use a 256-entry lookup table: split the value into 8 bytes with `(x >> 8k) & 0xFF`, gather each byte's count, and sum. Avoid the SWAR multiply trick: it overflows int64, and the arithmetic right shift then returns negative numbers.
- torch's `>>` is an arithmetic shift. That is why masks stay below 2^62 (D10).
- To find duplicate (x, z) pairs, use `torch.unique(torch.stack([x, z], 1), dim=0, return_inverse=True)` followed by `index_add` on the coefficients. Two masks of up to 62 bits each do not fit in one int64, so they cannot be packed into a single key.
- **Bit order:** masks use bit i = qubit i, while dense matrices and kets use MSB (D1). Do the conversion **in exactly one helper**, and test that helper on its own first.
- Y is stored as x = 1, z = 1. The relation Y = iXZ appears only in the phase formula, never in a stored coefficient.
- Check that the bitwise int64 ops (`bitwise_and`, `bitwise_xor`, shifts) run on the target device. CUDA supports them; `mps` is less certain, so test it if it matters. *Corrected:* MPS cannot run magpy at all, because it has no float64 or complex128 (NOT_CHECKED.md).

## Stage 3: Coefficient algebra (Opus 5.5, high)

Implement:

- `Coeff`, the time symbol `t`, and the exported functions.
- Wrapping of callables.
- Arithmetic: `+ − * /` with scalars, `Pow`, `conj`.
- Evaluation to `[B, T]` or `[T]`.
- `is_static` and `batch_size`.
- Readable printing, e.g. `0.3*exp(-t) + sin(2*t)`.

Acceptance tests:

- `sin(t) + cos(t)`, `sin(t) + 1` and `conj` all work (old bugs 10 and 11).
- `torch.tensor([1., 2.])*sin(t)` evaluated on a `T`-vector has shape `(2, T)` (old bug 12).
- Evaluation agrees with an equivalent hand-written lambda on random times.
- **gradcheck:** gradients with respect to a tensor amplitude and a frequency, e.g. `a*sin(w*t)`.

**Gotchas:**

- `torch.sin` of a real tensor returns a real tensor. Cast to complex128 when evaluating, not when building the tree.
- `torch.sin(t)` on the symbol will raise an error. That is expected: `mp.sin` is the supported spelling, and `__torch_function__` support is on the Later list. Make the error message point to `mp.sin`.
- Set `__array_ufunc__ = None` on `Coeff` so numpy scalars hand off to the class.
- Simplify only when it is cheap: fold constants and merge identical nodes. Never expand products of sums.
- `__eq__` must never return a tensor.

## Stage 4: Operator algebra and interface (Sonnet 5.5, high)

Using the stage 2 primitives, implement:

- `Operator`: `+`, `−`, multiplication by scalars, `Coeff`s and operators, `**`, `.H`, `comm`, `acomm`.
- Scalar addition meaning s·I (D4).
- `H(t)` and `H.at(times)`.
- `dense(n_qubits)`, `allclose`, pruning (following autograd rule 4), and printing.
- `is_static`, `is_hermitian`, `is_commuting`.
- The factories `X`, `Y`, `Z`, `I`.

Acceptance tests:

- **Property tests on random operators, checked against dense matrices:**
  - associativity and distributivity
  - (AB)† = B†A†
  - [A, B] = AB − BA
  - `A**n` equals repeated products, including odd n with a non-unit coefficient (old bug 6)
  - `X(0) + 1 == X(0) + I` (old bug 13)
- **Both operand orders work** for `2`, `np.float64(2)`, `torch.tensor(2.)`, `torch.tensor([1., 2.])`, `sin(t)`, a plain function and a callable object.
- Batched and time-dependent operators multiply correctly. `H.at(times)` has shape `[K, B, T]`.
- **gradcheck** through a product and a sum.

**Gotchas:**

- Set `__array_ufunc__ = None` on `Operator` as well.
- `tensor * Operator` must fall through to `Operator.__rmul__`. Test this; don't assume it.
- Have exactly one product implementation. The old code's separate mixed-type paths are where its bugs were.
- **Time-dependent × time-dependent products** multiply `Coeff` trees, giving K1·K2 trees. Keep the trees, and collect like terms on the masks.

## Stage 5: Quantum-information functions (Sonnet 5.5, high)

Implement:

- `trace`: 2^N times the coefficient of I.
- `expect` and `inner`, using 2^N Σ conj(a_P) b_P. Return a real result for Hermitian observables (D6).
- `purity`.
- `ptrace` in the Pauli basis: drop terms that act on traced-out qubits and multiply by 2^k.
- `fidelity` (squared, D7), `trace_distance` and `entropy`. These three go through dense matrices and are batched.

N is inferred or overridden (D5).

Acceptance tests:

- **Fidelity:**
  - `fidelity(ρ, ρ) = 1`, and the function is symmetric
  - for pure states it equals |⟨ψ|φ⟩|²
  - **single-qubit closed form:** F = tr(ρσ) + 2√(det ρ · det σ)
  - batched inputs work
  - replaces the old `uhlmann` (old bug 14)
- `expect(c·X(0), X(0)) == c·2^N`, so the coefficient is not ignored (old bug 7). The result is real for Hermitian inputs.
- N inference: `expect(0.5*(1 + X(0)), X(0))` with and without `n_qubits=2` gives the documented normalisations.
- `ptrace` agrees with a dense partial trace.
- **gradcheck** for `expect`, and for `fidelity` on mixed (non-degenerate) states.

**Gotchas:**

- **QuTiP's `fidelity()` returns the root fidelity.** Square it when comparing results.
- Before square roots, clamp eigenvalues of about −1e-16 up to zero. Use `clamp`, not an in-place operation (rule 1).
- When checking whether an operator is Hermitian, inspect its coefficients with gradients detached. The value returned must still carry gradients.
- The faster fidelity formula in HANDOFF is marked [recalled]. Use it only if it passes the tests above.

## Stage 6: Dense reference solver and test harness (Sonnet 5.5, medium)

Build:

- **A dense reference solver:** exponential midpoint with `matrix_exp` at very fine steps, for both ρ and ψ.
- **A `convergence_order(...)` helper** that returns the error, the ratio between successive errors, and a fitted slope.
- **A set of standard test Hamiltonians**, used again in stages 7–10:
  - `sin(t)*X(0) + Y(0)`: time-dependent and non-commuting. **The old tests never covered this case.**
  - `sin(t)*Z(0) + exp(-t)*Z(1)`: commuting, with an exact solution. This is where old bug 2 lived.
  - `X(0) + Y(0)`: static.
  - `2*Z(0) + 3*Z(0)*Z(1)`: static and commuting.
  - `sin(t)*X(0) + Y(1) + Z(0)*Z(1)`: coupled.
  - `torch.tensor([1., 2.])*X(0) + Y(0)`: batched.
  - `sin(t)*X(0) + 2*Z(0)`: mixes static and time-dependent terms (old bug 3).

**Gotchas:**

- Check that the reference is much more accurate than the method under test.
- Fit the slope only over the steady part of the curve, away from the floor around 1e-12.
- Build time grids with `linspace` and a step count, in float64 (old bug 15).
- *Done (2026-12-01).* Departures, recorded in DESIGN §12: the reference is Richardson-extrapolated midpoint using `eigh`, not plain midpoint with `matrix_exp`; the fit floor is 1e-10, not 1e-12.

## Stage 7: Quadrature and Magnus (Opus 5.5, xhigh)

Implement, for the D12 methods only:

- Gauss–Legendre quadrature with 1, 2 and 3 nodes.
- Θ for the exponential midpoint rule, for Magnus-4 with GL2, and for Magnus-4 with GL3. HANDOFF §5.7 and §6.7 give the derivation and the GL2 formula.

Everything is vectorised over terms, batch and quadrature nodes: the input is `H.at(nodes)` with shape `[K, B, n_nodes]`.

Acceptance tests:

- **Θ matches a dense Θ** (the matrix logarithm of the fine-step reference over one step) to O(h^{p+1}).
- **The measured order matches the claimed order on `sin(t)*X(0) + Y(0)`.** For Magnus-4 the error should fall by about 16× per halving of h. The old code fell by about 4× (old bug 1).
- The quadrature helpers return exactly the integrals their docstrings describe, checked against polynomial integrals (old bug 5).
- Θ is Hermitian for real coefficients: assert that every coefficient is real.
- **gradcheck** of Θ with respect to coefficient parameters.

**Gotchas:**

- **This is where the old code was wrong.** Write the derivation dU/dt = −iHU → Ω → Θ in full in the module docstring **before writing any code**. Put the factors of *i*, ½ and the signs in **one place** (where Θ is assembled). The quadrature helpers return plain integrals.
- The old helper returns −½ times the integral its own comment describes (HANDOFF §5.3). Don't reuse it as it stands.
- To compute the commutator terms vectorised, form all pairs (i < j), mask out the commuting pairs, take the products, then `collect`. Don't write a Python double loop over terms.
- **Use `matrix_exp` only in batched form, or use `eigh`** (DESIGN §12). On torch 2.10, unbatched `matrix_exp` is wrong by up to 2e-11 at small norms, which is exactly the size of one Magnus step. Measure against `tests/reference.py`.
- *Done (2026-12-01).* GL3 measured at order 4, so no fallback. Details in DESIGN Status, stage 7. The global order was measured with Θ exponentiated exactly through `eigh`, because splitting is stage 8. `_comm_same_rows` returns uncollected rows rather than an Operator.

## Stage 8: Exponentiation (Opus 5.5, high)

Implement:

- `DensityState.rotate`, vectorised, using the closed form from HANDOFF §6.4: the commuting terms of ρ are unchanged; for the anticommuting terms Q → cos(2θ)Q + i sin(2θ)QP, followed by `collect`.
- S2 splitting with the two middle half-steps merged, and S4 by the Suzuki recursion.
- Removing identity terms from Θ, on the density path only.

Acceptance tests:

- For a **fixed Θ**, S2 and S4 reach their expected orders against `matrix_exp`. This tests splitting on its own, without Magnus.
- `rotate` agrees with a dense conjugation and preserves trace and purity to 1e-13.
- **gradcheck** of a rotation with respect to θ.

**Gotchas:**

- **The order rotations are applied in versus the order in the product.** Applying u₁ and then u₂ gives u₂u₁. Test S2 for symmetry directly.
- The middle substep of S4 is negative (1 − 4p). This is correct.
- The closed form assumes θ is real. Assert that it is, with a structural check rather than a value check if possible (rule 2), or document the assumption. *Corrected:* the closed form is exact for any complex θ. A non-Hermitian H makes the density and ket paths solve different equations (SOLVER_ISSUES #4).
- Fix a deterministic order for the terms of Θ (for example, sorted masks) so that the S2 palindrome is identical on every call.
- **"Against `matrix_exp`" means batched `matrix_exp` (or `eigh`)** (DESIGN §12). For one fixed Θ, call it on a batch of at least two scaled copies, or use the `expm` helper in `tests/test_reference.py`. A single unbatched call can be wrong by 2e-11 at small norms on torch 2.10.
- *Done (2026-12-01).* S2 and S4 measured at slopes 2.004 and 4.000 for a fixed Θ. θ passed to `rotate` is `[]` when unbatched and `[B]` when batched (DESIGN Status, stage 8).

## Stage 9: LvN solver (Sonnet 5.5, high)

Implement `evolve` for density states:

- A `method` argument (`'midpoint'`, `'magnus4-gl2'`, `'magnus4-gl3'`), with GL3 as the default.
- For a static H, compute Θ once and reuse it.
- The time-stepping loop, observables (Operators or callables), optional storage of intermediate states, and a result object.
- Device handling.

Acceptance tests:

- **Every method passes on every standard Hamiltonian** against the dense reference, with the measured orders matching. This includes:
  - a single-term H (old bug 4)
  - the commuting time-dependent H, which must converge (old bug 2)
  - mixed static and time-dependent terms (old bug 3)
- Each member of a batched run matches the same problem run on its own.
- Observable shape is `(B, T)` and the type follows D6.
- **End-to-end gradcheck:** ⟨X⟩ at time T with respect to a pulse amplitude, on 1 qubit with a few steps.

**Gotchas:**

- Choose the stepper in **one function that returns one value**. No `if` chains that fall through (old bug 4).
- In the time loop, accumulate states and observables in Python lists and `torch.stack` them at the end, rather than writing into preallocated tensors (autograd rule 1).
- No `.item()` in the loop.
- On the term-count growth towards 4^N: prune according to rule 4.
- *Done (2026-12-01).* All methods match their orders on every standard Hamiltonian (DESIGN Status, stage 9). A static H is split with scale h instead of building Θ = h·H.

## Stage 10: Schrödinger (Sonnet 5.5 high to implement; Opus 5.5 to review)

Implement:

- **`Ket`:** a complex128 tensor of shape `[B, 2^N]` together with N, indexed MSB-first (D1).
- **Constructors:** `ket('01+-')` with labels 0, 1, +, −, r, l; `basis(N, index)`; `from_dense`.
- **`Operator * Ket`:** vectorised over terms using the stage 2 ket action. No dense matrices.
- **The state protocol:**
  - `rotate`: `cos θ·ψ − i sin θ·Pψ`. **Identity terms are kept and applied as a global phase** (D11).
  - `expect`, following D6.
- **Conversions and utilities:**
  - `to_density()` with ρ_P = ⟨ψ|P|ψ⟩/2^N. This costs O(4^N·2^N); document that.
  - `inner`, `norm`, and `fidelity` (which reduces to |⟨φ|ψ⟩|² for kets).
- **`evolve` dispatches on the state type.** Magnus, splitting and the loop are shared, not duplicated.

Acceptance tests:

- ψ(T) matches the dense reference **including global phase** (D11), for every method and standard Hamiltonian.
- **Consistency:** `evolve(H, ψ).to_density()` matches `evolve(H, |ψ⟩⟨ψ|)` to 1e-12.
- Norm is conserved to 1e-13, and batched kets work.
- `ket('01')` equals `kron(|0⟩, |1⟩)`, and `X(0)*ket('00') == ket('10')`.
- **gradcheck** through a Schrödinger evolution.

**Gotchas:**

- The density path removes identity terms from Θ but the ket path must not. Keep that branch structural: the state type decides.
- The bit-order conversion lives only in the stage 2 helper. Never reimplement it here.
- Memory grows as 2^N per batch member. Document this; don't add sparse states.
- *Done (2026-12-01).* Every method matches the reference including global phase, at the same measured orders as the density path; ket and density paths agree to 1e-12 (DESIGN Status, stage 10).

## Stage 11: Validation, docs and tidy-up (Sonnet 5.5, medium; Haiku 5.5 for mechanical parts)

- Redo `convergence/` with the new API: one plot per method on `sin(t)*X(0) + Y(0)`. Optionally compare with QuTiP (`scratch/comparison/`), squaring QuTiP's fidelity.
- README and example notebooks to replace `docs (out of date)/`. Haiku can port the examples; Sonnet checks every printed number.
- **Ask the owner before deleting** `scratch/`, `testing/`, `docs (out of date)/` or the `../magpy-old` worktree.

---

## Old bugs as regression tests

Each bug in HANDOFF §7 becomes a test in the new code. The bugs don't carry over, but each one marks a place where a rewrite could make the same mistake.

| Old bug (HANDOFF §7) | Why it matters for the rewrite | Tested in stage |
|---|---|---|
| 1. Magnus commutator factor wrong (order 2 instead of 4) | Errors in signs and factors of *i* are Claude's most likely integrator bug | 7 |
| 2. Disjoint branch applies h twice | Integrals that already include h get multiplied by h again; tested on the commuting time-dependent H | 9 |
| 3. Static coefficients crash the time-dependent path | Mixing static and time-dependent terms | 3, 9 |
| 4. A `PauliString` H crashes (`if`/`if`) | Stepper selection falling through | 9 |
| 5. Quadrature helper returns −½ × its docstring | Physical factors mixed into helpers | 7 |
| 6. `P**n` drops cⁿ for odd n | Shortcuts in `power` | 4 |
| 7. `expected` ignores its own coefficient | The PauliString/HamOp type split (now gone) | 5 |
| 8. `shape` uses N² instead of 2^N | Arithmetic slips | 2 |
| 9. `from_label` broken; label order contradicts tensor order | Ordering convention (D1) | 1, 2 |
| 10, 11. No `+` or `conj` on coefficient functions | Coefficient algebra not closed under these operations | 3 |
| 12. Batched scale × function fails | Batching (D9) | 3 |
| 13. `X + 1` silently drops the scalar | Scalar addition (D4) | 4 |
| 14. `uhlmann` returns the wrong quantity | Quantum-information formulas (D7) | 5 |
| 15. Time grid is float32 | Time dtype | 6 |
| 16. `is_disjoint` indentation bug | No longer relevant: there is no disjoint branch | — |
| 17. Expectation value takes N from the operators | N is supplied as in D5 | 1, 5 |
| 18. Observables stored as float64 | Observable dtype (D6) | 9 |
| 19. Dependencies not declared | Packaging | 0b |

---

## General gotchas for Claude

1. **Copying the old code.** Code that has been read into context gets reproduced, bugs included. Work from HANDOFF and DESIGN, and use `../magpy-old` only to look up behaviour.
2. **Tests that confirm the code instead of the maths.** Expected values must come from independent dense matrices, analytic results or measured convergence orders. Never from running the new code and copying its output.
3. **Tests too weak to catch the bug.** Old bug 1 survived because the only test used a static H. Every integrator is tested on `sin(t)*X(0) + Y(0)`.
4. **Loosening tolerances or skipping tests to get a pass.** A failing order or tolerance means the code is wrong until shown otherwise. Any change to a tolerance needs a written reason, which the review checks.
5. **Unverified formulas.** Anything marked [recalled] in HANDOFF stays unverified until a test passes.
6. **Python operator dispatch.** Test `__mul__` and `__rmul__` with torch tensors, numpy scalars, functions and callable objects.
7. **`==` or `__hash__` with numerical meaning.** Use `allclose` instead.
8. **Breaking autograd without noticing.** In-place operations, `.item()`, `torch.tensor(tensor)` and pruning all do it. The per-stage gradcheck tests exist to catch this.
9. **Getting the bit order wrong.** Masks use bit i = qubit i; dense matrices and kets are MSB-first (D1). One helper does the conversion, and it is tested directly.
10. **Quietly expanding scope.** Anything outside D1–D13 goes in DESIGN.md → "Later".
11. **Running out of context.** If a session runs long, write progress and the remaining work to DESIGN.md → "Status" before stopping.
12. **Claiming results that weren't measured.** Quote measured error ratios and orders. Never call a method "4th order" without them (CLAUDE.md).
