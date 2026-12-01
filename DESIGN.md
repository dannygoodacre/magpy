# MagPy design

Written in stage 1 of `REWRITE_PLAN.md`. When documents disagree, this file comes first, then REWRITE_PLAN.md, then HANDOFF.md, then the old code. Decisions D1–D13 are restated here where they apply, and this file adds nothing beyond them. New ideas go under "Later".

Shape letters used throughout, including in code comments:

| Letter | Meaning |
|---|---|
| K | rows (distinct Pauli strings) of an operator after collecting like terms |
| R | rows before collecting |
| M | coefficient columns of an operator: 1 + the number of time functions (§3) |
| B | batch size (D9). **B'** = B if batched, otherwise 1 (the stored size) |
| T | number of times |
| n | number of quadrature nodes (1, 2 or 3) |
| N | number of qubits. **D = 2^N** |

---

## 1. Conventions

- **Units and equations.** ħ = 1. dU/dt = −iH(t)U with U(t₀) = I. LvN: dρ/dt = −i[H, ρ], so ρ(t) = Uρ₀U†. Schrödinger: ψ(t) = Uψ₀. One step over [t₀, t₀+h] is U_step ≈ exp(−iΘ), where Θ is Hermitian when H is.
- **Dtypes.** complex128 for every coefficient, Θ and state amplitude. float64 for times and for the real-valued results listed in §8. int64 for masks and basis indices. User numbers and tensors become complex128 through `torch.as_tensor(x).to(torch.complex128)` when they enter an operator (rule 3). Coeff leaves are cast when they are evaluated (§4.3).
- **Pauli matrices.** X = [[0,1],[1,0]], Y = [[0,−i],[i,0]], Z = [[1,0],[0,−1]]. |0⟩ is the +1 eigenvector of Z.
- **Qubit order (D1).** Qubit 0 is the leftmost Kronecker factor and the most significant bit (MSB) of a basis index. An operator on N qubits is kron(M₀, M₁, …, M_{N−1}), and basis index j = Σ_q b_q·2^{N−1−q}. Labels read left to right as qubits 0, 1, …. So `from_label('XZ')` is kron(X, Z), and `ket('01')` has qubit 0 in |0⟩ and qubit 1 in |1⟩, which is basis index 1.
- **Masks** use bit i = qubit i, regardless of N (§2). Only `pauli.to_index_bits` converts between the two orders.
- **System size (D5).** An operator has no N of its own. N is inferred as max(1, `min_qubits` of H, the state and every Operator observable), where `min_qubits` is the highest qubit touched plus one. `n_qubits=` overrides the inferred value and must not be smaller than it. A state fixes its N when it is created.
- **Expectation values (D6).** `expect(ρ, O)` is float64 when every coefficient of O is real, otherwise complex128. Realness is tested on detached coefficients with a relative tolerance: every |imag| ≤ `REAL_RTOL` · max|c|, with `REAL_RTOL = 1e-14` (owner decision, 2026-12-01). The result is cast with `.real`, which keeps gradients. `Operator.is_hermitian` is this test, and it is the only implementation of it.
  *Why:* products of three or more operators leave imaginary parts of about 1e-16 relative to the largest coefficient (Status, stage 4). *Rejected:* the exact test `imag == 0`, which stage 1 originally specified.
- **Fidelity (D7).** F(ρ, σ) = (tr √(√ρ σ √ρ))², with F ∈ [0, 1]. For pure states F = |⟨ψ|φ⟩|². QuTiP's `fidelity` returns √F.
- **Batch (D9).** There is one batch axis. `batch_size` is `int | None`. None means unbatched, which is stored as size 1. Two batch sizes combine if they are equal or if one is None; any other combination raises ValueError. Operator coefficients put B after the row axis (`[K, M, B']`; `at` gives `[K, B', T]`), as the plan specifies. States and results put B first (`[B', D]`, `[B, T]`). **Public results drop the batch axis when batch_size is None.**
  *Why:* internal code never branches on batched versus unbatched, and unbatched users get shape `[T]` instead of the old `(1, N_t)`. *Rejected:* always returning the B axis.
- **Pruning.** The default tolerance is 1e-14. Operator algebra never prunes implicitly. Both `Operator.prune(tol)` and the density-state pruning in §6 skip pruning entirely when the coefficients require gradients (rule 4). With gradients on, a density state can therefore grow to 4^N rows.
- **Device.** `mp.set_default_device(d)` and `mp.get_device()` control the device; the default is CPU. Every tensor magpy creates goes on `get_device()`. Binary operations between operators, and `evolve`, move their operands there with `.to`, which is differentiable and a no-op when the tensor is already there. Coeff constants move to the device of the time tensor when evaluated.
  *Why:* the import-time constant `I`, and operators built before `set_default_device` is called, keep working. *Rejected:* torch's strict same-device rule, under which `X(0) + I` fails on a GPU.

---

## 2. Pauli table and bit order (D1, D10)

A Pauli string is a pair of int64 masks (x, z). Bit i of each mask refers to qubit i:

| (x_i, z_i) | operator on qubit i |
|---|---|
| (0, 0) | I |
| (1, 0) | X |
| (0, 1) | Z |
| (1, 1) | Y, stored as Y itself, not as iXZ |

An operator with K rows stores `x: int64[K]` and `z: int64[K]`. Rows are unique and kept in **canonical order**: lexicographic in (x, z). This is the order `torch.unique(torch.stack([x, z], 1), dim=0)` returns (checked on torch 2.10 in stage 1). S2 splitting relies on this order being deterministic (§7.3).

Masks satisfy 0 ≤ m < 2^62, so qubit indices run from 0 to 61 (D10). The sign bit is never set, so torch's arithmetic `>>` and the byte-table popcount are safe. `~m` is negative, but it only ever appears ANDed with a non-negative mask, so the result is non-negative.

Rules. All are elementwise, broadcast, and read only masks:

- **Product** (HANDOFF §3.2, [verified]): x₃ = x₁ ⊕ x₂, z₃ = z₁ ⊕ z₂, phase = i^((pos − neg) mod 4).
- **Commutation** (HANDOFF §3.3, [verified]): P and Q commute ⟺ popcount((z_P & x_Q) ⊕ (x_P & z_Q)) is even.
- Y = iXZ appears only inside the phase formula and the basis action below. It never appears in a stored coefficient.

**The single bit-order mapping.** Masks do not depend on N, while dense matrices and kets are MSB-first. The only conversion between the two is:

```
pauli.to_index_bits(m, N):   bit i of m  ↦  bit N−1−i      (an involution; error if m has a bit ≥ N)
```

It is used by dense matrices, by the basis action on kets, and when turning ket labels into indices. Pauli labels and printing do not need it, because character i of a label is qubit i, which is bit i of the mask.

**Basis action** (HANDOFF §6.1, rewritten for D1). Let x' = to_index_bits(x, N) and z' = to_index_bits(z, N). For a basis index j in the MSB convention:

```
P|j⟩ = i^popcount(x & z) · (−1)^popcount(j & z') · |j ⊕ x'⟩
```

popcount does not change under bit reversal, so the i^… factor can use x and z directly. The dense matrix of P has entries M[j ⊕ x', j] equal to that phase. For example, X(0) on N = 2 has x = 1 and x' = 2, so it flips the MSB and gives kron(X, I). As a check, Y|0⟩ = i|1⟩ and Y|1⟩ = −i|0⟩ (worked by hand).

---

## 3. Operators: coefficient storage and `H.at`

```python
@dataclass(frozen=True, eq=False)
class Operator:
    x: Tensor                     # int64[K]   unique rows, canonical order
    z: Tensor                     # int64[K]
    coeffs: Tensor                # complex128[K, M, B']
    funcs: tuple[Coeff, ...] = () # length M-1
    batch_size: int | None = None
```

An Operator represents

```
H(t) = Σ_k ( Σ_m coeffs[k, m, :] · g_m(t) ) · P_k,      g_0 ≡ 1,   g_m = funcs[m−1]
```

Column 0 holds the static part of every row. Column m ≥ 1 holds each row's weight on time function m.

- **Static** means M = 1, i.e. `funcs == ()`. In that case `coeffs[:, 0]` is the plan's `complex128[K, B']` table.
- **`H.at(times)`**: evaluate G = stack([1, g₁(times), …, g_{M−1}(times)]), broadcast to `[M, B', T]`, and return `torch.einsum('kmb,mbt->kbt', coeffs, G)`, a `complex128[K, B', T]` tensor. Row k lines up with `H.x[k]` and `H.z[k]`. This costs M tree evaluations and one einsum per call, and from this point on everything is a tensor.
- **`H(t)`** does the same evaluation with T = 1 and returns a static Operator with coeffs `[K, 1, B']`.

**Decision: static and time-dependent terms are stored together, in one coefficient tensor with a function axis.** Every operation on Pauli rows (collect, product, commutator, adjoint, pruning) then has a single vectorised tensor path, whether the operator is static, time-dependent or mixed. Python-level work grows with the number of distinct time functions, which is usually a handful, rather than with the number of terms.

- *Rejected: separate containers for static and time-dependent terms.* Each operation would need static×static, static×dynamic and dynamic×dynamic paths. Separate mixed-type paths are where old bugs 3, 10 and 11 came from.
- *Rejected: one Coeff tree per row (the plan's sketch, "K Coeff trees").* `H.at` would walk K trees on every step, and collect and product would need Python loops to merge the trees of rows with equal masks.
- *Cost:* multiplying two time-dependent operators gives M₁·M₂ columns. That is fine for Hamiltonians with a few control functions. A sparse function table is on the Later list.

How each operation works on this layout (stage 4; one implementation of each):

| Operation | Rows | coeffs | funcs |
|---|---|---|---|
| A + B | concatenate, then `collect` | align columns by `Coeff.key()` (pad with zeros), broadcast B', concatenate, `index_add` | union, deduplicated by key |
| s·A (number, tensor, list) | unchanged | `coeffs * s[None, None, :]` | unchanged |
| c·A (c a Coeff) | unchanged | `[zeros | coeffs]`: the old static column becomes c's column | (c, g₁·c, …, g_{M−1}·c) |
| A·B | K₁K₂ pairs through `pauli.mul`, then `collect` | phase·A[k₁, m₁, :]·B[k₂, m₂, :], giving `[K₁K₂, M₁M₂, B']` | g_{m₁}·h_{m₂} (with 1·h = h), deduplicated |
| comm(A, B), acomm(A, B) | the product restricted (structurally) to anticommuting / commuting row pairs, times 2 | | |
| A.H | unchanged (unit Paulis are Hermitian) | conj | `g.conj()` for each |
| A ** n | binary powering by the product; n = 0 gives I | | |
| A + s, s + A | s·I (D4); a Coeff s gives s·I with a time-dependent coefficient | | |

Nothing is pruned implicitly: `X(0) - X(0)` keeps one row with coefficient 0. Printing hides zero rows, and `allclose` treats a missing row as zero.

Other members:

- `n_terms` (K)
- `is_static`
- `min_qubits`: highest qubit touched plus one, or 0 if the operator only has identity rows. Reading the masks into Python is allowed because they are structural (§9).
- `static_coeffs`: `[K, B']`; raises TypeError if the operator is time-dependent
- `is_hermitian`: static operators only; true when all coefficients are real up to `REAL_RTOL` (detached; the D6 test, §1)
- `is_commuting`: every pair of rows commutes; checked on masks only
- `dense(n_qubits)`, `allclose(other)`, `prune(tol)`

`==` raises TypeError (see §5).

---

## 4. The Coeff tree (D2)

### 4.1 Nodes

All nodes are frozen dataclasses (immutable).

| Node | Fields | Value |
|---|---|---|
| `Const` | `value: complex \| Tensor`. A tensor is 0-d or `[B]`, real or complex, and is kept by reference | value |
| `Time` | none | t |
| `Func` | `name: str`, `fn`, `child` | fn(child) |
| `UserFn` | `fn` | fn(t) |
| `Add` | `a`, `b` | a + b |
| `Mul` | `a`, `b` | a · b |
| `Pow` | `base`, `n: int` (any sign, so `1/(1+t**2)` works) | baseⁿ |
| `Conj` | `child` | conj(child) |
| `Neg` | `child` | −child |

`UserFn` is the plan's `Callable` node. It is renamed so that it does not shadow `typing.Callable`.

### 4.2 What becomes a Coeff

The symbol `t` is a Coeff, and so is any arithmetic with a Coeff operand: `+ − * /` with numbers, tensors, lists, Coeffs or plain callables, `**` with an int, and unary `−`. Numbers and tensors on their own never become Coeffs: `mp.sin(2.0)` is a float and `mp.sin(tensor)` is a tensor. A plain callable becomes a `UserFn` only when it is combined with a Coeff or an Operator.

### 4.3 Evaluation shapes

`c(times)` with `times: float64[T]` returns `complex128[T]` when `batch_size` is None and `[B, T]` otherwise. A 0-d time gives `[]` or `[B]`.

Internally, `c._eval(times)` returns `complex128[1 or B, T]`:

- `Time` gives `times.to(complex128)[None, :]`.
- `Const` gives its value as complex128, reshaped to `[1, 1]` or `[B, 1]` and moved to `times.device`.
- `UserFn` calls `fn(times)` with real float64 times, converts the result with `torch.as_tensor(r).to(complex128)`, and broadcasts it to `[1, T]`.
- Every other node applies torch ops, broadcasting as usual.

Leaves are cast to complex when the tree is evaluated, not when it is built (plan stage 3 gotcha), so `Const` keeps the user's tensor and its autograd graph.

### 4.4 Structural properties

- `batch_size`: the B of the tree's batched `Const` leaves. If two leaves disagree, construction raises ValueError.
- `is_static`: true when the tree has no `Time` or `UserFn` leaf.
- `key()`: a hashable structural key built from the node type, Func name and the children's keys. Tensors are keyed by `id`, Python numbers by value, and `UserFn` by `id(fn)`. Operators use it to merge function columns, so two separately built `sin(t)` share one column.

### 4.5 Simplification

Only simplifications that are cheap and structural are allowed:

- Fold Python-number constants (`2*3 → 6`, `x*1 → x`, `x+0 → x`, `−(−x) → x`).
- Push `conj` through Add, Mul, Neg and Pow, and through Func for sin, cos, exp and tanh. If every leaf is real (Time, a real Python number or a real-dtype tensor), `conj` returns the subtree itself, so `H.H` reuses H's function columns. sqrt is excluded because of its branch cut.
- Never test a tensor's value. Never expand a product of sums.

### 4.6 Exported functions

`mp.sin`, `mp.cos`, `mp.exp`, `mp.sqrt` and `mp.tanh` behave as follows:

| Argument | Result |
|---|---|
| int, float, numpy real scalar | float from `math` (so `mp.sqrt(-1.0)` raises ValueError, as `math.sqrt` does) |
| complex, numpy complex scalar | complex from `cmath` |
| `torch.Tensor` | `torch.<fn>(x)`, with dtype and autograd graph unchanged |
| `Coeff` | `Func(name, torch.<fn>, x)` |
| anything else, including Operator | TypeError |

### 4.7 Dispatch and errors

The tensor, list and numpy cases below were checked on torch 2.10 in stage 1 (see Status).

- `__array_ufunc__ = None`, so numpy scalars and arrays defer to `__rmul__`.
- `tensor * coeff`, `[1., 2.] * coeff` and `np.float64(2) * coeff` all reach `Coeff.__rmul__`.
- `Coeff.__torch_function__` returns NotImplemented for the Tensor arithmetic dunders, which keeps the previous point working. For every other torch function it raises `TypeError("torch.sin does not accept magpy coefficients; use mp.sin")`. Making `torch.sin(t)` actually work is on the Later list.
- In Coeff's binary operators, the other operand is tested in this order:
  1. Coeff
  2. number, tensor, list or ndarray
  3. Operator: return NotImplemented so the Operator's reflected method runs. Import Operator lazily to avoid an import cycle.
  4. any other callable: wrap it in `UserFn`
  5. otherwise return NotImplemented

  The Operator test must come before the callable test, because Operators are callable (`H(t)`).
- `**` with a non-int exponent raises TypeError suggesting `mp.sqrt`. `2**t` raises TypeError.
- `==` raises TypeError (§5). Internal code compares Coeffs with `is` or `key()`, never with `==` or `in`.

### 4.8 Plain callables (D2)

A plain callable receives times as `float64[T]`. It must return a tensor broadcastable to `[T]` (or a number), computed with torch ops so that it is vectorised and differentiable. Closures over tensors that require gradients pass those gradients through. Callables are assumed to be unbatched; batched callables are on the Later list.

---

## 5. User interface

```python
import torch
import magpy as mp
from magpy import X, Y, Z, I, t, sin, cos, exp

# Construction (D2, D3)
H = sin(t)*X(0) + 0.5*Z(0)*Z(1) + t**2*Y(1)
amp = torch.tensor(0.3, requires_grad=True)          # gradients flow (D8)
H2 = amp*exp(-t)*X(0) + torch.tensor([1., 2.])*Z(0)  # H2.batch_size == 2 (D9)
H3 = (lambda s: torch.exp(-s**2))*X(0)               # plain callable; s is float64[T]
P = mp.from_label('XZ')                              # X on qubit 0, Z on qubit 1 (D1)

# Evaluation
H(1.3)                                   # static Operator
H.at(mp.timegrid(0, 1, steps=4))         # complex128[K, B', T] = [3, 1, 5]; rows match H.x, H.z
H.is_static, H.batch_size, H.min_qubits  # False, None, 2

# Algebra
A, B = X(0) + Y(1), Z(0)*X(1)
H.H; mp.comm(A, B); mp.acomm(A, B); A**3; -A; A - B; A/2
X(0) + 1                                 # equals X(0) + I (D4)
A.dense(n_qubits=2)                      # complex128[4, 4], qubit 0 leftmost (D1)
A.allclose(B)                            # bool. A == B raises TypeError
mp.sin(2.0)                              # 0.909..., a float

# Quantum information (§8). N is inferred (D5) or passed as n_qubits=
rho0 = 0.25*(1 + Z(0))*(1 + Z(1))
mp.trace(rho0); mp.expect(rho0, X(0)); mp.purity(rho0); mp.inner(A, B)
mp.fidelity(rho, sigma); mp.trace_distance(rho, sigma); mp.entropy(rho)
mp.ptrace(rho, keep=[0])

# Evolution (D12)
res = mp.evolve(H, rho0, mp.timegrid(0, 10, steps=1000),
                observables={'x0': X(0), 'z0': lambda state, time: state.expect(Z(0))},
                method='magnus4-gl3', store_states=False)
res.times          # float64[1001]
res.final          # DensityState
res.expect['x0']   # float64[1001]; float64[B, 1001] when batched
res.states         # None, or a list of 1001 states when store_states=True

# Schrödinger (stage 10): the same call, dispatched on the state's type
psi0 = mp.ket('01')
res = mp.evolve(H, psi0, mp.timegrid(0, 10, steps=1000), observables={'x0': X(0)})
```

- **Method names.** `'midpoint'`, `'magnus4-gl2'` and `'magnus4-gl3'` (the default), as in plan stage 9. The plan's interface sketch used `'magnus4'`.
- **Factories.** `X(i)`, `Y(i)` and `Z(i)` take an explicit qubit index (0 ≤ i ≤ 61). `I` is a module constant, not a function, as in the plan's sketch.
- **Equality.** `A == B` raises `TypeError("use A.allclose(B)")`, and so does `==` between Coeffs. *Why:* `==` on floating coefficients either compares exactly (so 0.1·X + 0.2·X ≠ 0.3·X) or falls back to identity (so `X(0) == X(0)` is silently False), and both mislead. As a consequence, Operators and Coeffs are unhashable. *Rejected:* identity equality, and exact structural equality.

---

## 6. States and the state protocol (D5, D11)

```python
class State(Protocol):
    n_qubits: int
    batch_size: int | None
    def rotate(self, x: Tensor, z: Tensor, theta: Tensor) -> Self: ...
        # x, z: int64[] (one Pauli string P); theta: complex128[B']. Returns exp(-i θ P) applied to the state.
    def expect(self, O: Operator) -> Tensor: ...   # [] or [B]; dtype per D6
```

Magnus, splitting and the time loop interact with states only through these four members, so they are written once for both state types. States are immutable: `rotate` returns a new state.

### DensityState

Implemented in stage 8, except `expect`, which is stage 5. Fields: `op: Operator` (static, coeffs `[K, 1, B']`), `n_qubits: int` and `prune_tol: float = 1e-14`. It represents ρ = op on N qubits.

**`rotate`** uses the closed form from HANDOFF §6.4. For each row Q of ρ:

- if [P, Q] = 0, Q is unchanged;
- otherwise Q → cos(2θ)·Q + i·sin(2θ)·QP, where QP comes from `pauli.mul`, phase included.

The result is then collected and pruned. The computation is vectorised over ρ's rows, the anticommuting subset is selected with a structural mask, and the coefficients broadcast to θ's batch.

- The identity behind this formula is e^{−iθP} Q e^{+iθP} = Q·e^{2iθP}, which holds for any complex θ. It equals UρU† only for real θ, that is, for Hermitian H. `evolve` documents Hermitian H as a precondition and does not check it, because checking would need a value test on every step.
- For P = I every row commutes, so `rotate` leaves ρ unchanged. The density path therefore drops identity terms of Θ (D11) without a separate branch.
- **Pruning.** After collecting, drop rows with 2^N·max_b |ρ_P| ≤ prune_tol, that is, |tr(ρP)| ≤ tol. This is skipped when the coefficients require gradients (rule 4). *Why scale by 2^N:* |ρ_P| ≤ 2^{−N}, so a fixed threshold on ρ_P itself would mean something different at each N. *Rejected:* pruning in the evolve loop, which would be one more operation whose output shape depends on values; `rotate` already synchronises with the device inside `collect`.

**`expect(O)`** computes 2^N Σ_P ρ_P O_P over the rows present in both (`pauli.overlap`), with the dtype set by D6.

### Ket

Implemented in stage 10. Fields: `data: Tensor  # complex128[B', D]`, `n_qubits` and `batch_size`. Indices are MSB-first (D1).

- **`rotate`**: ψ → cos θ·ψ − i sin θ·Pψ, with Pψ from `pauli.basis_action` (a gather, out of place). Identity rows are kept and contribute the global phase e^{−iθ} (D11).
- **`expect(O)`**: Σ_P o_P ⟨ψ|Pψ⟩, with the dtype set by D6. A Hermitian O gives a real value.
- Also provided:
  - `Operator * Ket`
  - `ket(label)` with the characters 0, 1, +, −, r, l
  - `basis(N, index)`, with the index in the D1 convention
  - `Ket.from_dense`
  - `to_density()`, using ρ_P = ⟨ψ|P|ψ⟩/2^N. This costs O(4^N·2^N).
  - `norm()`
  - Ket branches of `inner` and `fidelity`

### `as_state(obj, n_qubits)`

Turns an Operator into `DensityState(obj, N)` (static operators only). A State is returned unchanged after its N is checked. Anything else raises TypeError. Both `evolve` and `qinfo` use it.

---

## 7. Numerical methods (D12)

### 7.1 Quadrature (stage 7)

`gauss_legendre(n)` returns nodes c and weights b on [0, 1], with Σb = 1:

| n | c | b |
|---|---|---|
| 1 | ½ | 1 |
| 2 | ½ − √3/6, ½ + √3/6 | ½, ½ |
| 3 | ½ − √15/10, ½, ½ + √15/10 | 5/18, 8/18, 5/18 |

The helpers return plain integrals and nothing else (old bug 5):

- `integral(f_nodes, h)` ≈ ∫_{t₀}^{t₀+h} f(τ) dτ = h·Σ_j b_j f_j. Exact for polynomials of degree ≤ 2n−1.
- `first_moment(f_nodes, h)` ≈ ∫_{t₀}^{t₀+h} (τ − t₀ − h/2) f(τ) dτ = h²·Σ_j b_j (c_j − ½) f_j. Exact for f of degree ≤ 2n−2.

Store the offsets c_j − ½ as exact ± pairs, so that the moment of a constant comes out as exactly zero.

### 7.2 Θ (stage 7)

Let F = ∫H dτ and G = ∫(τ − t₀ − h/2)·H dτ over the step. Both are computed by the helpers from `H.at(t₀ + c·h)`, which has shape `[K, B', n]`. Then:

```
midpoint     (n = 1):  Θ = F                       ( = h·H(t₀ + h/2) )
magnus4-gl2  (n = 2):  Θ = F + (i/h)·[F, G]
magnus4-gl3  (n = 3):  Θ = F + (i/h)·[F, G]
```

**Derivation.** It is written out so that every factor of i, the 1/12 and the signs live in one place. U̇ = AU with A = −iH. Blanes et al. 2009, eq. (243), gives Ω = α₁ − (1/12)[α₁, α₂] + O(h⁵), where α₁ = A^(0) = ∫A and α₂ = 12·A^(1) (eqs. 245 and 249, with R^(2) = diag(1, 12)) and A^(1) = (1/h)∫(τ − t_{1/2})A dτ. So α₁ = −iF and α₂ = −12iG/h, which gives

```
Ω = −iF − (1/12)(−i)(−12i/h)[F, G] = −iF + (1/h)[F, G]
Θ = iΩ = F + (i/h)[F, G]
```

Checks done by hand in stage 1:

- With n = 2 this is Θ = (h/2)(H₁ + H₂) + i(√3h²/12)[H₁, H₂], which matches Blanes eqs. (253)–(254) and HANDOFF §6.7.
- For a linear H = H₀ + (τ − t_{1/2})H′, F = hH₀ and G = (h³/12)H′ exactly, so Θ = hH₀ + i(h³/12)[H₀, H′]. This matches the exact second Magnus term, −(i/2)∫∫[H(τ₁), H(τ₂)] (HANDOFF §5.7).
- The n = 3 form follows Blanes's recipe, eqs. (246) and (250), with s = 2 and the 3-point rule. **The paper does not print this combination, so stage 7 must measure its order.** It differs at O(h⁵) from the HANDOFF §5.7 form, which uses pairwise E_ij and was measured at order 4 in the old session. Keep the §5.7 form as the fallback if GL3 does not measure order 4.

**Computing [F, G] vectorised.** F and G have the same rows as H, so

```
[F, G] = Σ_{i<j, P_i and P_j anticommute} (F_i G_j − F_j G_i) · 2 P_i P_j
```

Form the i < j pairs with `torch.triu_indices`, keep the anticommuting pairs with a structural mask, multiply with `pauli.mul`, then `collect`. There is no Python loop over terms. When the coefficients are real, F and G are real and [F, G] is anti-Hermitian, so Θ is Hermitian. Stage 7's tests assert that every coefficient of Θ is real.

### 7.3 Splitting (stage 8)

Write Θ = Σ_k θ_k P_k with rows in canonical order, and e_k(s) = exp(−i·s·θ_k·P_k), which is applied as `state.rotate(x_k, z_k, s*θ_k)`.

- **S2(s)** applies e₀(s/2), …, e_{K−2}(s/2), e_{K−1}(s), e_{K−2}(s/2), …, e₀(s/2). The two middle half-steps are merged into one full step. The sequence is a palindrome, so the order of application and the order of the operator product agree.
- **S4(s)** = S2(ps)·S2(ps)·S2((1−4p)s)·S2(ps)·S2(ps), with p = 1/(4 − 4^{1/3}) = 0.414490771794375…. The middle scale 1 − 4p ≈ −0.658 is negative, which is correct. Source: Hatano & Suzuki 2005, eqs. (43) and (45), checked against `references/` in stage 1.
- Since Θ = O(h), the local splitting error is O(h³) for S2 and O(h⁵) for S4.
- Splitting code never asks which kind of state it has; D11 is handled entirely inside `rotate`.

### 7.4 `evolve` (stage 9)

```python
STEPPERS = {
    'midpoint':    (theta_midpoint,    s2),
    'magnus4-gl2': (theta_magnus4_gl2, s4),
    'magnus4-gl3': (theta_magnus4_gl3, s4),   # default
}
```

A single dict lookup chooses the stepper, so no `if` chain can fall through (old bug 4). Each method's splitting matches its order (D12 lists the pairs), so there is no separate splitting argument.

The loop:

1. Infer N (D5) and set `state = as_state(...)`.
2. Record the observables at `times[0]`.
3. For n in `range(T − 1)`: set `t₀ = times[n]` and `h = times[n+1] − times[n]` (both 0-d tensors, never `.item()`). Θ is `h*H` if `H.is_static`, otherwise `theta(H, t₀, h)`. Then `state = split(state, Θ)`, and record the observables.

For a static H every commutator vanishes, so Θ = h·H and only the scalar h changes from step to step. Observable values are collected in lists and stacked at the end (rule 1).

- **Observables** are either a static Operator (evaluated with `state.expect`, so D6 applies) or a callable `f(state, time)` returning `[]` or `[B]`. A time-dependent Operator observable raises TypeError (see Later).
- **`Result`** holds `times: float64[T]`, `final: State`, `expect: dict[str, Tensor]` with each entry `[T]` or `[B, T]`, and `states: list[State] | None`.
- **`timegrid(start, stop, steps)`** is `torch.linspace(start, stop, steps + 1, dtype=float64)` (old bug 15).

---

## 8. Quantum-information functions (stage 5; D5, D6, D7)

Every function accepts Operators and States. For Operators, N is inferred from all the operator arguments or passed as `n_qubits=`. For States, N is the state's own, and `n_qubits` must be None or equal to it. Results have shape `[]` or `[B]`.

| Function | Formula | Dtype |
|---|---|---|
| `trace(A)` | 2^N × the coefficient of I | float64 if `A.is_hermitian` (D6 test, §1), else complex128 |
| `inner(A, B)` | tr(A†B) = 2^N Σ_P conj(a_P) b_P | complex128 |
| `expect(ρ, O)` | tr(ρO) = 2^N Σ_P ρ_P O_P | D6 |
| `purity(ρ)` | 2^N Σ_P \|ρ_P\|² | float64 |
| `ptrace(ρ, keep)` | keep the rows that act as I on the traced-out qubits and multiply by 2^{number traced out}; kept qubit `keep[j]` becomes qubit j | same type as ρ |
| `fidelity(ρ, σ)` | (tr √(√ρ σ √ρ))², through `eigh` on dense matrices | float64 |
| `trace_distance(ρ, σ)` | ½ Σ \|eigvalsh(ρ − σ)\| | float64 |
| `entropy(ρ)` | −Σ λ ln λ, in nats, using `torch.xlogy` | float64 |

- **Faster fidelity.** Baldwin & Jones 2023, eq. (4) with (7) and (8), give F = (Σ_j √λ_j(ρσ))², using eigenvalues of the non-Hermitian product ρσ. I checked this against the paper's text in stage 1 but have not tested it. Stage 5 may use it only if it passes the stage 5 tests. Their eq. (16) gives the single-qubit closed form used as a test: F = tr(ρσ) + 2√(det ρ · det σ).
- Clamp eigenvalues to zero with `clamp(min=0)` before taking square roots (rule 1).
- Gradients through `eigh` are unstable when eigenvalues are degenerate, which is the case for every pure state (rule 6). Ket inputs use closed forms (|⟨φ|ψ⟩|²). The density path does not test purity by value.

---

## 9. Autograd rules (D8), per module

The rules from REWRITE_PLAN.md:

1. No in-place updates on tensors that may need gradients. Use out-of-place `index_add`, `scatter_add` or `torch.where`.
2. No `.item()`, `float(tensor)` or Python `if` on tensor values in numerical code. Branch on structure.
3. Don't detach. Inputs become tensors through `torch.as_tensor(x).to(complex128)`, never `torch.tensor(tensor)`.
4. Pruning drops gradients, so prune only when `requires_grad` is False.
5. Every stage from 3 on has a `gradcheck` test: complex128, a real output, 1–2 qubits, a few steps.
6. `eigh` gradients are unstable at degenerate eigenvalues. Document this, and use closed forms for pure states.

**Structure versus values.** Structure may be read into Python, may force a device sync, and may be branched on. It includes masks and anything computed from masks alone (N, K, which pairs anticommute, which rows match), shapes, dtypes, `requires_grad`, `is_static`, `batch_size`, and Python numbers inside Coeff trees. Values are every float or complex tensor.

| Module | Constraints |
|---|---|
| `pauli` | Masks never require gradients. `collect` sums coefficients with an out-of-place `index_add` and never drops rows. |
| `coeff` | `Const` keeps the user's tensor by reference. Leaves are cast at evaluation with `.to(complex128)`. Simplification never inspects tensor values. `UserFn` results enter through `torch.as_tensor(r).to(complex128)`. |
| `operators` | All algebra is out of place, with no implicit pruning. `prune` does nothing when `coeffs.requires_grad`. `is_hermitian`, `allclose` and printing read detached values and are never called from numerical code. |
| `qinfo` | The D6 realness test reads detached coefficients, and the result is cast with `.real`, which is differentiable. Use `clamp`, not in-place assignment. The rule-6 caveat is documented. |
| `magnus` | Quadrature uses tensor ops on `[K, B', n]`. Pairs come from `triu_indices` and structural masks. h and t₀ stay 0-d tensors. |
| `splitting` | Each step rebinds `state = state.rotate(...)`. The scales (p, 1−4p) are Python floats. |
| `states` | `rotate` returns a new state. The anticommuting subset is chosen by a structural mask. Pruning happens only when gradients are not required. `Ket` uses `gather`, which is out of place. |
| `solver` | The loop index is a Python int over `len(times)`. Results go into lists and are stacked at the end, with no `.item()`. Θ is cached for a static H. |

Gradcheck targets by stage:

- 3: `a*sin(w*t)`
- 4: a product and a sum
- 5: `expect`, and `fidelity` on mixed states
- 7: Θ
- 8: `rotate` with respect to θ
- 9: ⟨X⟩ at time T with respect to an amplitude
- 10: a Schrödinger evolution

---

## 10. Module layout

| Module | Contents | Stage |
|---|---|---|
| `magpy/_config.py` | `set_default_device`, `get_device` | 2 |
| `magpy/pauli.py` | `popcount`, `mul`, `commutes`, `collect`, `to_index_bits`, `basis_action`, `dense`, `from_label`, `to_label`, `min_qubits`, `overlap` | 2 (`overlap` in 5) |
| `magpy/coeff.py` | `Coeff`, the node classes, `t`, `sin`, `cos`, `exp`, `sqrt`, `tanh` | 3 |
| `magpy/operators.py` | `Operator`, `X`, `Y`, `Z`, `I`, `from_label`, `comm`, `acomm` | 4 |
| `magpy/qinfo.py` | `trace`, `inner`, `expect`, `purity`, `ptrace`, `fidelity`, `trace_distance`, `entropy` | 5 (Ket branches in 10) |
| `tests/reference.py` | dense reference solver, `convergence_order`, the standard Hamiltonians. Test code, not part of the package | 6 |
| `magpy/magnus.py` | `gauss_legendre`, `nodes`, `integral`, `first_moment`, `theta_midpoint`, `theta_magnus4_gl2`, `theta_magnus4_gl3` | 7 |
| `magpy/splitting.py` | `S4_P`, `s2`, `s4` | 8 |
| `magpy/states.py` | `State`, `DensityState`, `Ket`, `ket`, `basis`, `as_state` | 8 (`DensityState.expect` in 5; `Ket` in 10) |
| `magpy/solver.py` | `evolve`, `timegrid`, `Result`, `STEPPERS` | 9 |

Imports have no cycles. `pauli` and `coeff` depend only on torch. `operators` imports `pauli`, `coeff` and `_config`. `states` imports `operators` and `pauli`. `qinfo`, `magnus` and `splitting` import `operators` and `states`. `solver` imports all of them. `coeff` refers to `Operator` only through a lazy import inside its operator methods (§4.7).

`operators.py` avoids clashing with the stdlib `operator` module, and `solver.py` avoids the `evolve` function shadowing its own module in `magpy/__init__.py`.

---

## 11. Worked shape example

**H = a·sin(w·t)·X(0) + [1., 2.]·Z(0)·Z(1)**, followed by one `magnus4-gl3` step on a density state and one expectation value. This was worked by hand, without running code.

Assumptions: `a = torch.tensor(0.3, requires_grad=True)` and `w = torch.tensor(2.0, requires_grad=True)` are 0-d float64 tensors, and the device is CPU. Write f(τ) = a·sin(wτ).

### Step 1: build the coefficient tree

| Expression | Dispatch | Result |
|---|---|---|
| `w*t` | `Tensor.__mul__` returns NotImplemented, then `Coeff.__rmul__` | `Mul(Const(w), Time())`; Const value float64[]; batch_size None |
| `sin(w*t)` | `mp.sin` sees a Coeff | `Func('sin', torch.sin, Mul(...))` |
| `a*sin(w*t)` | `Coeff.__rmul__` | `f = Mul(Const(a), Func(...))`; batch_size None |

### Step 2: the time-dependent term, `f*X(0)`

`Coeff.__mul__` sees an Operator and returns NotImplemented, so `Operator.__rmul__(f)` runs.

- `X(0)` has x = [1], z = [0], coeffs `[1,1,1]` = [[[1]]], funcs = ().
- c·A rule: funcs = (f,) and coeffs `[1, 2, 1]` = [[[0], [1]]]. The static column is 0, and f's column is 1.

### Step 3: the batched term, `[1., 2.]*Z(0)*Z(1)`

- `[1., 2.]*Z(0)`: list has no numeric `__mul__`, so Python calls `Operator.__rmul__([1., 2.])` (checked in stage 1). The list becomes complex128[2], so batch_size = 2 and coeffs `[1, 1, 2]` = [[[1, 2]]], with x = [0], z = [1].
- `… * Z(1)` is an operator product with one pair: `pauli.mul(0, 1, 0, 2)` gives x₃ = 0, z₃ = 3, phase 1 (with no x bits, pos = neg = 0). The coeffs are `[1·1, 1·1, 2]`, giving `[1, 1, 2]` = [[[1, 2]]]. So x = [0], z = [3].

### Step 4: the sum

- funcs = (f,) ∪ () = (f,).
- Step 2's coeffs are broadcast to B' = 2, giving `[1, 2, 2]` = [[[0, 0], [1, 1]]].
- Step 3's coeffs are padded to M = 2, giving `[1, 2, 2]` = [[[1, 2], [0, 0]]].
- Concatenating gives R = 2 rows with x = [1, 0] and z = [0, 3]. `collect` sorts them into (0, 3) and then (1, 0).

The result:

```
H.x = [0, 1]          H.z = [3, 0]          # rows: Z0 Z1, X0
H.coeffs: complex128[K=2, M=2, B'=2]
  row 0 (Z0 Z1): [[1, 2],    <- static column
                  [0, 0]]    <- f column
  row 1 (X0):    [[0, 0],
                  [1, 1]]
H.funcs = (f,)    H.batch_size = 2    H.min_qubits = 2    H.is_static = False
```

### Step 5: `H.at(times)` with `times: float64[T]`

- `f._eval(times)`: `Const(w)` gives `[1,1]` and `Time` gives `[1,T]` (complex128), so `Mul` gives `[1,T]`, `sin` gives `[1,T]`, and the outer `Mul` with `Const(a)` (`[1,1]`) gives `[1,T]`.
- G = stack([ones `[2,T]`, f broadcast to `[2,T]`]) has shape `[M=2, B'=2, T]`.
- `einsum('kmb,mbt->kbt')` gives `[K=2, B'=2, T]`: `at[0, b, :] = (1, 2)[b]` at every time, and `at[1, b, :] = a·sin(w·times)` for both b.
- `H(1.3)` is the same evaluation with T = 1, giving a static Operator with coeffs `[2, 1, 2]`. `H(1.3).dense()` has shape `[2, 4, 4]`.

### Step 6: Θ for one `magnus4-gl3` step from t₀ with step h

t₀ and h are 0-d float64 tensors.

- The nodes are τ = t₀ + c·h, with c = (½ − √15/10, ½, ½ + √15/10), so τ is `float64[3]`. Then C = H.at(τ) has shape `[2, 2, 3]`. Write f_j = a·sin(w·τ_j).
- F = integral(C, h) has shape `[2, 2]`:
  - F_ZZ = h·(1, 2)
  - F_X = h·f̄·(1, 1), with f̄ = (5f₁ + 8f₂ + 5f₃)/18
- G = first_moment(C, h) has shape `[2, 2]`:
  - G_ZZ = h²·(1, 2)·Σ_j b_j(c_j − ½) = 0 exactly, because the offsets are an exact ± pair (§7.1)
  - G_X = h²·(5/18)(√15/10)(f₃ − f₁) = (√15/36)·h²·(f₃ − f₁)
- **Pairs.** With K = 2, `triu_indices` gives one pair, (Z0Z1, X0). For commutation, (z_a & x_b) ⊕ (x_a & z_b) = (3 & 1) ⊕ (0 & 0) = 1, which has odd popcount, so they anticommute and the pair is kept.
- **Product.** `pauli.mul(0, 3, 1, 0)` gives x₃ = 1 and z₃ = 3. The only nonzero phase term is ~x₁&z₁&x₂&~z₂ = 1, so pos = 1, neg = 0 and the phase is i. So Z0Z1·X0 = i·Y0Z1 (on qubit 0, Z·X = iY).
- [F, G] = (F_ZZ G_X − F_X G_ZZ)·2i·Y0Z1 = 2i·h·(1, 2)·(√15/36)h²(f₃ − f₁)·Y0Z1. This is one row, `[1, B'=2]`.
- (i/h)·[F, G] = −(√15/18)·h²·(f₃ − f₁)·(1, 2)·Y0Z1.
- `collect` over R = 3 rows finds no duplicates. **Θ** is a static Operator:

```
Θ.x = [0, 1, 1]       Θ.z = [3, 0, 3]       # rows: Z0 Z1, X0, Y0 Z1
Θ.coeffs: complex128[3, 1, 2]
  Z0 Z1:  h·(1, 2)
  X0:     h·f̄·(1, 1)
  Y0 Z1:  −(√15/18)·h²·(f₃ − f₁)·(1, 2)
```

All the coefficients are real, so Θ is Hermitian.

**Check against the exact result for linear f.** Take f(τ) = f_m + (τ − t_m)f′. Then f₃ − f₁ = (√15/5)·h·f′, so the Y0Z1 coefficient is −(15/90)·h³·b·f′ = −(h³/6)·b·f′. The exact term is i(h³/12)[H₀, H′] = i(h³/12)·b·f′·2i·Y0Z1 = −(h³/6)·b·f′·Y0Z1, which agrees.

### Step 7: S4 on ρ₀ = 0.25·(1 + Z(0))·(1 + Z(1))

- ρ₀ has 4 rows: I, Z0, Z1, Z0Z1, with x = [0,0,0,0], z = [0,1,2,3] and coeffs `[4, 1, 1]`, all 0.25. N = max(1, 2, 2, 1) = 2, from H, ρ₀ and X(0). `as_state` gives `DensityState(op, n_qubits=2)` with batch_size None.
- S4 is five S2 sweeps with scales p, p, 1−4p, p, p. With K_Θ = 3, each S2 sweep is 5 `rotate` calls: (row 0, s/2), (row 1, s/2), (row 2, s), (row 1, s/2), (row 0, s/2). That makes 25 calls per step. Each call is `rotate(x_k: int64[], z_k: int64[], θ = s·Θ.coeffs[k, 0]: complex128[2])`.
- **First rotation** (P = Z0Z1, θ = (p/2)·h·(1, 2)). Every row of ρ is Z-type, so all of them commute with P. The coefficients are unchanged but broadcast to `[4, 1, 2]`, and batch_size becomes 2.
- **Second rotation** (P = X0, θ = (p/2)·h·f̄·(1, 1)). The rows with z bit 0 set, Z0 and Z0Z1, anticommute with P. Their products are Z0·X0 = iY0 at (1, 1) and Z0Z1·X0 = iY0Z1 at (1, 3). The Q rows become cos(2θ)·0.25, and the new rows get i·sin(2θ)·0.25·i = −0.25·sin(2θ). R = 6 rows, all distinct after `collect`: I, Z0, Z1, Z0Z1, Y0, Y0Z1, so `[6, 1, 2]`.
- **Third rotation** (P = Y0Z1 at (1, 3)). Z0 and Z0Z1 anticommute with it; I, Z1, Y0 and Y0Z1 commute. The new rows are Z0·Y0Z1 = −iX0Z1 at (1, 2) and Z0Z1·Y0Z1 = −iX0 at (1, 0) (on qubit 0, Z·Y = −iX). That gives `[8, 1, 2]`.
- Later rotations keep K ≤ 4^N = 16.
- **No pruning.** a and w require gradients, so the coefficients do too (rule 4).

### Step 8: `expect(ρ, X(0))`

O has x = [1], z = [0] and coeffs [[[1]]], which are real, so by D6 the result is float64. `pauli.overlap` matches ρ's row (1, 0) and computes 2^N·ρ_X0·1 = 4·ρ_X0, of shape `[2]`, then takes `.real`. Over the run this gives `res.expect['x0']: float64[B=2, T]`.

### Gradient path

a and w → `Const` leaves → `f._eval` → G → `H.at` → C → F and G → [F, G] → Θ coefficients → θ → cos and sin inside `rotate` → ρ coefficients → `overlap` → `.real`. Nothing on this path detaches, writes in place or prunes.

### Ket variant

`psi0 = ket('00')` has data `[1, 4]`. The first `rotate` with θ of shape `[2]` broadcasts it to `[2, 4]`. Pψ is a gather at j ⊕ x' with phases from `pauli.basis_action`. If H had an identity row, Θ would keep it and `rotate` would apply the global phase e^{−iθ}.

### Variant with a batched frequency

If w = `torch.tensor([1., 2.])`, then `Const(w)` evaluates to `[2, 1]`, f has batch_size 2, `f._eval` gives `[2, T]`, and every other shape above stays the same.

---

## 12. Test reference and convergence harness (stage 6)

`tests/reference.py` is test code. Stages 7–10 measure their methods against it. The measurements behind these rules are in Status, under stage 6.

**Reference solver.**

- **Method:** exponential midpoint, U_step = exp(−ih·H(t + h/2)), Richardson-extrapolated as U_ref = (4U_{h/2} − U_h)/3. The midpoint rule is symmetric, so this is fourth order.
- **Step size:** `h_fine = 1e-3` by default, which gives an accuracy of about 1e-12 on the standard Hamiltonians over [0, 2].
  - *Why:* plain midpoint at very fine steps (the plan's wording) stalls near 1e-11. That is only about 300× below the errors stage 7 measures.
- **Exponentials go through `eigh`,** as V e^{−ihΛ} V†, never through `matrix_exp`. As a result the reference needs a Hermitian H (real coefficients) and raises ValueError otherwise.
- **Step products** are formed by pairwise reduction, with later steps on the left.
- **Time grids** must be float64 and 1-d (old bug 15).
- **Shapes:** results are `[T, D, D]` or `[T, D]`, with a batch axis `[T, B, …]` only when H or the initial state is batched (§1).

**`matrix_exp` rule for all tests.** On torch 2.10, on both CPU and CUDA, unbatched complex128 `torch.linalg.matrix_exp` is inaccurate at small norms, reaching 2e-11 at norm 3e-2. A batch of size one behaves the same. The batched path (batch ≥ 2) is accurate to about 1e-16. Tests must therefore either:

- use `matrix_exp` only on a batch of two or more matrices, for example via the `expm` helper in `tests/test_reference.py`, which stacks its argument twice, or
- exponentiate Hermitian generators with `eigh`.

`test_unbatched_matrix_exp_is_inaccurate` pins this behaviour. If it fails after a torch upgrade, the workaround can be removed.

**Convergence harness.** `convergence_order(run, steps, span, floor=1e-10)` returns the errors, the ratios between successive errors and a least-squares slope of log error against log h. Only errors above `floor` are fitted, and at least three are required.

- *Why 1e-10:* it is about 100× the reference's own error, so the reference cannot bend the fitted slope.
- Report the printed table, which shows h, the error, the ratio and floor markers, rather than just stating an order.

**Tolerances.** `EXACT_TOL = 5e-12` in `tests/test_reference.py`.

- It is for comparisons against the reference or exact solutions where only rounding should remain.
- *Why 5e-12:* for a static H the midpoint rule is exact, and rounding over thousands of steps (amplified 5/3 by the Richardson combination) was measured at up to 1.5e-12.

**Standard problems.**

- `standard_hamiltonians()` returns the plan's seven Hamiltonians, keyed `time_dependent`, `commuting_td`, `static`, `static_commuting`, `coupled`, `batched` and `mixed`. It builds them fresh on each call, so they land on the current default device.
- `random_ket(n, seed)` and `random_rho(n, seed)` give fixed initial states with no special structure.

---

## Status

### Stage 1: design (2026-11-30)

**Done.**

- Wrote this file and the typed stubs in `magpy/`. Every body raises `NotImplementedError`, except the dataclass field declarations and the constants `t`, `I`, `MAX_QUBITS`, `S4_P` and `STEPPERS`.
- Added the import smoke test, `tests/test_import.py`.
- Removed the old package modules from `magpy/` on this branch. They are still in git and in `../magpy-old`.
- `tests/core/test_pauli_string.py` and `scratch/comparison/test_system_torch.py` import the old API and now fail at collection, so a bare `pytest` errors. Both were left in place for the owner to decide; run `pytest tests/test_import.py` for now.

**Departures from REWRITE_PLAN.md.**

- **Coefficient storage.** It uses a function table (`coeffs[K, M, B']` plus `funcs`) instead of "K Coeff trees" (§3). Stage 4's "K₁·K₂ trees" gotcha becomes "M₁·M₂ function columns".
- **Magnus-4 Θ.** It is assembled as Θ = F + (i/h)[F, G] from two plain integrals (§7.2), instead of the pairwise E_ij double integral of HANDOFF §5.3/§5.7. The i < j pair gotcha still applies, to [F, G].
- **Identity terms on the density path** are dropped by `DensityState.rotate` acting as a no-op for P = I, not by a separate removal step.
- **Method name.** The interface uses `'magnus4-gl3'`, not `'magnus4'`.
- **Node name.** The `Callable` node is named `UserFn`.

**Checked in this stage.**

- Dispatch on torch 2.10.0 with numpy, using a throwaway script in the session scratchpad: `tensor * obj`, `tensor + obj`, `[1., 2.] * obj`, `np.float64 * obj` and `ndarray * obj` all reach `obj.__rmul__` / `__radd__` when `__array_ufunc__ = None`. This still holds when `__torch_function__` returns NotImplemented for the Tensor dunders. `torch.sin(obj)` then raises that class's TypeError message.
- `torch.unique(dim=0)` returns rows in lexicographic order.
- Against the PDFs in `references/`:
  - Magnus-4 recipe and GL2 formula: Blanes et al. eqs. (243), (245)–(250), (253)–(254)
  - S4 coefficient: Hatano & Suzuki eqs. (43), (45)
  - Fidelity: Baldwin & Jones eqs. (4), (7), (8), (16)
  - HANDOFF's [recalled] Magnus-6 formulas match Blanes eqs. (251) and (257) (they are on the Later list).
- By hand:
  - Θ for linear H
  - the GL3 Θ to leading order
  - the worked example in §11
  - the HANDOFF §6.4 conjugation identity
  - the §6.1 action of Y

**Not verified.**

- Any numerical behaviour (nothing is implemented).
- The order of the GL3 Θ (stage 7).
- Whether the Baldwin–Jones fidelity formula passes the stage 5 tests.
- Device behaviour on CUDA or MPS.
- Whether fused multiply-add in complex products can leave a tiny imaginary part, so that an operator built by algebra fails the exact D6 realness test.

**Checked against D1–D13.** I found no conflict. Pruning is compatible with rule 4 because pruning is skipped whenever gradients are required. The 62-qubit limit is compatible with the bit operations used, because negative values from `~` are only ever ANDed with non-negative masks.

---

### Stage 0b: tooling (2026-11-30)

- `pyproject.toml`: added `requires-python = ">=3.14"`, `dependencies = ["torch"]`, a `test` extra (pytest), `testpaths = ["tests"]`. `expsolve` was never declared there; nothing imports it.
- Added `.github/workflows/test.yml` (pytest on push and PR, CPU torch). `build.yml` is unchanged.
- The old-API tests `tests/core/test_pauli_string.py` and `scratch/comparison/test_system_torch.py` were deleted at the owner's request, so no `--ignore` is needed.
- Not verified: the workflow has not run on GitHub. `expsolve` is still installed in `.venv` (not uninstalled). `requirements/*.txt` left as is.

---

### Stage 2: Pauli core (2026-12-01)

**Done.** `_config.py` and every function in `pauli.py` except `overlap` (stage 5). Tests in `tests/test_pauli.py` (37 tests; the full suite has 48 and passes on torch 2.10.0, CPU and CUDA).

- `popcount`: a 256-entry byte table over the 8 bytes, as specified.
- Phases in `mul` and `basis_action` are exact: `i**k` is a lookup into the constants (1, i, −1, −i), indexed by k mod 4, so there are no rounding errors from `pow`. `basis_action` uses i^(popcount(x&z) + 2·popcount(j&z')).
- `dense` scatters the phases from `basis_action` into zeros, so `to_index_bits` is still the only bit-order conversion.
- `collect` is exactly the stub's recipe (`unique(dim=0)` + out-of-place `index_add`).

**Departures and additions** (small, all at the edges of the stubs):

- `from_label('')` returns the identity (0, 0), so that `to_label(0, 0, 0) == ''` round-trips.
- `to_label` raises ValueError if the string touches a qubit ≥ n_qubits, instead of truncating it.
- `to_index_bits` also raises on a negative mask, and on n_qubits outside [0, 62].
- `min_qubits` of zero rows is 0.

**How it was tested.** The expected values come from dense matrices built in the test with `torch.kron`, from `int.bit_count`, from a Python dict, and from hand-worked cases. The test builds the masks for labels itself rather than calling `from_label`.

- `mul` and `commutes` agree with dense products for every pair on 1, 2 and 3 qubits (4096 pairs at N = 3). Equality is exact, because every entry is 0, ±1 or ±i.
- `dense` equals `kron` for every string on 1–3 qubits. `basis_action` equals column j of the kron matrix for every string and index on 3 qubits.
- `to_index_bits` is tested on its own: hand cases, string reversal at N up to 62, the involution, and the error paths.
- `popcount` matches `int.bit_count` on 5000 random masks below 2^62, plus edge values.
- `collect` matches a dict reference, including the lexicographic row order, and passes `gradcheck` on complex coefficients.
- CUDA results match CPU (CUDA's `index_add` sums in a different order, so collected coefficients are compared to 1e-13).
- **Mutation check:** I ran the tests against two deliberately broken versions, a conjugated phase and a missing bit reversal. 11 and 12 tests failed respectively.

**Not verified.**

- MPS, which is not available on this machine.
- Performance. `popcount` copies its 256-entry table to the device on every call, which is a small host-to-device copy on CUDA. This is fine for now; caching it per device is a possible later optimisation if profiling shows it matters.
- Behaviour with masks ≥ 2^62. Only `to_index_bits` rejects them. `mul`, `commutes` and `collect` assume that callers respect D10.

---

### Stage 3: coefficient algebra (2026-12-01)

**Done.** All of `coeff.py`: the nodes, `t`, the arithmetic, `conj`, evaluation, `batch_size`, `is_static`, `key`, printing, `__torch_function__`, and `sin`, `cos`, `exp`, `sqrt` and `tanh`. Tests are in `tests/test_coeff.py` (73 tests). The full suite has 121 tests and passes, including the CUDA evaluation test.

- `batch_size`, `is_static` and a private "structurally real" flag are computed once, in `__post_init__`. This is where a batch mismatch or a coefficient tensor with more than one dimension raises ValueError.
- `conj` returns `self` for structurally real trees. Otherwise it pushes through Add, Mul, Neg, Pow, Conj and the four real-preserving Funcs, conjugates Python numbers in place, and wraps sqrt, UserFn and complex tensor Consts in `Conj`.
- Printing follows Python precedence and shows numbers with `:g` (6 significant digits). `a*b**-n` prints as `a/b**n`, and `a + (-x)` prints as `a - x`.

**Departures and clarifications.**

- **`__torch_function__` passthrough.** For `tensor <op> coeff`, torch does not pass the dunder itself. It passes `Tensor.add`, `sub`, `mul`, `div`, `eq` and `ne`, and `Tensor.__pow__` for `**` (checked on torch 2.10). Those are the functions that get NotImplemented. `torch.mul(tensor, t)` therefore raises the "use mp.…" TypeError, which is the intended behaviour.
- **`__rpow__`** is defined only so that it can raise a TypeError with a hint. `2**t` and `tensor**t` both raise.
- **Lists and tuples** are both accepted, matching the Operator stub. They are converted element by element (`torch.stack` of `e.to(complex128)` or `torch.tensor(e, dtype=complex128)`). Two reasons: a list of tensors keeps their autograd graph (rule 3), and `[0.1]` stays exact in float64 instead of going through float32 as `torch.as_tensor([0.1])` would. Stage 4 should reuse `coeff._lift` for the same reasons.
- **`_eval` shape.** It returns `[1 or B, 1 or T]`: subtrees without a time dependence keep a time axis of 1, and `__call__` expands it. The docstring has been updated to say so.
- **Folding**, beyond §4.5:
  - numbers move to the left of Mul (`t*2` becomes `2*t`)
  - `2*(3*t)` becomes `6*t`
  - `(x**a)**b` becomes `x**(a*b)`
  - `x/s` is built as `x * s**-1`, so a Python number folds (`t/2` becomes `0.5*t`) and `t/0` raises ZeroDivisionError at construction
  - `x**0` and `x*0` are **not** folded, because folding would drop the batch shape and change `is_static`
- **Pow** is evaluated with torch's complex `**`. It is accurate to rounding but not exact repeated multiplication.
- **A `[1]` tensor** counts as batched with B = 1.
- **UserFn results** are checked against shape `[]`, `[1]` or `[T]`, which is a structural check. A callable that returns `[B, T]` raises ValueError instead of being silently reshaped.

**How it was tested.** The expected values come from hand-written torch lambdas on random times, from `math`/`cmath`, or from strings worked out by hand.

- Old bugs: 10 (`sin+cos`, `sin+1`), 11 (`conj` on 17 expressions) and 12 (`[1, 2]*sin(t)` has shape (2, T)).
- Both operand orders, for `+ − * /` with 13 kinds of operand: int, float, complex, numpy int and float scalars, 0-d and [B] tensors, a list, a tuple, an ndarray, a function, a callable object and a Coeff.
- `gradcheck` with respect to a and w in `a*sin(w*t)`, and with respect to a batched complex amplitude and frequency through `conj` and division.
- Gradients through a list of tensors and through a closure in a plain callable.
- **Mutation check:** I ran the tests against four deliberately broken versions: `conj` as a no-op, a wrong sign when folding `Neg`, a wrong batch axis in `Const`, and lists converted through float32. They caused 6, 3, 12 and 2 failures respectively.

**Not verified.**

- **Performance.** `key()` walks the tree on every call and is not cached. If stage 4's column merging shows up in profiles, caching it in `__post_init__` is a one-line change.
- **Gradients at singular points**, such as `t**-1` at t = 0 or `sqrt` at 0. These are expected to give inf or nan, as in torch, and are not tested.
- **`__torch_function__` on other torch versions.** The passthrough set depends on which functions torch passes for the dunders. It was checked on 2.10 only.

---

### Stage 4: operator algebra (2026-12-01)

**Done.** All of `operators.py`: structure properties, `at`, `H(t)`, `dense`, `allclose`, `prune`, `.H`, `+ − * / **`, unary −, `==` raising, printing, `_product`, `comm`, `acomm`, `X`, `Y`, `Z` and `from_label`. Tests are in `tests/test_operators.py` (38 tests). The full suite has 159 tests and passes, including the CUDA device test.

- **Invariant:** `coeffs.shape[2]` is always `batch_size or 1`. Scalings and sums expand to it, which costs a view and no copy.
- **One column-layout helper, `_layout`.** It puts any number of coefficient tables on a shared function-column list, merging columns by `Coeff.key()` with an out-of-place `index_add`. Sum, product, Coeff scaling, `.H` and `allclose` all use it.
- **One product, `_product`.** It forms all K₁K₂ pairs with `meshgrid`, keeps the structural subset for `comm` and `acomm`, builds the coefficients `[P, M₁M₂, B']` by broadcasting, and then collects. `**` is binary powering through it.
- **Operand order:** Operator, then non-Const Coeff, then (via `coeff._lift`) number, tensor, list, tuple or ndarray as a complex128 tensor on `get_device()`, then any other callable as a UserFn. Anything else returns NotImplemented, so `Operator * Ket` reaches `Ket.__rmul__` (tested with a stand-in class).
- **Devices:** every binary op moves both operands to `get_device()` with `.to`, so `X(0) + I` works on CUDA even though `I` was created on the CPU (tested).

**Departures and clarifications.**

- **A `Const` Coeff is treated as a scalar,** so a constant never becomes a time-function column.
- **Zero-row operators.** `comm` of commuting operators gives an operator with K = 0. It prints as `0`, and its `dense` is all zeros.
- **`A**0`** returns the unbatched `I` even when A is batched. It broadcasts correctly in later operations.
- **Division by a zero tensor** gives inf, as in torch. Coeff division by the Python number 0 raises instead.
- **Printing a batched coefficient** whose entries are all equal shows it once. This is how `(1, 2)*Z0*Z1 + 0.3*sin(2*t)*X0` prints as in the stub docstring. It reads detached values and runs only when printing.
- **Commuted function products are separate columns.** `g*h` and `h*g` have different keys, so they are kept as two columns. The result is correct; it only costs extra columns.

**How it was tested.** Every expected matrix is built in the test with `torch.kron` from the term list.

- Random 2- and 3-qubit operators, some batched: associativity, distributivity, (AB)† = B†A†, [A, B] and {A, B}.
- `A**k` for k = 0–5, including `(2X)**3 = 8X` (old bug 6).
- `X(0) + 1 == X(0) + I` (old bug 13), and scalar ± operator in both orders.
- Ten operand types in both orders, for `*`, `+`, `−` and `/`.
- `H.at` has shape `[K, B', T]`, and its values match hand-written functions for an H that mixes static and time-dependent terms (old bug 3).
- Products, commutators and powers of time-dependent operators, evaluated at several times.
- `.H` of complex time-dependent operators.
- Batched operators against the same operator built for each batch member on its own.
- `gradcheck` through a product and a sum (via `at`), and through `comm`, `.H` and `dense`.
- **Mutation check:** I ran the tests against four deliberately broken versions: a conjugated product phase, `comm` restricted to the wrong pairs, `.H` without conjugation, and Coeff scaling that keeps the static column. They caused 8, 4, 3 and 8 failures respectively.

**Found: the exact realness test fails after ordinary algebra (an open question from stage 1, now answered).** I built 200 random pairs of real-coefficient 3-qubit operators with 8 terms each:

| Expression | Fails the exact `imag == 0` test | Largest \|imag\| / max \|c\| |
|---|---|---|
| `acomm(a, b)`, `1j*comm(a, b)` | 0 / 200 | 0 |
| `a*a` | 1 / 200 | 6e-18 |
| `a**3` | 90 / 200 | 4e-17 |
| `a*b*a` | 200 / 200 | 2e-16 |

`collect` adds the ±i contributions to each row in an order that need not cancel exactly. As a result, `is_hermitian` reports Hermitian operators such as `a*b*a` as non-Hermitian, and under D6 as written (§1: realness tested exactly), `expect` with such an observable would return complex128. **This needs an owner decision before stage 5.** Two options:

- a relative tolerance, |imag| ≤ 1e-14 · max|c|, on detached coefficients, in both `is_hermitian` and the D6 dtype test
- keep the exact test, and document that observables built by products may come back complex

I have not changed `is_hermitian`, which still uses the exact test from §3.

**Not verified.**

- **Performance and memory.** The product materialises every K₁K₂ pair before collecting it, and `dense` builds `[K, D, D]`.
- MPS.
- Printing of complex batched coefficients beyond the cases in `test_repr`.

---

### Stage 5: quantum-information functions (2026-12-01)

**Owner decision on the stage 4 finding:** use a relative tolerance for realness. `Operator.is_hermitian` now tests |imag| ≤ `REAL_RTOL` · max|c| on detached coefficients, with `REAL_RTOL = 1e-14` in `operators.py`. It is the single D6 test, used by `trace` and `DensityState.expect`. §1, §3 and §8 are updated to match.

**Done.**

- `pauli.overlap`: rows are matched with `torch.unique` and summed with `index_add`. Memory is O(K₁ + K₂), not an O(K₁K₂) match matrix, and repeated rows are summed.
- `DensityState`: `batch_size`, `expect`, and a `__post_init__` check that `op` is a static Operator with `min_qubits ≤ n_qubits ≤ 62`.
- `as_state`, for Operators and States.
- All of `qinfo.py` for Operator and DensityState inputs. Ket inputs raise NotImplementedError until stage 10.

Tests are in `tests/test_qinfo.py` (30 tests). The full suite has 189 tests and passes.

**Choices within the plan.**

- **N inference (D5)** happens in one place, `qinfo._system`:
  - If a DensityState is present, N is the state's own. `n_qubits` must be None or equal to it, and every operator must fit inside it.
  - Otherwise N is max(1, the largest `min_qubits`) or `n_qubits`, which must not be smaller.
  - Two states with different N raise ValueError.
- **Fidelity** uses the eigh form (√ρ from eigh, then the eigenvalues of √ρσ√ρ, clamped). It does not use the Baldwin–Jones formula. The tests use Baldwin–Jones eq. (8), computed with `torch.linalg.eigvals`, as an independent reference: it agrees to 1e-10 on random mixed states on 1–3 qubits.
- **`purity`** uses re² + im², so its gradient is smooth at zero coefficients, where `abs` is not.
- **`ptrace`** also accepts time-dependent Operators, since only masks and coefficient rows change. Kept qubits are renumbered in `keep` order, and the result is collected back into canonical order. An empty `keep` raises ValueError.
- `trace`, `inner` and `purity` read only the static coefficients. Time-dependent operators raise TypeError, with a hint to evaluate them at a time first.

**How it was tested.** The references are dense matrices built in the test from `torch.kron`, with operators made from dense matrices by Pauli decomposition in the test.

- `expect` matches tr(ρO) on 1–3 qubits for Hermitian O (float64) and non-Hermitian O (complex128).
- Old bug 7: `expect(0.3*X(0), X(0))` is 0.6 with N = 1 and 2.4 with N = 3.
- D5 normalisation: `expect(0.5*(1 + X(0)), X(0))` is 1 when N is inferred and 2 with `n_qubits=2`, checked against dense traces.
- The observable `a*b*a`, which fails the exact realness test, now returns float64 with the right value. An imaginary part 1000 × `REAL_RTOL` is still treated as complex.
- Batched ρ and batched O. A batch mismatch raises ValueError.
- `inner` and `purity` match dense traces.
- `ptrace` matches a dense partial trace (einsum) for seven `keep` lists, including reordered ones, and the 2^k factor follows N.
- **Fidelity:**
  - equals 1 for ρ with itself, and is symmetric
  - matches the single-qubit closed form, Baldwin & Jones eq. (16)
  - matches |⟨u|v⟩|² for pure states, to 1e-7 (see "Not verified")
  - matches the classical fidelity (Σ√(pᵢqᵢ))² for commuting states
  - works batched
- **Trace distance** matches ½Σ|pᵢ − qᵢ| for diagonal states and √(1 − |⟨u|v⟩|²) for pure states.
- **Entropy** gives N ln 2 for the maximally mixed state, 0 for a pure state, and −Σp ln p for a diagonal state.
- `gradcheck` passes for `expect`, and for `fidelity` on a mixed state whose eigenvalue gaps the test checks first (rule 6).
- **Mutation check:** I ran the tests against five deliberately broken versions:

  | Broken version | Failures |
  |---|---|
  | root fidelity instead of squared | 6 |
  | N taken from the operators (old bug 17) | 2 |
  | `inner` without conjugation | 1 |
  | exact realness test | 3 |
  | no 2^k factor in `ptrace` | 6 |

**Not verified.**

- **Pure-state fidelity precision.** It is only accurate to about 1e-7, because √ρ has eigenvalues near zero. This is the expected sqrt sensitivity and is why the test tolerance is 1e-7, with the reason written in the test. Kets will use closed forms in stage 10.
- **Gradients** of `fidelity`, `trace_distance` and `entropy` at degenerate or zero eigenvalues are not tested, by design (rule 6).
- **Comparison with QuTiP.** It is not installed in `.venv`. The plan's note that QuTiP returns √F is recorded in the docstring.
- **The tolerance scale.** `REAL_RTOL` is relative to the largest coefficient across all rows and batch members. A batch member whose coefficients are much smaller than the others' could keep a relatively large imaginary part and still pass.

---

### Stage 6: dense reference and convergence harness (2026-12-01)

**Done.** `tests/reference.py` contains:

- `midpoint_product`, `propagator`, `evolve_density`, `evolve_ket`
- `density_error` and `ket_error` (largest Frobenius or 2-norm over the leading axes)
- `convergence_order`, which returns a `Convergence` record with steps, h, errors, ratios, the fitted slope and which points were fitted, and prints as a table
- `standard_hamiltonians()`, with the plan's seven Hamiltonians, built fresh on each call so they land on the current device
- `random_ket` and `random_rho`, fixed-seed initial states

Tests are in `tests/test_reference.py` (18 tests). The full suite has 207 tests and passes.

**Departures from the plan.**

- **Richardson extrapolation.** The plan asks for exponential midpoint at very fine steps. Plain midpoint on `sin(t)*X(0) + Y(0)` over [0, 2] only reaches about 1e-11 at 2^20 steps, about 300× below Magnus-4's error at h = 2⁻⁶. That is not "much more accurate". The reference therefore returns (4U_{h/2} − U_h)/3, which is fourth order because the midpoint rule is symmetric. With `h_fine = 1e-3` it is accurate to about 1e-12.
- **`eigh` instead of `matrix_exp`.** Each step is exponentiated as V e^{−ihΛ} V†. The reference therefore needs a Hermitian H and raises ValueError otherwise.
- **Fit floor of 1e-10.** `convergence_order` fits the slope only to errors above 1e-10, about 100× the reference's own error.
- **Grid enforcement.** The reference requires float64 1-d time grids and raises TypeError otherwise (old bug 15).
- **Batch convention.** Results keep the batch axis only when H or the initial state is batched, as in §1.

**Found: torch 2.10's unbatched `matrix_exp` is inaccurate for small norms.** For complex128 `exp(−iθ(0.6X + 0.8Y))`, compared with the closed form cos θ·I − i sin θ·n·σ:

| θ | unbatched (also batch of one) | batched (batch ≥ 2) |
|---|---|---|
| 7e-3 | 1.4e-14 | 1.1e-16 |
| 1e-2 | 8.1e-14 | 2e-18 |
| 3e-2 | 2.0e-11 | 1.1e-16 |

The result is the same on CPU and CUDA. Elsewhere in the range the error is at rounding level (1e-4 to 3e-3 and 0.1 to 3 were tested). **Stages 7 and 8 compare against `matrix_exp`** (dense Θ via a matrix logarithm, and splitting against `matrix_exp` for a fixed Θ). They must use the batched path, as `expm` in `test_reference.py` does, or `eigh`; otherwise the reference error can reach 2e-11 per call. `test_unbatched_matrix_exp_is_inaccurate` pins this behaviour, so a torch upgrade that fixes it will show up as a failure there.

**How it was tested.**

- **Exact solutions**, built in the test with `kron` and batched `matrix_exp`:
  - static `X + Y`
  - `2Z0 + 3Z0Z1`
  - the commuting time-dependent `sin(t)Z0 + e^{−t}Z1`, with U = exp(−i∫H), on a non-uniform grid
  - each member of the batched H
  - an identity term, 0.7·I + X, which gives exactly the global phase e^{−0.7it} on kets (D11)
- **Ket and density paths agree:** ψψ† matches the evolved ρ.
- **Unitarity** holds to the same tolerance.
- **Product order:** `midpoint_product` matches an independent sequential loop with kron-built, non-commuting H(t).
- **Self-consistency:** halving `h_fine` changes the result by less than `EXACT_TOL` on the time-dependent, coupled and mixed Hamiltonians.
- **The harness measures known orders correctly.** Plain midpoint gives ratios 4.00, 4.00, 4.00, 4.00 and slope 2.000 on `time_dependent`, and slope 2.011 on `mixed`. On synthetic data of order 4 with a floor point, the slope is exactly 4 and the floor point is excluded.
- **Mutation check:** I ran the tests against two deliberately broken versions, a reversed product order and no Richardson step. They caused 1 and 5 failures respectively.

**Tolerances.** `EXACT_TOL = 5e-12`, with the reason written in the test. For a static H the midpoint rule is exact, so what remains is rounding: thousands of steps, amplified by 5/3 by the Richardson combination. The largest value measured was 1.5e-12.

**Not verified.**

- Accuracy for larger ‖H‖·T than the standard Hamiltonians over [0, 2]. The Richardson error scales roughly as h_fine⁴‖H‖⁵T, so stronger fields need a smaller `h_fine`.
- **Whether the `matrix_exp` behaviour is a known torch issue**, and which inputs trigger it beyond the scan above.
- **Speed for long trajectories.** The reference loops in Python over output intervals.

## Later

Deferred by the plan:

- exact steps for commuting H (HANDOFF §6.3) and for pairwise-anticommuting Θ (§6.5)
- 6th-order Magnus (formulas match Blanes eqs. 251 and 257), S6 and higher splitting, and the commutator-free CF4 scheme
- arbitrary batch shapes
- `torch.sin(t)` through `__torch_function__`
- Lindblad dynamics and adaptive step sizes

Ideas raised in stage 1:

- a unitary propagator mode (HANDOFF §6.2)
- a sparse function table, if products of time-dependent operators with many functions turn out to be needed (§3)
- batched plain callables returning `[B, T]` (§4.8)
- time-dependent Operator observables in `evolve`
- `is_hermitian` for time-dependent operators, using structural realness of Coeff trees
- one vectorised `rotate` per group of mutually commuting Θ rows
- merging adjacent half-steps across S2 sweeps inside S4, which gives 21 rotations instead of 25
- moving constant factors out of Coeff trees into `coeffs`
- print options (precision, showing identities)
- `Operator.from_dense` (Pauli decomposition)
- a public `Operator.to(device)`
