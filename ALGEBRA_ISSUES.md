# Operator algebra with function coefficients: issues found

Review of `magpy/coeff.py`, `magpy/operators.py`, `magpy/qinfo.py` and `magpy/magnus.py` on the `rewrite` branch (stages 2–7, uncommitted stage 7 included), 2026-12-01. Every claim below was reproduced on torch 2.10.0+cu128, Python 3.14, an RTX 4070 (CUDA) and the CPU. The full suite (257 tests) passes on both.

**Re-verified 2026-12-01 against the working tree (stages 2–10, 400 passed and 5 xfailed).** Every snippet below was re-run and gives the output shown. There are no false positives. Three issues were added (#14–#16). Issues #3, #6, #8 and #11 were corrected or extended. The 257-test count above dates from the original review.

The snippets assume `import torch, magpy as mp` and `from magpy import X, Y, Z, I, t, sin, cos, exp, comm`.

## Summary

| # | Issue | Severity | Kind |
|---|---|---|---|
| 1 | `allclose` gives false negatives for equal time-dependent operators, including a printed result typed back in | High | Correctness of comparisons |
| 2 | Algebraic zeros such as `comm(H, H)` do not vanish, and function columns multiply (39 columns for `H**4`) | High | Simplification, performance |
| 3 | Invisible zero rows raise the inferred N, which silently rescales `expect`, `trace` and `purity` | High | Silent wrong normalisation |
| 4 | The operator product materialises K₁K₂·M₁M₂·B coefficients: a 7.7 GB CUDA peak for one product on 12 qubits, and out of memory on 14 | Medium | Memory |
| 5 | Tensors in function coefficients are live references, while static coefficients are snapshots | Medium | Surprising semantics |
| 6 | `X(0)/0` silently gives a NaN operator; `sin(t)/0` raises; REVIEW_NOTES says inf | Medium | Inconsistency |
| 7 | float32 tensors are accepted silently, losing precision before the complex128 cast | Medium | Precision footgun |
| 8 | Device gaps: `H.at` follows the operator's device, direct Magnus calls fail on mixed devices (`evolve` is fine), and small problems are slower on CUDA | Low | Devices |
| 9 | Plain callables are never structurally real, so `H.H` doubles the columns | Low | Structure |
| 10 | `sum(ops)` adds a zero identity row | Low | Structure |
| 11 | Cryptic errors for `[] * X(0)` and `[sin(t), cos(t)] * X(0)` | Low | Error messages |
| 12 | Printing glitches: `+ -1j*…`, `exp(0.5*(-t**2))`, `((nan+nanj))` | Low | Display |
| 13 | `prune()` keeps unused function columns | Low | Structure |
| 14 | `Operator.prune()` silently drops NaN rows | Medium | Silent wrong result |
| 15 | `fidelity` of pure states given as operators or density states is accurate only to about 1e-8 | Low | Precision |
| 16 | The realness test behind D6 uses one tolerance for the whole batch, so a large member hides a small member's imaginary part | Low | Silent wrong result (needs a wide dynamic range) |

Issues 1, 2 and 9 share one root cause, `Coeff.key()`; it is described under issue 1. Issues 3 and 10 share another: algebra never drops zero rows. Issue 14 shares its cause with SOLVER_ISSUES #1: a `> tol` comparison is False for NaN.

---

## 1. `allclose` false negatives for time-dependent operators

`Operator.allclose` aligns function columns by `Coeff.key()`, which is purely syntactic:

- products are not put in a canonical order, so `g*h` and `h*g` get different keys
- `g*g` and `g**2` get different keys
- a number can sit inside the Coeff tree (`(2*sin(t))*X(0)`) or in the coefficient table (`2*(sin(t)*X(0))`)
- tensors are keyed by `id`, so two tensors with equal values never match

Python evaluates `2j*sin(t)*Z(0)` left to right, so the natural spelling puts the number inside the tree. The algebra puts it in the table. The result is that **a printed result, typed back in, does not compare equal to itself**:

```python
c = comm(sin(t)*X(0), Y(0))
print(c)                               # 2j*sin(t)*Z0
c.allclose(2j*sin(t)*Z(0))             # False
c.allclose(2j*(sin(t)*Z(0)))           # True

a, b = (2*sin(t))*X(0), 2*(sin(t)*X(0))
print(a, b)                            # 2*sin(t)*X0 2*sin(t)*X0
a.allclose(b)                          # False, though they print identically and evaluate equal

(sin(t)*sin(t)*X(0)).allclose(sin(t)**2*X(0))   # False
```

DESIGN §3 documents that structurally different but equal functions compare unequal (`sin(2t)` against `2 sin t cos t`). These cases are worse: they differ only in bracketing or operand order, which is not visible in the printed form, so a user cannot tell why the comparison fails.

**Workaround** (used in `examples/`): compare at sample times, `all(A(s).allclose(B(s)) for s in times)`. Static `allclose` handles missing rows correctly. `torch.allclose(A.at(ts), B.at(ts))` is not a substitute, because A and B can have different rows.

**Suggested fix.** Canonicalise in the constructors. In `_mul` and `_add`, order the two children by a total order on their keys (for example `repr(key)`), and hoist a leading number out of a Coeff when it multiplies an Operator, so that `(2*g)*P` stores `2` in the table and `g` as the column. Both are structural and cheap, and stay within DESIGN §4.5. DESIGN "Later" already lists "moving constant factors out of Coeff trees into `coeffs`". This finding argues for doing it before examples and docs are written (stage 11).

## 2. Algebraic zeros do not vanish, and function columns multiply

The same root cause means that terms which cancel mathematically land in different columns and never cancel:

```python
H = sin(t)*X(0) + cos(t)*Y(0)
print(H*H)        # (sin(t)*sin(t) + cos(t)*cos(t))*I + (1j*sin(t)*cos(t) + -1j*cos(t)*sin(t))*Z0
print(comm(H, H)) # (2j*sin(t)*cos(t) + -2j*cos(t)*sin(t))*Z0
comm(H, H).allclose(0*I)     # False
```

H·H = I is the first identity a physicist checks for a unit Bloch-vector Hamiltonian. Here the printout shows a spurious Z₀ term, which is zero only after evaluation. `prune()` cannot remove it, because its coefficients are non-zero in the table.

Columns also multiply under powers. H above has M = 3 (1, sin, cos). `H*H` has M = 7, and `H**4` has **M = 39**. A 12-qubit driven chain has M = 14, and one product gives M = 196 before deduplication (issue 4). Each column is a separate tree evaluation in `H.at`, and shared subtrees such as `sin(t)` are evaluated again inside every product column.

The fix is the canonical ordering from issue 1. With it, `g*h` and `h*g` share a column and cancel inside `collect`. Folding `g*g` into `g**2` is a further, optional step.

## 3. Invisible zero rows raise the inferred N

Algebra never prunes (DESIGN §1), and printing hides zero rows, but `min_qubits` counts them. N inferred under D5 can therefore be larger than any qubit the operator visibly acts on, and every 2^N factor changes:

```python
O = X(3) - X(3) + Z(0)
print(O, O.min_qubits)                         # Z0 4
mp.expect(0.5*(1 + Z(0)), Z(0))                # 1.0
mp.expect(0.5*(1 + Z(0)), O)                   # 8.0: N = 4, not 1

Hh = X(0) + Z(0)*Z(5)
print(comm(Hh, Hh))                            # 0, but min_qubits 6
mp.expect(0.5*(1 + Z(0)), Z(0) + comm(Hh, Hh)) # 32.0
```

This is consistent with D5 as written (an operator on 4 qubits has a 4-qubit trace), but nothing visible tells the user why the normalisation changed. The same zero rows make `is_commuting` structurally False: `(X(1) - X(1) + Z(1)).is_commuting` is False although the operator is Z₁. Commutators of conserved quantities, Heisenberg-picture series and `(A + B)*(A - B)` all produce such rows.

The opposite also happens: N comes out **smaller** than intended when the highest qubit carries only I. magpy's own functions produce such operators. `ptrace` on an Operator returns an Operator normalised for `len(keep)` qubits, but D5 re-infers N from its rows:

```python
r = mp.ptrace(0.125*(1 + Z(0)), [0, 1], n_qubits=3)   # 0.25*I + 0.25*Z0, meant for 2 qubits
mp.trace(r), mp.trace(r, n_qubits=2)                  # 0.5, 1.0
```

`evolve(...).final.op` behaves the same way when passed on to `qinfo` without its DensityState. `ptrace` on a DensityState is unaffected, because it keeps `n_qubits`.

**Workaround:** pass `n_qubits=` explicitly, or call `.prune()` when nothing requires gradients.

**ATTENTION: options for the owner** (a D5 question, so not decided here):

- print zero rows, or print the N an operator implies, so the effect is at least visible
- have `qinfo` warn when the inferred N comes only from zero-coefficient rows. That is a value test, so it would run on detached values and only for the warning, the same way printing reads values.

## 4. The product's memory is K₁K₂·M₁M₂·B

`_product` builds `phase * a.coeffs[i][:, :, None, :] * b.coeffs[j][:, None, :, :]` for every pair before `collect`. Measured with a Heisenberg chain with per-site drives `sin((i+1)t)·X_i + cos(t)·Z_i` and a batch of couplings J:

| N | B | K | M | `H*H` on CPU | `H*H` on CUDA | Size of the pair tensor | Measured CUDA peak |
|---|---|---|---|---|---|---|---|
| 8 | 64 | 38 | 10 | 90 ms | 4.7 ms | 0.15 GB | not measured |
| 12 | 256 | 58 | 14 | 1.77 s | 70 ms | 2.7 GB | 7.7 GB |
| 14 | 256 | 68 | 16 | not run | out of memory | 4.8 GB | above 11.6 GB |

The peak is about three times the pair tensor, because the broadcast product creates temporaries. The 12-qubit result has K = 1471 and M = 183. This is known (NOT_CHECKED, "Performance"); the table gives it numbers. Issue 2 makes it worse, because columns that should merge do not. Possible remedies are chunking the pair axis, or collecting the masks first and then using a segment-sum over the pairs.

## 5. Live tensors in function coefficients, snapshots in static ones

`Const` keeps the user's tensor by reference (DESIGN §4.1, needed for autograd), but static scaling copies it through `.to(complex128)`:

```python
amp = torch.tensor(1.0, dtype=torch.float64)
Hs, Hf = amp*X(0), amp*sin(t)*X(0)
with torch.no_grad():
    amp += 1.0
Hs.static_coeffs   # 1: the snapshot
Hf(torch.pi/2)     # 2·X0: live
```

The usual optimisation loop updates parameters in place under `no_grad` (`p -= lr * p.grad`, or any `torch.optim` optimiser). An H built once before such a loop then has stale static terms and current function terms, with no error.

**ATTENTION: document or unify (owner decision).** Recommendation: document "rebuild H from the parameters on every iteration" in the `evolve` docstring and the examples (`examples/05_batches_gpu_gradients.py` does this). Alternatively, make both paths behave the same way.

## 6. Division by zero is inconsistent

```python
X(0)/0                 # ((nan+nanj))*X0, silently
X(0)/torch.tensor(0.)  # ((nan+nanj))*X0
sin(t)/0               # ZeroDivisionError at construction
```

DESIGN Status (stage 4, `DESIGN.md:783`) still says "Division by a zero tensor gives inf, as in torch". For complex128, torch gives nan+nanj, so that sentence is wrong. REVIEW_NOTES:105 now appends the correction but keeps the wrong sentence. A Python-number divisor is structure, not a tensor value, so raising ZeroDivisionError for `Operator / 0` would match Coeff and would not break rule 2.

For a time-dependent operator, the NaN also fills the static column, which was zero: `(sin(t)*X(0))/0` prints `(((nan+nanj)) + ((nan+nanj))*sin(t))*X0`, because 0·NaN = NaN.

## 7. float32 tensors are accepted silently

```python
(torch.tensor([0.1, 0.2]) * X(0)).static_coeffs   # 0.10000000149…, 0.20000000298…
([0.1, 0.2] * X(0)).static_coeffs                 # 0.1, 0.2
```

`torch.tensor([0.1, 0.2])` is float32 by default, so it is rounded to float32 before magpy casts it to complex128. Lists were deliberately made exact (stage 3), but tensors were not, and the error (about 1e-9) is far above the 1e-12 to 1e-14 tolerances the solvers are tested to. The same applies to amplitudes in Coeffs, and to float32 times passed to `Coeff.__call__`. **ATTENTION: warn or raise (owner decision).** Suggested: warn, or raise, when a float32 or complex64 tensor enters an Operator or a Coeff. The check reads a dtype, so it is structural.

## 8. Devices

**Correctness on CUDA is good** (see "Verified" below). The gaps are:

- **`H.at(times)` uses the operator's own device**, not `mp.get_device()`. An H built before `set_default_device('cuda')` evaluates on the CPU, even for CUDA times. This is consistent with DESIGN §1, but it is easy to miss.
- **Direct Magnus calls with mixed devices fail.** `mp.magnus.theta_magnus4_gl3(H_cpu, t0_cuda, h_cuda)` raises "Expected all tensors to be on the same device", because `nodes` uses `get_device()` while `H.at` uses H's device. **`evolve` is not affected:** it moves H and the times to `get_device()` (`solver.py:84`). Re-checked: a CPU-built H evolved after `set_default_device('cuda')` runs and returns CUDA results. Only users who call the `magnus` module directly can hit this, and it is not exported in `__all__`.
- **Callables that close over tensors** on another device fail inside `at`. This is the user's responsibility, but `evolve`'s docstring should say so.
- **Small problems are slower on CUDA.** For a 1-qubit H, one GL3 Θ takes 0.40 ms on the CPU and 1.37 ms on CUDA, and `H*H` takes 0.29 ms and 0.94 ms. The time goes to:
  - the synchronisations in `torch.unique` and `int(...)`, which are structural reads (§9)
  - a host-to-device copy of every Python-number `Const` on every evaluation (`Const._eval` calls `torch.tensor(..., device=...)`)
  - the per-call copies of the `popcount` and `i**k` tables

  At 8 qubits with B = 64, CUDA already wins for `at` over 1000 times (14 ms on the CPU, 1.6 ms on CUDA) and for products, but Θ is still faster on the CPU (1.3 ms against 2.0 ms). At 12 qubits with B = 256, CUDA also wins for Θ (4.0 ms on the CPU, 2.2 ms on CUDA).

## 9. Plain callables are never structurally real

`UserFn` is always treated as complex (DESIGN §4.4), so `.H` wraps every callable column in `Conj`:

```python
f = lambda s: torch.exp(-s)
Hc = f*X(0)
Hc.H.funcs               # (conj(<lambda>(t)),)
Hc.allclose(Hc.H)        # False, although Hc is Hermitian
(Hc + Hc.H).coeffs.shape # M = 3: two columns for one real function
```

The same happens when a frequency is a tensor: `exp(1j*w*t)` with a tensor `w` conjugates to a column keyed by a new id, so `H.allclose(H.H)` is False for a rotating-frame drive with a tensor frequency. It is True with a Python-number frequency. This is only a matter of structure and performance, because values are correct. An opt-in `real=True` flag on callables would fix it (DESIGN "Later" already has "is_hermitian for time-dependent operators").

**ATTENTION: new API (owner decision).** A `real=True` flag is outside D1–D13, so it needs approval, or it stays on the Later list.

## 10. `sum(ops)` adds a zero identity row

`sum` starts from the integer 0, and 0 + A means 0·I + A (D4), with no pruning:

```python
s = sum(X(i) for i in range(3))
print(s, s.n_terms)      # X0 + X1 + X2 4: rows I (coefficient 0), X0, X1, X2
```

This is harmless for values and for N, because I touches no qubit. Once stage 10 exists, it will add a zero rotation per Magnus step on the ket path, and it already surprises anyone reading `n_terms`. `math.prod` does not have this problem, because 1·A is a scaling. A cheap fix within the rules is to make `__radd__` return `self` when the operand is the Python integer `0`, which is a structural test on a Python number, not on a tensor value.

## 11. Cryptic construction errors

| Expression | Error |
|---|---|
| `[] * X(0)` | `RuntimeError: stack expects a non-empty TensorList` |
| `[sin(t), cos(t)] * X(0)` | `TypeError: must be real number, not Func` (batched functions are "Later"; the message should say so) |
| `X(0) * 'a'` | `TypeError: can't multiply sequence by non-int of type 'Operator'` (comes from `str`) |
| `[w_cuda, 2.0] * X(0)` | `RuntimeError: Expected all tensors to be on the same device` (`_lift` builds Python numbers in a list on the CPU, then `torch.stack`s them with the CUDA tensor) |

## 12. Printing

- `H*H` above prints `… + -1j*cos(t)*sin(t)`, because `_negated` only recognises real negative numbers.
- `exp(-t**2/2)` prints as `exp(0.5*(-t**2))`, because `_mul` does not fold a `Neg` into a number.
- `1j*comm(Z(0) + 0.5*cos(2*t)*X(0), Y(0))` prints `-1*cos(2*t)*Z0`. The `-2` from the algebra folds with the `0.5` inside the tree (issue 1) into a number −1, which `_mul` keeps instead of turning it into a negation.
- `X(0)/0` prints `((nan+nanj))*X0`, with doubled parentheses.

## 13. `prune()` keeps unused function columns

`(sin(t)*X(0) - sin(t)*X(0)).prune()` has K = 0 but still has `funcs == (sin(t),)`, so `H.at` still evaluates sin.

## 14. `Operator.prune()` drops NaN rows

`prune` keeps a row when `(coeffs.abs() > tol).any()` (`operators.py:150`). That comparison is False for NaN, so a NaN row is removed:

```python
(X(0)/0 + Z(0)).prune()     # Z0: the NaN X0 row is gone
```

The cause is the same as SOLVER_ISSUES #1, but this is a separate call site, and fixing `DensityState.rotate` alone leaves it. The same fix applies: `keep = ~(coeffs.abs() <= tol).flatten(1).all(1)`.

## 15. Pure-state fidelity through eigh is accurate to about 1e-8

`fidelity` on two operators or density states takes sqrt of the eigenvalues of √ρ σ √ρ. For pure states those eigenvalues are 0 up to rounding (~1e-16), and their square roots (~1e-8) enter the sum. Over 50 random pairs of 2-qubit pure states given as `Ket.to_density()`, the worst error against |⟨φ|ψ⟩|² was **2.3e-8**. The tests and solvers otherwise work to 1e-10–1e-14. Kets use a closed form and are exact. REVIEW_NOTES.md mentions this ("about 1e-7"), but no issue list did. Passing a Ket for at least one argument gives an exact result today.

**Fix (prototyped, not applied):** compute F = (Σ singular values of √ρ√σ)². The pure-state error drops to 2e-15, and the result agrees with the current form to 2e-15 on mixed states. It also turns a backward-pass RuntimeError at rank-deficient ρ into a NaN gradient. Details are in NOT_CHECKED_ACTIONS.md N1 and N2.

## 16. One realness tolerance for the whole batch

`is_hermitian` tests `|imag| <= REAL_RTOL * max|c|`, with the maximum taken over every row **and every batch member** (`operators.py:78`). `expect`, `trace` and `DensityState.expect` then take `.real` for every member. One member with a large scale therefore hides a genuine imaginary part in another:

```python
O = torch.tensor([1e15, 1.0])*Z(0) + torch.tensor([0, 1j])*X(0)
O.is_hermitian                       # True
mp.expect(0.5*(1 + X(0)), O)         # [0., 0.]: member 1 should be 1j
```

This needs a dynamic range of about 1e14 between members, so it is unlikely in practice. A per-member maximum (`c.abs().amax(0)`) would remove it and still give one dtype for the whole result. 

**ATTENTION: changes the D6 realness test (owner decision).** The owner chose this test in stage 5, so get approval before changing it. It is also listed in NOT_CHECKED.md.

---

## Verified: batching and GPU support work

The check script compares each batched result with the same problem built separately for each member, and compares CUDA results with CPU results. **All 76 comparisons pass, on both devices.**

| Area | What was compared | CPU | CUDA |
|---|---|---|---|
| Building | batched amplitude `[B]·sin(w·t)` with a batched frequency `w: [B]`, plus a batched static term | ✓ | ✓ |
| Evaluation | `H.at(times)` per member; `H(1.3).dense()` gives `[B, D, D]` per member | ✓ ≤1e-12 | ✓ ≤1e-12 |
| Algebra | `H*K*H`, `comm`, `acomm`, `(1j*H*K).H`, `H**3` and `2H − H/3 + 1`, with a time-dependent K, per member | ✓ | ✓ |
| Quantum information | `trace`, `expect`, `purity`, `inner`, `fidelity`, `trace_distance`, `entropy` and `ptrace` on a batched ρ against an unbatched σ or observable, per member | ✓ ≤1e-10 | ✓ ≤1e-10 |
| D6 | `expect` returns float64 for a Hermitian O and complex128 otherwise | ✓ | ✓ |
| Magnus | batched GL3 Θ per member | ✓ | ✓ |
| Autograd | `gradcheck` of ⟨Θ²⟩ with respect to the amplitude and frequency in a·sin(w·t) | ✓ | ✓ |
| Devices | every result stays on the device; CUDA equals CPU to 1e-12 for `at`, products, `comm`, powers, Θ and batched fidelity | | ✓ |
| Mixed devices | a CPU-built operator plus a CUDA-built one gives a CUDA result | | ✓ |

This answers NOT_CHECKED's "CUDA for `qinfo` and `DensityState.expect`" item, except that there is still no test in the repo. The check script was run from a session scratchpad and has not been kept. NOT_CHECKED.md still lists the missing test.

**Also measured, and not a problem:** the "Pow accuracy" item in NOT_CHECKED. `t**n` matches repeated multiplication exactly for n = 2, 3, −1 and −2, and to 3e-15 relative for n = 5. Gradients of `(w*t)**2` and `sin(w*t)**2` with respect to w are finite and correct at t = 0, where the base is zero.

**Batching limits that are by design** (DESIGN §1, §4.8): there is one batch axis; a batch of size 1 does not broadcast against size B, and raises; plain callables cannot be batched.

## Not checked

- MPS (not available here).
- Batches with more than one axis, which are out of scope (D9).
- Memory and speed beyond the three sizes in issue 4 and §8.
- Whether the canonical ordering suggested in issue 1 interacts badly with the `Coeff.key()`-based column merge used by `_layout`. It should not, because it only changes which trees are built, but nothing has been implemented.
