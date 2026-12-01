# NOT_CHECKED.md: answers, fixes and actions

Each open item in NOT_CHECKED.md was investigated on 2026-12-01 against the working tree (stages 2–10, 400 passed and 5 xfailed). Setup: torch 2.10.0+cu128, Python 3.14, QuTiP 5.2.3, CPU and an RTX 4070. Every number below was measured with throwaway scripts that have not been kept. Each item says enough to reproduce its measurement. None of the fixes has been applied.

This file is a snapshot of that investigation. **NOT_CHECKED.md is the live list.** It has since been updated: answered items were removed, new findings added, and items that need the owner first are marked ATTENTION. The item codes here (N1, P2, …) are not used in NOT_CHECKED.md.

**Status key:**
- **Answered:** the unknown is resolved, and nothing needs to change except possibly a line of documentation.
- **Fix ready:** a fix was prototyped and measured.
- **Owner:** a decision on D1–D13 or a project rule is needed first.
- **Action:** a concrete next step, which could not be completed here.

## Summary

| # | Item | Status | Outcome |
|---|---|---|---|
| N1 | Pure-state fidelity precision | Fix ready | The error is 2.5e-8, not 1e-7. An `svdvals` form brings it to 2e-15 |
| N2 | Gradients at degenerate or zero eigenvalues | Answered, plus the N1 fix | `fidelity` **raises** in backward at rank-deficient ρ. `entropy` gives NaN at pure states |
| N3 | Gradients at singular coefficient points | Answered | NaN at the singular point (complex `0**-1` is NaN, not inf). `evolve` never samples grid points, so it is unaffected |
| N4 | `Pow` accuracy | Answered | Exact for n = 2, 3, −1, −2. 3e-15 relative error for n = 5 (ALGEBRA_ISSUES review) |
| N5 | Realness tolerance scale | Fix ready | Confirmed (ALGEBRA_ISSUES #16). Use a per-member maximum |
| N6 | Reference solver at large ‖H‖·T | Answered | Order 4 up to ‖H‖T ≈ 200. 1e-12 or better needs h_fine·‖H‖ ≲ 0.025 |
| N7 | Gradients with respect to times | Answered | gradcheck passes (SOLVER_ISSUES review, `tests/test_evolution.py`) |
| N8 | Non-Hermitian H | Owner | Measured (SOLVER_ISSUES #4). The NOT_CHECKED wording "rotate assumes real θ" is wrong |
| N9 | Masks ≥ 2^62 | Answered | Only the raw constructor can create them. `mul` and `commutes` are still correct for them |
| D1 | MPS | Answered, small fix | MPS cannot run magpy: it has no float64 or complex128. Reject it in `set_default_device` |
| D2 | CUDA for `qinfo` | Action | Correct on CUDA (ALGEBRA_ISSUES review), but there is no test in the repo |
| D3 | torch's unbatched `matrix_exp` | Answered; Action | Trigger range found. Real float64 and CUDA are affected too. Not reported upstream |
| D4 | `__torch_function__` on other torch versions | Action | The tests already cover it, so CI needs a torch-version matrix |
| P1 | Operator product memory | Fix ready elsewhere | See ALGEBRA_ISSUES #4 and #1 |
| P2 | `Operator.dense` builds `[K, D, D]` | Fix ready | Scatter into `[D, D]`: same result, 30× faster at N = 8, and it works at N = 10, where the current code tries to allocate 69 GB |
| P3 | `Coeff.key()` walks the tree on every call | Fix ready | 68% of the time in `H**4`. Cache the key |
| P4 | Reference solver on long trajectories | Answered | 0.1 s at ‖H‖T ≈ 200. Defer |
| P5 | `popcount` table copy | Fix ready | Happens on CUDA only; on the CPU `.to` is a no-op. Cache the table per device |
| P6 | Magnus commutator pairs | Owner | Memory is negligible at realistic K. The exactly-zero rows are confirmed |
| P7 | `collect` in every `DensityState.rotate` | Answered | Profiled in SOLVER_ISSUES #5. The fix is commuting groups (Later) |
| P8 | Growth of ρ with gradients on | Answered | Generic driven ρ fills all 4^N rows after one step whether or not gradients are on |
| P9 | Kets at larger N | Fix ready | `Ket.expect` peaks at 6 GB for a 17 MB ket (N = 20) and runs out of memory at N = 22. Chunk over rows |
| P10 | `evolve` on long runs | Answered; Owner | Autograd memory is linear in steps: 154 kB per step (1-qubit ket), 1.18 MB per step (3-qubit density) |
| P11 | Commuted function products | Fix ready elsewhere | See ALGEBRA_ISSUES #1 and #2 |
| C1 | QuTiP | Answered | Installed. The solver and the reference agree with it (`test_matches_qutip`) |
| S1 | Printing of complex batched coefficients | Answered | Eight cases checked and correct, apart from the known NaN parentheses (ALGEBRA_ISSUES #12) |
| T1 | GitHub Actions workflow | Fix ready | **It would fail:** four test modules import numpy, which is not installed |
| T2 | `expsolve` installed in `.venv` | Owner | Nothing imports it. Uninstall with approval |
| T3 | `requirements/*.txt` | Owner | They duplicate `pyproject.toml` and also miss numpy |

**Suggested order:**
1. T1, because CI is broken.
2. N1 with N2, because `fidelity` raises in backward.
3. P3, P2 and P9, which are small, measured wins.
4. D1, a one-line fix.
5. D2, a test.
6. The owner decisions (N8, P6, P10, T2, T3).

---

## Numerics and correctness

### N1. Pure-state fidelity precision: fix ready

**Finding.** The current eigh route sums square roots of eigenvalues that should be 0 but come out around 1e-16, so each adds about 1e-8. Over 50 random pairs of 2-qubit pure states (`Ket.to_density()`), the worst error against |⟨φ|ψ⟩|² was **2.5e-8**. NOT_CHECKED's "about 1e-7" overstates it.

**Fix.** Use F = (Σ singular values of √ρ√σ)². This is the same quantity, because tr|√ρ√σ| = tr√(√ρσ√ρ), but singular values are computed without taking a square root of a near-zero eigenvalue:

```python
sqrt_a, sqrt_b = _sqrtm_psd(ra), _sqrtm_psd(rb)   # the existing eigh + clamp + sqrt, once per argument
return _unbatch(torch.linalg.svdvals(sqrt_a @ sqrt_b).sum(-1) ** 2, a, b)
```

Measured results:

| Case | Current | SVD form |
|---|---|---|
| Pure pairs, worst error | 2.5e-8 | 1.8e-15 |
| Mixed pairs, difference between the two forms | | 2.3e-15 |
| ∂F/∂p at a pure σ (exact value 0) | −5.7e-10 | 4.5e-17 |
| gradcheck on full-rank 2-qubit ρ | | passes |

It costs one extra 2^N eigh. No thresholds are needed. Add a test with two pure density states compared with the Ket closed form at 1e-12.

### N2. Gradients at degenerate or zero eigenvalues: answered

Measured with ρ(p) = ½(I + Z₀) + p·X₀ at p = 0:

| Function | Value | Gradient |
|---|---|---|
| `entropy` (pure) | 0 | **NaN** (d(−λ ln λ)/dλ → ∞ at λ = 0) |
| `entropy` at I/2 (degenerate, full rank) | ln 2 | 0, correct |
| `purity` | 1 | 0, correct |
| `trace_distance(ρ, ρ₀)` with ρ₀ = ρ(0) | 0 | 0 (the subgradient of \|·\| at 0) |
| `fidelity(ρ, mixed σ)` | 0.65 | **RuntimeError** "linalg_eigh_backward: … ill-defined" |
| `fidelity(mixed ρ, pure σ)` | 0.65 | −5.7e-10, should be 0 |
| `fidelity(mixed, mixed)` | 0.949 | −0.2133, matches the SVD form |

The `fidelity` case is worse than "unstable" (rule 6). The infinite derivative of √· at a zero eigenvalue of ρ trips eigh's gauge check, and **the whole backward pass raises**. Any loss that contains `fidelity` with a rank-deficient first argument cannot be trained.

**Fix.** With the N1 change, the same case gives a NaN gradient instead of an exception, so the loss no longer crashes, and the pure-σ case becomes exact. The remaining NaNs (`entropy` at pure states, `fidelity` at a pure first argument) are genuine infinite derivatives. Document them in the docstrings: "gradients are NaN at rank-deficient states; use Kets". Add one test per row of the table, pinning NaN or the value.

### N3. Gradients at singular points of coefficients: answered

| Coefficient at t = 0 | Value | ∂/∂a |
|---|---|---|
| `a*t**-1` | nan+nanj | NaN |
| `sqrt(a*t)` | 0 | NaN |
| `a*sqrt(t)` | 0 | 0 |

Complex `0**-1` is NaN in torch, not inf, so DESIGN Status (stage 3, "inf or nan") should say "NaN". `evolve` never evaluates H at grid points: Gauss–Legendre nodes and the midpoint lie strictly inside each step. `evolve(a*sqrt(t)*X(0) + Y(0), ket('0'), timegrid(0, 1, 8))` gives finite gradients from t = 0 with every method (−0.4498 GL3, −0.4532 midpoint). Direct `H(0)` or `H.at` calls at the singular point give NaN, as in torch. No code change is needed. Close the item, and correct the DESIGN line.

### N4. `Pow` accuracy: answered

Already measured in the ALGEBRA_ISSUES review: `t**n` equals repeated multiplication exactly for n = 2, 3, −1 and −2, and to 3e-15 relative for n = 5. Gradients of `(w*t)**2` and `sin(w*t)**2` are finite at t = 0. Close.

### N5. Realness tolerance scale: fix ready

Confirmed as ALGEBRA_ISSUES #16. `[1e15, 1]·Z₀ + [0, 1j]·X₀` counts as Hermitian, and `expect` drops member 1's imaginary part. Fix in `operators.py:78`: take the maximum per batch member, `c.abs().amax(0)`, and compare elementwise. That still gives one dtype for the whole result (D6). It only affects batches spanning about 14 orders of magnitude.

### N6. Reference solver at large ‖H‖·T: answered

Measured against QuTiP `sesolve` (vern9, atol 1e-14) on λ·(sin t X₀ + Y₀ + ½Z₀Z₁ + 0.3e^{−t}X₁), with a random 2-qubit ket and T = 2:

| λ | ‖H‖T (approx.) | h_fine = 1e-3 | 5e-4 | 2.5e-4 |
|---|---|---|---|---|
| 1 | 5 | 6.2e-14 | 6.5e-14 | 1.8e-13 |
| 10 | 50 | 1.4e-12 | 1.7e-13 | 1.5e-13 |
| 40 | 200 | 8.2e-11 | 5.1e-12 | 3.7e-13 |

- The error falls 16× per halving until it reaches a floor of about 1e-13, so the Richardson step is fourth order as designed.
- Rule of thumb: h_fine·‖H‖ ≲ 0.025 gives ≲ 1e-12.
- Every run took ≤ 0.1 s.

**Action:** add this rule to the docstring of `propagator` in `tests/reference.py`, and close the item. The standard Hamiltonians are at λ ≈ 1, well inside the rule.

### N7. Gradients with respect to times: answered

The SOLVER_ISSUES review added gradchecks with respect to the end time, every grid point, and the initial state, for all three methods on both paths. A physical check (d⟨O⟩/dT against ⟨i[H(T), O]⟩) converges at orders 2 and 4. They are in `tests/test_evolution.py`. Close.

### N8. Non-Hermitian H: owner decision

Measured in SOLVER_ISSUES #4. The ket path gives e^{−iHT}ψ (4e-10 against expm). The density path gives Uρ₀U⁻¹, which differs from Uρ₀U† by 0.6 in this session's case. NOT_CHECKED says "`DensityState.rotate` assumes real θ", which is wrong. `rotate` is an exact similarity transform for any θ. The `evolve` docstring (`solver.py:65`) repeats the error.

The decision is the one SOLVER_ISSUES #4 sets out: either reject non-Hermitian H for density states, or document that the two paths solve different equations. Either way, correct both sentences.

### N9. Masks ≥ 2^62: answered

`X(62)` and `from_label` with 63 characters both raise ValueError, so only the raw `Operator(x, z, coeffs)` constructor can create such masks, and its docstring already says not to use it. Measured:
- `popcount` is correct for negative int64 (bit 63): 64, 1 and 3 set bits, as expected.
- So `mul` and `commutes` are correct for bits 62 and 63.
- What breaks: `min_qubits` reports 63 or 64, and `to_label`, `__repr__` and `to_index_bits` raise.

No fix is needed. Close the item, with a note in DESIGN §2 that D10 is enforced at the public constructors.

## Devices and versions

### D1. MPS: answered, plus a one-line fix

PyTorch's MPS backend supports neither float64 nor complex128, because Metal has no double type. Double-precision tensors cannot be moved to MPS at all, and `PYTORCH_ENABLE_MPS_FALLBACK` does not help ([PyTorch MPS notes](https://docs.pytorch.org/docs/2.15/notes/mps.html), [PyTorch forum](https://discuss.pytorch.org/t/float64-tensors-on-mps/224325)). magpy is complex128 and float64 throughout (rules and D2), so **it cannot run on MPS**, and no test is needed. This was looked up, not run, because there is no Mac here.

**Fix.** In `set_default_device`, raise `ValueError("MPS has no float64/complex128 support; magpy needs double precision. Use 'cpu'.")` when `torch.device(device).type == "mps"`. Today the call is accepted and fails later, deep inside the first factory call. Add one line to the README in stage 11.

### D2. CUDA for `qinfo`: action

The ALGEBRA_ISSUES review checked every `qinfo` function on CUDA against the CPU (≤ 1e-10, including batched ρ), but from a scratchpad script. **Action:** add a `@pytest.mark.skipif(not torch.cuda.is_available())` test to `tests/test_qinfo.py`, in the style of the CUDA tests in the other modules. It should compare `trace`, `expect`, `purity`, `inner`, `fidelity`, `trace_distance`, `entropy` and `ptrace` on CUDA with the CPU for a batched ρ, and check that results stay on the device. Then close the item.

### D3. torch's unbatched `matrix_exp`: answered; upstream report pending

Measured against eigh, for random Hermitian A scaled to a given 1-norm, computing exp(−iA):
- **Trigger range:** the error exceeds 1e-13 only for 1-norms between about **0.014 and 0.045**. It rises to 5e-11 at 0.045 and drops to 1e-16 just above. Below 0.014 and above 0.05 the result is accurate.
- **Every size is affected** when scaled by the 1-norm: n = 2 to 8 give 4e-12 to 3e-13 at a 1-norm of 0.03. The earlier finding that "n = 8 is accurate" came from scaling by the 2-norm.
- **Not complex-specific:** real float64 gives 3.3e-12 at a 1-norm of 0.03. DESIGN Status (stage 6) says "complex128" and should say both.
- **CUDA as well:** 9e-12.
- **The batched path is fine:** a batch of 2 or more is accurate; a batch of one behaves like unbatched.

The sharp drop at a fixed norm looks like a degree-selection threshold in the unbatched kernel. That is an inference from the shape of the curve; I didn't read the torch source.

No PyTorch issue was found by a web search. The search was not exhaustive, so a direct search of `pytorch/pytorch` issues for "matrix_exp" is the first step. magpy's library code does not use `matrix_exp`: only `tests/test_reference.py` does, through its batched helper. **Action for the owner:** search GitHub issues; if none matches, file one with a ten-line reproduction (I can draft it). Posting it is the owner's call. Until it is fixed, the test rule in DESIGN §12 stands. Close the "range of inputs" half of the item.

### D4. `Coeff.__torch_function__` on other torch versions: action

`tests/test_coeff.py` already applies every Tensor dunder to a Coeff in both orders (the OPERANDS tests include 0-d and 1-d tensors), so a change in what torch passes to `__torch_function__` would fail those tests. **Action:** add a torch-version matrix to `.github/workflows/test.yml`: the oldest torch that supports Python 3.14, plus the latest. Fix T1 first. I couldn't run other versions here without installing them.

## Performance and memory

### P1. Operator product memory, and P11. commuted function products

Both are measured in ALGEBRA_ISSUES. #4 has the memory table: 7.7 GB on CUDA for one 12-qubit product. #1 and #2 cover duplicate columns, with M = 39 for `H**4` of a 1-qubit H, and M = 405 for the 2-qubit H in P3. The fixes are there:
1. Canonical ordering in `Coeff._mul` and `_add`, which merges `g*h` with `h*g`.
2. Then chunking the pair axis of `_product`.

Do the first one first, because it shrinks M, which multiplies everything else.

### P2. `Operator.dense` builds `[K, D, D]`: fix ready

Each row contributes exactly one nonzero per column, so the dense matrix can be accumulated directly:

```python
j_out, ph = pauli.basis_action(x, z, torch.arange(D, device=...), n)       # [K, D]
vals = c[:, None, :] * ph[..., None]                                         # [K, D, B']
flat = (j_out * D + torch.arange(D, device=...)).reshape(-1)
d = c.new_zeros(D * D, c.shape[-1]).index_add(0, flat, vals.reshape(-1, c.shape[-1]))
d = d.reshape(D, D, -1).permute(2, 0, 1)                                     # [B', D, D]
```

Measured with K = 4096 random rows, on the CPU:

| N | Current | Scatter | Difference | Current intermediate |
|---|---|---|---|---|
| 6 | 85 ms | 7 ms | 0 | 0.27 GB |
| 8 | 1204 ms | 39 ms | 0 | 4.3 GB |
| 10 | runs out of memory (tries to allocate 69 GB) | | | |

The scatter is out of place and differentiable through `index_add`. Apply it to `Operator.dense` and to `qinfo._dense`, which has the same einsum. The existing `dense` tests cover it. `pauli.dense` itself can stay, for the tests that use it.

### P3. `Coeff.key()`: fix ready

A profile of `H**4` for `sin(t)X₀ + cos(t)Y₀ + sin(2t)Z₁ + e^{−t}X₁` (M = 405) spends **68%** of its time in `key()`, because `_layout` re-walks every tree on every merge. Cache the key in `__post_init__` as `object.__setattr__(self, "_key", ...)` and return it from `key()`. Caching is safe, because nodes are frozen and a `Const` holds its tensor, so the `id()` in the key stays valid while the node lives.

### P4. Reference solver on long trajectories: answered

At ‖H‖T ≈ 200 with h_fine = 2.5e-4, 2 qubits took 0.1 s. This is test code, and no test needs more. Defer until one does, then vectorise over the output intervals.

### P5. `popcount` table copy: fix ready

On the CPU, `_BYTE_COUNTS.to("cpu")` returns the same tensor (checked), so there is no copy. On CUDA, every call makes a host-to-device copy, and so does `_i_pow`. Fix: a small dict cache keyed by device in `pauli.py`, used by `popcount` and `_i_pow`. This helps CUDA only (SOLVER_ISSUES #5).

### P6. Magnus commutator pairs: owner decision

- **Memory is not a concern.** The pairs cost K(K−1)/2·B·16 bytes: 9.5 kB for the 12-qubit chain (K = 35) at B = 1, and 2.4 MB at B = 256. It matters only at K in the thousands.
- **Θ keeps exactly-zero rows.** Confirmed: `sin(t)*Z(1) + X(0) + Y(0)` gives a `0·Z0` row from [X₀, Y₀], which costs 10 extra rotations per S4 step.
- **Owner question.** Should "this row of H is static" count as a pruning-style value test, allowed when `not H.coeffs.requires_grad` (rule 4)? If yes: drop pairs where both rows have all-zero function columns, read detached. Otherwise this stays on Later.

### P7. `collect` in every `DensityState.rotate`: answered

Profiled in SOLVER_ISSUES #5. For one qubit over 50 steps, 1250 `rotate` calls take 92% of the time, including 1300 `torch.unique` calls. The real fix is one vectorised rotation per group of commuting Θ rows (DESIGN Later). That is a design change, not a bug fix. Close as measured.

### P8. Growth of ρ with gradients on: answered

Driven Ising chain, ρ₀ = |0…0⟩⟨0…0|, GL3, 20 steps:

| N | Gradients | Rows after 0, 1, 5 and 20 steps | 4^N |
|---|---|---|---|
| 3 | off | 8, 64, 64, 64 | 64 |
| 3 | on | 8, 64, 64, 64 | 64 |
| 4 | off | 16, 256, 256, 256 | 256 |
| 4 | on | 16, 256, 256, 256 | 256 |

For a generic driven H, ρ fills all 4^N rows after the first step, so pruning saves nothing, and switching gradients on changes neither the row count nor the time. Skipping the pruning (rule 4) costs something only for sparse dynamics, such as commuting or nearly commuting H. Close. Memory with gradients is P10.

### P9. Kets at larger N: fix ready

Peak CUDA memory for H = Σ ZᵢZᵢ₊₁ + Σ Xᵢ:

| N | K | Size of the ket | `Ket.expect` peak | `Ket.rotate` peak |
|---|---|---|---|---|
| 16 | 32 | 1 MB | 0.30 GB | 10 MB |
| 20 | 40 | 17 MB | **6.05 GB** | 159 MB |
| 22 | 44 | 67 MB | runs out of memory (12 GB card) | 638 MB |

- **`expect` and `Operator * Ket`** materialise P_k ψ for every row (`[B', K, D]`, plus int64 `[K, D]` indices), about 360× the size of the ket. **Fix:** process the rows in chunks so that a chunk is about the size of the ket, then accumulate the sums. For `expect`, ⟨ψ|P_k|ψ⟩ needs only one row at a time.
- **`rotate`** uses about 10× the size of the ket: the byte-table `popcount` builds `[D, 8]` int64 for the phase. This is acceptable for now; a parity computation without the table would cut it.
- **`to_density`** is O(4^N·2^N) and already documented.

### P10. `evolve` on long runs: answered; owner decision on a remedy

Cost per step is measured in SOLVER_ISSUES #5. Autograd memory, measured as the CUDA forward peak with one parameter requiring gradients and GL3:

| Problem | 50 steps | 100 steps | 200 steps | Per step |
|---|---|---|---|---|
| 1-qubit ket | 16 MB | 15 MB | 31 MB | 154 kB |
| 3-qubit density state | 59 MB | 118 MB | 235 MB | 1.18 MB |

Memory is linear in the number of steps, and about 10⁴ times the state's size per step, because every rotation saves its intermediates. 10⁵ steps on 3 qubits would need about 118 GB.

**Options for the owner:**
1. `torch.utils.checkpoint` over blocks of steps, which trades about 2× compute for √(steps) memory.
2. An adjoint method, which is a design change.
3. Document the per-step figure, and leave the remedy on Later.

Option 1 would be a new `evolve` argument, which is why this needs a decision.

## Comparisons, display and tooling

### C1. QuTiP: answered

QuTiP 5.2.3 is installed. `test_matches_qutip` (ket and density) passes, and the reference agrees with QuTiP to 7e-14 and 9e-14. QuTiP's `fidelity` returns √F; this matters only if a future test compares fidelities. Close.

### S1. Printing of complex batched coefficients: answered

Checked: `(1j, -1j)*X0`, `((1+1j), 2)*sin(t)*X0`, `-X0` for [−1, −1], `-1j*X0` for [−1j, −1j], `Z0 + (0, 1j)*sin(t)*X0`, `-Z0 + (-2, 3)*X0` and `(1e-20, 1)*X0`. All are correct. The one glitch is `((nan+nanj), 1)*X0`, which is ALGEBRA_ISSUES #12. Close. Pin two or three of these in `test_repr` if wanted.

### T1. GitHub Actions workflow: fix ready

**It would fail at test collection.** `tests/test_coeff.py`, `test_operators.py`, `test_magnus.py` and `test_evolution.py` import numpy at module level. torch does not depend on numpy (checked in `pip show torch`), and `pip install -e .[test]` installs only pytest. QuTiP is optional (`importorskip`), CUDA tests skip, and the `tests/reference.py` import works under pytest's rootdir handling. So numpy is the only missing piece I found, but this is inferred, not run.

**Fix:** set `test = ["pytest", "numpy"]` in `pyproject.toml`. Optionally add `qutip` to also run the QuTiP cross-check in CI. Then push a branch and let the owner confirm a green run. `build.yml` (manual trigger) looks correct, but it has not been run either.

### T2. `expsolve` still installed: owner decision

Nothing in the repo imports it. The only mention is the docstring of `magpy/solver.py`, and nothing in `.venv` depends on it. Removing it with `.venv/bin/python -m pip uninstall expsolve` is safe as far as I can tell; it needs the owner's approval.

### T3. `requirements/*.txt`: owner decision

`dev.txt` lists torch and build. `test.txt` adds pytest. Both duplicate `pyproject.toml`, neither workflow uses them, and both miss numpy. Either delete them, which needs approval, or make `test.txt` say `-e .[test]` so that there is one source of truth. Deleting them is better.

## Not covered

- MPS was not run (there is no Mac). D1 rests on PyTorch's documentation.
- Other torch versions (D4), and an actual GitHub Actions run (T1).
- The prototyped fixes (N1, P2) were tested only in scratch scripts, not in the repository's code paths or test suite.
- The `matrix_exp` threshold explanation (D3) is inferred from the shape of the error curve, not from the torch source.
