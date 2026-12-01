# Solver and simulation: issues found

Review of the solver side on the `rewrite` branch (stages 7–10, uncommitted), 2026-12-01: `magpy/magnus.py`, `magpy/splitting.py`, `magpy/states.py` (`DensityState.rotate`, `Ket`) and `magpy/solver.py`, with their tests. Everything below was reproduced on torch 2.10.0+cu128, Python 3.14, QuTiP 5.2.3, on the CPU and an RTX 4070.

**Re-verified 2026-12-01 against the working tree.** Every snippet in issues 1–4 and 7 was re-run and gives the output shown. Issues 5 and 8 were re-measured: the figures agree within timing noise, and GL3 was again slightly worse than GL2. The suite is 400 passed and 5 xfailed, as stated. One part of issue 9 was stale and has been removed. Issue 5 is corrected and extended. New algebra-side findings went into ALGEBRA_ISSUES #14–#16.

**Overall: the numerical methods are correct.** Every method reaches its claimed order against references that share no code with magpy, on both the density and ket paths (see "Verified"). The issues are at the edges: NaN handling, zero-length steps, normalisation, unsupported input that is not rejected, and speed.

The snippets assume `import torch, magpy as mp` and `from magpy import X, Y, Z, I, t, sin, ket`.

## Summary

| # | Issue | Severity | Kind |
|---|---|---|---|
| 1 | The density path silently prunes NaN rows, so a corrupted run returns a plausible trace-1 state | High | Silent wrong result |
| 2 | A zero-length step (a repeated time in the grid) gives NaN in both Magnus-4 methods | High | Wrong result (NaN, or silent through #1) |
| 3 | An initial density operator on fewer qubits than H is silently renormalised (D5) | Medium | Silent wrong normalisation; owner decision |
| 4 | Non-Hermitian H is accepted, and the ket and density paths then solve different equations | Medium | Unsupported input not rejected |
| 5 | Cost per step: 12 ms for one qubit, and CUDA is slower than the CPU at every size measured | Medium | Performance |
| 6 | No step-size diagnostics: h‖H‖ beyond the Magnus radius gives silently wrong results | Low | Usability |
| 7 | Small gaps in `evolve`: empty grids, callables returning floats, the docstring on time order | Low | Error messages, docs |
| 8 | The default method (GL3) is never more accurate than GL2 on non-commuting H | Note | Design; owner decision |
| 9 | Stale text in the algebra examples and in the `evolve` docstring | Low | Docs |

Issues 1 and 2 are pinned by strict xfail tests in `tests/test_evolution.py`, so fixing them makes those tests fail until the marks are removed.

---

## 1. The density path silently prunes NaN rows

`DensityState.rotate` keeps a row when `2**N * |c|.amax(1) > prune_tol`. For NaN this comparison is False, so **every NaN row is dropped**. A NaN anywhere in Θ therefore removes the rows it touches instead of propagating:

```python
bad = (lambda s: torch.where(s > 0.5, torch.nan, 1.0))*X(0) + Y(0)
mp.evolve(bad, 0.5*(1 + Z(0)), mp.timegrid(0, 1, 4), {"z": Z(0)}).final.op   # 0.5*I
#   expect["z"] = [1.0000, 0.7602, 0.1559, 0.0000, 0.0000]: no NaN anywhere
mp.evolve(bad, ket("0"), mp.timegrid(0, 1, 4), {"z": Z(0)}).expect["z"]       # [..., nan, nan]
```

The identity row commutes with every rotation and is never touched, so the trace stays exactly 1 and the result looks like a valid, maximally mixed state. NaN can come from a user callable, a coefficient singular at a quadrature node, or issue 2.

The ket path propagates NaN correctly (`test_nan_in_H_reaches_a_ket`).

**Suggested fix (one line, `states.py`):** `keep = ~(2**self.n_qubits * rc.abs().amax(1) <= self.prune_tol)`, which keeps NaN rows. Pinned by `test_nan_in_H_reaches_a_density_state` (strict xfail). I tried this fix, together with issue 2's, on a copy of the repository: the five pinned tests pass and the other 400 still pass. It is not applied here.

## 2. A zero-length step gives NaN in Magnus-4

`_theta_magnus4` computes Θ = F + (1j/h)·[F, G]. With h = 0, F and G are 0 and (1j/0)·0 is NaN. Concatenating two grids repeats their shared end point, which is an easy way to get h = 0:

```python
H = sin(t)*X(0) + Y(0)
grid = torch.cat([mp.timegrid(0, 1, 4), mp.timegrid(1, 2, 4)])         # 1.0 appears twice
mp.magnus.theta_magnus4_gl3(H, torch.tensor(1.), torch.tensor(0.))     # ((nan+nanj))*Z0
mp.evolve(H, ket("0"), grid, {"z": Z(0)}).expect["z"][-1]              # nan
mp.evolve(H, 0.5*(1 + Z(0)), grid, {"z": Z(0)}).expect["z"][-1]        # 0.5162; correct: 0.2738
```

On the density path the NaN is then pruned (issue 1), and the run continues from a damaged state with no sign of a problem. Midpoint (Θ = F) and static H are unaffected.

**Suggested fix:** remove the division. Since F = h·F̄, with F̄ = Σ_j b_j H_j the node average, (i/h)[F, G] = i[F̄, G]. Compute F̄ with the existing helper as `integral(c, 1.0)` and F as `h * F̄`. The factor of i stays in `_theta_magnus4`. A zero step then gives Θ = 0, which is the identity. Rejecting non-increasing grids in `evolve` would also work, but it needs a value check of the grid on entry. Pinned by `test_repeated_time_is_a_zero_length_step` (strict xfail for the two Magnus-4 methods, both paths; midpoint passes). I tried this fix on a copy of the repository (`fbar, g = integral(c, 1.0), first_moment(c, h)`, then `torch.cat([h * fbar, 1j * cc])` with `cc` from `_comm_same_rows(H.x, H.z, fbar, g)`): with issue 1's fix, every test passes. It is not applied here.

## 3. An initial density operator on fewer qubits than H is renormalised

N is inferred from H, the state and the observables together (D5), and the normalisation of a density operator depends on N. A state written for qubit 0 alone therefore changes meaning when H touches qubit 1:

```python
rho0 = 0.5*(1 + Z(0))                          # |0><0|, trace 1 on one qubit
res = mp.evolve(X(0) + 0.5*Z(0)*Z(1), rho0, mp.timegrid(0, 1, 4), {"z0": Z(0)})
res.final.n_qubits, res.expect["z0"][0]        # 2, 2.0: tr(rho) = 2
mp.evolve(X(0) + 0.5*Z(0)*Z(1), ket("0"), mp.timegrid(0, 1, 4))   # ValueError (the ket fixes N)
```

The ket path raises for the same mistake. The density path returns every expectation value scaled by 2^(N − N_state), silently. This is consistent with D5 as written, and it has the same root as ALGEBRA_ISSUES.md #3, but here the user did nothing unusual.

**ATTENTION: options for the owner** (a D5 question, so not decided here):

- In `evolve` and `as_state`, raise when the initial state is an Operator, N was inferred rather than passed, and N > max(1, `state.min_qubits`). This is a structural check, and the message can suggest `DensityState(rho, n)` or `n_qubits=`.
- Or document the behaviour in `evolve`'s docstring and in the examples.

## 4. Non-Hermitian H: the two paths solve different equations

`evolve` documents Hermitian H as a precondition and does not check it (DESIGN §6). With a non-Hermitian H, both paths run without error, but they compute different things. Measured with a static H = X + 0.4Y − 0.3iZ, T = 1.5 and 64 steps, against `scipy.linalg.expm`:

| Path | Matches | Error | Against UρU† |
|---|---|---|---|
| ket | e^{−iHT}ψ₀ | 4.1e-10 | — |
| density | Uρ₀U⁻¹, the solution of dρ/dt = −i[H, ρ] | 5.9e-10 | 0.32 |

`DensityState.rotate` is exact for complex θ: it computes e^{−iθP}ρe^{iθP}, which is a similarity transform. The density path therefore solves the LvN equation exactly as DESIGN §1 writes it. For a non-Hermitian H, though, that equation does not describe |ψ⟩⟨ψ|, whose evolution is dρ/dt = −i(Hρ − ρH†). So `evolve(H, ψ).final.to_density()` and `evolve(H, |ψ⟩⟨ψ|).final` differ by 0.32 here. The stage 10 consistency test, which assumes they agree, only covers Hermitian H.

The ket path gives the right answer for this non-Hermitian H, which is useful for effective Hamiltonians with decay. Only a static non-Hermitian H was measured.

**ATTENTION: options for the owner:**

- Reject non-Hermitian H in `evolve` for density states. For static H this is `H.is_hermitian`, read detached, like printing. For time-dependent H it needs structural realness of Coeff trees, which is on DESIGN's Later list.
- Or document the two behaviours precisely, and allow non-Hermitian H on kets only.

The `evolve` docstring's reason, "DensityState.rotate assumes real theta", should change either way, because rotate does not assume it.

## 5. Cost per step, and CUDA

Each step applies S2 or S4 to Θ. That is 5(2K − 1) Pauli rotations for a K-row Θ with S4, and every rotation is about ten small torch ops. `DensityState.rotate` also runs a `collect`, which is a `torch.unique`. The cost is a fixed overhead per rotation of about 0.34 ms (density) or 0.18 ms (ket) on the CPU, rather than arithmetic.

Measured on the CPU after a warm-up run, with a driven Ising chain of 0.7 sin(1.3t + i)·Xᵢ + 0.4·Zᵢ + 0.5·ZᵢZᵢ₊₁, using GL3:

| N | Θ rows | rotations per step | density, ms/step | ket, ms/step |
|---|---|---|---|---|
| 1 | 4 | 35 | 11.9 | 6.3 |
| 2 | 10 | 95 | 34.0 | 16.3 |
| 3 | 16 | 155 | 72.5 | 26.3 |
| 4 | 22 | 215 | 195 | 37.1 |
| 5 | 28 | 275 | 736 | 47.7 |
| 8 | 46 | 455 | — | 81.4 |
| 12 | 70 | 695 | — | 173 |

A 1000-step run on one qubit therefore takes about 10 s on the density path.

The H in this table was built with `sum(...)`, so each Θ has one extra zero identity row (the N = 1 row: X, Y, Z plus I). Without it, re-measured on `0.7 sin(1.3t + 1)·X₀ + 0.4·Z₀` with 3 Θ rows, one qubit costs 8.9 ms per step (density) and 4.8 ms (ket), which is about 25/35 of the figures in the table.

- **Batching is nearly free.** A batch of 256 costs the same per step as one problem, and a batch of 4096 costs about twice as much.
- **CUDA is slower than the CPU at every size measured.** For example: 44 ms against 12 ms per step for a one-qubit density state, 404 ms against 174 ms for a 12-qubit ket, and 0.75 s against 0.36 s for 81 batched one-qubit kets over 64 steps. The kernels are tiny, and each `rotate` synchronises with the device.
- **The zero identity row** that `sum(...)` or `0 + ...` leaves in H (ALGEBRA_ISSUES.md #10) becomes a Θ row with coefficient 0. On one qubit that is 35 rotations per step instead of 25, all for nothing.
- **Θ also keeps commutator rows that are exactly zero.** A pair of static rows of H has G = 0, so its commutator row has coefficient exactly 0, and `_theta_magnus4` keeps it on purpose (dropping it would be a value test). For example, `sin(t)*Z(1) + X(0) + Y(0)` gives a 4-row Θ with a `0·Z0` row from [X₀, Y₀], which adds 10 rotations per S4 step that do nothing. This does not affect the Ising chain in the table, because its static rows (Z, ZZ) commute.
- **Profile** (one qubit, 50 steps, density): 1250 `rotate` calls account for 92% of the time. Inside them there are 9100 `popcount` calls, 1300 `pauli.mul` calls and 1300 `torch.unique` calls. **Correction:** on the CPU, `popcount` does not copy its table: `_BYTE_COUNTS.to("cpu")` returns the same tensor (re-checked). The per-call copy NOT_CHECKED describes happens only on CUDA, where it is a host-to-device transfer. The CPU cost is the number of small torch ops, not copying.

**Suggestions, in order of payoff.** None of these is implemented. Several are already on DESIGN's Later list.

1. Apply one vectorised rotation per group of mutually commuting Θ rows (Later). For the chain above, every Z, ZZ and identity row commutes.
2. Merge adjacent half-steps across the S2 sweeps inside S4 (Later): 21 rotations instead of 25 for K = 3.
3. Cache the `popcount` and `i**k` tables per device. This helps only on CUDA.
4. Drop structurally zero rows (from `sum`) before building Θ.

## 6. No step-size diagnostics

The steps are fixed, as D12 specifies (adaptive steps are on Later), so nothing detects a step that is too large for the Magnus expansion. That needs roughly h‖H‖ < π. For example, a Landau–Zener sweep H = (vt/2)Z + (Δ/2)X over [−40, 40] with 800 steps:

| v | h·‖H‖ at the ends | P(stay in \|0⟩) | exp(−πΔ²/2v) | change when the steps are doubled |
|---|---|---|---|---|
| 1 | 2 | 0.6651 | 0.6752 | 1.4e-3 |
| 4 | 8 | 0.4994 | 0.9065 | 0.31 |

The v = 4 result is meaningless, and nothing in the output says so. This is normal for a fixed-step integrator, but `evolve`'s docstring does not mention the constraint.

**Suggestion:** state the rule of thumb (h·Σ_k|c_k(t)| ≲ 1) in `evolve`'s docstring. Optionally, `evolve` could warn once from the detached coefficients on the grid, the same way printing reads values.

**ATTENTION: warning or docstring only (owner decision).** The docstring rule needs no decision. A warning would be new behaviour that reads values, so it does.

## 7. Small gaps in `evolve`

- **An empty grid** raises `IndexError: index 0 is out of bounds` from `times[0]`. It should raise a ValueError that names the grid.
- **A callable observable that returns a Python number** (for example `lambda s, time: float(mp.purity(s))`) fails in `_stack` with `AttributeError: 'float' object has no attribute 'shape'`. The docstring asks for a tensor. `torch.as_tensor(...)` in `record` would accept both.
- **The docstring says the times must be increasing**, but a decreasing grid works. It is exact time reversal: stepping forward and then back over the same grid returns the initial state to 7e-16, for every method and both paths (`test_time_reversal`). The docstring should say that any grid with nonzero steps works, which ties in with issue 2.

## 8. Note: GL3 as the default

At equal h, GL3's error on non-commuting H was never smaller than GL2's in any measurement:

| Measurement | GL2 | GL3 |
|---|---|---|
| stage 7: `time_dependent`, `coupled`, `mixed` | — | 4–6% larger |
| closed form, 2 qubits, ket, h = 1/32 | 1.93e-6 | 2.51e-6 (+30%) |
| closed form, 2 qubits, density, h = 1/32 | 1.66e-6 | 2.09e-6 (+26%) |
| `examples/06`, one qubit, 64 steps | 4.18e-7 | 4.98e-7 (+19%) |

GL3's advantage is order 6 on commuting H, where only quadrature error remains. Its extra H evaluation per step costs nothing compared with the splitting. This is not a bug, since D12 and DESIGN §7.4 chose GL3. It is noted only because users comparing methods will see it.

**ATTENTION: for information only.** No action is needed unless the owner wants to revisit D12's choice of default.

## 9. Stale documentation

- **`evolve`'s docstring** (`solver.py:65`) says "DensityState.rotate assumes real theta". It does not (issue 4).
- **`examples/01_single_qubit.py`** says "Kets are stage 10 of the rewrite; until then…". **`examples/04_time_dependent.py`** says "`mp.evolve` is stage 9 and does not exist yet". The same text is in their notebooks.

---

## Verified: the numerical methods are correct

**Magnus Θ.** I re-derived Θ = F + (i/h)[F, G] from Blanes et al. eq. (243) and checked the GL3 case against Blanes's sixth-order basis: F = hA₂ + (10h/36)(A₁ − 2A₂ + A₃) = h(5A₁ + 8A₂ + 5A₃)/18, and 12·G/h = (√15/3)h(A₃ − A₁), so α₁ and α₂ match. `S4_P` = 1/(4 − 4^{1/3}), and S(−s)S(s) = I holds (stage 8).

**Orders against references that share no code with magpy.** These are new tests in `tests/test_evolution.py`. Each entry gives the ratios per halving of h:

| Reference | Path | midpoint | magnus4-gl2 | magnus4-gl3 |
|---|---|---|---|---|
| Closed form: circularly driven qubit plus Z₀Z₁ + X₁, solved in the rotating frame, ‖H‖T ≈ 10, global phase included | ket | 4.01, 4.00 | 16.07, 16.02 | 16.05, 16.01 |
| the same | density, mixed ρ₀ | 4.01, 4.00 | 15.97, 15.99 | 15.92, 15.98 |
| QuTiP `sesolve` / `mesolve` (vern9, atol 1e-14), 2 qubits with two time functions | ket / density | — | — | 15.90, 15.97 (both) |
| Dense reference, 3-qubit driven Ising chain | ket | 4.05, 4.01 | 16.01, 16.00 | 16.00, 16.00 |
| Autograd d⟨O⟩/dT against the Heisenberg ⟨i[H(T), O]⟩ | ket | 3.95, 3.99 | 15.88, 15.97 | 15.87, 15.97 |

**Also verified:**

- **QuTiP agrees with `tests/reference.py`** to 7e-14 (sesolve) and 9e-14 (mesolve). This cross-checks the reference independently.
- **Gradients with respect to the time grid** (the end time T, and every grid point) and **with respect to the initial state** (ρ₀ and ψ₀) pass gradcheck for all three methods on both paths, static H included. The last row of the table shows they are also physically right.
- **Time reversal** is exact to rounding (7e-16), for every method on both paths.
- **Conservation** after 64 steps of the strongly driven problem: trace and purity to 1e-13 on the density path, and the norm to 1e-13 on the ket path.
- **Pruning** made no difference over 600 steps on a coupled 2-qubit problem: `prune_tol` of 1e-14, 0 and 1e-10 gave identical states. This is a weak check, because a full-rank 2-qubit state fills all 16 rows, so pruning rarely triggers.
- **Mismatched batches** between H, the state and the observables raise ValueError (tested).

**Mutation check of the new tests.** Each broken version was run against `tests/test_evolution.py` and, separately, against the stage 7–10 tests, on a copy of the repository:

| Broken version | New tests failing | Stage 7–10 tests failing |
|---|---|---|
| t evaluated as −t inside `Coeff` (a bug shared by the reference) | 8 | 2 |
| commutator factor −i/h | 10 | 28 |
| S4 middle scale 4p − 1 | 10 | 38 |
| `Ket.rotate` with +i sin θ | 10 | 41 |

The first row is why the independent references matter. A bug in what the reference shares with the solver (`H.at`, `pauli.dense`) moves both together, so only the two `test_magnus` closed-form tests among the stage 7–10 tests see it. The algebra tests do catch this particular mutation directly (54 failures in `test_coeff`, `test_operators` and `test_reference`).

## Added in this review

- **`tests/test_evolution.py`**: 37 tests, of which 32 pass and 5 are strict xfails pinning issues 1 and 2. It adds about 24 s to the suite. The full suite is 400 passed and 5 xfailed.
- **`examples/06_lvn_solver.py` to `examples/09_batches_gradients_control.py`**, and the matching notebooks in `examples_jupyter/`. Every result is checked against an exact or independent value, and each script ends with "all checks passed".
  - The notebooks' code cells are the scripts' sections verbatim.
  - Each notebook was executed cell by cell in a Jupyter kernel. Outputs are not saved, as in the existing notebooks.
  - Run times: 4 s, 14 s, 11 s and 7 s.

## NOT_CHECKED.md items this answers

NOT_CHECKED.md has since been updated, and these items have been removed from it.

- **Gradients with respect to times:** answered (above).
- **Non-Hermitian H:** measured (issue 4).
- **QuTiP:** it is installed (5.2.3), and both the solver and the reference agree with it.
- **`evolve` on long runs and larger N:** cost measured up to 12 qubits (issue 5). Memory is still not measured.
- **Reference solver at large ‖H‖·T:** the solver was checked against a closed form at ‖H‖T ≈ 10. The reference itself was cross-checked against QuTiP only over [0, 2].

## Not checked

- MPS.
- Memory, in particular the autograd graph over long runs, and anything beyond 12 qubits (kets) or 5 qubits (density states).
- Non-normalised initial kets in `evolve`, and time-dependent non-Hermitian H (only a static one was measured).
- Gradients through `fidelity`, `trace_distance` or `entropy` of a pure density state inside `evolve` (rule 6: expected to be unstable).
- The fixes for issues 3–7 were not tried. The fixes for issues 1 and 2 were tried only on a copy of the repository.
