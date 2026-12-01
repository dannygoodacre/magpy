"""Pure states: kets and the Schrödinger solver.

i dpsi/dt = H(t) psi, so psi(t) = U psi0. A Ket is a dense vector of 2^N amplitudes (qubit 0 is the
most significant bit, D1), against 4^N Pauli rows for a density state, and `mp.evolve` takes it in
the same call. Unlike the density path, the ket path keeps the global phase, identity terms of H
included (D11).

    .venv/bin/python examples/07_schrodinger.py
"""

import math
import time

import torch

import magpy as mp
from magpy import I, Ket, X, Y, Z, basis, cos, ket, sin, t


def rot(theta, P):
    """exp(-i theta P) for a Pauli sum with P^2 = I: cos(theta) I - i sin(theta) P, exactly."""
    return math.cos(theta) - 1j*math.sin(theta)*P


def close(a, b, tol=1e-12):
    """Two kets (or batches of kets) agree, amplitude by amplitude, global phase included."""
    return torch.allclose(a.data, b.data, atol=tol, rtol=0)


# --- 1. Kets --------------------------------------------------------------------------------------
# Labels read left to right as qubits 0, 1, ...: '0', '1', '+', '-', 'r' = |+i>, 'l' = |-i>.
psi = ket("01")
print("ket('01')       =", psi.data[0].tolist(), "= basis(2, 1)")
print("X(0) * ket('00') is ket('10'):", close(X(0)*ket("00"), ket("10")))
print("Y|0>            =", (Y(0)*ket("0")).data[0].tolist(), "= i|1>")
assert close(psi, basis(2, 1)) and close(X(0)*ket("00"), ket("10"))
assert close(Y(0)*ket("0"), Ket.from_dense(torch.tensor([0, 1j])))
r = ket("r")
print("<X>, <Y>, <Z> of |+i> =", [float(mp.expect(r, P(0))) for P in (X, Y, Z)])
print("|+i><+i| as a Pauli sum:", r.to_density().op)
assert r.to_density().op.allclose(0.5*(1 + Y(0)))
bell = (ket("00").data + ket("11").data)/math.sqrt(2)
bell = Ket.from_dense(bell[0])
print("Bell state: <ZZ> =", float(mp.expect(bell, Z(0)*Z(1))), " S(qubit 0) =",
      f"{float(mp.entropy(mp.ptrace(bell, keep=[0]))):.6f}", f"= ln 2 = {math.log(2):.6f}")

# --- 2. evolve on a ket, against an exact propagator ---------------------------------------------
# The driven qubit of 06_lvn_solver.py: in the frame rotating with exp(-i w t Z/2) the Hamiltonian is
# static, so U(T) = exp(-i w T Z/2) exp(-i T (D Z + Om X)/2) is a Pauli sum, and U * psi0 is exact.
w0, w, Om = 2.0, 1.8, 0.5
H = 0.5*w0*Z(0) + 0.5*Om*(cos(w*t)*X(0) + sin(w*t)*Y(0))
T = 4.0
D, G = w0 - w, math.hypot(w0 - w, Om)
U = rot(w*T/2, Z(0)) * rot(G*T/2, (D*Z(0) + Om*X(0))/G)
psi0 = ket("0")
res = mp.evolve(H, psi0, mp.timegrid(0, T, 64))
exact = U*psi0
err = float(torch.linalg.vector_norm(res.final.data - exact.data))
print(f"\n|psi(T) - U psi0| = {err:.2e} with 64 Magnus-4 steps (global phase included)")
assert err < 1e-6
# The same run on |psi0><psi0| gives the same density operator: the two paths share Theta and the
# splitting, and differ only in how a Pauli rotation acts on the state.
rho = mp.evolve(H, psi0.to_density(), mp.timegrid(0, T, 64)).final
assert res.final.to_density().op.allclose(rho.op, atol=1e-13)
print("evolve(H, psi).to_density() == evolve(H, |psi><psi|):", True)

# --- 3. Global phases -----------------------------------------------------------------------------
# (a) An identity term E0*I multiplies psi by exp(-i E0 T). The density path drops it.
E0 = 0.7
shifted = mp.evolve(H + E0*I, psi0, mp.timegrid(0, T, 64)).final
phase = complex(torch.vdot(res.final.data[0], shifted.data[0]))
print(f"\n<psi|psi_shifted> = {phase:.12f},  exp(-i E0 T) = {complex(math.cos(E0*T), -math.sin(E0*T)):.12f}")
assert abs(phase - complex(math.cos(E0*T), -math.sin(E0*T))) < 1e-12

# (b) A 2 pi rotation of a spin-1/2 is -1, not 1. The density operator cannot see this sign...
spin = mp.evolve(0.5*Om*X(0), ket("0"), mp.timegrid(0, 2*math.pi/Om, 16)).final
print("2 pi rotation: psi(T) =", " ".join(f"{complex(v):.6f}" for v in spin.data[0]), " = -|0>")
assert close(spin, Ket.from_dense(torch.tensor([-1, 0j])))

# ...but a controlled 2 pi rotation turns it into a relative phase: phase kickback. Qubit 1 rotates
# only when qubit 0 is |1>, H = (Om/2) (1 - Z0)/2 X1. From |+>|0>, <X0>(t) = cos(Om t/2), so at
# Om t = 2 pi the control has flipped to |-> while the target is back in |0>.
Hc = 0.5*Om*0.5*(1 - Z(0))*X(1)
res = mp.evolve(Hc, ket("+0"), mp.timegrid(0, 2*math.pi/Om, 8), {"x0": X(0), "z1": Z(1)})
print("<X0>", " ".join(f"{v:6.3f}" for v in res.expect["x0"].tolist()))
print("<Z1>", " ".join(f"{v:6.3f}" for v in res.expect["z1"].tolist()))
assert torch.allclose(res.expect["x0"], torch.cos(Om*res.times/2), atol=1e-14, rtol=0)
assert close(res.final, ket("-0"))

# --- 4. Landau-Zener, a batch of sweep rates ------------------------------------------------------
# H = (v t/2) Z + (Delta/2) X swept from -T to T. Starting in |0>, the probability of staying in |0>
# (crossing diabatically) tends to exp(-pi Delta^2/(2v)) as T -> infinity. A batch of rates is one
# tensor, so all of them run in one call. The finite sweep leaves oscillations that decay only as
# 1/T, so the comparison with the formula is loose (0.03); the numerical error is far smaller.
#
# Step size: a Magnus step needs h |H| well below pi. At the ends of the sweep |H| ~ vT/2 = 15 for
# v = 1, so h = 0.05 gives 0.75. With v = 4 and h = 0.1 (h |H| = 8) the result is silently wrong:
# evolve has no step-size control or warning (SOLVER_ISSUES.md).
Delta, T = 0.5, 30.0
v = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float64)
H_lz = 0.5*v*t*Z(0) + 0.5*Delta*X(0)
P0 = 0.5*(1 + Z(0))
t1 = time.perf_counter()
p = mp.evolve(H_lz, ket("0"), mp.timegrid(-T, T, 1200), {"p0": P0}).expect["p0"][:, -1]
dt = time.perf_counter() - t1
coarse = mp.evolve(H_lz, ket("0"), mp.timegrid(-T, T, 600), {"p0": P0}).expect["p0"][:, -1]
lz = torch.exp(-math.pi*Delta**2/(2*v))
print(f"\nLandau-Zener, {len(v)} sweep rates in one call ({dt:.1f} s for 1200 steps)")
print("v                ", " ".join(f"{x:7.3f}" for x in v.tolist()))
print("P(stay in |0>)   ", " ".join(f"{x:7.4f}" for x in p.tolist()))
print("exp(-pi D^2/2v)  ", " ".join(f"{x:7.4f}" for x in lz.tolist()))
# Order 4: the error at 1200 steps is about (change from 600 steps)/15 (measured 1.6e-4 / 15).
change = float((p - coarse).abs().max())
print(f"change from halving the steps: {change:.1e}, so the error at 1200 steps is ~{change/15:.0e}")
assert (p - lz).abs().max() < 0.04
assert change < 1e-3

# --- 5. Kets cost 2^N, density states up to 4^N -------------------------------------------------
n = 4
Hn = sum((0.7*sin(1.3*t + i)*X(i) + 0.4*Z(i) for i in range(n)), start=0*I)
Hn = Hn + sum((0.5*Z(i)*Z(i + 1) for i in range(n - 1)), start=0*I)
grid = mp.timegrid(0, 1, 10)
t1 = time.perf_counter()
k = mp.evolve(Hn, ket("0"*n), grid).final
t2 = time.perf_counter()
d = mp.evolve(Hn, ket("0"*n).to_density(), grid).final
t3 = time.perf_counter()
print(f"\n{n} qubits, 10 steps: ket {t2 - t1:.2f} s, density {t3 - t2:.2f} s ({d.op.n_terms} Pauli rows)")
assert k.to_density().op.allclose(d.op, atol=1e-12)
print("\nall checks passed")
