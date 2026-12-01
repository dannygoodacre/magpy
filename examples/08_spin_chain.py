"""Many qubits: quenches, entanglement growth and annealing in a transverse-field Ising chain.

H = -J sum_i Z_i Z_{i+1} - g sum_i X_i on an open chain. Kets hold 2^N amplitudes, so they are the
practical choice beyond 3 or 4 qubits (a density state can grow to 4^N Pauli rows). The quench is
checked against exact diagonalisation and the entanglement entropy against an SVD of the amplitudes.

    .venv/bin/python examples/08_spin_chain.py
"""

import math
import time

import torch

import magpy as mp
from magpy import X, Z, ket, t
from magpy.magnus import theta_magnus4_gl3


def tfim(n, J, g):
    """Transverse-field Ising chain; g may be a number, a tensor or a Coeff such as g0*(1 - t)."""
    return -J*sum(Z(i)*Z(i+1) for i in range(n - 1)) - g*sum(X(i) for i in range(n))


# --- 1. A quench, against exact diagonalisation --------------------------------------------------
# Start in the ferromagnet |00000000> and switch on a critical field g = J. H is static, so evolve
# splits h*H directly (no Magnus step) and the only error is S4's splitting error, order 4.
n, J, g = 8, 1.0, 1.0
H = tfim(n, J, g)
psi0 = ket("0"*n)
mz = sum(Z(i) for i in range(n))/n
T = 4.0
print(f"H on {n} qubits:", H)
w, V = torch.linalg.eigh(H.dense(n))                 # 256 x 256: fine for a check
exact = ((V*torch.exp(-1j*T*w)) @ V.mH) @ psi0.data[0]

print(f"\n{'steps':>6} {'|psi - exact|':>14} {'ratio':>6} {'time':>6}")
prev = None
for steps in (20, 40, 80):
    t1 = time.perf_counter()
    res = mp.evolve(H, psi0, mp.timegrid(0, T, steps),
                    {"mz": mz, "echo": lambda s, time: mp.fidelity(s, psi0)})
    err = float(torch.linalg.vector_norm(res.final.data[0] - exact))
    r = "" if prev is None else f"{prev/err:.2f}"
    print(f"{steps:>6} {err:>14.3e} {r:>6} {time.perf_counter() - t1:>5.1f}s")
    prev = err
assert abs(float(r)/16 - 1) < 0.05                    # order 4
# The Loschmidt echo |<psi0|psi(t)>|^2 and the magnetisation both decay after the quench.
print("t      ", " ".join(f"{v:6.2f}" for v in res.times[::10].tolist()))
print("<Z>    ", " ".join(f"{v:6.3f}" for v in res.expect["mz"][::10].tolist()))
print("echo   ", " ".join(f"{v:6.3f}" for v in res.expect["echo"][::10].tolist()))
want_mz = float(torch.vdot(exact, mz.dense(n) @ exact).real)
assert abs(float(res.expect["mz"][-1]) - want_mz) < 1e-5
assert abs(float(res.expect["echo"][-1]) - abs(complex(torch.vdot(psi0.data[0], exact)))**2) < 1e-5

# --- 2. Entanglement grows after the quench ------------------------------------------------------
# Half-chain entropy S = -tr(rho_A ln rho_A) of qubits 0-2 of a 6-qubit chain, as a callable
# observable: ptrace of a ket goes through to_density, which costs O(4^N 2^N), fine at N = 6.
n = 6
res = mp.evolve(tfim(n, J, g), ket("0"*n), mp.timegrid(0, 3, 30),
                {"S": lambda s, time: mp.entropy(mp.ptrace(s, keep=[0, 1, 2]))})
print("\nt      ", " ".join(f"{v:5.2f}" for v in res.times[::3].tolist()))
print("S_half ", " ".join(f"{v:5.3f}" for v in res.expect["S"][::3].tolist()), f"  (at most 3 ln 2 = {3*math.log(2):.3f})")
# Independent check: Schmidt coefficients from an SVD of the 8 x 8 amplitude matrix psi[a, b],
# where a indexes qubits 0-2 (the most significant bits, D1).
p = torch.linalg.svdvals(res.final.data[0].reshape(8, 8))**2
S_svd = float(-(p*torch.log(p)).sum())
print(f"final S: evolve {float(res.expect['S'][-1]):.10f}, SVD {S_svd:.10f}")
assert abs(float(res.expect["S"][-1]) - S_svd) < 1e-10
assert abs(float(res.expect["S"][0])) < 1e-12 and float(res.expect["S"].max()) > 1.0

# --- 3. Annealing: a batch of ramp durations in one call -----------------------------------------
# Ramp g from 2J to 0 over a time T_r, starting in |++++>, the ground state at g = 2J. With
# s = t/T_r in [0, 1], i dpsi/ds = T_r H(s) psi, so a [3] tensor of durations T_r times H(s) is one
# batched Hamiltonian on one grid. Slower ramps follow the ground state better and leave fewer
# domain walls, (1 - <Z_i Z_{i+1}>)/2 per bond (the Kibble-Zurek picture).
n = 4
durations = torch.tensor([1.0, 4.0, 16.0], dtype=torch.float64)
H_s = durations*tfim(n, J, 2.0*J*(1 - t))            # here t plays the role of s
zz = sum(Z(i)*Z(i+1) for i in range(n - 1))/(n - 1)
# h |H| <= 1/200 * 16 * (3 + 8) ~ 0.9 at the start of the slowest ramp
res = mp.evolve(H_s, ket("+"*n), mp.timegrid(0, 1, 200), {"zz": zz})
walls = (1 - res.expect["zz"][:, -1])/2
print("\nramp duration    ", " ".join(f"{v:7.1f}" for v in durations.tolist()))
print("domain walls/bond", " ".join(f"{v:7.4f}" for v in walls.tolist()))
assert walls[0] > walls[1] > walls[2] > 0

# --- 4. Cost --------------------------------------------------------------------------------------
# Each step applies S4 to Theta: 5 (2K - 1) Pauli rotations for K rows. A time-dependent field adds
# a commutator row for every anticommuting pair, so Theta is larger than H.
for n in (4, 8):
    Hn = tfim(n, J, 1.0 + 0.5*mp.sin(t))
    th = theta_magnus4_gl3(Hn, torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.1, dtype=torch.float64))
    print(f"N = {n}: H has {Hn.n_terms} rows, Theta {th.n_terms}, so {5*(2*th.n_terms - 1)} rotations per step")
print("\nall checks passed")
