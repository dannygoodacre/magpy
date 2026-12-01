"""Many qubits: GHZ states from stabilisers, collective spin, and the symmetries of a Heisenberg chain.

The stabiliser projectors (I + S)/2 multiply out to the state itself, with every Pauli term
explicit. Nothing here needs a dense matrix except the final checks.

    .venv/bin/python examples/03_many_qubits.py
"""

import math

import torch

import magpy as mp
from magpy import I, X, Y, Z, comm


def ghz(n):
    """|GHZ_n><GHZ_n| = (I + X..X)/2 * prod_i (I + Z_i Z_{i+1})/2."""
    stabilisers = [math.prod(X(i) for i in range(n))] + [Z(i)*Z(i+1) for i in range(n - 1)]
    return math.prod(0.5*(1 + S) for S in stabilisers), stabilisers


# --- 1. GHZ on 4 qubits --------------------------------------------------------------------------
n = 4
rho, stabs = ghz(n)
print(f"|GHZ_{n}><GHZ_{n}| has {rho.n_terms} Pauli terms:\n ", rho)
for S in stabs:                              # S rho = rho for every stabiliser
    assert (S*rho).allclose(rho)
assert math.isclose(float(mp.purity(rho)), 1.0)

psi = torch.zeros(2**n, dtype=torch.complex128)
psi[0] = psi[-1] = 1/math.sqrt(2)            # (|0000> + |1111>)/sqrt2
assert torch.allclose(rho.dense(), torch.outer(psi, psi.conj()))

# Reduced states: one qubit is maximally mixed; two qubits are only classically correlated.
print("\ntr_{123} =", mp.ptrace(rho, keep=[0]))
print("tr_{23}  =", mp.ptrace(rho, keep=[0, 1]))
assert mp.ptrace(rho, keep=[0]).allclose(0.5*I)
assert mp.ptrace(rho, keep=[0, 1]).allclose(0.25*(1 + Z(0)*Z(1)))
print(f"S(half chain) = {float(mp.entropy(mp.ptrace(rho, keep=[0, 1]))):.6f} = ln 2")

# --- 2. Collective spin --------------------------------------------------------------------------
Sx, Sy, Sz = (0.5*sum(P(i) for i in range(n)) for P in (X, Y, Z))
S2 = Sx*Sx + Sy*Sy + Sz*Sz
print("\nS^2 =", S2)
assert comm(Sx, Sy).allclose(1j*Sz) and comm(Sy, Sz).allclose(1j*Sx)   # su(2)
assert comm(S2, Sz).allclose(0*I)

# GHZ lives in the S = n/2 multiplet, with the largest possible spread in Sz.
s = n/2
print(f"<S^2> = {float(mp.expect(rho, S2)):.6f} = S(S+1) = {s*(s + 1)}")
print(f"<Sz> = {float(mp.expect(rho, Sz)):.6f},  <Sz^2> = {float(mp.expect(rho, Sz*Sz)):.6f} = (n/2)^2")
assert math.isclose(float(mp.expect(rho, S2)), s*(s + 1))
assert math.isclose(float(mp.expect(rho, Sz*Sz)), s**2)

# --- 3. A Heisenberg chain and its symmetries ----------------------------------------------------
J = 1.0
H = J*sum(X(i)*X(i+1) + Y(i)*Y(i+1) + Z(i)*Z(i+1) for i in range(n - 1))
for name, A in [("Sx", Sx), ("Sy", Sy), ("Sz", Sz), ("S^2", S2)]:
    assert comm(H, A).allclose(0*I), name
print("\n[H, Sx] = [H, Sy] = [H, Sz] = [H, S^2] = 0: total spin is conserved")

# Only ZZ bonds contribute in GHZ, so <H> = J (n - 1).
print(f"<H>_GHZ = {float(mp.expect(rho, H)):.6f} = J (n - 1)")
assert math.isclose(float(mp.expect(rho, H)), J*(n - 1))

# --- 4. The same, on 10 qubits -------------------------------------------------------------------
n = 10
rho, _ = ghz(n)
print(f"\nGHZ_{n}: {rho.n_terms} Pauli terms (= 2^{n}); the dense matrix would be {2**n}x{2**n}")
print(f"purity            {float(mp.purity(rho)):.6f}")
print(f"<X^(x){n}>         {float(mp.expect(rho, mp.from_label('X'*n))):.6f}")
print(f"<Z0 Z9>           {float(mp.expect(rho, Z(0)*Z(9))):.6f}")
print(f"<Y0 Y1 X2..X9>    {float(mp.expect(rho, mp.from_label('YY' + 'X'*(n - 2)))):.6f}   (two Ys: -1)")
half = mp.ptrace(rho, keep=range(5))
print(f"S(5 of 10 qubits) {float(mp.entropy(half)):.6f} = ln 2")
assert rho.n_terms == 2**n
assert math.isclose(float(mp.expect(rho, mp.from_label('YY' + 'X'*(n - 2)))), -1.0)
assert math.isclose(float(mp.entropy(half)), math.log(2), rel_tol=1e-10)
print("\nall checks passed")
