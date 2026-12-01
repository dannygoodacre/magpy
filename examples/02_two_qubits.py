"""Two qubits: product states, gates as Pauli sums, a Bell state, entanglement and Bell's inequality.

The circuit H(0) then CNOT(0 -> 1) on |00> is done with operator algebra alone,
rho -> U rho U^dag, and checked against a dense state vector built here with torch.

    .venv/bin/python examples/02_two_qubits.py
"""

import math

import torch

import magpy as mp
from magpy import I, X, Y, Z

r2 = math.sqrt(2)

# --- 1. A product state and two gates ------------------------------------------------------------
rho00 = 0.25*(1 + Z(0))*(1 + Z(1))           # |00><00| = (I + Z0)/2 (I + Z1)/2
print("|00><00| =", rho00)

Had = (X(0) + Z(0))/r2                        # Hadamard on qubit 0
CNOT = 0.5*(1 + Z(0)) + 0.5*(1 - Z(0))*X(1)   # |0><0| (x) I + |1><1| (x) X
print("Hadamard =", Had)
print("CNOT     =", CNOT)
assert (Had*Had).allclose(I) and (CNOT*CNOT).allclose(I)    # both are involutions

# --- 2. The Bell state |Phi+> = (|00> + |11>)/sqrt2 ----------------------------------------------
U = CNOT*Had
bell = U*rho00*U.H
print("\nCNOT H |00><00| H CNOT =", bell)

# The stabiliser picture: |Phi+> is the +1 eigenstate of X0X1 and Z0Z1, so
# rho = (I + X0X1)/2 (I + Z0Z1)/2, and X0X1 Z0Z1 = -Y0Y1 supplies the last term.
print("X0X1 * Z0Z1 =", X(0)*X(1)*Z(0)*Z(1))
assert bell.allclose(0.5*(1 + X(0)*X(1)) * 0.5*(1 + Z(0)*Z(1)))
assert bell.allclose(0.25*(1 + X(0)*X(1) - Y(0)*Y(1) + Z(0)*Z(1)))

# Independent check: the dense outer product, with qubit 0 as the leftmost factor (D1).
psi = torch.tensor([1, 0, 0, 1], dtype=torch.complex128)/r2
assert torch.allclose(bell.dense(), torch.outer(psi, psi.conj()))

# --- 3. Entanglement -----------------------------------------------------------------------------
rhoA = mp.ptrace(bell, keep=[0])
print("\ntr_B |Phi+><Phi+| =", rhoA, "  (maximally mixed)")
print(f"S(rho_A) = {float(mp.entropy(rhoA)):.6f} = ln 2 = {math.log(2):.6f}")
assert rhoA.allclose(0.5*I)
assert math.isclose(float(mp.entropy(rhoA)), math.log(2), rel_tol=1e-12)

# Perfect correlations, no local information:
print(f"<Z0 Z1> = {float(mp.expect(bell, Z(0)*Z(1))):.6f}   <Z0> = {float(mp.expect(bell, Z(0))):.6f}")

# --- 4. CHSH -------------------------------------------------------------------------------------
# A0 = Z, A1 = X on qubit 0; B0 = (Z + X)/sqrt2, B1 = (Z - X)/sqrt2 on qubit 1.
A0, A1 = Z(0), X(0)
B0, B1 = (Z(1) + X(1))/r2, (Z(1) - X(1))/r2
chsh = A0*B0 + A0*B1 + A1*B0 - A1*B1
S = float(mp.expect(bell, chsh))
print(f"\nCHSH <S> = {S:.10f}  (Tsirelson bound 2 sqrt2 = {2*r2:.10f}, local bound 2)")
assert math.isclose(S, 2*r2, rel_tol=1e-12)

# --- 5. Werner states, as one batched object -----------------------------------------------------
# rho_W(p) = p |Phi+><Phi+| + (1 - p) I/4. A [B] tensor of coefficients gives a batch of B states.
p = torch.linspace(0, 1, 5, dtype=torch.float64)
werner = p*bell + (1 - p)*0.25*I
row = lambda v: " ".join(f"{x:6.3f}" for x in v.tolist())
print("\nWerner states, batch_size =", werner.batch_size)
print("p                     ", row(p))
print("<Phi+|rho_W|Phi+>     ", row(mp.expect(werner, bell)), "  (1 + 3p)/4")
print("purity                ", row(mp.purity(werner)), "  (1 + 3p^2)/4")
print("CHSH                  ", row(mp.expect(werner, chsh)), "  2 sqrt2 p: violates 2 for p > 1/sqrt2")
assert torch.allclose(mp.expect(werner, bell), (1 + 3*p)/4)
assert torch.allclose(mp.purity(werner), (1 + 3*p**2)/4)
assert torch.allclose(mp.expect(werner, chsh), 2*r2*p)
print("\nall checks passed")
