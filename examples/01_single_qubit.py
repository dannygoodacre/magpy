"""One qubit on the blackboard: Pauli algebra, Bloch vectors, rotations and measurement.

A state is a density operator written in the Pauli basis, rho = (I + r.sigma)/2. Kets are
stage 10 of the rewrite; until then a pure state is its projector |psi><psi|.

    .venv/bin/python examples/01_single_qubit.py
"""

import math

import magpy as mp
from magpy import I, X, Y, Z, acomm, comm

# --- 1. The Pauli algebra ------------------------------------------------------------------------
print("X X    =", X(0)*X(0))
print("X Y    =", X(0)*Y(0))
print("[X, Y] =", comm(X(0), Y(0)))
print("{X, Y} =", acomm(X(0), Y(0)))
assert (X(0)*X(0)).allclose(I) and (X(0)*Y(0)).allclose(1j*Z(0))
assert comm(Y(0), Z(0)).allclose(2j*X(0)) and comm(Z(0), X(0)).allclose(2j*Y(0))


# --- 2. States as Bloch vectors ------------------------------------------------------------------
def bloch(rx, ry, rz):
    """rho = (I + r.sigma)/2. A plain number s in a sum means s*I."""
    return 0.5*(1 + rx*X(0) + ry*Y(0) + rz*Z(0))


zero = 0.5*(1 + Z(0))            # |0><0|
plus = 0.5*(1 + X(0))            # |+><+|
mixed = bloch(0.3, 0.0, 0.4)     # |r| = 0.5, so mixed

print("\n|0><0| =", zero, "   |+><+| =", plus, "   mixed =", mixed)
for name, rho in [("|0><0|", zero), ("|+><+|", plus), ("mixed", mixed)]:
    r = [float(mp.expect(rho, P(0))) for P in (X, Y, Z)]
    print(f"{name:7s} tr = {float(mp.trace(rho)):.3f}  purity = {float(mp.purity(rho)):.3f}  "
          f"<X>,<Y>,<Z> = {r}")

assert (zero*zero).allclose(zero)          # pure: rho^2 = rho
assert not (mixed*mixed).allclose(mixed)
assert math.isclose(float(mp.purity(mixed)), (1 + 0.5**2)/2)   # tr rho^2 = (1 + |r|^2)/2

# --- 3. Rotations --------------------------------------------------------------------------------
# (n.sigma)^2 = I, so exp(-i theta n.sigma/2) = cos(theta/2) I - i sin(theta/2) n.sigma exactly.
theta = math.pi/3
Ry = math.cos(theta/2) - 1j*math.sin(theta/2)*Y(0)
assert (Ry*Ry.H).allclose(I)               # unitary

rho = Ry*zero*Ry.H
print("\nRy(pi/3) |0><0| Ry^dag =", rho)
assert rho.allclose(bloch(math.sin(theta), 0, math.cos(theta)))

# Heisenberg picture: a Z rotation turns X towards Y, Rz^dag X Rz = cos(phi) X - sin(phi) Y.
phi = 0.4
Rz = math.cos(phi/2) - 1j*math.sin(phi/2)*Z(0)
print("Rz^dag X Rz =", Rz.H*X(0)*Rz)
assert (Rz.H*X(0)*Rz).allclose(math.cos(phi)*X(0) - math.sin(phi)*Y(0))

# --- 4. Measurement in the Z basis ---------------------------------------------------------------
P0 = zero                                  # the projector onto |0>
p0 = mp.expect(rho, P0)                    # p(0) = tr(P0 rho)
post = P0*rho*P0/p0                        # state after the outcome 0
print(f"\np(0) = {float(p0):.4f}, expected cos^2(theta/2) = {math.cos(theta/2)**2:.4f}")
print("post-measurement state:", post)
assert math.isclose(float(p0), math.cos(theta/2)**2)
assert post.allclose(zero)

# --- 5. Distances between states -----------------------------------------------------------------
# For qubits the trace distance is |r1 - r2|/2, and for single-qubit states
# F = tr(rho sigma) + 2 sqrt(det rho det sigma), with det rho = (1 - |r|^2)/4.
other = bloch(-0.2, 0.5, 0.1)
F = float(mp.fidelity(mixed, other))
F_closed = float(mp.expect(mixed, other)) + 2*math.sqrt((1 - 0.25)/4*(1 - 0.30)/4)
T = float(mp.trace_distance(mixed, other))
print(f"\nF(mixed, other) = {F:.10f}   closed form {F_closed:.10f}")
print(f"T(mixed, other) = {T:.10f}   |r1 - r2|/2 {math.dist((0.3, 0, 0.4), (-0.2, 0.5, 0.1))/2:.10f}")
print(f"S(mixed) = {float(mp.entropy(mixed)):.6f} nats")
assert math.isclose(F, F_closed, rel_tol=1e-12)
assert math.isclose(T, math.dist((0.3, 0, 0.4), (-0.2, 0.5, 0.1))/2, rel_tol=1e-12)
# For a pure state, fidelity goes through sqrt of a singular matrix: only ~1e-7 accurate (NOT_CHECKED).
assert math.isclose(float(mp.fidelity(zero, plus)), 0.5, abs_tol=1e-6)
print("\nall checks passed")
