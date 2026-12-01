"""The Liouville-von Neumann solver: mp.evolve on density operators.

drho/dt = -i[H(t), rho], so rho(t) = U rho0 U^dag. A density operator is a Pauli sum, as in the
algebra examples; `mp.evolve` steps it with a Magnus generator Theta per step, exponentiated by
S2 or S4 splitting into single Pauli rotations. Every result here is checked against an exact
solution written with the operator algebra.

    .venv/bin/python examples/06_lvn_solver.py
"""

import math

import torch

import magpy as mp
from magpy import X, Y, Z, cos, sin, t
from magpy.magnus import theta_magnus4_gl3
from magpy.splitting import s4


def rot(theta, P):
    """exp(-i theta P) for a Pauli sum with P^2 = I: cos(theta) I - i sin(theta) P, exactly."""
    return math.cos(theta) - 1j*math.sin(theta)*P


# --- 1. A first run: Rabi oscillation ------------------------------------------------------------
# H = (Om/2) X. From |0>, <Z>(t) = cos(Om t) and <Y>(t) = -sin(Om t).
Om = 2.0
zero = 0.5*(1 + Z(0))
times = mp.timegrid(0, math.pi, 8)                # float64, 9 points, the end point exact
res = mp.evolve(0.5*Om*X(0), zero, times, observables={"y": Y(0), "z": Z(0)})
print("times   ", " ".join(f"{v:6.3f}" for v in res.times.tolist()))
print("<Z>     ", " ".join(f"{v:6.3f}" for v in res.expect["z"].tolist()))
print("<Y>     ", " ".join(f"{v:6.3f}" for v in res.expect["y"].tolist()))
print("final state:", res.final.op, "  on", res.final.n_qubits, "qubit")
# A static H with one term is a single Pauli rotation per step, so this is exact, not approximate.
assert torch.allclose(res.expect["z"], torch.cos(Om*times), atol=1e-14, rtol=0)
assert torch.allclose(res.expect["y"], -torch.sin(Om*times), atol=1e-14, rtol=0)

# --- 2. A driven qubit, and the three methods ----------------------------------------------------
# H(t) = (w0/2) Z + (Om/2)(cos(wt) X + sin(wt) Y): time-dependent, and H(t1), H(t2) do not commute.
# In the frame rotating with exp(-i w t Z/2) it becomes static, so the exact propagator is
#     U(T) = exp(-i w T Z/2) exp(-i T (D Z + Om X)/2),   D = w0 - w,
# and (D Z + Om X)/G with G = sqrt(D^2 + Om^2) squares to I, so both factors are closed forms.
w0, w, Om = 2.0, 1.8, 0.5
H = 0.5*w0*Z(0) + 0.5*Om*(cos(w*t)*X(0) + sin(w*t)*Y(0))
rho0 = 0.5*(1 + 0.48*X(0) + 0.64*Z(0))           # a mixed state: Bloch vector of length 0.8
T = 4.0
D, G = w0 - w, math.hypot(w0 - w, Om)
U = rot(w*T/2, Z(0)) * rot(G*T/2, (D*Z(0) + Om*X(0))/G)
exact = U*rho0*U.H
print("\nH(t) =", H)
print("exact Bloch vector at T:", [round(float(mp.expect(exact, P(0))), 6) for P in (X, Y, Z)])

print(f"\nTrace distance to the exact rho({T}); the ratio is per halving of h")
print(f"{'steps':>6}" + "".join(f"{m:>14} {'ratio':>6}" for m in ("midpoint", "magnus4-gl2", "magnus4-gl3")))
prev = None
for steps in (8, 16, 32, 64):
    err = [float(mp.trace_distance(mp.evolve(H, rho0, mp.timegrid(0, T, steps), method=m).final, exact))
           for m in ("midpoint", "magnus4-gl2", "magnus4-gl3")]
    ratios = [None]*3 if prev is None else [p/e for p, e in zip(prev, err)]
    print(f"{steps:>6}" + "".join(f"{e:>14.3e} {'' if r is None else f'{r:.2f}':>6}" for e, r in zip(err, ratios)))
    prev = err
assert abs(ratios[0]/4 - 1) < 0.05                  # midpoint: order 2
assert abs(ratios[1]/16 - 1) < 0.05 and abs(ratios[2]/16 - 1) < 0.05   # Magnus-4: order 4
print("midpoint falls 4x per halving of h (order 2), both Magnus-4 methods 16x (order 4)")

# --- 3. Observables, stored states and dtypes ----------------------------------------------------
# An observable is a static Operator (expect, real for Hermitian ones: D6) or any callable
# f(state, time) returning a tensor. Coherences such as <sigma+> are complex.
sp = 0.5*(X(0) + 1j*Y(0))                         # sigma+ = |0><1|
obs = {
    "z": Z(0),
    "sp": sp,                                     # not Hermitian, so complex128
    "purity": lambda s, time: mp.purity(s),
    "fid0": lambda s, time: mp.fidelity(s, rho0),
}
res = mp.evolve(H, rho0, mp.timegrid(0, T, 40), obs, store_states=True)
for k, v in res.expect.items():
    print(f"{k:7s} {str(v.dtype):15s} shape {tuple(v.shape)}  last {complex(v[-1]):.6f}")
print(f"{len(res.states)} stored states; states[-1] is res.final: {res.states[-1] is res.final}")
# Splitting applies exact rotations, so the trace and the purity tr(rho^2) are conserved.
assert res.expect["z"].dtype == torch.float64 and res.expect["sp"].dtype == torch.complex128
assert torch.allclose(res.expect["purity"], torch.full((41,), (1 + 0.8**2)/2, dtype=torch.float64))
assert abs(float(mp.trace(res.final)) - 1) < 1e-14
# <sigma+> = (<X> + i<Y>)/2, from the stored states
x, y = (mp.expect(res.states[10], P(0)) for P in (X, Y))
assert abs(complex(res.expect["sp"][10]) - complex(x + 1j*y)/2) < 1e-14

# --- 4. Two qubits: entangling with an Ising coupling --------------------------------------------
# H = J Z0 Z1 from |++>. The reduced state of qubit 0 has Bloch vector (cos 2Jt, 0, 0), so its
# purity is (1 + cos^2 2Jt)/2 and it is maximally mixed, entropy ln 2, at Jt = pi/4.
J = 0.5
plus2 = 0.25*(1 + X(0))*(1 + X(1))
res = mp.evolve(J*Z(0)*Z(1), plus2, mp.timegrid(0, math.pi/(4*J), 10),
                {"S0": lambda s, time: mp.entropy(mp.ptrace(s, keep=[0])),
                 "x0": X(0)})
print("\nS(rho_0)", " ".join(f"{v:.3f}" for v in res.expect["S0"].tolist()), f"   ln 2 = {math.log(2):.3f}")
assert abs(float(res.expect["S0"][-1]) - math.log(2)) < 1e-12
assert torch.allclose(res.expect["x0"], torch.cos(2*J*res.times), atol=1e-14, rtol=0)
# The pair stays pure while each qubit alone becomes mixed.
assert abs(float(mp.purity(res.final)) - 1) < 1e-14
print("final two-qubit state:", res.final.op)

# --- 5. What one step does ------------------------------------------------------------------------
# evolve's step is: Theta from the Magnus expansion over [t0, t0 + h], then exp(-i Theta) applied by
# Suzuki's S4 splitting into Pauli rotations. Doing it by hand gives the same state.
t0, h = torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.5, dtype=torch.float64)
theta = theta_magnus4_gl3(H, t0, h)
print("\nTheta for one step of h = 0.5:", theta)
# On one qubit every commutator of X, Y and Z is again one of them, so the [F, G] term of Magnus-4
# lands on H's own rows: Theta differs from h*H(t0 + h/2) only in its coefficients.
print("Theta rows:", theta.n_terms, "  Hermitian:", theta.is_hermitian, "  h*H(t0 + h/2) =", 0.5*H(0.25))
by_hand = s4(mp.DensityState(rho0, 1), theta)
by_evolve = mp.evolve(H, rho0, torch.stack([t0, t0 + h])).final
assert by_hand.op.allclose(by_evolve.op, atol=1e-15)
print("\nall checks passed")
