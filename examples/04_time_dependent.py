"""Time-dependent Hamiltonians: the symbol t, equations of motion, and Magnus steps done by hand.

`mp.evolve` is stage 9 and does not exist yet. Section 4 does what it will do using operator
algebra alone: a Magnus generator Theta for each step, then rho -> e^{-i Theta} rho e^{i Theta}
from nested commutators (the Hadamard lemma). The result is checked against the exact solution
of a resonant drive.

    .venv/bin/python examples/04_time_dependent.py
"""

import math

import torch

import magpy as mp
from magpy import X, Y, Z, comm, cos, exp, sin, t
from magpy.magnus import theta_magnus4_gl3, theta_midpoint

F64 = torch.float64
times = torch.linspace(0, 3, 7, dtype=F64)


def same(A, B):
    """A(s) == B(s) at sample times. `A.allclose(B)` compares the stored structure, so equal
    time-dependent operators written differently can compare unequal (ALGEBRA_ISSUES.md #1)."""
    return all(A(s).allclose(B(s)) for s in times)


# --- 1. A driven qubit ---------------------------------------------------------------------------
w0, Om, w = 2.0, 0.5, 2.0                    # splitting, Rabi frequency, drive frequency
H = 0.5*w0*Z(0) + Om*cos(w*t)*X(0)
print("H(t)   =", H)
print("H(0.3) =", H(0.3))
print("H.at(times) has shape", tuple(H.at(times).shape), "= [rows, batch, times]")

# --- 2. Equations of motion, symbolic in t -------------------------------------------------------
# Heisenberg: dO/dt = i[H(t), O]
for name, O in [("X", X(0)), ("Y", Y(0)), ("Z", Z(0))]:
    print(f"d{name}/dt = i[H, {name}] =", 1j*comm(H, O))
assert same(1j*comm(H, X(0)), -w0*Y(0))
assert same(1j*comm(H, Y(0)), w0*X(0) - 2*Om*cos(w*t)*Z(0))
assert same(1j*comm(H, Z(0)), 2*Om*cos(w*t)*Y(0))

# H does not commute with itself at different times, which is why a plain exp(-i int H) is wrong:
# [H(t1), H(t2)] = i w0 Om (cos w t2 - cos w t1) Y.
c12 = comm(H(0.0), H(1.0))
print("\n[H(0), H(1)] =", c12)
assert c12.allclose(1j*w0*Om*(math.cos(w) - 1)*Y(0))

# --- 3. The same drive written with complex exponentials -----------------------------------------
sp, sm = (X(0) + 1j*Y(0))/2, (X(0) - 1j*Y(0))/2       # |0><1| and |1><0|
H_rwa = 0.5*w0*Z(0) + 0.5*Om*(exp(-1j*w*t)*sp + exp(1j*w*t)*sm)
print("\nH_rwa(t) =", H_rwa)
# e^{-iwt} s+ + e^{iwt} s- = cos(wt) X + sin(wt) Y: the algebra does the expansion.
assert same(H_rwa, 0.5*w0*Z(0) + 0.5*Om*(cos(w*t)*X(0) + sin(w*t)*Y(0)))
assert H_rwa.allclose(H_rwa.H) and H_rwa(0.3).is_hermitian
print("H_rwa = H_rwa^dag, and H_rwa(0.3) has real Pauli coefficients")


# --- 4. Time evolution, by hand ------------------------------------------------------------------
def conjugate(theta, rho, terms=30):
    """e^{-i Theta} rho e^{i Theta} = sum_k (-i)^k/k! [Theta, [Theta, ... rho]] (Hadamard lemma).
    Converges fast when |Theta| is small, which is the case for one time step."""
    out = term = rho
    for k in range(1, terms + 1):
        term = (-1j/k)*comm(theta, term)
        out = out + term
    return out


def evolve(H, rho, T, steps, theta):
    h = torch.tensor(T/steps, dtype=F64)
    for k in range(steps):
        rho = conjugate(theta(H, k*h, h), rho)
    return rho


# On resonance (w = w0) the rotating frame turns H_rwa into (Om/2) X, so from |0> the exact
# populations are <Z>(T) = cos(Om T) and <X>^2 + <Y>^2 = sin^2(Om T). Both are frame independent.
T = 4.0
rho0 = 0.5*(1 + Z(0))


def error(rho):
    x, y, z = (float(mp.expect(rho, P(0))) for P in (X, Y, Z))
    return max(abs(z - math.cos(Om*T)), abs(x*x + y*y - math.sin(Om*T)**2))


print(f"\nError at T = {T} against the exact solution (each step: Theta, then the Hadamard series)")
print(f"{'steps':>6} {'midpoint':>10} {'ratio':>6} {'magnus4-gl3':>12} {'ratio':>6}")
prev = None
for steps in (8, 16, 32, 64):
    e = (error(evolve(H_rwa, rho0, T, steps, theta_midpoint)),
         error(evolve(H_rwa, rho0, T, steps, theta_magnus4_gl3)))
    r = ("", "") if prev is None else (f"{prev[0]/e[0]:.2f}", f"{prev[1]/e[1]:.2f}")
    print(f"{steps:>6} {e[0]:>10.2e} {r[0]:>6} {e[1]:>12.2e} {r[1]:>6}")
    ratios, prev = (None if prev is None else (prev[0]/e[0], prev[1]/e[1])), e
assert abs(ratios[0]/4 - 1) < 0.1 and abs(ratios[1]/16 - 1) < 0.1   # orders 2 and 4
print("\nmidpoint falls ~4x per halving of h (order 2), Magnus-4 ~16x (order 4)")
