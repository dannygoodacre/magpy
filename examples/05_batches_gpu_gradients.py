"""Batches, GPU and gradients: many problems in one object, on the GPU when there is one, with
autograd through the algebra.

    .venv/bin/python examples/05_batches_gpu_gradients.py
    CUDA_VISIBLE_DEVICES= .venv/bin/python examples/05_batches_gpu_gradients.py   # force the CPU

These problems are one qubit, so the CPU is faster here (about 4 s against 11 s on an RTX 4070;
ALGEBRA_ISSUES.md #8). The GPU pays off for large batches and many qubits.
"""

import math

import torch

import magpy as mp
from magpy import X, Y, Z, comm, cos, sin, t
from magpy.magnus import theta_magnus4_gl3

device = "cuda" if torch.cuda.is_available() else "cpu"
mp.set_default_device(device)                # every tensor magpy creates goes here
F64 = torch.float64
print("device:", device)


def conjugate(theta, rho, terms=30):
    """e^{-i Theta} rho e^{i Theta} by the Hadamard lemma (see 04_time_dependent.py)."""
    out = term = rho
    for k in range(1, terms + 1):
        term = (-1j/k)*comm(theta, term)
        out = out + term
    return out


zero = 0.5*(1 + Z(0))

# --- 1. A batch of states ------------------------------------------------------------------------
# 181 points on a great circle of the Bloch sphere, as one operator with batch_size 181.
th = torch.linspace(0, math.pi, 181, dtype=F64, device=device)
rho = 0.5*(1 + torch.sin(th)*X(0) + torch.cos(th)*Z(0))
print(f"\nrho: batch_size {rho.batch_size}, coefficients on {rho.coeffs.device}")
overlap = mp.expect(rho, zero)               # tr(rho sigma), the fidelity when sigma is pure
dist = mp.trace_distance(rho, zero)
print("theta/pi       ", " ".join(f"{v:6.3f}" for v in (th[::45]/math.pi).tolist()))
print("<0|rho|0>      ", " ".join(f"{v:6.3f}" for v in overlap[::45].tolist()), "  cos^2(theta/2)")
print("T(rho, |0><0|) ", " ".join(f"{v:6.3f}" for v in dist[::45].tolist()), "  sin(theta/2)")
assert torch.allclose(overlap, torch.cos(th/2)**2)
assert torch.allclose(dist, torch.sin(th/2), atol=1e-12)

# --- 2. A batch of Hamiltonians: a Rabi detuning scan --------------------------------------------
# Rotating frame: H = (D/2) Z + (Om/2) X, with a [201] tensor of detunings D. From |0>,
# P1(T) = Om^2/(Om^2 + D^2) sin^2(sqrt(Om^2 + D^2) T/2). H is static, so Theta = h H for each step.
Om = 1.0
D = torch.linspace(-5, 5, 201, dtype=F64, device=device)
H = 0.5*D*Z(0) + 0.5*Om*X(0)
T, steps = math.pi/Om, 16                    # a pi pulse on resonance
rho = zero
for _ in range(steps):
    rho = conjugate(T/steps*H, rho)
P1 = (1 - mp.expect(rho, Z(0)))/2
G = torch.sqrt(Om**2 + D**2)
print(f"\nRabi scan: {H.batch_size} detunings evolved together")
print("D        ", " ".join(f"{v:6.2f}" for v in D[60:141:20].tolist()))
print("P1(T)    ", " ".join(f"{v:6.3f}" for v in P1[60:141:20].tolist()))
assert torch.allclose(P1, Om**2/G**2*torch.sin(G*T/2)**2, atol=1e-12)

# --- 3. Gradients: tune a pulse amplitude --------------------------------------------------------
# A resonant drive with envelope Om(t) = a sin(pi t/T). The rotation angle is the pulse area,
# int Om dt = 2aT/pi, so <Z>(T) = cos(2aT/pi), and a pi pulse needs a* = pi^2/(2T).
w0 = w = 2.0
T, steps = 4.0, 32
h = torch.tensor(T/steps, dtype=F64, device=device)


def final_z(a):
    # Rebuild H from `a` on every call. Coeffs hold `a` by reference but static terms copy it,
    # so an H built once goes stale after an in-place optimiser step (ALGEBRA_ISSUES.md #5).
    H = 0.5*w0*Z(0) + 0.5*a*sin(math.pi/T*t)*(cos(w*t)*X(0) + sin(w*t)*Y(0))
    rho = zero
    for k in range(steps):
        rho = conjugate(theta_magnus4_gl3(H, k*h, h), rho, terms=20)
    return mp.expect(rho, Z(0))


a = torch.tensor(0.4, dtype=F64, device=device, requires_grad=True)
z = final_z(a)
(grad,) = torch.autograd.grad(z, a)
exact = -2*T/math.pi*math.sin(2*float(a.detach())*T/math.pi)
print(f"\nd<Z>/da at a = 0.4: autograd {float(grad):.6f}, exact {exact:.6f}")

opt = torch.optim.LBFGS([a], max_iter=20, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    loss = final_z(a)                        # minimise <Z>: drive |0> to |1>
    loss.backward()
    return loss


opt.step(closure)
a_star = math.pi**2/(2*T)
print(f"optimised a = {float(a.detach()):.6f}, pi pulse a* = {a_star:.6f}, <Z>(T) = {float(final_z(a).detach()):.8f}")
# 32 Magnus-4 steps leave ~4e-5 in the gradient; it falls 16x per halving of h (order 4).
assert abs(float(grad) - exact) < 1e-4
assert abs(float(a.detach()) - a_star) < 1e-4
print("\nall checks passed")
