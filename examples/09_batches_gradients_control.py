"""Batched runs, gradients and pulse optimisation with mp.evolve.

A batch is one leading tensor axis (D9): a [B] tensor anywhere in H or the state runs B problems
in one call. Gradients flow from any tensor in the coefficients, the initial state or the time
grid, through every Magnus step and Pauli rotation, to the observables (D8).

    .venv/bin/python examples/09_batches_gradients_control.py

Everything runs on the CPU. CUDA works (mp.set_default_device('cuda'), compared at the end when a
GPU is present), but for problems this size it is slower: the cost is the number of small rotations
per step, not arithmetic (SOLVER_ISSUES.md).
"""

import math
import time

import torch

import magpy as mp
from magpy import X, Y, Z, comm, cos, exp, ket, sin, t

F64 = torch.float64

# --- 1. A Rabi chevron: 81 detunings in one call ---------------------------------------------------
# Rotating frame, H = (D/2) Z + (Om/2) X with a [81] tensor of detunings D. From |0>,
# P1(t) = Om^2/G^2 sin^2(G t/2) with G = sqrt(Om^2 + D^2). H is static, so the only error is S4's.
Om = 1.0
D = torch.linspace(-4, 4, 81, dtype=F64)
H = 0.5*D*Z(0) + 0.5*Om*X(0)
P1 = 0.5*(1 - Z(0))                                # |1><1|
t1 = time.perf_counter()
res = mp.evolve(H, ket("0"), mp.timegrid(0, 2*math.pi, 64), {"p1": P1})
cpu_time = time.perf_counter() - t1
chevron = res.expect["p1"]
G = torch.sqrt(Om**2 + D**2)[:, None]
exact = Om**2/G**2*torch.sin(G*res.times/2)**2
print(f"batch of {H.batch_size}: expect['p1'] has shape {tuple(res.expect['p1'].shape)} = [B, T], "
      f"{cpu_time:.2f} s")
print("D \\ t   " + " ".join(f"{v:5.2f}" for v in res.times[::8].tolist()))
for i in range(0, 81, 10):
    print(f"{float(D[i]):+5.1f}   " + " ".join(f"{v:5.2f}" for v in res.expect["p1"][i, ::8].tolist()))
err = float((res.expect["p1"] - exact).abs().max())
print(f"max |P1 - exact| over all 81 x 65 values: {err:.1e}")
assert err < 1e-6                                   # measured 7.9e-7; 1.3e-5 at 32 steps (order 4)

# --- 2. Gradients through evolve -----------------------------------------------------------------
# A resonant drive with a sine envelope, H = (w0/2) Z + (a sin(pi t/T)/2)(cos(w0 t) X + sin(w0 t) Y).
# In the rotating frame the drive is (a sin(pi t/T)/2) X, which commutes with itself at all times,
# so the rotation angle is the pulse area 2aT/pi: <Z>(T) = cos(2aT/pi), and a pi pulse needs
# a* = pi^2/(2T). The derivative d<Z>/da = -(2T/pi) sin(2aT/pi) is exact too.
w0, T, steps = 2.0, 4.0, 32
grid = mp.timegrid(0, T, steps)


def final_z(a):
    # Build H from `a` on every call: static coefficients copy a tensor, so an H built once would
    # not see an optimiser's in-place update (ALGEBRA_ISSUES.md #5).
    H = 0.5*w0*Z(0) + 0.5*a*sin(math.pi/T*t)*(cos(w0*t)*X(0) + sin(w0*t)*Y(0))
    return mp.evolve(H, ket("0"), grid, {"z": Z(0)}).expect["z"][-1]


a = torch.tensor(0.4, dtype=F64, requires_grad=True)
(grad,) = torch.autograd.grad(final_z(a), a)
exact = -2*T/math.pi*math.sin(2*0.4*T/math.pi)
print(f"\nd<Z>/da at a = 0.4: autograd {float(grad):.8f}, exact {exact:.8f}")
assert abs(float(grad) - exact) < 1e-4              # measured 4.3e-5 with 32 steps; falls 16x per halving

opt = torch.optim.LBFGS([a], max_iter=20, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    loss = final_z(a)                               # minimise <Z>: drive |0> to |1>
    loss.backward()
    return loss


opt.step(closure)
a_star = math.pi**2/(2*T)
print(f"optimised a = {float(a.detach()):.8f}, pi pulse a* = {a_star:.8f}")
assert abs(float(a.detach()) - a_star) < 1e-4

# --- 3. Two control parameters: a phase and an amplitude -----------------------------------------
# Prepare |+i> = (|0> + i|1>)/sqrt2 from |0> with a Gaussian pulse (Om(t)/2)(cos(phi) X + sin(phi) Y)
# in the rotating frame. The answer is a pi/2 rotation about -X: phi = pi (mod 2 pi) and pulse area
# int Om dt = pi/2. The loss is the infidelity 1 - |<+i|psi(T)>|^2, a closed form for kets.
T = 2.0
grid = mp.timegrid(0, T, 32)
target = ket("r")


def infidelity(p):
    amp, phi = p[0], p[1]
    env = exp(-((t - T/2)/(T/6))**2)               # area: (T/6) sqrt(pi), to within 3e-5
    H = 0.5*amp*env*(torch.cos(phi)*X(0) + torch.sin(phi)*Y(0))
    return 1 - mp.fidelity(mp.evolve(H, ket("0"), grid).final, target)


p = torch.tensor([1.0, 2.0], dtype=F64, requires_grad=True)
opt = torch.optim.LBFGS([p], max_iter=50, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    loss = infidelity(p)
    loss.backward()
    return loss


print(f"\ninfidelity before: {float(infidelity(p)):.3e}")
opt.step(closure)
amp, phi = (float(v) for v in p.detach())
area = amp*T/6*math.sqrt(math.pi)
print(f"after: {float(infidelity(p)):.3e}   phi = {phi:.6f} (pi = {math.pi:.6f}), area = {area:.6f} (pi/2 = {math.pi/2:.6f})")
assert float(infidelity(p)) < 1e-10
assert abs(phi - math.pi) < 1e-4 and abs(area - math.pi/2) < 1e-3

# --- 4. Gradients with respect to time -----------------------------------------------------------
# Differentiating through the grid T*linspace(0, 1) gives d<O>(T)/dT, which must equal the Heisenberg
# equation's <i[H(T), O]>(T). Here on two coupled qubits.
H = sin(t)*X(0) + Y(0) + 0.5*Z(0)*Z(1)
O = X(0) + 0.5*Z(0)*Y(1)
T = torch.tensor(1.5, dtype=F64, requires_grad=True)
res = mp.evolve(H, ket("0r"), T*torch.linspace(0, 1, 33, dtype=F64), {"o": O})
(dT,) = torch.autograd.grad(res.expect["o"][-1], T)
heis = float(res.final.expect(1j*comm(H(1.5), O)))
print(f"\nd<O>/dT: autograd {float(dT):.8f}, <i[H(T), O]> = {heis:.8f}")
assert abs(float(dT) - heis) < 1e-6                 # measured 2.7e-7 with 32 steps

# --- 5. The same chevron on a GPU ------------------------------------------------------------------
if torch.cuda.is_available():
    mp.set_default_device("cuda")
    Hc = 0.5*torch.linspace(-4, 4, 81, dtype=F64, device="cuda")*Z(0) + 0.5*Om*X(0)
    t1 = time.perf_counter()
    gpu = mp.evolve(Hc, ket("0"), mp.timegrid(0, 2*math.pi, 64), {"p1": P1})
    torch.cuda.synchronize()
    diff = float((gpu.expect["p1"].cpu() - chevron).abs().max())
    print(f"\nCUDA: {time.perf_counter() - t1:.2f} s against {cpu_time:.2f} s on the CPU, "
          f"max difference {diff:.0e}")
    assert gpu.expect["p1"].device.type == "cuda" and diff < 1e-12
    mp.set_default_device("cpu")
print("\nall checks passed")
