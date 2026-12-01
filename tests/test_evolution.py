"""Solver review (2026-12-01): evolve against references that share no code with magpy, and the
properties stages 9-10 did not test. Findings are written up in SOLVER_ISSUES.md.

The stage 9-10 tests measure against tests/reference.py, which builds its dense H from magpy's own
H.at and pauli.dense, over [0, 2] with |H| ~ 1-3. The references here do not use magpy:

- an exact closed form: a circularly driven qubit coupled to a second qubit, solved in the rotating
  frame, with kron-built matrices, at |H| T ~ 10;
- QuTiP's sesolve and mesolve (skipped if QuTiP is not installed).

Properties: time reversal, d<O>/dT from autograd against the Heisenberg equation, conservation,
gradients with respect to the time grid and the initial state, three qubits. Tests marked xfail
pin bugs listed in SOLVER_ISSUES.md; they are strict, so a fix makes them fail until the mark is
removed. Run with -s to see the error tables.
"""

import math

import numpy as np
import pytest
import torch
from reference import (convergence_order, density_error, evolve_ket, ket_error, random_ket,
                       random_rho)

import magpy as mp
from magpy import Ket, X, Y, Z, comm, cos, exp, ket, sin, t
from magpy.solver import STEPPERS

C = torch.complex128
F = torch.float64
ORDER = {"midpoint": 2, "magnus4-gl2": 4, "magnus4-gl3": 4}
_MAT = {"I": torch.eye(2, dtype=C), "X": torch.tensor([[0, 1], [1, 0]], dtype=C),
        "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=C), "Z": torch.tensor([[1, 0], [0, -1]], dtype=C)}


def kron(label):
    """Dense Pauli string, character i = qubit i = leftmost factor (D1)."""
    m = torch.ones(1, 1, dtype=C)
    for ch in label:
        m = torch.kron(m, _MAT[ch])
    return m


def expm_herm(a, s):
    """exp(-i s a) for Hermitian a, through eigh (DESIGN §12: no unbatched matrix_exp)."""
    w, v = torch.linalg.eigh(a)
    return (v * torch.exp(-1j * s * w)[..., None, :]) @ v.mH


def assert_order(conv, order):
    """As in test_solver.py: fitted slope within 0.1 of the order, last ratio within 5% of 2^p."""
    assert all(conv.fitted), conv
    assert abs(conv.slope - order) < 0.1, conv
    assert abs(conv.ratios[-1] - 2**order) < 0.05 * 2**order, conv


# ---- exact closed form: a circularly driven qubit -----------------------------------------------
# H(t) = (w0/2) Z0 + (Om/2)(cos(wt) X0 + sin(wt) Y0) + J Z0 Z1 + g X1.
# With R(t) = exp(-i w t Z0 / 2): R^dag (cos X0 + sin Y0) R = X0, and R commutes with Z0, Z0 Z1 and
# X1, so psi = R phi turns i psi' = H psi into i phi' = H_rot phi with the static
#     H_rot = ((w0 - w)/2) Z0 + (Om/2) X0 + J Z0 Z1 + g X1,
# giving U(T) = exp(-i w T Z0 / 2) exp(-i H_rot T) exactly, global phase included. H(t) does not
# commute with itself at different times, and the second qubit gets entangled through J.
W0, OM, W, J, G = 6.0, 2.0, 5.0, 0.7, 0.4
DRIVE = 0.5*W0*Z(0) + 0.5*OM*(cos(W*t)*X(0) + sin(W*t)*Y(0)) + J*Z(0)*Z(1) + G*X(1)
H_ROT = 0.5*(W0 - W)*kron("ZI") + 0.5*OM*kron("XI") + J*kron("ZZ") + G*kron("IX")
SPAN = 2.0  # |H| T ~ 10; the reference solver was only checked for |H| T <= ~4 (NOT_CHECKED.md)


def exact_drive(s):
    return expm_herm(kron("ZI"), 0.5 * W * s) @ expm_herm(H_ROT, s)


def test_closed_form_is_exact():
    """The closed form solves i U' = H U: a central difference at a few times, from dense H(t)."""
    for s in (0.3, 1.1, 1.9):
        e = 1e-4
        du = (exact_drive(s + e) - exact_drive(s - e)) / (2 * e)
        hs = (0.5*W0*kron("ZI") + 0.5*OM*(math.cos(W*s)*kron("XI") + math.sin(W*s)*kron("YI"))
              + J*kron("ZZ") + G*kron("IX"))
        assert torch.allclose(1j * du, hs @ exact_drive(s), atol=1e-6, rtol=0)  # O(e^2) ~ 1e-7


@pytest.mark.parametrize("method", list(STEPPERS))
def test_closed_form_ket_including_global_phase(method):
    psi0 = random_ket(2, seed=3)
    want = exact_drive(SPAN) @ psi0
    finals = {}

    def run(n):
        finals[n] = mp.evolve(DRIVE, Ket.from_dense(psi0), mp.timegrid(0, SPAN, n), method=method).final
        return ket_error(finals[n].data[0], want)

    conv = convergence_order(run, [16, 32, 64], SPAN)
    print(f"\nclosed form, ket, {method}:\n{conv}")
    # measured: midpoint 4.01, 4.00; magnus4-gl2 16.05, 16.01; magnus4-gl3 16.02, 16.00
    assert_order(conv, ORDER[method])
    assert abs(float(finals[64].norm()) - 1) < 1e-13


@pytest.mark.parametrize("method", list(STEPPERS))
def test_closed_form_density(method):
    rho0 = random_rho(2, seed=4)  # full rank, so every Pauli row is present
    u = exact_drive(SPAN)
    want = u @ rho0 @ u.mH
    finals = {}

    def run(n):
        finals[n] = mp.evolve(DRIVE, rho_op(rho0), mp.timegrid(0, SPAN, n), method=method).final
        return density_error(finals[n].op.dense(2), want)

    conv = convergence_order(run, [16, 32, 64], SPAN)
    print(f"\nclosed form, density, {method}:\n{conv}")
    assert_order(conv, ORDER[method])
    rho = finals[64]  # unitary splitting: trace and purity are kept to rounding
    assert abs(float(mp.trace(rho)) - 1) < 1e-13
    assert abs(float(mp.purity(rho)) - float(torch.trace(rho0 @ rho0).real)) < 1e-13
    assert rho.op.is_hermitian


def rho_op(m):
    """Pauli decomposition c_P = tr(P m) / 4 of a dense 2-qubit matrix."""
    out = 0
    for lab in (a + b for a in "IXYZ" for b in "IXYZ"):
        out = out + torch.einsum("ij,ji->", kron(lab), m) / 4 * mp.from_label(lab)
    return out


# ---- QuTiP --------------------------------------------------------------------------------------
# vern9 at atol 1e-14, rtol 1e-13 agrees with tests/reference.py to 7e-14 (sesolve) and 9e-14
# (mesolve) on this H (measured), far below the errors fitted here.

QUTIP_OPTS = {"atol": 1e-14, "rtol": 1e-13, "nsteps": 10**7, "method": "vern9"}


@pytest.mark.parametrize("kind", ["ket", "density"])
def test_matches_qutip(kind):
    qt = pytest.importorskip("qutip")
    sx, sy, sz, si = qt.sigmax(), qt.sigmay(), qt.sigmaz(), qt.qeye(2)
    # qt.tensor(A, B) puts A leftmost, as D1 does
    Hq = qt.QobjEvo([qt.tensor(sy, si) + 0.5*qt.tensor(sz, sz),
                     [qt.tensor(sx, si), lambda s: np.sin(s)],
                     [qt.tensor(si, sx), lambda s: 0.3*np.exp(-s)]])
    H = sin(t)*X(0) + Y(0) + 0.5*Z(0)*Z(1) + 0.3*exp(-t)*X(1)
    if kind == "ket":
        psi0 = random_ket(2, seed=5)
        out = qt.sesolve(Hq, qt.Qobj(psi0.numpy(), dims=[[2, 2], [1, 1]]), [0, SPAN], options=QUTIP_OPTS)
        want = torch.tensor(out.states[-1].full()[:, 0])
        state0, err = Ket.from_dense(psi0), lambda s: ket_error(s.data[0], want)
    else:
        rho0 = random_rho(2, seed=5)
        out = qt.mesolve(Hq, qt.Qobj(rho0.numpy(), dims=[[2, 2], [2, 2]]), [0, SPAN], options=QUTIP_OPTS)
        want = torch.tensor(out.states[-1].full())
        state0, err = rho_op(rho0), lambda s: density_error(s.op.dense(2), want)
    conv = convergence_order(lambda n: err(mp.evolve(H, state0, mp.timegrid(0, SPAN, n)).final),
                             [8, 16, 32], SPAN)
    print(f"\nQuTiP {kind}, magnus4-gl3:\n{conv}")
    assert_order(conv, 4)


# ---- three qubits -------------------------------------------------------------------------------

def chain(n):
    """Driven Ising chain: every qubit has its own drive phase, so no two X rows share a function."""
    H = 0
    for i in range(n):
        H = H + 0.7*sin(1.3*t + i)*X(i) + 0.4*Z(i)
    for i in range(n - 1):
        H = H + 0.5*Z(i)*Z(i + 1)
    return H


@pytest.mark.parametrize("method", list(STEPPERS))
def test_three_qubit_chain(method):
    """Qubit indices up to 2 in Theta's commutator rows (Z0 Y1, Y1 Z2, ...), against the reference."""
    H, psi0 = chain(3), random_ket(3, seed=1)
    want = evolve_ket(H, psi0, torch.tensor([0.0, SPAN], dtype=F))[-1]
    conv = convergence_order(
        lambda n: ket_error(mp.evolve(H, Ket.from_dense(psi0), mp.timegrid(0, SPAN, n), method=method)
                            .final.data[0], want), [8, 16, 32], SPAN)
    print(f"\nthree-qubit chain, ket, {method}:\n{conv}")
    # measured: midpoint 4.05, 4.01; magnus4-gl3 16.00, 16.00
    assert_order(conv, ORDER[method])
    grid = mp.timegrid(0, SPAN, 4)
    k = mp.evolve(H, Ket.from_dense(psi0), grid, method=method).final
    d = mp.evolve(H, Ket.from_dense(psi0).to_density(), grid, method=method).final
    assert torch.allclose(k.to_density().op.dense(3), d.op.dense(3), atol=1e-12, rtol=0)


# ---- properties ---------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["ket", "density"])
@pytest.mark.parametrize("method", list(STEPPERS))
def test_time_reversal(method, kind):
    """Every method is symmetric: Theta(t0 + h, -h) = -Theta(t0, h), and S2, S4 are palindromes, so
    stepping back over the same grid undoes the forward run to rounding (measured 7e-16). This also
    shows that a decreasing grid works, though the evolve docstring asks for increasing times."""
    H = sin(t)*X(0) + Y(1) + Z(0)*Z(1)
    s0 = Ket.from_dense(random_ket(2, seed=6))
    s0 = s0 if kind == "ket" else s0.to_density()
    fwd = mp.evolve(H, s0, mp.timegrid(0, SPAN, 8), method=method).final
    back = mp.evolve(H, fwd, mp.timegrid(SPAN, 0, 8), method=method).final
    if kind == "ket":
        assert ket_error(back.data, s0.data) < 1e-13
    else:
        assert density_error(back.op.dense(2), s0.op.dense(2)) < 1e-13


@pytest.mark.parametrize("method", list(STEPPERS))
def test_time_derivative_matches_heisenberg(method):
    """d<O>(T)/dT by autograd through a grid T*linspace(0, 1) converges to <i[H(T), O]>(T) at the
    method's order: gradients with respect to times are physically right, not only consistent."""
    H, O = sin(t)*X(0) + Y(0) + 0.5*Z(0)*Z(1), X(0) + 0.5*Z(0)*Y(1)
    end = 1.5

    def run(n):
        T = torch.tensor(end, dtype=F, requires_grad=True)
        res = mp.evolve(H, ket("0r"), T * torch.linspace(0, 1, n + 1, dtype=F), {"o": O}, method=method)
        (grad,) = torch.autograd.grad(res.expect["o"][-1], T)
        return abs(grad - res.final.expect(1j*comm(H(end), O)).detach())

    conv = convergence_order(run, [8, 16, 32], end)
    print(f"\nd<O>/dT against Heisenberg, {method}:\n{conv}")
    # measured: midpoint 3.95, 3.99; magnus4-gl2 15.88, 15.97; magnus4-gl3 15.87, 15.97
    assert_order(conv, ORDER[method])


@pytest.mark.parametrize("kind", ["ket", "density"])
@pytest.mark.parametrize("method", list(STEPPERS))
def test_gradcheck_with_respect_to_the_time_grid(method, kind):
    """Gradients through h and t0 into the Magnus nodes (NOT_CHECKED: only coefficient parameters
    were gradchecked before), for the end time alone and for every grid point."""
    H = 0.9*sin(1.7*t)*X(0) + 0.7*Y(0) + 0.4*Z(0)
    s0 = ket("r") if kind == "ket" else 0.5*(1 + 0.6*Z(0) + 0.3*X(0))

    def f(grid):
        return mp.evolve(H, s0, grid, {"x": X(0)}, method=method).expect["x"][-1]

    assert torch.autograd.gradcheck(lambda T: f(T * torch.linspace(0, 1, 4, dtype=F)),
                                    torch.tensor(1.3, dtype=F, requires_grad=True))
    assert torch.autograd.gradcheck(f, torch.tensor([0.0, 0.3, 0.7, 1.2], dtype=F, requires_grad=True))
    # a static H takes the split-with-scale-h path (stage 9)
    g = lambda T: mp.evolve(X(0) + 0.3*Z(0), s0, T * torch.linspace(0, 1, 3, dtype=F),
                            {"z": Z(0)}, method=method).expect["z"][-1]
    assert torch.autograd.gradcheck(g, torch.tensor(0.8, dtype=F, requires_grad=True))


def test_gradcheck_with_respect_to_the_initial_state():
    H, grid = sin(t)*X(0) + Y(0), mp.timegrid(0, 1, 3)

    def from_rho(r):
        rho = 0.5*(1 + r[0].to(C)*X(0) + r[1].to(C)*Z(0))
        return mp.evolve(H, rho, grid, {"y": Y(0)}).expect["y"][-1]

    def from_ket(a):
        psi = Ket.from_dense(torch.stack([torch.cos(a), torch.sin(a)]).to(C))
        return mp.evolve(H, psi, grid, {"y": Y(0)}).expect["y"][-1]

    assert torch.autograd.gradcheck(from_rho, torch.tensor([0.3, 0.5], dtype=F, requires_grad=True))
    assert torch.autograd.gradcheck(from_ket, torch.tensor(0.4, dtype=F, requires_grad=True))


def test_mismatched_batches_raise():
    H, grid = torch.tensor([1.0, 2.0])*X(0), mp.timegrid(0, 1, 2)
    with pytest.raises(ValueError, match="batch"):
        mp.evolve(H, 0.5 + torch.tensor([0.1, 0.2, 0.3])*Z(0), grid)
    with pytest.raises(ValueError, match="batch"):
        mp.evolve(H, Ket.from_dense(torch.eye(2, dtype=C)[[0, 1, 0]]), grid)
    with pytest.raises(ValueError, match="batch"):
        mp.evolve(H, 0.5*(1 + Z(0)), grid, {"o": torch.tensor([1.0, 2.0, 3.0])*Z(0)})


# ---- known bugs (SOLVER_ISSUES.md) ---------------------------------------------------------------

def _xfail_magnus4(reason):
    return [m if m == "midpoint" else pytest.param(m, marks=pytest.mark.xfail(strict=True, reason=reason))
            for m in STEPPERS]


@pytest.mark.parametrize("kind", ["ket", "density"])
@pytest.mark.parametrize("method", _xfail_magnus4(
    "SOLVER_ISSUES.md #2: a zero-length step divides by h in Theta = F + (i/h)[F, G], giving NaN"))
def test_repeated_time_is_a_zero_length_step(method, kind):
    """Concatenating two grids repeats their shared end point. A step of length 0 is the identity, so
    the result must equal the run on the grid without the repeat."""
    H = sin(t)*X(0) + Y(0)
    s0 = ket("0") if kind == "ket" else 0.5*(1 + Z(0))
    dup = torch.cat([mp.timegrid(0, 1, 4), mp.timegrid(1, 2, 4)])
    once = torch.cat([mp.timegrid(0, 1, 4), mp.timegrid(1, 2, 4)[1:]])
    a = mp.evolve(H, s0, dup, {"z": Z(0)}, method=method).expect["z"]
    b = mp.evolve(H, s0, once, {"z": Z(0)}, method=method).expect["z"]
    assert torch.allclose(torch.cat([a[:5], a[6:]]), b, atol=1e-14, rtol=0)


# The NaN arrives in one step of [0.5, 0.75]: the node times there exceed 0.5.
NAN_H = (lambda s: torch.where(s > 0.5, torch.nan, 1.0))*X(0) + Y(0)


def test_nan_in_H_reaches_a_ket():
    res = mp.evolve(NAN_H, ket("0"), mp.timegrid(0, 1, 4), {"z": Z(0)})
    assert res.expect["z"][-1].isnan()


@pytest.mark.xfail(strict=True, reason="SOLVER_ISSUES.md #1: DensityState.rotate prunes with "
                   "`2**N * |c| > tol`, which is False for NaN, so NaN rows are silently dropped")
def test_nan_in_H_reaches_a_density_state():
    res = mp.evolve(NAN_H, 0.5*(1 + Z(0)), mp.timegrid(0, 1, 4), {"z": Z(0)})
    assert res.expect["z"][-1].isnan()  # today: 0.0, from the maximally mixed state 0.5*I
