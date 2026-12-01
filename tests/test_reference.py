"""Stage 6: the dense reference solver and convergence harness (tests/reference.py).

Exact solutions are built here from kron-built matrices and matrix_exp: static H, commuting
time-dependent H (U = exp(-i int H)), and an identity term (a pure global phase). The harness is
checked on synthetic errors and on the plain midpoint rule, whose order 2 is a known fact.
"""

import math

# Exact-solution tolerance. For static H the midpoint rule is exact, so what remains is rounding:
# thousands of matrix_exp steps, amplified by 5/3 in the Richardson combination. Measured up to
# 1.5e-12 (2*Z0 + 3*Z0*Z1 at t = 2), so 5e-12. The convergence fit floor (1e-10) stays well above it.
EXACT_TOL = 5e-12

import pytest
import torch
from reference import (convergence_order, density_error, evolve_density, evolve_ket, ket_error,
                       midpoint_product, propagator, random_ket, random_rho, standard_hamiltonians)

from magpy import I, X, Y, Z, exp, sin, t

C = torch.complex128
F = torch.float64
_MAT = {"I": torch.eye(2, dtype=C), "X": torch.tensor([[0, 1], [1, 0]], dtype=C),
        "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=C), "Z": torch.tensor([[1, 0], [0, -1]], dtype=C)}


def kron(label):
    m = torch.ones(1, 1, dtype=C)
    for ch in label:
        m = torch.kron(m, _MAT[ch])
    return m


def expm(a):
    """matrix_exp through its batched path. On torch 2.10 the unbatched (and batch-of-one) path of
    complex128 matrix_exp is inaccurate for small norms (up to 2e-11 at norm 3e-2); the batched
    path is accurate. See test_unbatched_matrix_exp_is_inaccurate."""
    return torch.linalg.matrix_exp(torch.stack([a, a]))[0]


TIMES = torch.tensor([0.0, 0.3, 1.0, 2.0], dtype=F)


def test_static_exact():
    h = kron("X") + kron("Y")
    exact = torch.stack([expm(-1j*float(s)*h) for s in TIMES])
    assert density_error(propagator(X(0) + Y(0), TIMES)[:, 0], exact) < EXACT_TOL
    rho0 = random_rho(1)
    rho = evolve_density(X(0) + Y(0), rho0, TIMES)
    assert rho.shape == (4, 2, 2) and density_error(rho, exact @ rho0 @ exact.mH) < EXACT_TOL


def test_commuting_time_dependent_exact():
    # H = sin(t) Z0 + exp(-t) Z1 commutes with itself at all times: U(t) = exp(-i int_0^t H)
    times = torch.tensor([0.0, 0.25, 1.7, 3.0, 3.1], dtype=F)       # non-uniform grid
    exact = torch.stack([expm(-1j*((1 - math.cos(s))*kron("ZI") + (1 - math.exp(-s))*kron("IZ")))
                         for s in times.tolist()])
    psi0 = random_ket(2)
    psi = evolve_ket(sin(t)*Z(0) + exp(-t)*Z(1), psi0, times)
    assert psi.shape == (5, 4) and ket_error(psi, exact @ psi0) < EXACT_TOL


def test_static_commuting_and_batched_exact():
    u = propagator(2*Z(0) + 3*Z(0)*Z(1), TIMES)[:, 0]
    h = 2*kron("ZI") + 3*kron("ZZ")
    assert density_error(u, torch.stack([expm(-1j*float(s)*h) for s in TIMES])) < EXACT_TOL
    rho0 = random_rho(1, seed=1)
    rho = evolve_density(torch.tensor([1.0, 2.0])*X(0) + Y(0), rho0, TIMES)
    assert rho.shape == (4, 2, 2, 2)
    for b, w in enumerate((1.0, 2.0)):
        ub = torch.stack([expm(-1j*float(s)*(w*kron("X") + kron("Y"))) for s in TIMES])
        assert density_error(rho[:, b], ub @ rho0 @ ub.mH) < EXACT_TOL


def test_ket_keeps_global_phase():
    # D11: an identity term is a pure phase exp(-0.7 i t)
    psi0 = random_ket(1)
    psi = evolve_ket(0.7*I + X(0), psi0, TIMES)
    exact = torch.stack([math.e**(-0.7j*s)*expm(-1j*s*kron("X")) @ psi0 for s in TIMES.tolist()])
    assert ket_error(psi, exact) < EXACT_TOL


def test_ket_and_density_agree():
    psi0 = random_ket(2, seed=3)
    h = sin(t)*X(0) + Y(1) + Z(0)*Z(1)
    psi = evolve_ket(h, psi0, TIMES)
    rho = evolve_density(h, torch.outer(psi0, psi0.conj()), TIMES)
    assert density_error(rho, psi[:, :, None] * psi[:, None, :].conj()) < 1e-13


@pytest.mark.parametrize("name", ["time_dependent", "coupled", "mixed"])
def test_reference_accuracy(name):
    # Halving the fine step changes the result by no more than the rounding floor (EXACT_TOL; the
    # finer run has more rounding, measured 1.2e-12). That is far below the fit floor of 1e-10 and
    # the errors stages 7-9 measure (Magnus-4 at h = 2**-6 is ~3e-9 on time_dependent, HANDOFF §5.7).
    h = standard_hamiltonians()[name]
    times = torch.tensor([0.0, 2.0], dtype=F)
    diff = density_error(propagator(h, times), propagator(h, times, h_fine=5e-4))
    assert diff < EXACT_TOL, f"{name}: {diff:.2e}"


def test_propagator_is_unitary():
    u = propagator(standard_hamiltonians()["coupled"], TIMES)
    assert density_error(u @ u.mH, torch.eye(4, dtype=C).expand_as(u)) < 1e-12


@pytest.mark.parametrize("name", ["time_dependent", "mixed"])
def test_harness_measures_midpoint_order_two(name):
    # The plain exponential midpoint rule is second order: error ratio ~4 per halving.
    h = standard_hamiltonians()[name]
    t0, t1 = torch.tensor(0.0, dtype=F), torch.tensor(2.0, dtype=F)
    rho0 = random_rho(1)
    ref = evolve_density(h, rho0, torch.stack([t0, t1]))[-1]

    def run(n):
        u = midpoint_product(h, t0, t1, n, 1)[0]
        return density_error(u @ rho0 @ u.mH, ref)

    c = convergence_order(run, [8, 16, 32, 64, 128], span=2.0)
    print(name, c, sep="\n")
    assert all(3.8 < r < 4.2 for r in c.ratios), c
    assert abs(c.slope - 2) < 0.05, c


def test_convergence_order_synthetic():
    steps = [4, 8, 16, 32, 64, 128]
    errs = {n: 3*(2.0/n)**4 for n in steps[:-1]} | {128: 1e-12}      # order 4, then a floor
    c = convergence_order(errs.__getitem__, steps, span=2.0)
    assert c.fitted == [True, True, True, True, True, False]
    assert abs(c.slope - 4) < 1e-12 and all(abs(r - 16) < 1e-9 for r in c.ratios[:4])
    with pytest.raises(ValueError):
        convergence_order(lambda n: 1e-14, steps, span=2.0)


def test_times_must_be_float64():  # old bug 15
    with pytest.raises(TypeError):
        propagator(X(0), torch.tensor([0.0, 1.0]))


def test_standard_hamiltonians():
    hs = standard_hamiltonians()
    assert len(hs) == 7
    assert not hs["time_dependent"].is_static and not hs["coupled"].is_static
    assert hs["static"].is_static and not hs["static"].is_commuting
    assert hs["static_commuting"].is_commuting and hs["batched"].batch_size == 2
    assert hs["mixed"].n_terms == 2 and not hs["mixed"].is_static


def test_midpoint_product_matches_sequential_loop():
    # Independent of H.at, pauli.dense and the pairwise reduction: a plain loop with kron-built H.
    # Non-commuting and time-dependent, so a reversed product order would show.
    def h(s):
        return math.sin(s)*kron("XI") + kron("IY") + kron("ZZ")

    n, t1 = 300, 2.0
    u = torch.eye(4, dtype=C)
    for k in range(n):
        u = expm(-1j*(t1/n)*h((k + 0.5)*t1/n)) @ u
    got = midpoint_product(standard_hamiltonians()["coupled"], torch.tensor(0.0, dtype=F),
                           torch.tensor(t1, dtype=F), n, 2)[0]
    assert density_error(got, u) < EXACT_TOL


@pytest.mark.parametrize("theta", [7e-3, 1e-2, 3e-2])
def test_unbatched_matrix_exp_is_inaccurate(theta):
    # Documents the torch 2.10 behaviour that the reference (eigh) and `expm` above work around.
    # If this starts failing because the unbatched path became accurate, torch has fixed it and
    # the workarounds can go (record it in DESIGN Status).
    m = 0.6*kron("X") + 0.8*kron("Y")
    exact = math.cos(theta)*kron("I") - 1j*math.sin(theta)*m
    assert (expm(-1j*theta*m) - exact).abs().max() < 1e-15
    assert (torch.linalg.matrix_exp(-1j*theta*m) - exact).abs().max() > 1e-14
