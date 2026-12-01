"""Stage 7: Gauss-Legendre quadrature and the Magnus Theta (magpy/magnus.py).

Expected values come from: numpy's Gauss-Legendre rule, polynomial integrals worked by hand,
dense commutators of kron-built matrices, Blanes et al. 2009 eq. (254) built with operator algebra,
the exact second Magnus term for a linear H (HANDOFF §5.7), and the dense reference solver
(tests/reference.py) for measured orders. Matrix exponentials and logarithms go through eigh,
never unbatched matrix_exp (DESIGN §12).

Run with -s to see the measured error tables.
"""

import math

import numpy as np
import pytest
import torch
from reference import convergence_order, propagator, standard_hamiltonians

from magpy import X, Y, Z, comm, get_device, pauli, set_default_device, sin, t
from magpy.magnus import (_comm_same_rows, first_moment, gauss_legendre, integral, nodes,
                          theta_magnus4_gl2, theta_magnus4_gl3, theta_midpoint)

C = torch.complex128
F = torch.float64
METHODS = {"midpoint": (theta_midpoint, 2),          # (Theta function, claimed order)
           "magnus4-gl2": (theta_magnus4_gl2, 4),
           "magnus4-gl3": (theta_magnus4_gl3, 4)}
T0, STEP = 0.3, 0.9          # an arbitrary step [T0, T0 + STEP], away from t = 0 where sin vanishes
TD = ["time_dependent", "coupled", "mixed"]   # standard Hamiltonians with a nonzero commutator term
_MAT = {(0, 0): torch.eye(2, dtype=C), (1, 0): torch.tensor([[0, 1], [1, 0]], dtype=C),
        (1, 1): torch.tensor([[0, -1j], [1j, 0]], dtype=C), (0, 1): torch.tensor([[1, 0], [0, -1]], dtype=C)}


def kron_masks(x, z, n):
    """Dense Pauli string from masks (bit q = qubit q), qubit 0 leftmost (D1), built with kron."""
    m = torch.ones(1, 1, dtype=C)
    for q in range(n):
        m = torch.kron(m, _MAT[(x >> q & 1, z >> q & 1)])
    return m


def expm_herm(a):
    """exp(-i a) for Hermitian a, through eigh."""
    w, v = torch.linalg.eigh(a)
    return (v * torch.exp(-1j * w)[..., None, :]) @ v.mH


def logm_unitary(u):
    """Theta with u = exp(-i Theta), for u near I. The eigenvectors come from the Hermitian
    (u - u^H)/2i = -sin(Theta), which is a function of Theta while its eigenvalues stay in
    (-pi/2, pi/2); the eigenvalues are the phases of the diagonal of V^H u V."""
    _, v = torch.linalg.eigh((u - u.mH) / 2j)
    lam = -torch.angle(torch.diagonal(v.mH @ u @ v, dim1=-2, dim2=-1))
    return (v * lam[..., None, :]) @ v.mH


# --- quadrature ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3])
def test_gauss_legendre_matches_numpy(n):
    x, w = np.polynomial.legendre.leggauss(n)            # nodes and weights on [-1, 1]
    c, b = gauss_legendre(n)
    assert c.dtype == F and b.dtype == F
    assert torch.allclose(c, torch.tensor((x + 1) / 2), rtol=0, atol=1e-15)
    assert torch.allclose(b, torch.tensor(w / 2), rtol=0, atol=1e-15)


def test_gauss_legendre_rejects_other_sizes():
    for n in (0, 4):
        with pytest.raises(ValueError):
            gauss_legendre(n)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_integral_is_exact_up_to_degree_2n_minus_1(n):
    # old bug 5: the helper returns exactly the integral it documents, with no physics factors
    a, tau, end = 0.7 - 0.4j, nodes(T0, STEP, n), T0 + STEP
    for d in range(2 * n + 1):
        exact = a * (end**(d + 1) - T0**(d + 1)) / (d + 1)
        err = abs(complex(integral(a * tau.to(C)**d, STEP)) - exact)
        if d <= 2 * n - 1:
            assert err < 1e-14, (d, err)
        else:
            assert err > 1e-6, (d, err)    # degree 2n is not exact, so the test can tell rules apart
    assert integral(torch.ones(2, 3, n, dtype=C), STEP).shape == (2, 3)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_first_moment_is_exact_up_to_degree_2n_minus_2(n):
    # int_{t0}^{t0+h} (tau - t0 - h/2) tau^d dtau, worked by hand
    a, tau, end, mid = 0.7 - 0.4j, nodes(T0, STEP, n), T0 + STEP, T0 + STEP / 2
    for d in range(2 * n):
        exact = a * ((end**(d + 2) - T0**(d + 2)) / (d + 2) - mid * (end**(d + 1) - T0**(d + 1)) / (d + 1))
        err = abs(complex(first_moment(a * tau.to(C)**d, STEP)) - exact)
        if d <= 2 * n - 2:
            assert err < 1e-14, (d, err)
        else:
            assert err > 1e-6, (d, err)
    # exactly zero for a constant: the offsets c_j - 1/2 are an exact +- pair (DESIGN §7.1)
    assert first_moment(torch.full((4, n), 0.37 - 1.3j, dtype=C), STEP).eq(0).all()


# --- Theta: closed forms ------------------------------------------------------------------------------

def test_comm_same_rows_matches_dense_commutator():
    x = torch.arange(4).repeat_interleave(4)               # all 16 Pauli strings on 2 qubits
    z = torch.arange(4).repeat(4)
    gen = torch.Generator().manual_seed(7)
    f = torch.randn(16, 2, dtype=C, generator=gen)          # batch of 2
    g = torch.randn(16, 2, dtype=C, generator=gen)
    px, pz, c = _comm_same_rows(x, z, f, g)
    got = torch.einsum("kb,kij->bij", c, pauli.dense(px, pz, 2))
    mats = torch.stack([kron_masks(int(a), int(b), 2) for a, b in zip(x, z)])
    fd, gd = torch.einsum("kb,kij->bij", f, mats), torch.einsum("kb,kij->bij", g, mats)
    assert torch.allclose(got, fd @ gd - gd @ fd, rtol=0, atol=1e-13)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", ["static", "static_commuting", "batched"])
def test_static_H_gives_h_times_H(method, name):
    H = standard_hamiltonians()[name]
    assert METHODS[method][0](H, T0, STEP).allclose(STEP * H, rtol=0, atol=1e-14)


@pytest.mark.parametrize("name", TD)
def test_midpoint_is_h_times_H_at_the_midpoint(name):
    H = standard_hamiltonians()[name]                       # HANDOFF §6.7
    assert theta_midpoint(H, T0, STEP).allclose(STEP * H(T0 + STEP / 2), rtol=0, atol=1e-14)


@pytest.mark.parametrize("name", TD)
def test_gl2_matches_blanes_254(name):
    # Theta = i Omega with Blanes eq. (254) and A = -iH: (h/2)(H1 + H2) + i (sqrt3 h^2/12)[H1, H2]
    H = standard_hamiltonians()[name]
    h1 = H(T0 + (0.5 - math.sqrt(3) / 6) * STEP)
    h2 = H(T0 + (0.5 + math.sqrt(3) / 6) * STEP)
    expected = STEP / 2 * (h1 + h2) + 1j * math.sqrt(3) * STEP**2 / 12 * comm(h1, h2)
    assert theta_magnus4_gl2(H, T0, STEP).allclose(expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("method", ["magnus4-gl2", "magnus4-gl3"])
def test_linear_H_gives_the_exact_second_magnus_term(method):
    # H = H0 + (tau - t_mid) H'. Omega_1 + Omega_2 = -i h H0 - (1/2) int int [H(t1), H(t2)] dt2 dt1, and
    # [H(t1), H(t2)] = (t2 - t1)[H0, H'] integrates to -(h^3/6)[H0, H'], so
    # Theta = h H0 + i (h^3/12)[H0, H'] (HANDOFF §5.7). Both quadratures are exact here.
    H = (1 + 2*t)*X(0) + (0.5 - t)*Y(0) + Z(0)*Z(1) + 0.3*t*Z(1)
    dH = 2*X(0) - Y(0) + 0.3*Z(1)
    h0 = H(T0 + STEP / 2)
    expected = STEP * h0 + 1j * STEP**3 / 12 * comm(h0, dH)
    assert METHODS[method][0](H, T0, STEP).allclose(expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_theta_is_hermitian_for_real_coefficients(method):
    hams = [standard_hamiltonians()[name] for name in TD]
    hams.append(torch.tensor([1.0, -2.5])*sin(t)*X(0) + Y(0) + Z(0)*Z(1))
    for H in hams:
        assert METHODS[method][0](H, T0, STEP).is_hermitian


@pytest.mark.parametrize("method", METHODS)
def test_batched_matches_each_member(method):
    fn = METHODS[method][0]
    amps = [1.0, -2.5]
    th = fn(torch.tensor(amps)*sin(t)*X(0) + Y(0) + Z(0)*Z(1), T0, STEP)
    assert th.batch_size == 2
    for b, a in enumerate(amps):
        single = fn(a*sin(t)*X(0) + Y(0) + Z(0)*Z(1), T0, STEP)
        assert torch.allclose(th.dense()[b], single.dense(), rtol=0, atol=1e-14)


# --- Theta: measured orders ---------------------------------------------------------------------------
# Ratio tolerance: within 10% of 2^p. Measured ratios were within 5% (the largest deviations are at
# h = 1/2, from higher-order terms), and 10% still separates order p from p - 1 (a factor of 2).

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", TD)
def test_theta_matches_dense_log_to_order_p_plus_1(method, name):
    # one step from T0: Theta - log(U_ref) = O(h^(p+1)), so the error falls 2^(p+1) per halving
    fn, p = METHODS[method]
    H = standard_hamiltonians()[name]
    n, t0 = H.min_qubits, torch.tensor(T0, dtype=F)

    def run(k):
        h = torch.tensor(1.0 / k, dtype=F)
        ref = logm_unitary(propagator(H, torch.stack([t0, t0 + h]), n)[1])
        return torch.linalg.matrix_norm(fn(H, t0, h).dense(n) - ref).max()

    conv = convergence_order(run, [2, 4, 8, 16, 32], 1.0)
    print(f"\n{method}, one step on {name}:\n{conv}")
    assert all(conv.fitted)
    assert all(abs(r / 2**(p + 1) - 1) < 0.1 for r in conv.ratios), conv


@pytest.mark.parametrize("method", METHODS)
def test_measured_order_on_sin_t_X_plus_Y(method):
    # old bug 1: Magnus-4 must fall 16x per halving of h on a time-dependent, non-commuting H (the
    # old code fell 4x). Theta is exponentiated exactly here, so only the Magnus error is measured.
    fn, p = METHODS[method]
    H = sin(t)*X(0) + Y(0)
    ref = propagator(H, torch.tensor([0.0, 2.0], dtype=F))[1, 0]

    def run(steps):
        times = torch.linspace(0, 2, steps + 1, dtype=F)
        u = torch.eye(2, dtype=C)
        for a, b in zip(times[:-1], times[1:]):
            u = expm_herm(fn(H, a, b - a).dense(1)) @ u
        return torch.linalg.matrix_norm(u - ref)

    conv = convergence_order(run, [4, 8, 16, 32, 64], 2.0)
    print(f"\n{method}, propagator error on sin(t)*X(0) + Y(0) over [0, 2]:\n{conv}")
    assert all(conv.fitted)
    assert all(abs(r / 2**p - 1) < 0.1 for r in conv.ratios), conv


# --- autograd and device ------------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_gradcheck_theta(method):
    fn = METHODS[method][0]
    t0, h = torch.tensor(0.3, dtype=F), torch.tensor(0.2, dtype=F)

    def f(a, w, b):
        return fn(a*sin(w*t)*X(0) + b*Y(0) + Z(0)*Z(1), t0, h).static_coeffs

    a = torch.tensor(0.7, dtype=F, requires_grad=True)
    w = torch.tensor(1.3, dtype=F, requires_grad=True)
    b = torch.tensor([0.4, -1.1], dtype=F, requires_grad=True)   # batched
    assert torch.autograd.gradcheck(f, (a, w, b))


@pytest.fixture
def restore_device():
    old = get_device()
    yield
    set_default_device(old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA to check Theta stays on the device")
def test_cuda_matches_cpu(restore_device):
    cpu = theta_magnus4_gl3(standard_hamiltonians()["coupled"], T0, STEP)
    set_default_device("cuda")
    th = theta_magnus4_gl3(standard_hamiltonians()["coupled"], torch.tensor(T0, dtype=F, device="cuda"),
                           torch.tensor(STEP, dtype=F, device="cuda"))
    assert th.coeffs.device.type == "cuda" and th.x.device.type == "cuda"
    assert torch.allclose(th.dense().cpu(), cpu.dense(), rtol=0, atol=1e-14)
