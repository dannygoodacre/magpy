"""Stage 8: DensityState.rotate and S2/S4 splitting (magpy/states.py, magpy/splitting.py).

Expected values come from dense matrices built here with kron: single rotations from the exact
closed form exp(-i theta P) = cos(theta) I - i sin(theta) P (P^2 = I), and the exponential of a
fixed Theta through eigh, never unbatched matrix_exp (DESIGN §12). Splitting orders are measured
with tests/reference.convergence_order.

Run with -s to see the measured error tables.
"""

import itertools
import math

import pytest
import torch
from reference import convergence_order, random_rho

from magpy import X, Y, Z, comm, expect, from_label, get_device, set_default_device
from magpy.splitting import S4_P, s2, s4
from magpy.states import DensityState

C = torch.complex128
F = torch.float64
_MAT = {"I": torch.eye(2, dtype=C), "X": torch.tensor([[0, 1], [1, 0]], dtype=C),
        "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=C), "Z": torch.tensor([[1, 0], [0, -1]], dtype=C)}


def kron(label):
    """Dense Pauli string, character i = qubit i = leftmost factor (D1)."""
    m = torch.ones(1, 1, dtype=C)
    for ch in label:
        m = torch.kron(m, _MAT[ch])
    return m


def labels(n):
    return ["".join(p) for p in itertools.product("IXYZ", repeat=n)]


def to_state(m, n):
    """DensityState from a dense [D, D] or [B, D, D] matrix: c_P = tr(P m) / 2**n."""
    op = None
    for lab in labels(n):
        c = torch.einsum("ij,...ji->...", kron(lab), m) / 2**n
        op = c*from_label(lab) if op is None else op + c*from_label(lab)
    return DensityState(op, n)


def pauli_rot(label, theta):
    """exp(-i theta P), exact closed form; theta float or [B] tensor -> [D, D] or [B, D, D]."""
    p = kron(label)
    th = torch.as_tensor(theta, dtype=F)[..., None, None]
    return torch.cos(th) * torch.eye(len(p), dtype=C) - 1j * torch.sin(th) * p


def conj(u, rho):
    return u @ rho @ u.mH


def masks(label):
    op = from_label(label)
    return op.x[0], op.z[0]


def theta_c(v):
    return torch.as_tensor(v, dtype=F).to(C)


# ---- rotate ------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3])
def test_rotate_matches_dense_conjugation(n):
    g = torch.Generator().manual_seed(n)
    rho = random_rho(n, seed=n)
    state = to_state(rho, n)
    labs = labels(n) if n < 3 else [labels(3)[i] for i in torch.randperm(64, generator=g)[:20]]
    for lab in labs:
        th = float(torch.rand(1, generator=g, dtype=F)) * 4 - 2
        got = state.rotate(*masks(lab), theta_c(th)).op.dense(n)
        assert torch.allclose(got, conj(pauli_rot(lab, th), rho), atol=1e-13, rtol=0), lab


def test_rotate_preserves_trace_and_purity():
    n, g = 3, torch.Generator().manual_seed(7)
    rho = random_rho(n, seed=3)
    state = to_state(rho, n)
    tr0, pur0 = torch.trace(rho), torch.trace(rho @ rho)
    for _ in range(60):
        lab = labels(n)[int(torch.randint(1, 64, (1,), generator=g))]
        state = state.rotate(*masks(lab), theta_c(float(torch.randn(1, generator=g, dtype=F))))
    d = state.op.dense(n)
    assert abs(torch.trace(d) - tr0) < 1e-13
    assert abs(torch.trace(d @ d) - pur0) < 1e-13


def test_identity_rotation_leaves_rho_unchanged():  # D11, density path
    state = to_state(random_rho(2, seed=1), 2)
    out = state.rotate(*masks("II"), theta_c(0.8))
    assert torch.equal(out.op.x, state.op.x) and torch.equal(out.op.z, state.op.z)
    assert torch.equal(out.op.coeffs, state.op.coeffs)


def test_rotate_batching():
    rho = random_rho(2, seed=2)
    state = to_state(rho, 2)
    th = torch.tensor([0.3, -1.1], dtype=F)
    out = state.rotate(*masks("XY"), th.to(C))
    assert out.batch_size == 2 and state.rotate(*masks("XY"), theta_c([0.3])).batch_size == 1
    assert state.rotate(*masks("XY"), theta_c(0.3)).batch_size is None
    assert torch.allclose(out.op.dense(2), conj(pauli_rot("XY", th), rho), atol=1e-13, rtol=0)
    # batched rho with batched theta: each member against its own dense conjugation
    rhos = torch.stack([rho, random_rho(2, seed=5)])
    out = to_state(rhos, 2).rotate(*masks("ZX"), th.to(C))
    assert torch.allclose(out.op.dense(2), conj(pauli_rot("ZX", th), rhos), atol=1e-13, rtol=0)
    with pytest.raises(ValueError):
        to_state(rhos, 2).rotate(*masks("ZX"), theta_c([0.1, 0.2, 0.3]))


def test_pruning_and_rule_4():
    # e^{-i pi/4 X} Z e^{+i pi/4 X} = -Y: the Z row is left with cos(pi/2)/2 ~ 3e-17 and is pruned
    state = DensityState(0.5*(1 + Z(0)), 1)
    out = state.rotate(*masks("X"), theta_c(math.pi / 4))
    assert out.op.allclose(0.5*(1 - Y(0)), atol=1e-15)
    assert out.op.n_terms == 2
    th = theta_c(math.pi / 4).requires_grad_()  # gradients on: nothing is pruned (rule 4)
    assert state.rotate(*masks("X"), th).op.n_terms == 3


def test_gradcheck_rotate():
    state = to_state(random_rho(2, seed=4), 2)
    obs = 0.7*X(0) + 0.2*Y(0)*Z(1) - 0.5*Z(1)

    def f(th):  # real [2] -> real []
        s = state.rotate(*masks("XZ"), th[0].to(C))
        return expect(s.rotate(*masks("YI"), th[1].to(C)), obs)

    assert torch.autograd.gradcheck(f, torch.tensor([0.4, -0.9], dtype=F, requires_grad=True))


# ---- splitting: the exact sequence -------------------------------------------------------------

class Recorder:
    """A stand-in State that records every rotate call; splitting must use only the protocol."""

    def __init__(self, calls=None):
        self.calls = [] if calls is None else calls
        self.n_qubits, self.batch_size = 2, None

    def rotate(self, x, z, theta):
        self.calls.append((int(x), int(z), complex(theta)))
        return Recorder(self.calls)


THETA = 0.3*Z(0) + 0.5*X(0) - 0.2*Y(0)*Z(1)  # canonical rows: (0,1) Z0, (1,0) X0, (1,3) Y0Z1


def test_s2_sequence():
    calls = s2(Recorder(), THETA, 0.8).calls
    want = [(0, 1, 0.12), (1, 0, 0.2), (1, 3, -0.16), (1, 0, 0.2), (0, 1, 0.12)]
    assert [c[:2] for c in calls] == [w[:2] for w in want]
    assert all(abs(c[2] - w[2]) < 1e-16 for c, w in zip(calls, want))
    assert [c[:2] for c in s2(Recorder(), 0.4*X(0), 1.0).calls] == [(1, 0)]
    assert s2(Recorder(), 0.4*X(0), 1.0).calls[0][2] == 0.4 + 0j  # K = 1: one full step
    assert s2(Recorder(), comm(X(0), X(0))).calls == []          # K = 0: nothing to do


def test_s4_sequence():
    calls = s4(Recorder(), THETA, 0.8).calls
    assert len(calls) == 25
    p = 1 / (4 - 4 ** (1 / 3))
    assert S4_P == pytest.approx(p, rel=1e-15) and 1 - 4 * S4_P < 0
    for j, s in enumerate((p, p, 1 - 4 * p, p, p)):
        sweep = s2(Recorder(), THETA, 0.8 * s).calls
        assert all(c[:2] == w[:2] and abs(c[2] - w[2]) < 1e-16 for c, w in zip(calls[5*j:5*j+5], sweep))


# ---- splitting against dense matrices ----------------------------------------------------------

def dense_s2(terms, s):
    """Dense S2 operator for Theta = sum c_k P_k: E_0(s/2) ... E_{K-1}(s) ... E_0(s/2) as a product,
    built by applying the factors in order (later factors on the left)."""
    seq = [(lab, c * s / 2) for lab, c in terms[:-1]]
    seq = seq + [(terms[-1][0], terms[-1][1] * s)] + seq[::-1]
    u = torch.eye(len(kron(terms[0][0])), dtype=C)
    for lab, th in seq:
        u = pauli_rot(lab, th) @ u
    return u


TERMS = [("IZ", 0.31), ("XI", 0.47), ("YZ", 0.62), ("XY", -0.23)]  # canonical row order of Theta


def theta_op(terms):
    out = None
    for lab, c in terms:
        out = c*from_label(lab) if out is None else out + c*from_label(lab)
    return out


def test_s2_and_s4_match_dense_products():
    rho = random_rho(2, seed=6)
    theta = theta_op(TERMS)
    assert [(int(a), int(b)) for a, b in zip(theta.x, theta.z)] == [
        (int(from_label(lab).x[0]), int(from_label(lab).z[0])) for lab, _ in TERMS]  # order as listed
    u2 = dense_s2(TERMS, 0.9)
    got = s2(to_state(rho, 2), theta, 0.9).op.dense(2)
    assert torch.allclose(got, conj(u2, rho), atol=1e-13, rtol=0)
    u4 = torch.eye(4, dtype=C)
    for s in (S4_P, S4_P, 1 - 4 * S4_P, S4_P, S4_P):
        u4 = dense_s2(TERMS, 0.9 * s) @ u4
    got = s4(to_state(rho, 2), theta, 0.9).op.dense(2)
    assert torch.allclose(got, conj(u4, rho), atol=1e-13, rtol=0)


@pytest.mark.parametrize("split", [s2, s4])
def test_splitting_is_symmetric(split):
    """A symmetric method satisfies S(-s) S(s) = I; a non-palindromic sequence would not."""
    rho = random_rho(2, seed=8)
    state = split(split(to_state(rho, 2), theta_op(TERMS), 0.7), theta_op(TERMS), -0.7)
    assert torch.allclose(state.op.dense(2), rho, atol=1e-13, rtol=0)


def expm_herm(a):
    w, v = torch.linalg.eigh(a)
    return (v * torch.exp(-1j * w)[..., None, :]) @ v.mH


@pytest.mark.parametrize("split, order", [(s2, 2), (s4, 4)])
def test_measured_order_for_fixed_theta(split, order):
    """n steps of S(Theta = (T/n) A) against exp(-i T A) rho exp(+i T A), T = 1: global order."""
    rho, span = random_rho(2, seed=9), 1.0
    a = theta_op(TERMS)
    exact = conj(expm_herm(span * a.dense(2)), rho)

    def run(n):
        state = to_state(rho, 2)
        for _ in range(n):
            state = split(state, a, span / n)
        return torch.linalg.matrix_norm(state.op.dense(2) - exact)

    conv = convergence_order(run, [2, 4, 8, 16, 32, 64], span)
    print(f"\n{split.__name__}:\n{conv}")
    assert abs(conv.slope - order) < 0.05
    assert all(abs(r - 2**order) < 0.05 * 2**order for r in conv.ratios[-3:] if r == r)


def test_gradcheck_s4():
    rho = to_state(random_rho(1, seed=10), 1)

    def f(c):  # Theta = c0 X + c1 Y + c2 Z with real c
        theta = c[0].to(C)*X(0) + c[1].to(C)*Y(0) + c[2].to(C)*Z(0)
        return expect(s4(rho, theta, 0.5), X(0) + 0.3*Z(0))

    assert torch.autograd.gradcheck(f, torch.tensor([0.4, -0.3, 0.8], dtype=F, requires_grad=True))


@pytest.fixture
def restore_device():
    d = get_device()
    yield
    set_default_device(d)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_matches_cpu(restore_device):
    rho = random_rho(2, seed=11)
    cpu = s4(to_state(rho, 2), theta_op(TERMS), 0.6).op.dense(2)
    set_default_device("cuda")
    gpu = s4(to_state(rho, 2), theta_op(TERMS), 0.6)
    assert gpu.op.coeffs.device.type == "cuda"
    assert torch.allclose(gpu.op.dense(2).cpu(), cpu, atol=1e-13, rtol=0)
