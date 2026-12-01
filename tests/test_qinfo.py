"""Stage 5: quantum-information functions (magpy.qinfo, DensityState.expect, as_state, pauli.overlap).

References are dense matrices built here with torch.kron, analytic results for pure, diagonal and
single-qubit states, and an independent fidelity formula (eigenvalues of the non-Hermitian rho sigma).
Operators are built from dense matrices by Pauli decomposition in the test (`to_op`).
"""

import itertools
import math

import pytest
import torch

import magpy as mp
from magpy import I, X, Y, Z, from_label, sin, t
from magpy.operators import REAL_RTOL, Operator
from magpy.states import DensityState, as_state

C = torch.complex128
F = torch.float64
_MAT = {
    "I": torch.eye(2, dtype=C),
    "X": torch.tensor([[0, 1], [1, 0]], dtype=C),
    "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=C),
    "Z": torch.tensor([[1, 0], [0, -1]], dtype=C),
}


def kron(label):
    m = torch.ones(1, 1, dtype=C)
    for ch in label:
        m = torch.kron(m, _MAT[ch])
    return m


def labels(n):
    return ["".join(p) for p in itertools.product("IXYZ", repeat=n)]


def to_op(m, n):
    """Pauli decomposition c_P = tr(P m) / 2**n of a dense [D, D] or [B, D, D] matrix."""
    op = None
    for lab in labels(n):
        c = torch.einsum("ij,...ji->...", kron(lab), m) / 2**n
        op = c*from_label(lab) if op is None else op + c*from_label(lab)
    return op


def rand_rho(n, g, batch=()):
    a = torch.randn(*batch, 2**n, 2**n, dtype=C, generator=g)
    r = a @ a.mH
    return r / torch.einsum("...ii->...", r)[..., None, None]


def rand_ket(n, g):
    v = torch.randn(2**n, dtype=C, generator=g)
    return v / torch.linalg.vector_norm(v)


def proj(v):
    return torch.outer(v, v.conj())


def close(a, b, tol=1e-12):
    b = b.to(a.dtype) if isinstance(b, torch.Tensor) else torch.as_tensor(b, dtype=a.dtype)
    return a.shape == b.shape and torch.allclose(a, b, rtol=0, atol=tol)


@pytest.fixture
def g():
    return torch.Generator().manual_seed(0)


# --- pauli.overlap -----------------------------------------------------------------------------

def test_overlap_matches_dict(g):
    from magpy import pauli
    x1, z1 = torch.tensor([0, 1, 3, 1]), torch.tensor([0, 2, 1, 2])   # row (1, 2) repeated
    x2, z2 = torch.tensor([3, 1, 5]), torch.tensor([1, 2, 0])
    c1, c2 = torch.randn(4, 2, dtype=C, generator=g), torch.randn(3, 1, dtype=C, generator=g)
    ref = c1[2]*c2[0] + (c1[1] + c1[3])*c2[1]
    assert close(pauli.overlap(x1, z1, c1, x2, z2, c2), ref)
    e = torch.tensor([], dtype=torch.int64)
    assert close(pauli.overlap(e, e, torch.zeros(0, 1, dtype=C), x2, z2, c2), torch.zeros(1))


# --- trace, expect, inner, purity ----------------------------------------------------------------

def test_trace(g):
    rho = to_op(rand_rho(2, g), 2)
    tr = mp.trace(rho)
    assert tr.dtype == F and close(tr, 1.0)
    assert close(mp.trace(2*X(0) + 3, n_qubits=2), 12.0)
    assert close(mp.trace(X(0)), 0.0)
    ct = mp.trace(1j*I + X(0))
    assert ct.dtype == C and close(ct, 2j)
    assert mp.trace(torch.tensor([1.0, 2.0])*I).shape == (2,)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_expect_matches_dense(n, g):
    rd = rand_rho(n, g)
    od = to_op(rand_rho(n, g), n).dense(n)            # Hermitian observable
    rho, o = to_op(rd, n), to_op(od, n)
    e = mp.expect(rho, o)
    assert e.dtype == F and close(e, torch.trace(rd @ od).real)
    oc = o + 0.3j*from_label("X" + "I"*(n - 1))       # non-Hermitian: complex (D6)
    e = mp.expect(rho, oc)
    assert e.dtype == C and close(e, torch.trace(rd @ oc.dense(n)))


def test_expect_includes_coefficient_and_system_size():
    # old bug 7: the state's coefficient counts; old bug 17: N is the system's, not the operators'
    assert close(mp.expect(0.3*X(0), X(0)), 0.3*2)
    assert close(mp.expect(0.3*X(0), X(0), n_qubits=3), 0.3*8)
    # documented normalisations (D5): tr over N qubits of 0.5(1 + X0) times X0
    rho = 0.5*(1 + X(0))
    assert close(mp.expect(rho, X(0)), torch.trace(0.5*(kron("I") + kron("X")) @ kron("X")).real)
    assert close(mp.expect(rho, X(0), n_qubits=2),
                 torch.trace(0.5*(kron("II") + kron("XI")) @ kron("XI")).real)
    assert close(mp.expect(rho, X(0), n_qubits=2), 2.0)
    assert close(mp.expect(0.25*(1 + Z(0))*(1 + Z(1)), Z(1)), 1.0)    # N = 2 from the state


def test_expect_hermitian_products_are_real(g):
    # Products of three or more operators leave ~1e-16 imaginary parts; D6 uses a relative tolerance
    a = to_op(rand_rho(3, g), 3)
    b = to_op(rand_rho(3, g), 3)
    o = a*b*a
    assert o.is_hermitian
    rd = rand_rho(3, g)
    e = mp.expect(to_op(rd, 3), o)
    assert e.dtype == F and close(e, torch.trace(rd @ a.dense() @ b.dense() @ a.dense()).real)
    assert not (X(0) + 1e3*REAL_RTOL*1j*Y(0)).is_hermitian       # a real imaginary part is kept


def test_expect_batched(g):
    rd = rand_rho(2, g, batch=(3,))
    rho = to_op(rd, 2)
    assert rho.batch_size == 3
    o = Z(0)*X(1) + 0.5*Y(1)
    od = o.dense(2)
    e = mp.expect(rho, o)
    assert e.shape == (3,) and close(e, torch.einsum("bij,ji->b", rd, od).real)
    ob = torch.tensor([1.0, 2.0, 3.0])*Z(0)
    assert close(mp.expect(rho, ob), torch.tensor([1.0, 2.0, 3.0], dtype=F)*torch.einsum(
        "bij,ji->b", rd, kron("ZI")).real)
    with pytest.raises(ValueError):
        mp.expect(rho, torch.ones(2)*X(0))


def test_expect_errors_and_states(g):
    rho = DensityState(0.5*(1 + Z(0)), 2)
    assert close(mp.expect(rho, Z(0)), 2.0) and close(rho.expect(Z(0)), 2.0)
    with pytest.raises(ValueError):
        mp.expect(rho, Z(0), n_qubits=3)
    with pytest.raises(ValueError):
        mp.expect(rho, Z(2))                                    # observable outside the state
    with pytest.raises(TypeError):
        mp.expect(rho, sin(t)*X(0))
    with pytest.raises(ValueError):
        mp.expect(X(2), X(0), n_qubits=2)                       # n_qubits below the inferred 3
    with pytest.raises(TypeError):
        mp.expect("rho", X(0))


def test_inner(g):
    ad = torch.randn(4, 4, dtype=C, generator=g)
    bd = torch.randn(4, 4, dtype=C, generator=g)
    v = mp.inner(to_op(ad, 2), to_op(bd, 2))
    assert v.dtype == C and close(v, torch.trace(ad.mH @ bd))
    assert close(mp.inner(X(0), 1j*X(0)), 2j)


def test_purity(g):
    rd = rand_rho(2, g)
    p = mp.purity(to_op(rd, 2))
    assert p.dtype == F and close(p, torch.trace(rd @ rd).real)
    assert close(mp.purity(to_op(proj(rand_ket(3, g)), 3)), 1.0)
    assert close(mp.purity(I/8, n_qubits=3), 1/8)


# --- partial trace -------------------------------------------------------------------------------

def dense_ptrace(m, n, keep):
    letters = "abcdefghijklmnopqrstuvwxyz"
    row, col = list(letters[:n]), list(letters[n:2*n])
    for q in range(n):
        if q not in keep:
            col[q] = row[q]
    out = "".join(row[q] for q in keep) + "".join(col[q] for q in keep)
    r = torch.einsum("".join(row) + "".join(col) + "->" + out, m.reshape([2]*(2*n)))
    return r.reshape(2**len(keep), 2**len(keep))


@pytest.mark.parametrize("keep", [[0], [2], [0, 2], [2, 0], [1, 0], [0, 1, 2], [2, 0, 1]])
def test_ptrace_matches_dense(keep, g):
    rd = rand_rho(3, g)
    r = mp.ptrace(to_op(rd, 3), keep)
    assert isinstance(r, Operator)
    assert close(r.dense(len(keep)), dense_ptrace(rd, 3, keep))


def test_ptrace_types_and_size():
    rho = DensityState(0.25*(1 + Z(0))*(1 + X(1)), 3)
    r = mp.ptrace(rho, [1])
    assert isinstance(r, DensityState) and r.n_qubits == 1
    assert close(r.op.dense(1), dense_ptrace(rho.op.dense(3), 3, [1]))
    # the 2**k factor follows the system size (D5)
    assert mp.ptrace(0.5*(1 + Z(0)), [0]).allclose(0.5*(1 + Z(0)))
    assert mp.ptrace(0.5*(1 + Z(0)), [0], n_qubits=2).allclose(1 + Z(0))
    td = mp.ptrace(sin(t)*Z(0)*Z(1) + t*X(1), [1])                        # time-dependent
    assert td.allclose(t*(2*X(0)))     # coefficient 2 on the column t (allclose compares structure)
    assert close(td(0.7).dense(1), 1.4*kron("X"))
    for bad in ([], [0, 0], [3]):
        with pytest.raises(ValueError):
            mp.ptrace(rho, bad)


# --- fidelity, trace distance, entropy ------------------------------------------------------------

def fidelity_bj(a, b):
    """Independent route: F = (sum_j sqrt(lambda_j(a b)))**2, eigenvalues of the non-Hermitian
    product (Baldwin & Jones 2023, eq. 8)."""
    lam = torch.linalg.eigvals(a @ b)
    return (torch.sqrt(lam).sum(-1).real)**2


@pytest.mark.parametrize("n", [1, 2, 3])
def test_fidelity_mixed(n, g):
    ad, bd = rand_rho(n, g), rand_rho(n, g)
    a, b = to_op(ad, n), to_op(bd, n)
    f = mp.fidelity(a, b)
    assert f.dtype == F and f.shape == () and 0 <= f <= 1
    assert close(f, fidelity_bj(ad, bd), tol=1e-10)
    assert close(mp.fidelity(b, a), f, tol=1e-10)              # symmetric
    assert close(mp.fidelity(a, a), 1.0, tol=1e-10)            # old bug 14: a scalar, equal to 1


def test_fidelity_single_qubit_closed_form(g):
    for _ in range(5):
        ad, bd = rand_rho(1, g), rand_rho(1, g)
        ref = torch.trace(ad @ bd).real + 2*torch.sqrt((torch.linalg.det(ad)*torch.linalg.det(bd)).real)
        assert close(mp.fidelity(to_op(ad, 1), to_op(bd, 1)), ref, tol=1e-10)


def test_fidelity_pure_and_diagonal(g):
    u, v = rand_ket(2, g), rand_ket(2, g)
    ref = abs(torch.vdot(u, v))**2
    assert close(mp.fidelity(to_op(proj(u), 2), to_op(proj(v), 2)), ref, tol=1e-7)  # sqrt of ~0 eigenvalues
    p, q = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=F), torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=F)
    ref = torch.sqrt(p*q).sum()**2                              # classical (commuting) fidelity
    assert close(mp.fidelity(to_op(torch.diag(p).to(C), 2), to_op(torch.diag(q).to(C), 2)), ref)


def test_fidelity_batched(g):
    ad, bd = rand_rho(2, g, batch=(3,)), rand_rho(2, g)
    f = mp.fidelity(to_op(ad, 2), to_op(bd, 2))
    assert f.shape == (3,)
    for i in range(3):
        assert close(f[i], fidelity_bj(ad[i], bd), tol=1e-10)


def test_trace_distance(g):
    p, q = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=F), torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=F)
    d = mp.trace_distance(to_op(torch.diag(p).to(C), 2), to_op(torch.diag(q).to(C), 2))
    assert d.dtype == F and close(d, 0.5*(p - q).abs().sum())
    u, v = rand_ket(2, g), rand_ket(2, g)                       # pure: sqrt(1 - |<u|v>|^2)
    assert close(mp.trace_distance(to_op(proj(u), 2), to_op(proj(v), 2)),
                 torch.sqrt(1 - abs(torch.vdot(u, v))**2))
    a = to_op(rand_rho(2, g), 2)
    assert close(mp.trace_distance(a, a), 0.0)


def test_entropy(g):
    assert close(mp.entropy(I/8, n_qubits=3), 3*math.log(2))
    assert close(mp.entropy(to_op(proj(rand_ket(2, g)), 2)), 0.0, tol=1e-10)
    p = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=F)
    e = mp.entropy(to_op(torch.diag(p).to(C), 2))
    assert e.dtype == F and close(e, -(p*torch.log(p)).sum())
    assert mp.entropy(to_op(rand_rho(1, g, batch=(2,)), 1)).shape == (2,)


# --- autograd (rule 5) ---------------------------------------------------------------------------

def test_gradcheck_expect():
    o = X(0) + 0.5*Z(0)*Y(1) - 0.2*Y(1)

    def f(a):
        rho = 0.25*(1 + a[0]*X(0) + a[1]*Z(0)*Y(1)) + a[2]*Y(1)
        return mp.expect(rho, o)

    assert torch.autograd.gradcheck(f, (torch.tensor([0.3, -0.2, 0.1], dtype=F, requires_grad=True),))


def test_gradcheck_fidelity_mixed():
    sigma = 0.25*(1 + 0.2*Z(0) - 0.25*X(1) + 0.1*Z(0)*Z(1))

    def f(a):
        rho = 0.25*(1 + a[0]*X(0) + a[1]*Z(1) + 0.1*Y(0)*Y(1))
        return mp.fidelity(rho, sigma)

    a = torch.tensor([0.35, 0.3], dtype=F, requires_grad=True)
    rho = 0.25*(1 + 0.35*X(0) + 0.3*Z(1) + 0.1*Y(0)*Y(1))
    w = torch.linalg.eigvalsh(rho.dense())
    assert w.min() > 0.05 and (w.diff() > 1e-3).all()          # mixed and non-degenerate (rule 6)
    assert torch.autograd.gradcheck(f, (a,))


# --- as_state and DensityState ------------------------------------------------------------------

def test_as_state():
    s = as_state(0.5*(1 + Z(0)), 2)
    assert isinstance(s, DensityState) and s.n_qubits == 2 and s.batch_size is None
    assert as_state(s, 2) is s
    with pytest.raises(ValueError):
        as_state(s, 3)
    with pytest.raises(TypeError):
        as_state(sin(t)*X(0), 1)
    with pytest.raises(TypeError):
        as_state(1.0, 1)
    with pytest.raises(ValueError):
        DensityState(X(2), 2)
    assert DensityState(torch.tensor([1.0, 2.0])*X(0), 1).batch_size == 2
