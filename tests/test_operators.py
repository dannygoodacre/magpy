"""Stage 4: operator algebra and interface (magpy.operators).

Every expected matrix is built here from the term list with torch.kron (`_ref`), never from
Operator.dense. Expected coefficient functions are hand-written torch expressions.
"""

import itertools
import math

import numpy as np
import pytest
import torch

import magpy as mp
from magpy import I, X, Y, Z, acomm, comm, cos, from_label, sin, t
from magpy._config import get_device, set_default_device
from magpy.operators import Operator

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


def close(a, b, tol=1e-12):
    b = b.to(C) if isinstance(b, torch.Tensor) else torch.as_tensor(b, dtype=C)
    return a.shape == torch.broadcast_shapes(a.shape, b.shape) and torch.allclose(a, b, rtol=0, atol=tol)


def rand_op(n, k, g, batch=None):
    """(Operator built by algebra, independent dense reference [D, D] or [B, D, D])."""
    labels = ["".join(p) for p in itertools.product("IXYZ", repeat=n)]
    shape = () if batch is None else (batch,)
    op, ref = None, 0
    for _ in range(k):  # repeats are likely, so collect is exercised
        lab = labels[int(torch.randint(len(labels), (), generator=g))]
        c = torch.randn(shape, dtype=C, generator=g)
        term = c * from_label(lab)
        op = term if op is None else op + term
        ref = ref + c[..., None, None] * kron(lab)
    return op, ref


@pytest.fixture
def g():
    return torch.Generator().manual_seed(0)


# --- factories and dense (D1) --------------------------------------------------------------------

def test_factories_match_kron():
    assert close(X(0).dense(2), kron("XI")) and close(Y(1).dense(2), kron("IY"))
    assert close(Z(2).dense(), kron("IIZ"))                      # N inferred as 3
    assert close(from_label("XZ").dense(), kron("XZ"))
    assert close(from_label("IYX").dense(4), kron("IYXI"))
    assert (int(Y(3).x), int(Y(3).z)) == (8, 8)                  # stored as Y, not iXZ
    assert I.dense().shape == (2, 2) and close(I.dense(), kron("I"))


def test_factory_errors():
    for bad in (62, -1):
        with pytest.raises(ValueError):
            X(bad)
    for bad in (1.0, "0", True):
        with pytest.raises(TypeError):
            Z(bad)


def test_dense_shape_and_n_qubits():
    assert X(2).dense().shape == (8, 8)                          # old bug 8: 2**N, not N**2
    with pytest.raises(ValueError):
        X(2).dense(n_qubits=2)
    with pytest.raises(TypeError):
        (sin(t)*X(0)).dense()


@pytest.mark.parametrize("n", [2, 3])
def test_dense_random(n, g):
    for batch in (None, 3):
        op, ref = rand_op(n, 6, g, batch)
        assert close(op.dense(n), ref)


# --- algebra against dense matrices --------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3])
def test_associativity_and_distributivity(n, g):
    (a, da), (b, db), (c, dc) = (rand_op(n, 5, g) for _ in range(3))
    assert close(((a*b)*c).dense(n), da @ db @ dc)
    assert close((a*(b*c)).dense(n), da @ db @ dc)
    assert close((a*(b + c)).dense(n), da @ (db + dc))
    assert close(((a + b)*c).dense(n), (da + db) @ dc)
    assert close((a - b).dense(n), da - db)
    assert close((-a).dense(n), -da)


@pytest.mark.parametrize("n", [2, 3])
def test_adjoint_of_product(n, g):
    (a, da), (b, db) = rand_op(n, 5, g), rand_op(n, 5, g)
    assert close((a*b).H.dense(n), (da @ db).mH)
    assert (a*b).H.allclose(b.H*a.H, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3])
def test_commutator_and_anticommutator(n, g):
    (a, da), (b, db) = rand_op(n, 6, g), rand_op(n, 6, g)
    assert close(comm(a, b).dense(n), da @ db - db @ da)
    assert close(acomm(a, b).dense(n), da @ db + db @ da)
    assert comm(Z(0), Z(0)*Z(1)).n_terms == 0                   # commuting: the zero operator
    with pytest.raises(TypeError):
        comm(X(0), 2)


def test_powers(g):
    a, da = rand_op(2, 4, g)
    for k in range(6):
        assert close((a**k).dense(2), torch.linalg.matrix_power(da, k), tol=1e-10)
    assert ((2*X(0))**3).allclose(8*X(0))                        # old bug 6: c**n for odd n
    assert (((0.5 + 1j)*Y(1))**5).allclose((0.5 + 1j)**5*Y(1))
    b, db = rand_op(2, 3, g, batch=2)
    assert close((b**3).dense(2), db @ db @ db, tol=1e-10)
    for bad in (-1, 0.5):
        with pytest.raises(TypeError):
            X(0)**bad


def test_scalar_means_identity():  # D4, old bug 13
    assert (X(0) + 1).allclose(X(0) + I)
    assert close((X(0) + 1).dense(1), kron("X") + kron("I"))
    assert close((1 + X(0)).dense(1), kron("X") + kron("I"))
    assert close((X(0) - 2).dense(1), kron("X") - 2*kron("I"))
    assert close((2 - X(0)).dense(1), 2*kron("I") - kron("X"))
    assert close((Z(1) + 0.5j).dense(2), kron("IZ") + 0.5j*kron("II"))


# --- operand types, both orders ------------------------------------------------------------------

def pulse(s):
    return torch.exp(-s**2)


class Amp:
    def __call__(self, s):
        return 2*s + 1


TAU = 0.7
OPERANDS = [  # (operand, its value at TAU: number or [B] tensor)
    (2, 2.0),
    (np.float64(2), 2.0),
    (1 - 0.5j, 1 - 0.5j),
    (torch.tensor(2.0), 2.0),
    (torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])),
    ([1.0, 3.0], torch.tensor([1.0, 3.0])),
    (np.array([1.0, 3.0]), torch.tensor([1.0, 3.0])),
    (sin(t), math.sin(TAU)),
    (pulse, math.exp(-TAU**2)),
    (Amp(), 2*TAU + 1),
]


@pytest.mark.parametrize("x, v", OPERANDS, ids=lambda o: type(o).__name__)
def test_both_operand_orders(x, v):
    a = X(0) + 0.5*Z(1)
    da = kron("XI") + 0.5*kron("IZ")
    v = torch.as_tensor(v, dtype=C)
    vv = v[..., None, None]
    i4 = kron("II")
    for got, ref in [(x*a, vv*da), (a*x, vv*da), (a + x, da + vv*i4), (x + a, da + vv*i4),
                     (a - x, da - vv*i4), (x - a, vv*i4 - da), (a/x, da/vv)]:
        assert isinstance(got, Operator)
        assert close(got(TAU).dense(2), ref)


def test_tensor_times_operator_falls_through():
    for s in (torch.tensor(2.0), torch.tensor([1.0, 2.0]), np.float64(3.0)):
        r = s*X(0)
        assert isinstance(r, Operator)


def test_unknown_operands():
    class Other:
        def __rmul__(self, o):
            return "other"
    assert X(0)*Other() == "other"                               # NotImplemented, e.g. for Ket
    for bad in ("x", None):
        with pytest.raises(TypeError):
            X(0) + bad
    with pytest.raises(TypeError):
        X(0)/Y(0)
    with pytest.raises(TypeError):
        2/X(0)


def test_equality_and_hash_raise():
    for other in (X(0), sin(t), 1, torch.tensor(1.0)):
        with pytest.raises(TypeError):
            X(0) == other
    with pytest.raises(TypeError):
        hash(X(0))


# --- time dependence -----------------------------------------------------------------------------

def test_at_and_call():
    h = sin(t)*X(0) + 2*Z(0) + t**2*Y(1)                         # mixed static and dynamic (old bug 3)
    times = torch.linspace(0, 2, 7, dtype=F)
    at = h.at(times)
    assert at.shape == (3, 1, 7) and at.dtype == C
    expected = {(1, 0): torch.sin(times), (0, 1): 2 + 0*times, (2, 2): times**2}
    for k, (xk, zk) in enumerate(zip(h.x.tolist(), h.z.tolist())):
        assert close(at[k, 0], expected[(xk, zk)])
    assert close(h(TAU).dense(), math.sin(TAU)*kron("XI") + 2*kron("ZI") + TAU**2*kron("IY"))
    assert h(torch.tensor(TAU)).is_static
    assert (2*X(0))(TAU).is_static
    with pytest.raises(TypeError):
        h(times)


def test_time_dependent_products():
    a = sin(t)*X(0) + Z(0)
    b = cos(t)*Y(0) + t*X(1)

    def da(s):
        return math.sin(s)*kron("XI") + kron("ZI")

    def db(s):
        return math.cos(s)*kron("YI") + s*kron("IX")

    for s in (0.3, 1.1, -2.0):
        assert close((a*b)(s).dense(2), da(s) @ db(s))
        assert close(comm(a, b)(s).dense(2), da(s) @ db(s) - db(s) @ da(s))
        assert close((a*a)(s).dense(2), da(s) @ da(s))
        assert close((a**3)(s).dense(2), da(s) @ da(s) @ da(s))
    assert (sin(t)*X(0)*sin(t)).n_terms == 1                     # Coeff on both sides


def test_function_columns_merge_by_key():
    h = sin(t)*X(0) + sin(t)*Y(0) + cos(t)*X(0)
    assert len(h.funcs) == 2 and h.coeffs.shape == (2, 3, 1)


def test_adjoint_time_dependent():
    h = (1j*sin(t))*X(0) + (1 + 2j)*Y(0) + t*Z(1)
    for s in (0.4, -1.3):
        assert close(h.H(s).dense(), h(s).dense().mH)
    r = sin(t)*X(0) + t*Y(1)
    assert all(f is g for f, g in zip(r.H.funcs, r.funcs))      # real functions reused


# --- batching (D9) -------------------------------------------------------------------------------

def test_batched_operators():
    w = torch.tensor([1.0, 2.0])
    h = w*X(0) + sin(t)*Y(0) + Z(0)*Z(1)
    assert h.batch_size == 2
    times = torch.linspace(0, 1, 4, dtype=F)
    assert h.at(times).shape == (3, 2, 4)
    d = h(TAU).dense()
    assert d.shape == (2, 4, 4)
    for b in range(2):
        single = float(w[b])*X(0) + sin(t)*Y(0) + Z(0)*Z(1)
        assert close(d[b], single(TAU).dense())
    hb = (torch.tensor([1.0, -1.0])*sin(t))*X(0) * (2*Y(1))
    assert hb.batch_size == 2 and close(hb(TAU).dense()[1], -2*math.sin(TAU)*kron("XY"))
    with pytest.raises(ValueError):
        w*X(0) + torch.tensor([1.0, 2.0, 3.0])*Y(0)
    with pytest.raises(ValueError):
        (w*X(0))*(torch.ones(3)*Y(0))


# --- autograd (rule 5) ---------------------------------------------------------------------------

def test_gradcheck_product_and_sum():
    times = torch.tensor([0.2, 0.9], dtype=F)

    def f(a, b):
        h = (a*X(0) + b*sin(t)*Y(0) + 1) * (b*Z(0) + X(1)) + a*Z(1)
        return h.at(times)

    a = torch.tensor(0.3, dtype=F, requires_grad=True)
    b = torch.tensor(-0.7 + 0.2j, dtype=C, requires_grad=True)
    assert torch.autograd.gradcheck(f, (a, b))


def test_gradcheck_dense_comm_and_adjoint():
    def f(a):
        h = a*X(0) + Y(0)*Z(1)
        return comm(h, h.H*Z(0)).dense(2)

    a = torch.tensor([0.4 + 0.1j, -1.0], dtype=C, requires_grad=True)
    assert torch.autograd.gradcheck(f, (a,))


# --- comparison, pruning, structure, printing ----------------------------------------------------

def test_allclose():
    assert (X(0) + 0*Y(0)).allclose(X(0))                        # missing rows count as zero
    assert (sin(t)*X(0) + cos(t)*Y(0)).allclose(cos(t)*Y(0) + sin(t)*X(0))   # columns by key
    assert not (sin(t)*X(0)).allclose(cos(t)*X(0))
    assert not X(0).allclose(Y(0))
    assert (torch.tensor([2.0, 2.0])*X(0)).allclose(2*X(0))      # batch broadcasts
    assert not (torch.tensor([2.0, 3.0])*X(0)).allclose(2*X(0))
    assert (0.1*X(0) + 0.2*X(0)).allclose(0.3*X(0))
    with pytest.raises(TypeError):
        X(0).allclose(1)


def test_no_implicit_pruning_and_prune():
    h = X(0) - X(0) + Y(0)
    assert h.n_terms == 2 and repr(h) == "Y0"
    assert repr(X(0) - X(0)) == "0"
    p = h.prune()
    assert p.n_terms == 1 and p.allclose(Y(0))
    a = torch.tensor(1.0, requires_grad=True)
    hg = a*X(0) - a*X(0) + Y(0)
    assert hg.prune() is hg                                      # rule 4


def test_structure():
    h = sin(t)*X(0) + 2*Z(0) + t**2*Y(1)
    assert h.n_terms == 3 and not h.is_static and h.min_qubits == 2 and h.batch_size is None
    with pytest.raises(TypeError):
        h.static_coeffs
    with pytest.raises(TypeError):
        h.is_hermitian
    assert (X(0) + 2*Z(1)).is_hermitian and not (1j*X(0)).is_hermitian
    assert (Z(0)*Z(1) + Z(0) + 3).is_commuting and not (X(0) + Z(0)).is_commuting
    assert (2*I).min_qubits == 0
    assert (X(0) + Y(1)).static_coeffs.shape == (2, 1)


def test_repr():
    h = torch.tensor([1.0, 2.0])*Z(0)*Z(1) + 0.3*sin(2*t)*X(0)
    assert repr(h) == "(1, 2)*Z0*Z1 + 0.3*sin(2*t)*X0"
    assert repr(X(0) + 1) == "I + X0"
    assert repr(2*X(0) - 0.5*Y(2)) == "2*X0 - 0.5*Y2"
    assert repr((1 + sin(t))*X(0) - cos(t)*Y(0)) == "(1 + sin(t))*X0 - cos(t)*Y0"
    assert repr(-X(0)*Z(3)) == "-X0*Z3"
    assert repr(comm(X(0), Y(0))) == "2j*Z0"


@pytest.fixture
def restore_device():
    old = get_device()
    yield
    set_default_device(old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA to check operands move to the default device")
def test_device(restore_device):
    set_default_device("cuda")
    h = X(0) + 1                                                 # I was created on the CPU
    assert h.coeffs.device.type == "cuda" and h.x.device.type == "cuda"
    hc = (sin(t)*X(0) + torch.tensor([1.0, 2.0])*Z(0))*Y(1)
    assert hc.at(torch.linspace(0, 1, 3, dtype=F)).device.type == "cuda"
    assert close(hc(TAU).dense().cpu()[1], (math.sin(TAU)*kron("XI") + 2*kron("ZI")) @ kron("IY"))
