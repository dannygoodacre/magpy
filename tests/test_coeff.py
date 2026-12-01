"""Stage 3: coefficient algebra (magpy.coeff).

Expected values come from hand-written torch lambdas evaluated on the same times, from Python's
math/cmath, or from hand-worked strings. Never from running the code under test.
"""

import cmath
import math

import numpy as np
import pytest
import torch

import magpy as mp
from magpy.coeff import Coeff, Conj, Const, Func, Pow, UserFn, cos, exp, sin, sqrt, t, tanh
from magpy.operators import Operator

C = torch.complex128
F = torch.float64


@pytest.fixture
def times():
    return torch.rand(17, dtype=F, generator=torch.Generator().manual_seed(0)) * 6 - 3


def close(a, b):
    b = b.to(C) if isinstance(b, torch.Tensor) else torch.as_tensor(b, dtype=C)  # not via float32
    return torch.allclose(a, b, rtol=1e-13, atol=1e-13)


def pulse(s):
    return torch.exp(-s**2)


class Amp:
    def __call__(self, s):
        return 2 * s


# --- evaluation against hand-written lambdas ---------------------------------------------------

z = torch.tensor(0.5 - 1.5j, dtype=C)
CASES = [
    (sin(t) + cos(t), lambda s: torch.sin(s) + torch.cos(s)),             # old bug 10
    (sin(t) + 1, lambda s: torch.sin(s) + 1),                             # old bug 10
    (0.3*exp(-t) + sin(2*t), lambda s: 0.3*torch.exp(-s) + torch.sin(2*s)),
    (t**2 - 3*t + 2, lambda s: s**2 - 3*s + 2),
    (1/(1 + t**2), lambda s: 1/(1 + s**2)),
    (t**-3, lambda s: s**-3.0),
    ((2 - t)/(sin(t) + 3), lambda s: (2 - s)/(torch.sin(s) + 3)),
    (-(t + 1)*tanh(t), lambda s: -(s + 1)*torch.tanh(s)),
    (sqrt(t + 1j), lambda s: torch.sqrt(s.to(C) + 1j)),
    (sqrt(t), lambda s: torch.sqrt(s.to(C))),                             # principal branch for s < 0
    ((1 + 2j)*t, lambda s: (1 + 2j)*s),
    (z*exp(1j*t), lambda s: z*torch.exp(1j*s)),
    (pulse*sin(t), lambda s: torch.exp(-s**2)*torch.sin(s)),             # plain function
    (sin(t)*Amp(), lambda s: torch.sin(s)*2*s),                          # callable object
    ((lambda s: 3.0)*t, lambda s: 3*s),                                  # callable returning a number
    (cos(sin(t)**2)**3, lambda s: torch.cos(torch.sin(s)**2)**3),
    (t - t, lambda s: 0*s),
]


@pytest.mark.parametrize("c, ref", CASES, ids=[repr(c) for c, _ in CASES])
def test_eval_matches_lambda(c, ref, times):
    out = c(times)
    assert out.shape == times.shape and out.dtype == C
    assert close(out, ref(times))


@pytest.mark.parametrize("c, ref", CASES, ids=[repr(c) for c, _ in CASES])
def test_conj_matches_conj_of_eval(c, ref, times):  # old bug 11
    assert close(c.conj()(times), ref(times).to(C).conj())


def test_scalar_time_and_static_shapes(times):
    assert sin(t)(0.5).shape == () and close(sin(t)(0.5), math.sin(0.5))
    assert sin(t)(torch.tensor(0.5)).shape == ()
    s = Const(2.0) + Const(torch.tensor(1.0))                  # static, no Time leaf
    assert s.is_static and close(s(times), torch.full_like(times, 3.0))
    b = torch.tensor([1.0, 2.0])*sin(t)
    assert b(0.5).shape == (2,)
    with pytest.raises(ValueError):
        sin(t)(torch.zeros(2, 3))


# --- batching (D9) -------------------------------------------------------------------------------

def test_batched_scale_times_function(times):  # old bug 12
    s = torch.tensor([1.0, 2.0])
    c = s*sin(t)
    assert c.batch_size == 2
    out = c(times)
    assert out.shape == (2, len(times))
    assert close(out, s[:, None]*torch.sin(times)[None, :])


def test_batched_frequency_and_sum(times):
    w = torch.tensor([1.0, 2.0, 3.0])
    c = sin(w*t) + 1 + exp(-t)
    assert c.batch_size == 3
    assert close(c(times), torch.sin(w[:, None]*times) + 1 + torch.exp(-times))


def test_batched_static(times):
    c = Const(torch.tensor([1.0, 2.0])) + 1
    assert c.batch_size == 2 and c.is_static
    assert close(c(times), torch.tensor([[2.0], [3.0]]).expand(2, len(times)))


def test_batch_mismatch_and_bad_shapes():
    with pytest.raises(ValueError):
        torch.tensor([1.0, 2.0])*t + torch.tensor([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        torch.ones(2, 2)*t
    with pytest.raises(ValueError):
        ((lambda s: torch.ones(3, len(s)))*t)(torch.zeros(4))
    with pytest.raises(ValueError):
        ((lambda s: torch.ones(5))*t)(torch.zeros(4))


# --- autograd (rule 5) ---------------------------------------------------------------------------

def test_gradcheck_amplitude_and_frequency(times):
    def f(a, w):
        return (a*sin(w*t))(times[:5]).real
    a = torch.tensor(0.3, dtype=F, requires_grad=True)
    w = torch.tensor(2.0, dtype=F, requires_grad=True)
    assert torch.autograd.gradcheck(f, (a, w))


def test_gradcheck_batched_and_complex(times):
    def f(a, w):
        return ((a*exp(1j*w*t)).conj() + w/(1 + t**2))(times[:4])
    a = torch.tensor([0.3 + 0.1j, -1.2j], dtype=C, requires_grad=True)
    w = torch.tensor([2.0, 0.5], dtype=F, requires_grad=True)
    assert torch.autograd.gradcheck(f, (a, w))


def test_gradient_through_list_of_tensors_and_user_fn(times):
    a = torch.tensor(1.5, dtype=F, requires_grad=True)
    b = torch.tensor(-0.5, dtype=F, requires_grad=True)
    c = [a, b]*t + (lambda s: a*s**2)                    # closure over a, broadcast to both rows
    ga, gb = torch.autograd.grad(c(times).real.sum(), (a, b))
    assert torch.allclose(ga, times.sum() + 2*(times**2).sum()) and torch.allclose(gb, times.sum())


def test_const_keeps_tensor_by_reference():
    a = torch.tensor(0.3, requires_grad=True)
    c = a*sin(t)
    assert c.a.value is a and c.a.value.dtype == torch.float32   # cast only at evaluation


# --- dispatch (DESIGN §4.7) ----------------------------------------------------------------------

OPERANDS = [2, 2.5, 1 - 2j, np.float64(2), np.int64(3), torch.tensor(2.0), torch.tensor([1.0, 2.0]),
            [1.0, 2.0], (1.0, 2.0), np.array([1.0, 2.0]), pulse, Amp(), cos(t)]


def _value(x, s):
    """Hand-computed value of an operand at times s, shape [T] or [B, T]."""
    if isinstance(x, Coeff):
        return torch.cos(s)
    if callable(x):
        return x(s)
    v = x.to(C) if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x), dtype=C)
    return v[:, None] + 0*s if v.ndim else v + 0*s


@pytest.mark.parametrize("x", OPERANDS, ids=lambda x: type(x).__name__)
def test_both_operand_orders(x, times):
    s, e = times, torch.exp(times)
    v = _value(x, s).to(C)
    c = exp(t)
    for got, ref in [(x*c, v*e), (c*x, v*e), (x + c, v + e), (c + x, v + e),
                     (x - c, v - e), (c - x, e - v), (c/x, e/v), (x/c, v/e)]:
        assert isinstance(got, Coeff)
        assert close(got(s), ref)


def test_operator_operand_returns_notimplemented():
    op = Operator(torch.tensor([1]), torch.tensor([0]), torch.ones(1, 1, 1, dtype=C))
    for m in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__",
              "__truediv__", "__rtruediv__"):
        assert getattr(t, m)(op) is NotImplemented


def test_unsupported_operands():
    with pytest.raises(TypeError):
        t + "x"
    with pytest.raises(TypeError):
        t**0.5
    with pytest.raises(TypeError):
        t**torch.tensor(2)
    with pytest.raises(TypeError):
        2**t
    with pytest.raises(TypeError):
        torch.tensor(2.0)**t


def test_torch_functions_point_to_mp():
    with pytest.raises(TypeError, match="use mp.sin"):
        torch.sin(t)
    with pytest.raises(TypeError, match="use mp.exp"):
        torch.exp(2*t)
    with pytest.raises(TypeError, match="mp.sin"):
        torch.matmul(t, t)


def test_equality_and_hash_raise():
    with pytest.raises(TypeError):
        t == t
    with pytest.raises(TypeError):
        sin(t) != cos(t)
    with pytest.raises(TypeError):
        torch.tensor(1.0) == t
    with pytest.raises(TypeError):
        hash(t)


# --- structure: is_static, key, conj, simplification --------------------------------------------

def test_is_static():
    assert not t.is_static and not sin(2*t).is_static and not (pulse*Const(1.0)).is_static
    assert (Const(2.0)*Const(torch.tensor(3.0))).is_static
    assert sin(Const(torch.tensor(1.0))).is_static


def test_key_merges_equal_trees():
    a = torch.tensor(0.3)
    assert (0.3*sin(2*t)).key() == (0.3*sin(2*t)).key()
    assert (a*sin(t)).key() == (a*sin(t)).key()
    assert (a*sin(t)).key() != (torch.tensor(0.3)*sin(t)).key()  # tensors by identity
    assert sin(t).key() != cos(t).key()
    assert (pulse*t).key() == (pulse*t).key() != ((lambda s: pulse(s))*t).key()
    assert (t**2).key() != (t**3).key()
    hash((sin(t) + 1).key())


def test_conj_structure():
    real = 0.3*exp(-t)*sin(torch.tensor([1.0, 2.0])*t) + tanh(t)**-2 - pulse(torch.tensor(0.0))
    assert real.conj() is real                                   # real tree: H.H reuses columns
    assert ((1 + 2j)*t).conj().key() == ((1 - 2j)*t).key()      # pushed into the number
    assert isinstance(sqrt(t).conj(), Conj)                       # sqrt: branch cut, so wrapped
    assert isinstance(((lambda s: s)*t).conj(), Coeff)
    c = sin(1j*t)
    assert isinstance(c.conj(), Func) and c.conj().conj().key() == c.key()
    zc = Const(torch.tensor([1j, 2.0], dtype=C))
    assert isinstance(zc.conj(), Conj) and zc.conj().conj() is zc


def test_constant_folding():
    assert repr(2*3*t) == "6*t"
    assert repr(2*(3*t)) == "6*t"
    assert t*1 is t and 1*t is t and t + 0 is t and 0 + t is t and -(-t) is t and t**1 is t
    assert repr((t**2)**3) == "t**6"
    assert repr(Const(2)*Const(3) + 1) == "7"
    assert isinstance(t/2, Coeff) and repr(t/2) == "0.5*t"
    with pytest.raises(ZeroDivisionError):
        t/0


def test_repr():
    assert repr(0.3*exp(-t) + sin(2*t)) == "0.3*exp(-t) + sin(2*t)"
    assert repr(sin(t) - 2*cos(t)) == "sin(t) - 2*cos(t)"
    assert repr(t - 1) == "t - 1"
    assert repr(-(t + 1)) == "-(t + 1)"
    assert repr(1/(1 + t**2)) == "1/(1 + t**2)"
    assert repr(sin(t)/t**2) == "sin(t)/t**2"
    assert repr((2*t)**3) == "(2*t)**3"
    assert repr(torch.tensor([1.0, 2.0])*sin(t)) == "(1, 2)*sin(t)"
    assert repr(pulse*t) == "pulse(t)*t"
    assert repr(sqrt(t).conj()) == "conj(sqrt(t))"
    assert repr((1 + 2j)*t) == "(1+2j)*t"


# --- exported functions (DESIGN §4.6) -----------------------------------------------------------

@pytest.mark.parametrize("name", ["sin", "cos", "exp", "sqrt", "tanh"])
def test_exported_functions(name):
    f = getattr(mp, name)
    r = f(2.0)
    assert type(r) is float and r == getattr(math, name)(2.0)
    assert type(f(np.float64(2.0))) is float and type(f(3)) is float
    assert f(1 + 1j) == getattr(cmath, name)(1 + 1j)
    x = torch.tensor([0.5, 1.5], dtype=torch.float32, requires_grad=True)
    y = f(x)
    assert y.dtype == torch.float32 and y.grad_fn is not None
    assert isinstance(f(t), Func) and f(t).name == name
    with pytest.raises(TypeError):
        f("x")
    with pytest.raises(TypeError):
        f(Operator(torch.tensor([1]), torch.tensor([0]), torch.ones(1, 1, 1, dtype=C)))


def test_sqrt_negative_real_raises():
    with pytest.raises(ValueError):
        mp.sqrt(-1.0)
    assert mp.sqrt(-1 + 0j) == 1j


# --- precision and device -----------------------------------------------------------------------

def test_list_keeps_float64_precision():
    out = ([0.1, 0.2]*t)(1.0)
    assert out[0] == 0.1 and out[1] == 0.2     # not rounded through float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA to check constants follow the time tensor's device")
def test_eval_on_time_device(times):
    c = torch.tensor([1.0, 2.0])*sin(t) + 0.5 + (lambda s: s**2)
    out = c(times.cuda())
    assert out.device.type == "cuda"
    assert close(out.cpu(), torch.tensor([[1.0], [2.0]])*torch.sin(times) + 0.5 + times**2)
