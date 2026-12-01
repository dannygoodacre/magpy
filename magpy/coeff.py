"""Time-dependent coefficients: the Coeff tree, the time symbol `t` and the exported
functions (D2; DESIGN §4).

A Coeff is an immutable expression tree in the time symbol `t`, constants (Python numbers or
tensors, possibly batched [B] and requiring gradients) and plain user callables. Evaluating it on
float64 times returns complex128[T], or [B, T] when batched.

Rules from DESIGN §4 and §9:
- Leaves are cast to complex128 when evaluated, never when the tree is built, so `Const` keeps the
  user's tensor and its autograd graph (rule 3).
- Simplify only when cheap and structural: fold Python-number constants, push conj through
  real-preserving nodes. Never test a tensor's value (rule 2), never expand products of sums.
- `==` raises TypeError; compare trees with `is` or `key()`, never with `==` or `in`.
Fixes old bugs 10 (no +), 11 (no conj) and 12 (batched scale x function).
"""

import cmath
import dataclasses
import math
import numbers
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ._config import get_device

C128 = torch.complex128

# Nodes are immutable; eq/repr come from Coeff (== raises, readable printing), not from dataclass.
_node = dataclass(frozen=True, eq=False, repr=False)

_REAL_FUNCS = frozenset({"sin", "cos", "exp", "tanh"})  # real on reals, and f(conj z) = conj f(z)
_EXPORTED = ("sin", "cos", "exp", "sqrt", "tanh")
# What torch passes to __torch_function__ for `tensor <op> coeff` (checked on torch 2.10). Returning
# NotImplemented for these lets Python fall through to Coeff's reflected method.
_TENSOR_DUNDERS = frozenset({Tensor.add, Tensor.sub, Tensor.mul, Tensor.div, Tensor.eq, Tensor.ne,
                             Tensor.__pow__})


class Coeff:
    """Base class of every tree node. Supports + - * / with numbers, tensors, lists, Coeffs and
    plain callables, ** with an int, unary -, and conj().

    Operand order in binary ops (DESIGN §4.7): Coeff -> number/tensor/list/ndarray -> Operator
    (return NotImplemented, so Operator's reflected method runs; lazy import avoids a cycle) ->
    other callable (wrap in UserFn) -> NotImplemented. Operators are callable, so they must be
    tested before the callable case.
    """

    __array_ufunc__ = None  # numpy scalars and arrays defer to our reflected methods

    def __post_init__(self):
        # Structural properties, computed once at construction (frozen, so via object.__setattr__).
        kids = self._children()
        batch = None
        for b in [k.batch_size for k in kids] + [_const_batch(self)]:
            batch = _merge_batch(batch, b)
        object.__setattr__(self, "_batch", batch)
        object.__setattr__(self, "_static",
                           not isinstance(self, (Time, UserFn)) and all(k.is_static for k in kids))
        object.__setattr__(self, "_real", _is_real(self, kids))

    def _children(self) -> tuple["Coeff", ...]:
        return tuple(v for f in dataclasses.fields(self)
                     if isinstance(v := getattr(self, f.name), Coeff))

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """Return NotImplemented for Tensor arithmetic dunders (so `tensor * coeff` reaches
        `__rmul__`); raise TypeError("torch.sin does not accept magpy coefficients; use mp.sin")
        for anything else. Behaviour checked on torch 2.10 in stage 1 (DESIGN Status).
        """
        if func in _TENSOR_DUNDERS:
            return NotImplemented
        name = getattr(func, "__name__", str(func))
        hint = f"mp.{name}" if name in _EXPORTED else "the magpy functions mp." + ", mp.".join(_EXPORTED)
        raise TypeError(f"torch.{name} does not accept magpy coefficients; use {hint}")

    def __call__(self, time: float | Tensor) -> Tensor:
        """Evaluate at times.

        time: float64[T] -> complex128[T] (batch_size None) or complex128[B, T].
        A Python float or 0-d tensor -> complex128[] or complex128[B].
        """
        if isinstance(time, Tensor):
            times = time.to(torch.float64)
        else:
            times = torch.as_tensor(time, dtype=torch.float64, device=get_device())
        if times.ndim > 1:
            raise ValueError(f"times must be 0-d or 1-d, got shape {tuple(times.shape)}")
        r = self._eval(times.reshape(-1))
        r = r.expand(r.shape[0], times.numel())  # constants evaluate to [., 1]
        if self.batch_size is None:
            r = r[0]
        return r if times.ndim else r[..., 0]

    def _eval(self, times: Tensor) -> Tensor:  # float64[T] -> complex128[1 or B, 1 or T]
        """Internal evaluation with a broadcast-ready leading axis (DESIGN §4.3). The time axis is
        1 for subtrees without Time or UserFn; `__call__` expands it.

        Time -> times.to(complex128)[None, :]; Const -> value.to(complex128) as [1, 1] or [B, 1],
        moved to times.device; UserFn -> torch.as_tensor(fn(times)).to(complex128) broadcast to
        [1, T]; other nodes apply torch ops.
        """
        raise NotImplementedError  # every node class overrides this

    @property
    def batch_size(self) -> int | None:
        """B of the batched Const leaves, or None. Mismatched sizes raise ValueError at construction."""
        return self._batch

    @property
    def is_static(self) -> bool:
        """True when the tree has no Time and no UserFn leaf."""
        return self._static

    def key(self) -> tuple:
        """Hashable structural key: node type, Func name, child keys; tensors by id(), Python numbers
        by value, UserFn by id(fn). Used by Operator to merge equal function columns.
        """
        match self:
            case Const(value=Tensor() as v):
                return ("Const", "tensor", id(v))
            case Const(value=v):
                return ("Const", v)
            case Func(name=name, child=c):
                return ("Func", name, c.key())
            case UserFn(fn=fn):
                return ("UserFn", id(fn))
            case Pow(base=b, n=n):
                return ("Pow", b.key(), n)
        return (type(self).__name__, *(k.key() for k in self._children()))

    def conj(self) -> "Coeff":
        """Complex conjugate. Returns self when every leaf is real (Time, real Python number,
        real-dtype tensor) and every Func is sin, cos, exp or tanh; otherwise pushes Conj down
        through Add, Mul, Neg, Pow and those Funcs, and wraps the rest (sqrt, UserFn,
        complex Const) in Conj.
        """
        if self._real:
            return self
        match self:
            case Const(value=v) if not isinstance(v, Tensor):
                return Const(v.conjugate())
            case Func(name=name, fn=fn, child=c) if name in _REAL_FUNCS:
                return Func(name, fn, c.conj())
            case Add(a=a, b=b):
                return _add(a.conj(), b.conj())
            case Mul(a=a, b=b):
                return _mul(a.conj(), b.conj())
            case Pow(base=b, n=n):
                return _pow(b.conj(), n)
            case Neg(child=c):
                return _neg(c.conj())
            case Conj(child=c):
                return c
        return Conj(self)  # complex tensor Const, sqrt, UserFn

    def __add__(self, other: object) -> "Coeff":
        o = _operand(other)
        return NotImplemented if o is None else _add(self, o)

    def __radd__(self, other: object) -> "Coeff":
        o = _operand(other)
        return NotImplemented if o is None else _add(o, self)

    def __sub__(self, other: object) -> "Coeff":
        o = _operand(other)
        return NotImplemented if o is None else _add(self, _neg(o))

    def __rsub__(self, other: object) -> "Coeff":
        o = _operand(other)
        return NotImplemented if o is None else _add(o, _neg(self))

    def __mul__(self, other: object) -> "Coeff":
        o = _operand(other)
        return NotImplemented if o is None else _mul(self, o)

    def __rmul__(self, other: object) -> "Coeff":
        o = _operand(other)
        return NotImplemented if o is None else _mul(o, self)

    def __truediv__(self, other: object) -> "Coeff":
        o = _operand(other)
        return NotImplemented if o is None else _mul(self, _pow(o, -1))

    def __rtruediv__(self, other: object) -> "Coeff":
        o = _operand(other)
        return NotImplemented if o is None else _mul(o, _pow(self, -1))

    def __neg__(self) -> "Coeff":
        return _neg(self)

    def __pow__(self, n: int) -> "Coeff":
        """Pow(self, n) for any int n. Non-int exponents raise TypeError suggesting mp.sqrt."""
        if not isinstance(n, numbers.Integral):
            raise TypeError(f"Coeff exponents must be ints, got {type(n).__name__}; use mp.sqrt "
                            "for square roots")
        return _pow(self, int(n))

    def __rpow__(self, other: object):
        raise TypeError("a Coeff cannot be an exponent; write a**t as mp.exp(t*log(a))")

    def __eq__(self, other: object) -> bool:
        """Raise TypeError: compare evaluations instead (DESIGN §5, "Equality")."""
        raise TypeError("Coeff == is not supported; compare evaluations, e.g. torch.allclose(a(ts), b(ts))")

    __hash__ = None

    def __repr__(self) -> str:
        """Readable form, e.g. '0.3*exp(-t) + sin(2*t)'."""
        return _fmt(self)[0]


@_node
class Const(Coeff):
    value: complex | Tensor  # Python number, or Tensor float/complex [] or [B], kept by reference

    def _eval(self, times):
        if isinstance(self.value, Tensor):
            return self.value.to(device=times.device, dtype=C128).reshape(-1, 1)
        return torch.tensor(complex(self.value), dtype=C128, device=times.device).reshape(1, 1)


@_node
class Time(Coeff):
    """The time symbol. Evaluates to the given times."""

    def _eval(self, times):
        return times.to(C128)[None, :]


@_node
class Func(Coeff):
    name: str                       # 'sin', 'cos', 'exp', 'sqrt', 'tanh'
    fn: Callable[[Tensor], Tensor]  # the torch function, applied to complex128
    child: Coeff

    def _eval(self, times):
        return self.fn(self.child._eval(times))


@_node
class UserFn(Coeff):
    """A plain user callable (the plan's `Callable` node). Receives float64[T]; must return a tensor
    broadcastable to [T] (or a number), computed with torch ops. Assumed unbatched (DESIGN §4.8).
    """
    fn: Callable[[Tensor], Tensor]

    def _eval(self, times):
        r = torch.as_tensor(self.fn(times), device=times.device).to(C128)
        if r.ndim > 1 or (r.ndim == 1 and r.shape[0] not in (1, times.shape[0])):
            raise ValueError(f"callable {_fn_name(self.fn)} returned shape {tuple(r.shape)} for "
                             f"{times.shape[0]} times; expected a number or a tensor of shape [T]")
        return r.reshape(1, -1)


@_node
class Add(Coeff):
    a: Coeff
    b: Coeff

    def _eval(self, times):
        return self.a._eval(times) + self.b._eval(times)


@_node
class Mul(Coeff):
    a: Coeff
    b: Coeff

    def _eval(self, times):
        return self.a._eval(times) * self.b._eval(times)


@_node
class Pow(Coeff):
    base: Coeff
    n: int  # any sign

    def _eval(self, times):
        return self.base._eval(times) ** self.n


@_node
class Conj(Coeff):
    child: Coeff

    def _eval(self, times):
        return self.child._eval(times).conj()


@_node
class Neg(Coeff):
    child: Coeff

    def _eval(self, times):
        return -self.child._eval(times)


# --- construction helpers -----------------------------------------------------------------------

def _const_batch(c: Coeff) -> int | None:
    if not isinstance(c, Const) or not isinstance(c.value, Tensor):
        return None
    if c.value.ndim > 1:
        raise ValueError(f"coefficient tensors must be 0-d or [B], got shape {tuple(c.value.shape)}")
    return c.value.shape[0] if c.value.ndim else None


def _merge_batch(a: int | None, b: int | None) -> int | None:
    if a is not None and b is not None and a != b:
        raise ValueError(f"batch sizes {a} and {b} do not match")
    return b if a is None else a


def _is_real(c: Coeff, kids: tuple[Coeff, ...]) -> bool:
    """Structurally real: evaluates to real values at real times (checks dtypes, never values)."""
    match c:
        case Time():
            return True
        case Const(value=Tensor() as v):
            return not v.is_complex()
        case Const(value=v):
            return isinstance(v, numbers.Real)
        case UserFn() | Conj():
            return False
        case Func(name=name):
            return name in _REAL_FUNCS and kids[0]._real
    return all(k._real for k in kids)  # Add, Mul, Pow, Neg


def _isnum(c: Coeff) -> bool:
    return isinstance(c, Const) and not isinstance(c.value, Tensor)


def _lift(x: object) -> Coeff | None:
    """Coeff for a Coeff, number, tensor, list/tuple or ndarray; None for anything else."""
    if isinstance(x, Coeff):
        return x
    if isinstance(x, numbers.Number):
        return Const(x.item() if hasattr(x, "item") else x)  # numpy scalar -> Python number
    if isinstance(x, Tensor):
        return Const(x)  # by reference: keeps dtype and autograd graph (rule 3)
    if isinstance(x, (list, tuple)):
        # element-wise so that tensors keep their graph and Python floats keep float64 precision
        return Const(torch.stack([e.to(C128) if isinstance(e, Tensor) else torch.tensor(e, dtype=C128)
                                  for e in x]))
    if hasattr(x, "__array__"):  # numpy array
        return Const(torch.as_tensor(x))
    return None


def _operand(x: object) -> Coeff | None:
    """The other operand of a binary op, in DESIGN §4.7 order; None means NotImplemented."""
    c = _lift(x)
    if c is not None:
        return c
    from .operators import Operator  # lazy: operators imports coeff
    if isinstance(x, Operator):
        return None
    if callable(x):
        return UserFn(x)
    return None


def _add(a: Coeff, b: Coeff) -> Coeff:
    if _isnum(a) and _isnum(b):
        return Const(a.value + b.value)
    if _isnum(b) and b.value == 0:
        return a
    if _isnum(a) and a.value == 0:
        return b
    return Add(a, b)


def _mul(a: Coeff, b: Coeff) -> Coeff:
    if _isnum(b) and not _isnum(a):
        a, b = b, a  # numbers on the left: '2*t', not 't*2'
    if _isnum(a):
        if _isnum(b):
            return Const(a.value * b.value)
        if a.value == 1:
            return b
        if isinstance(b, Mul) and _isnum(b.a):
            return _mul(Const(a.value * b.a.value), b.b)
    return Mul(a, b)


def _neg(a: Coeff) -> Coeff:
    if _isnum(a):
        return Const(-a.value)
    if isinstance(a, Neg):
        return a.child
    if isinstance(a, Mul) and _isnum(a.a):
        return _mul(Const(-a.a.value), a.b)
    return Neg(a)


def _pow(a: Coeff, n: int) -> Coeff:
    if n == 1:
        return a
    if _isnum(a):
        return Const(a.value ** n)
    if isinstance(a, Pow):
        return _pow(a.base, a.n * n)  # (x^a)^b = x^(ab) for integer a, b
    return Pow(a, n)


t = Time()  # after the helpers: construction runs __post_init__


# --- printing -----------------------------------------------------------------------------------
# Precedence: Add 1, Neg and negative numbers 2, Mul 3, Pow 4, atoms 5.

def _num(v) -> tuple[str, int]:
    if isinstance(v, complex):
        if v.imag == 0:
            v = v.real
        elif v.real == 0:
            return f"{v.imag:g}j", 2 if v.imag < 0 else 5
        else:
            return f"({v.real:g}{v.imag:+g}j)", 5
    s = f"{v:g}" if isinstance(v, float) else str(v)
    return s, 2 if v < 0 else 5


def _negated(c: Coeff) -> Coeff | None:
    """-c in printable form when c prints with a leading minus, else None."""
    if isinstance(c, Neg):
        return c.child
    if _isnum(c) and isinstance(c.value, numbers.Real) and c.value < 0:
        return Const(-c.value)
    if isinstance(c, Mul) and _isnum(c.a) and isinstance(c.a.value, numbers.Real) and c.a.value < 0:
        return _mul(Const(-c.a.value), c.b)
    return None


def _wrap(c: Coeff, need: int) -> str:
    s, p = _fmt(c)
    return f"({s})" if p < need else s


def _fn_name(fn) -> str:
    return getattr(fn, "__name__", type(fn).__name__)


def _fmt(c: Coeff) -> tuple[str, int]:
    match c:
        case Const(value=Tensor() as v):
            vals = v.detach().cpu().tolist()  # printing reads values; never called from numerics
            if v.ndim == 0:
                return _num(vals)
            return "(" + ", ".join(_num(x)[0] for x in vals) + ")", 5
        case Const(value=v):
            return _num(v)
        case Time():
            return "t", 5
        case Func(name=name, child=ch):
            return f"{name}({_fmt(ch)[0]})", 5
        case UserFn(fn=fn):
            return f"{_fn_name(fn)}(t)", 5
        case Conj(child=ch):
            return f"conj({_fmt(ch)[0]})", 5
        case Neg(child=ch):
            return "-" + _wrap(ch, 3), 2
        case Add(a=a, b=b):
            nb = _negated(b)
            if nb is not None:
                return f"{_wrap(a, 1)} - {_wrap(nb, 2)}", 1
            return f"{_wrap(a, 1)} + {_wrap(b, 1)}", 1
        case Mul(a=a, b=Pow(base=base, n=n)) if n < 0:
            return f"{_wrap(a, 2)}/{_wrap(_pow(base, -n), 5 if n == -1 else 4)}", 3
        case Mul(a=a, b=b):
            return f"{_wrap(a, 2)}*{_wrap(b, 3)}", 3
        case Pow(base=base, n=n) if n < 0:
            return f"1/{_wrap(_pow(base, -n), 5 if n == -1 else 4)}", 3
        case Pow(base=base, n=n):
            return f"{_wrap(base, 5)}**{n}", 4
    raise TypeError(f"unknown Coeff node {type(c).__name__}")


# --- exported functions (DESIGN §4.6) -----------------------------------------------------------

def _apply(name: str, x):
    if isinstance(x, Coeff):
        return Func(name, getattr(torch, name), x)
    if isinstance(x, Tensor):
        return getattr(torch, name)(x)
    if isinstance(x, numbers.Real):
        return getattr(math, name)(float(x))
    if isinstance(x, numbers.Complex):
        return getattr(cmath, name)(complex(x))
    raise TypeError(f"mp.{name} accepts numbers, tensors and Coeffs, not {type(x).__name__}")


def sin(x):
    """sin. Number -> float (math) or complex (cmath); Tensor -> torch.sin(x), dtype and graph kept;
    Coeff -> Func('sin', torch.sin, x); anything else (including Operator) -> TypeError. DESIGN §4.6.
    `mp.sin(2.0)` returns a plain float.
    """
    return _apply("sin", x)


def cos(x):
    """cos. Same argument rules as `sin` (DESIGN §4.6)."""
    return _apply("cos", x)


def exp(x):
    """exp. Same argument rules as `sin` (DESIGN §4.6)."""
    return _apply("exp", x)


def sqrt(x):
    """Principal square root. Same argument rules as `sin`; a negative real number raises
    ValueError, as math.sqrt does (DESIGN §4.6). Not real-preserving, so conj() does not pass through it.
    """
    return _apply("sqrt", x)


def tanh(x):
    """tanh. Same argument rules as `sin` (DESIGN §4.6)."""
    return _apply("tanh", x)
