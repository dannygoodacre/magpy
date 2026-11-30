"""Time-dependent coefficients: the Coeff tree, the time symbol `t` and the exported
functions (D2; DESIGN §4). Filled in by stage 3.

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

from collections.abc import Callable
from dataclasses import dataclass

from torch import Tensor

# Nodes are immutable; eq/repr come from Coeff (== raises, readable printing), not from dataclass.
_node = dataclass(frozen=True, eq=False, repr=False)


class Coeff:
    """Base class of every tree node. Supports + - * / with numbers, tensors, lists, Coeffs and
    plain callables, ** with an int, unary -, and conj().

    Operand order in binary ops (DESIGN §4.7): Coeff -> number/tensor/list/ndarray -> Operator
    (return NotImplemented, so Operator's reflected method runs; lazy import avoids a cycle) ->
    other callable (wrap in UserFn) -> NotImplemented. Operators are callable, so they must be
    tested before the callable case.
    """

    __array_ufunc__ = None  # numpy scalars and arrays defer to our reflected methods

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """Return NotImplemented for Tensor arithmetic dunders (so `tensor * coeff` reaches
        `__rmul__`); raise TypeError("torch.sin does not accept magpy coefficients; use mp.sin")
        for anything else. Behaviour checked on torch 2.10 in stage 1 (DESIGN Status).
        """
        raise NotImplementedError

    def __call__(self, time: float | Tensor) -> Tensor:
        """Evaluate at times.

        time: float64[T] -> complex128[T] (batch_size None) or complex128[B, T].
        A Python float or 0-d tensor -> complex128[] or complex128[B].
        """
        raise NotImplementedError

    def _eval(self, times: Tensor) -> Tensor:  # float64[T] -> complex128[1 or B, T]
        """Internal evaluation with a broadcast-ready leading axis (DESIGN §4.3).

        Time -> times.to(complex128)[None, :]; Const -> value.to(complex128) as [1, 1] or [B, 1],
        moved to times.device; UserFn -> torch.as_tensor(fn(times)).to(complex128) broadcast to
        [1, T]; other nodes apply torch ops.
        """
        raise NotImplementedError

    @property
    def batch_size(self) -> int | None:
        """B of the batched Const leaves, or None. Mismatched sizes raise ValueError at construction."""
        raise NotImplementedError

    @property
    def is_static(self) -> bool:
        """True when the tree has no Time and no UserFn leaf."""
        raise NotImplementedError

    def key(self) -> tuple:
        """Hashable structural key: node type, Func name, child keys; tensors by id(), Python numbers
        by value, UserFn by id(fn). Used by Operator to merge equal function columns.
        """
        raise NotImplementedError

    def conj(self) -> "Coeff":
        """Complex conjugate. Returns self when every leaf is real (Time, real Python number,
        real-dtype tensor) and every Func is sin, cos, exp or tanh; otherwise pushes Conj down
        through Add, Mul, Neg, Pow and those Funcs, and wraps the rest (sqrt, UserFn,
        complex Const) in Conj.
        """
        raise NotImplementedError

    def __add__(self, other: object) -> "Coeff": raise NotImplementedError
    def __radd__(self, other: object) -> "Coeff": raise NotImplementedError
    def __sub__(self, other: object) -> "Coeff": raise NotImplementedError
    def __rsub__(self, other: object) -> "Coeff": raise NotImplementedError
    def __mul__(self, other: object) -> "Coeff": raise NotImplementedError
    def __rmul__(self, other: object) -> "Coeff": raise NotImplementedError
    def __truediv__(self, other: object) -> "Coeff": raise NotImplementedError
    def __rtruediv__(self, other: object) -> "Coeff": raise NotImplementedError
    def __neg__(self) -> "Coeff": raise NotImplementedError

    def __pow__(self, n: int) -> "Coeff":
        """Pow(self, n) for any int n. Non-int exponents raise TypeError suggesting mp.sqrt."""
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        """Raise TypeError: compare evaluations instead (DESIGN §5, "Equality")."""
        raise NotImplementedError

    def __repr__(self) -> str:
        """Readable form, e.g. '0.3*exp(-t) + sin(2*t)'."""
        raise NotImplementedError


@_node
class Const(Coeff):
    value: complex | Tensor  # Python number, or Tensor float/complex [] or [B], kept by reference


@_node
class Time(Coeff):
    """The time symbol. Evaluates to the given times."""


@_node
class Func(Coeff):
    name: str                       # 'sin', 'cos', 'exp', 'sqrt', 'tanh'
    fn: Callable[[Tensor], Tensor]  # the torch function, applied to complex128
    child: Coeff


@_node
class UserFn(Coeff):
    """A plain user callable (the plan's `Callable` node). Receives float64[T]; must return a tensor
    broadcastable to [T] (or a number), computed with torch ops. Assumed unbatched (DESIGN §4.8).
    """
    fn: Callable[[Tensor], Tensor]


@_node
class Add(Coeff):
    a: Coeff
    b: Coeff


@_node
class Mul(Coeff):
    a: Coeff
    b: Coeff


@_node
class Pow(Coeff):
    base: Coeff
    n: int  # any sign


@_node
class Conj(Coeff):
    child: Coeff


@_node
class Neg(Coeff):
    child: Coeff


t = Time()


def sin(x):
    """sin. Number -> float (math) or complex (cmath); Tensor -> torch.sin(x), dtype and graph kept;
    Coeff -> Func('sin', torch.sin, x); anything else (including Operator) -> TypeError. DESIGN §4.6.
    `mp.sin(2.0)` returns a plain float.
    """
    raise NotImplementedError


def cos(x):
    """cos. Same argument rules as `sin` (DESIGN §4.6)."""
    raise NotImplementedError


def exp(x):
    """exp. Same argument rules as `sin` (DESIGN §4.6)."""
    raise NotImplementedError


def sqrt(x):
    """Principal square root. Same argument rules as `sin`; a negative real number raises
    ValueError, as math.sqrt does (DESIGN §4.6). Not real-preserving, so conj() does not pass through it.
    """
    raise NotImplementedError


def tanh(x):
    """tanh. Same argument rules as `sin` (DESIGN §4.6)."""
    raise NotImplementedError
