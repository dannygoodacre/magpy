"""The single operator type: a Pauli sum with static, time-dependent or batched coefficients
(D2, D3, D4, D9, D10; DESIGN §3).

    H(t) = sum_k ( sum_m coeffs[k, m, :] * g_m(t) ) * P_k,     g_0 = 1,  g_m = funcs[m-1]

Rows (x[k], z[k]) are unique and in canonical order (lexicographic in (x, z), from pauli.collect).
Column 0 of `coeffs` is the static part; column m >= 1 is each row's weight on time function m.
Static operators have M = 1 and funcs == ().

There is exactly one product implementation (`_product`); comm, acomm, ** and Coeff/scalar
multiplication reuse it or are pure tensor scalings. The old code's separate mixed-type paths were
where its bugs were (HANDOFF §4, §7). All algebra is out of place and never prunes (rule 1, rule 4).
"""

import numbers
from dataclasses import dataclass

import torch
from torch import Tensor

from . import pauli
from ._config import get_device
from .coeff import Coeff, Const, UserFn, _fmt, _lift, _merge_batch

C128 = torch.complex128
REAL_RTOL = 1e-14  # D6 / is_hermitian: |imag| <= REAL_RTOL * max |c| counts as real


@dataclass(frozen=True, eq=False)
class Operator:
    """Immutable Pauli sum. Build it with X, Y, Z, I, from_label and algebra, not the constructor."""

    x: Tensor                      # int64[K]   X-part masks, bit i = qubit i (D1, D10)
    z: Tensor                      # int64[K]   Z-part masks
    coeffs: Tensor                 # complex128[K, M, B']
    funcs: tuple[Coeff, ...] = ()  # length M-1; deduplicated by Coeff.key()
    batch_size: int | None = None  # None = unbatched (stored as B' = 1)

    __array_ufunc__ = None  # numpy scalars and arrays defer to our reflected methods

    # ---- structure ---------------------------------------------------------------------------

    @property
    def n_terms(self) -> int:
        """K, the number of rows."""
        return self.x.shape[0]

    @property
    def is_static(self) -> bool:
        """True when M == 1 (no time functions). Structural."""
        return not self.funcs

    @property
    def min_qubits(self) -> int:
        """Highest qubit touched plus one, or 0 for identity-only operators (D5). pauli.min_qubits."""
        return pauli.min_qubits(self.x, self.z)

    @property
    def static_coeffs(self) -> Tensor:  # complex128[K, B']
        """coeffs[:, 0]. Raises TypeError for a time-dependent operator (evaluate with H(t) first)."""
        if self.funcs:
            raise TypeError("time-dependent operator: evaluate it with H(t) first")
        return self.coeffs[:, 0]

    @property
    def is_hermitian(self) -> bool:
        """Static operators only: every coefficient is real, up to |imag| <= REAL_RTOL * max |c|,
        tested on detached values. This is also the D6 realness test (DESIGN §1).

        Rows are unique unit Pauli strings, which are Hermitian, so H is Hermitian iff all its
        coefficients are real. The tolerance absorbs the ~1e-16 imaginary residue that products of
        three or more operators leave (DESIGN Status, stage 4). TypeError for time-dependent
        operators (DESIGN Later).
        """
        c = self.static_coeffs.detach()
        if c.numel() == 0:
            return True
        return bool((c.imag.abs() <= REAL_RTOL * c.abs().max()).all())

    @property
    def is_commuting(self) -> bool:
        """Every pair of rows commutes (pauli.commutes on all pairs). Structural, vectorised."""
        x, z = self.x, self.z
        return bool(pauli.commutes(x[:, None], z[:, None], x[None], z[None]).all())

    # ---- evaluation --------------------------------------------------------------------------

    def at(self, times: Tensor) -> Tensor:  # float64[T] -> complex128[K, B', T]
        """Coefficients at many times, aligned with self.x and self.z (DESIGN §3).

        G = stack([1, g_1(times), ..., g_{M-1}(times)]) broadcast to [M, B', T];
        return torch.einsum('kmb,mbt->kbt', coeffs, G).
        """
        times = torch.as_tensor(times, dtype=torch.float64, device=self.coeffs.device).reshape(-1)
        bp, nt = self.coeffs.shape[2], times.shape[0]
        g = [torch.ones(bp, nt, dtype=C128, device=times.device)]
        g += [f(times).expand(bp, nt) for f in self.funcs]
        return torch.einsum("kmb,mbt->kbt", self.coeffs, torch.stack(g))

    def __call__(self, time: float | Tensor) -> "Operator":
        """Static operator H(time): `at` with T = 1, coeffs [K, 1, B']. A static H returns itself.
        `time` is a Python float or a 0-d tensor; anything else raises TypeError.
        """
        if not (isinstance(time, numbers.Real) or (isinstance(time, Tensor) and time.ndim == 0)):
            raise TypeError("H(t) takes one time (a float or a 0-d tensor); use H.at(times) for many")
        if self.is_static:
            return self
        return Operator(self.x, self.z, self.at(time)[:, None, :, 0], (), self.batch_size)

    def dense(self, n_qubits: int | None = None) -> Tensor:  # complex128[D, D] or [B, D, D]
        """Dense matrix sum_k c_k * pauli.dense(P_k) with qubit 0 leftmost (D1), D = 2**N.

        N = n_qubits, or max(1, min_qubits) when omitted (D5). Static operators only. The batch
        axis comes first and is dropped when batch_size is None.
        """
        c = self.static_coeffs
        m = self.min_qubits
        n = max(1, m) if n_qubits is None else n_qubits
        if n < m:
            raise ValueError(f"n_qubits={n} is smaller than the {m} qubits this operator acts on")
        d = torch.einsum("kb,kij->bij", c, pauli.dense(self.x, self.z, n))
        return d if self.batch_size is not None else d[0]

    # ---- comparison and housekeeping ---------------------------------------------------------

    def allclose(self, other: "Operator", rtol: float = 1e-5, atol: float = 1e-8) -> bool:
        """torch.allclose on coeffs after aligning rows by mask and columns by Coeff.key().

        Missing rows and columns count as zero; batch axes broadcast. Structurally different but
        equal functions (sin(2t) vs 2 sin t cos t) compare unequal: compare H.at(times) instead.
        """
        if not isinstance(other, Operator):
            raise TypeError(f"allclose needs an Operator, got {type(other).__name__}")
        a, b = _on_device(self), _on_device(other)
        _merge_batch(a.batch_size, b.batch_size)
        (ca, cb), _ = _layout((a.coeffs.detach(), a.funcs), (b.coeffs.detach(), b.funcs))
        x, z = torch.cat([a.x, b.x]), torch.cat([a.z, b.z])
        ca = pauli.collect(x, z, torch.cat([ca, ca.new_zeros(b.n_terms, *ca.shape[1:])]))[2]
        cb = pauli.collect(x, z, torch.cat([cb.new_zeros(a.n_terms, *cb.shape[1:]), cb]))[2]
        return torch.allclose(ca, cb, rtol=rtol, atol=atol)

    def prune(self, tol: float = 1e-14) -> "Operator":
        """Drop rows whose every coefficient has |c| <= tol.

        Returns self unchanged when coeffs.requires_grad (rule 4): a small term can still have a
        non-zero gradient. Never called implicitly by the algebra.
        """
        if self.coeffs.requires_grad:
            return self
        keep = (self.coeffs.abs() > tol).flatten(1).any(1)
        return Operator(self.x[keep], self.z[keep], self.coeffs[keep], self.funcs, self.batch_size)

    @property
    def H(self) -> "Operator":
        """Adjoint: conj(coeffs), each func -> func.conj(); masks unchanged (unit Paulis are Hermitian)."""
        (c,), funcs = _layout((torch.conj_physical(self.coeffs), [f.conj() for f in self.funcs]))
        return Operator(self.x, self.z, c, funcs, self.batch_size)

    # ---- arithmetic (DESIGN §3 table) --------------------------------------------------------
    # Operand order in every binary op: Operator -> Coeff -> number/tensor/list/tuple/ndarray
    # (via torch.as_tensor(s).to(complex128), shape [] or [B]) -> other callable (UserFn) ->
    # NotImplemented (so Ket.__rmul__ can handle Operator * Ket). Coeff must be tested before the
    # callable case because Coeffs are callable.

    def __add__(self, other: object) -> "Operator":
        """A + B: concatenate rows, merge function columns by key, collect. A + s is A + s*I (D4)."""
        o = _operand(other)
        return NotImplemented if o is None else _add(self, _as_operator(o))

    def __radd__(self, other: object) -> "Operator":
        """s + A = A + s*I (D4). Fixes old bug 13."""
        o = _operand(other)
        return NotImplemented if o is None else _add(_as_operator(o), self)

    def __sub__(self, other: object) -> "Operator":
        """A - B = A + (-B)."""
        o = _operand(other)
        return NotImplemented if o is None else _add(self, -_as_operator(o))

    def __rsub__(self, other: object) -> "Operator":
        """s - A = s*I + (-A)."""
        o = _operand(other)
        return NotImplemented if o is None else _add(_as_operator(o), -self)

    def __neg__(self) -> "Operator":
        """-A: negate coeffs."""
        return Operator(self.x, self.z, -self.coeffs, self.funcs, self.batch_size)

    def __mul__(self, other: object) -> "Operator":
        """A*B (operator product), A*s (scalar or batch [B]), A*c (Coeff). D3: `*` for everything."""
        o = _operand(other)
        if o is None:
            return NotImplemented
        return _product(self, o) if isinstance(o, Operator) else _scale(self, o)

    def __rmul__(self, other: object) -> "Operator":
        """s*A, c*A, f*A for a plain callable f (D2). `tensor * A` and `[1., 2.] * A` reach here
        (checked in stage 1); stage 4 tests every operand type in both orders.
        """
        o = _operand(other)
        if o is None:
            return NotImplemented
        return _product(o, self) if isinstance(o, Operator) else _scale(self, o)

    def __truediv__(self, other: object) -> "Operator":
        """A / s = A * (1/s); A / c = A * c**-1 for a Coeff c."""
        o = _operand(other)
        if o is None or isinstance(o, Operator):
            return NotImplemented
        return _scale(self, o**-1 if isinstance(o, Coeff) else 1 / o)

    def __pow__(self, n: int) -> "Operator":
        """A**n for int n >= 0 by binary powering of the product; A**0 = I. Includes the
        coefficient for odd n (old bug 6). Other exponents raise TypeError.
        """
        if not isinstance(n, numbers.Integral) or n < 0:
            raise TypeError(f"Operator exponents must be ints >= 0, got {n!r}")
        n = int(n)
        if n == 0:
            return _on_device(I)
        result, base = None, self
        while True:  # binary powering through the one product
            if n & 1:
                result = base if result is None else _product(result, base)
            n >>= 1
            if not n:
                return result
            base = _product(base, base)

    __hash__ = None

    def __eq__(self, other: object) -> bool:
        """Raise TypeError('use A.allclose(B)') for Operator, Coeff and number operands; return
        NotImplemented otherwise (DESIGN §5, "Equality").
        """
        if isinstance(other, (Operator, Coeff, numbers.Number, Tensor)):
            raise TypeError("Operator == is not supported; use A.allclose(B)")
        return NotImplemented

    def __repr__(self) -> str:
        """Rows in canonical order, e.g. '(1, 2)*Z0*Z1 + 0.3*sin(2*t)*X0'. Zero rows are hidden;
        the identity prints as 'I'; batched coefficients print as tuples.
        """
        vals = self.coeffs.detach().cpu()
        terms = []
        for k in range(self.n_terms):
            coef = None  # the row's coefficient as a Coeff, for printing only
            for m in range(vals.shape[1]):
                v = vals[k, m]
                if not v.any():
                    continue
                c = Const(v[0].item() if bool((v == v[0]).all()) else v)  # equal batch entries print once
                minus_one = isinstance(c.value, numbers.Number) and c.value == -1
                g = c if m == 0 else (-self.funcs[m - 1] if minus_one else c * self.funcs[m - 1])
                coef = g if coef is None else coef + g
            if coef is not None:
                terms.append(_row_str(coef, self.x[k], self.z[k]))
        if not terms:
            return "0"
        return terms[0] + "".join(f" - {s[1:]}" if s.startswith("-") else f" + {s}" for s in terms[1:])


def _product(a: Operator, b: Operator, pairs: str = "all") -> Operator:
    """The one product implementation (DESIGN §3).

    For row pairs (k1, k2), restricted by `pairs` ('all', 'anticommuting' or 'commuting', using
    pauli.commutes on masks only): masks and phase from pauli.mul; coefficients
    phase * a.coeffs[k1, m1, :] * b.coeffs[k2, m2, :] -> [P, M1*M2, B']; funcs g_m1 * h_m2 with
    1*h = h and g*1 = g; then collect rows and merge equal function columns by key.
    """
    a, b = _on_device(a), _on_device(b)
    batch = _merge_batch(a.batch_size, b.batch_size)
    i, j = (g.flatten() for g in torch.meshgrid(torch.arange(a.n_terms, device=a.x.device),
                                                torch.arange(b.n_terms, device=a.x.device), indexing="ij"))
    if pairs != "all":
        com = pauli.commutes(a.x[i], a.z[i], b.x[j], b.z[j])
        keep = com if pairs == "commuting" else ~com
        i, j = i[keep], j[keep]
    x, z, phase = pauli.mul(a.x[i], a.z[i], b.x[j], b.z[j])
    ma, mb = a.coeffs.shape[1], b.coeffs.shape[1]
    c = phase[:, None, None, None] * a.coeffs[i][:, :, None, :] * b.coeffs[j][:, None, :, :]
    c = c.reshape(i.shape[0], ma * mb, c.shape[-1])  # column m1*mb + m2 holds g_m1 * h_m2
    ga, gb = (None, *a.funcs), (None, *b.funcs)
    funcs = [h if g is None else g if h is None else g * h for g in ga for h in gb][1:]
    (c,), funcs = _layout((c, funcs))
    x, z, c = pauli.collect(x, z, c)
    return Operator(x, z, c, funcs, batch)


def comm(a: Operator, b: Operator) -> Operator:
    """[A, B] = 2 * sum over anticommuting row pairs of a_i b_j P_i Q_j (HANDOFF §3.3).
    _product(a, b, 'anticommuting') times 2.
    """
    _check_operators(a, b)
    return 2 * _product(a, b, "anticommuting")


def acomm(a: Operator, b: Operator) -> Operator:
    """{A, B} = 2 * sum over commuting row pairs of a_i b_j P_i Q_j (HANDOFF §3.3).
    _product(a, b, 'commuting') times 2.
    """
    _check_operators(a, b)
    return 2 * _product(a, b, "commuting")


def X(i: int) -> Operator:
    """Pauli X on qubit i (0 <= i < 62): x = 1 << i, z = 0, coeffs [[[1]]]."""
    return _single(i, 1, 0)


def Y(i: int) -> Operator:
    """Pauli Y on qubit i (0 <= i < 62): x = z = 1 << i, coeffs [[[1]]]. Stored as Y, not iXZ."""
    return _single(i, 1, 1)


def Z(i: int) -> Operator:
    """Pauli Z on qubit i (0 <= i < 62): x = 0, z = 1 << i, coeffs [[[1]]]."""
    return _single(i, 0, 1)


def from_label(label: str) -> Operator:
    """Operator for a Pauli label; character i acts on qubit i (D1). from_label('XZ') = X(0)*Z(1),
    whose dense matrix is kron(X, Z). Uses pauli.from_label.
    """
    x, z = pauli.from_label(label)
    return Operator(x[None], z[None], torch.ones(1, 1, 1, dtype=C128, device=x.device))


# ---- helpers -----------------------------------------------------------------------------------

def _on_device(op: Operator) -> Operator:
    """op on get_device(); `.to` is differentiable and a no-op when already there (DESIGN §1)."""
    d = get_device()
    return Operator(op.x.to(d), op.z.to(d), op.coeffs.to(d), op.funcs, op.batch_size)


def _operand(o: object) -> "Operator | Coeff | Tensor | None":
    """Classify the other operand (order above): Operator, Coeff, scalar tensor [] or [B] on the
    device, or None for NotImplemented. A Const Coeff counts as a scalar.
    """
    if isinstance(o, Operator):
        return o
    if isinstance(o, Coeff) and not isinstance(o, Const):
        return o
    c = _lift(o)  # Const for a Const, number, tensor, list, tuple or ndarray (lists element-wise)
    if c is not None:
        v = c.value
        v = v.to(C128) if isinstance(v, Tensor) else torch.tensor(complex(v), dtype=C128)
        return v.to(get_device())
    if callable(o):
        return UserFn(o)
    return None


def _as_operator(o: "Operator | Coeff | Tensor") -> Operator:
    """A scalar or Coeff s becomes s*I (D4)."""
    return o if isinstance(o, Operator) else _scale(I, o)


def _scale(op: Operator, s: "Coeff | Tensor") -> Operator:
    """s*op for a scalar tensor [] or [B], or a Coeff (DESIGN §3 table)."""
    op = _on_device(op)
    if isinstance(s, Tensor):
        batch = _merge_batch(op.batch_size, s.shape[0] if s.ndim else None)
        return Operator(op.x, op.z, op.coeffs * s, op.funcs, batch)
    batch = _merge_batch(op.batch_size, s.batch_size)
    coeffs = torch.cat([torch.zeros_like(op.coeffs[:, :1]), op.coeffs], 1)  # static column -> s
    (c,), funcs = _layout((coeffs, [s, *(g * s for g in op.funcs)]))
    return Operator(op.x, op.z, c.expand(-1, -1, batch or 1), funcs, batch)


def _add(a: Operator, b: Operator) -> Operator:
    a, b = _on_device(a), _on_device(b)
    batch = _merge_batch(a.batch_size, b.batch_size)
    (ca, cb), funcs = _layout((a.coeffs, a.funcs), (b.coeffs, b.funcs))
    bp = batch or 1
    x, z, c = pauli.collect(torch.cat([a.x, b.x]), torch.cat([a.z, b.z]),
                            torch.cat([ca.expand(-1, -1, bp), cb.expand(-1, -1, bp)]))
    return Operator(x, z, c, funcs, batch)


def _layout(*parts: tuple[Tensor, "list[Coeff] | tuple[Coeff, ...]"]) -> tuple[list[Tensor], tuple[Coeff, ...]]:
    """Put coefficient tables [K_i, 1 + len(funcs_i), B_i] on one shared function-column list,
    merging functions with equal Coeff.key() (their columns are added, out of place).
    Column 0 stays the static column. Returns the re-laid tables and the shared funcs.
    """
    funcs, index, idxs = [], {}, []
    for _, fs in parts:
        idx = [0]
        for f in fs:
            k = f.key()
            if k not in index:
                index[k] = len(funcs) + 1
                funcs.append(f)
            idx.append(index[k])
        idxs.append(idx)
    m = len(funcs) + 1
    out = []
    for (c, _), idx in zip(parts, idxs):
        if idx == list(range(m)):
            out.append(c)
        else:
            out.append(c.new_zeros(c.shape[0], m, c.shape[2])
                       .index_add(1, torch.tensor(idx, device=c.device), c))
    return out, tuple(funcs)


def _check_operators(a: object, b: object) -> None:
    if not (isinstance(a, Operator) and isinstance(b, Operator)):
        raise TypeError("comm and acomm take two Operators")


def _single(i: int, xbit: int, zbit: int) -> Operator:
    if not isinstance(i, numbers.Integral) or isinstance(i, bool):
        raise TypeError(f"qubit index must be an int, got {type(i).__name__}")
    if not 0 <= i < pauli.MAX_QUBITS:
        raise ValueError(f"qubit index must be in [0, {pauli.MAX_QUBITS}), got {i}")
    d, m = get_device(), 1 << int(i)
    return Operator(torch.tensor([m * xbit], device=d), torch.tensor([m * zbit], device=d),
                    torch.ones(1, 1, 1, dtype=C128, device=d))


def _row_str(coef: Coeff, x: Tensor, z: Tensor) -> str:
    """'coef*X0*Z1' for one row; the identity prints as 'I'."""
    label = pauli.to_label(x, z, int(x | z).bit_length())
    p = "*".join(f"{ch}{q}" for q, ch in enumerate(label) if ch != "I") or "I"
    s, prec = _fmt(coef)
    if s == "1":
        return p
    if s == "-1":
        return "-" + p
    return f"({s})*{p}" if prec < 2 else f"{s}*{p}"


# The identity, created at import on the CPU. Binary ops move operands to mp.get_device() (DESIGN §1).
I = Operator(
    x=torch.zeros(1, dtype=torch.int64),
    z=torch.zeros(1, dtype=torch.int64),
    coeffs=torch.ones(1, 1, 1, dtype=torch.complex128),
)
