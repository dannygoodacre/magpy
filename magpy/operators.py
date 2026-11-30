"""The single operator type: a Pauli sum with static, time-dependent or batched coefficients
(D2, D3, D4, D9, D10; DESIGN §3). Filled in by stage 4.

    H(t) = sum_k ( sum_m coeffs[k, m, :] * g_m(t) ) * P_k,     g_0 = 1,  g_m = funcs[m-1]

Rows (x[k], z[k]) are unique and in canonical order (lexicographic in (x, z), from pauli.collect).
Column 0 of `coeffs` is the static part; column m >= 1 is each row's weight on time function m.
Static operators have M = 1 and funcs == ().

There is exactly one product implementation (`_product`); comm, acomm, ** and Coeff/scalar
multiplication reuse it or are pure tensor scalings. The old code's separate mixed-type paths were
where its bugs were (HANDOFF §4, §7). All algebra is out of place and never prunes (rule 1, rule 4).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from .coeff import Coeff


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
        raise NotImplementedError

    @property
    def is_static(self) -> bool:
        """True when M == 1 (no time functions). Structural."""
        raise NotImplementedError

    @property
    def min_qubits(self) -> int:
        """Highest qubit touched plus one, or 0 for identity-only operators (D5). pauli.min_qubits."""
        raise NotImplementedError

    @property
    def static_coeffs(self) -> Tensor:  # complex128[K, B']
        """coeffs[:, 0]. Raises TypeError for a time-dependent operator (evaluate with H(t) first)."""
        raise NotImplementedError

    @property
    def is_hermitian(self) -> bool:
        """Static operators only: every coefficient is real, tested exactly on detached values.

        Rows are unique unit Pauli strings, which are Hermitian, so H is Hermitian iff all its
        coefficients are real. TypeError for time-dependent operators (DESIGN Later).
        """
        raise NotImplementedError

    @property
    def is_commuting(self) -> bool:
        """Every pair of rows commutes (pauli.commutes on all pairs). Structural, vectorised."""
        raise NotImplementedError

    # ---- evaluation --------------------------------------------------------------------------

    def at(self, times: Tensor) -> Tensor:  # float64[T] -> complex128[K, B', T]
        """Coefficients at many times, aligned with self.x and self.z (DESIGN §3).

        G = stack([1, g_1(times), ..., g_{M-1}(times)]) broadcast to [M, B', T];
        return torch.einsum('kmb,mbt->kbt', coeffs, G).
        """
        raise NotImplementedError

    def __call__(self, time: float | Tensor) -> "Operator":
        """Static operator H(time): `at` with T = 1, coeffs [K, 1, B']. A static H returns itself.
        `time` is a Python float or a 0-d tensor; anything else raises TypeError.
        """
        raise NotImplementedError

    def dense(self, n_qubits: int | None = None) -> Tensor:  # complex128[D, D] or [B, D, D]
        """Dense matrix sum_k c_k * pauli.dense(P_k) with qubit 0 leftmost (D1), D = 2**N.

        N = n_qubits, or max(1, min_qubits) when omitted (D5). Static operators only. The batch
        axis comes first and is dropped when batch_size is None.
        """
        raise NotImplementedError

    # ---- comparison and housekeeping ---------------------------------------------------------

    def allclose(self, other: "Operator", rtol: float = 1e-5, atol: float = 1e-8) -> bool:
        """torch.allclose on coeffs after aligning rows by mask and columns by Coeff.key().

        Missing rows and columns count as zero; batch axes broadcast. Structurally different but
        equal functions (sin(2t) vs 2 sin t cos t) compare unequal: compare H.at(times) instead.
        """
        raise NotImplementedError

    def prune(self, tol: float = 1e-14) -> "Operator":
        """Drop rows whose every coefficient has |c| <= tol.

        Returns self unchanged when coeffs.requires_grad (rule 4): a small term can still have a
        non-zero gradient. Never called implicitly by the algebra.
        """
        raise NotImplementedError

    @property
    def H(self) -> "Operator":
        """Adjoint: conj(coeffs), each func -> func.conj(); masks unchanged (unit Paulis are Hermitian)."""
        raise NotImplementedError

    # ---- arithmetic (DESIGN §3 table) --------------------------------------------------------
    # Operand order in every binary op: Operator -> Coeff -> number/tensor/list/tuple/ndarray
    # (via torch.as_tensor(s).to(complex128), shape [] or [B]) -> other callable (UserFn) ->
    # NotImplemented (so Ket.__rmul__ can handle Operator * Ket). Coeff must be tested before the
    # callable case because Coeffs are callable.

    def __add__(self, other: object) -> "Operator":
        """A + B: concatenate rows, merge function columns by key, collect. A + s is A + s*I (D4)."""
        raise NotImplementedError

    def __radd__(self, other: object) -> "Operator":
        """s + A = A + s*I (D4). Fixes old bug 13."""
        raise NotImplementedError

    def __sub__(self, other: object) -> "Operator":
        """A - B = A + (-B)."""
        raise NotImplementedError

    def __rsub__(self, other: object) -> "Operator":
        """s - A = s*I + (-A)."""
        raise NotImplementedError

    def __neg__(self) -> "Operator":
        """-A: negate coeffs."""
        raise NotImplementedError

    def __mul__(self, other: object) -> "Operator":
        """A*B (operator product), A*s (scalar or batch [B]), A*c (Coeff). D3: `*` for everything."""
        raise NotImplementedError

    def __rmul__(self, other: object) -> "Operator":
        """s*A, c*A, f*A for a plain callable f (D2). `tensor * A` and `[1., 2.] * A` reach here
        (checked in stage 1); stage 4 tests every operand type in both orders.
        """
        raise NotImplementedError

    def __truediv__(self, other: object) -> "Operator":
        """A / s = A * (1/s); A / c = A * c**-1 for a Coeff c."""
        raise NotImplementedError

    def __pow__(self, n: int) -> "Operator":
        """A**n for int n >= 0 by binary powering of the product; A**0 = I. Includes the
        coefficient for odd n (old bug 6). Other exponents raise TypeError.
        """
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        """Raise TypeError('use A.allclose(B)') for Operator, Coeff and number operands; return
        NotImplemented otherwise (DESIGN §5, "Equality").
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        """Rows in canonical order, e.g. '(1, 2)*Z0*Z1 + 0.3*sin(2*t)*X0'. Zero rows are hidden;
        the identity prints as 'I'; batched coefficients print as tuples.
        """
        raise NotImplementedError


def _product(a: Operator, b: Operator, pairs: str = "all") -> Operator:
    """The one product implementation (DESIGN §3).

    For row pairs (k1, k2), restricted by `pairs` ('all', 'anticommuting' or 'commuting', using
    pauli.commutes on masks only): masks and phase from pauli.mul; coefficients
    phase * a.coeffs[k1, m1, :] * b.coeffs[k2, m2, :] -> [P, M1*M2, B']; funcs g_m1 * h_m2 with
    1*h = h and g*1 = g; then collect rows and merge equal function columns by key.
    """
    raise NotImplementedError


def comm(a: Operator, b: Operator) -> Operator:
    """[A, B] = 2 * sum over anticommuting row pairs of a_i b_j P_i Q_j (HANDOFF §3.3).
    _product(a, b, 'anticommuting') times 2.
    """
    raise NotImplementedError


def acomm(a: Operator, b: Operator) -> Operator:
    """{A, B} = 2 * sum over commuting row pairs of a_i b_j P_i Q_j (HANDOFF §3.3).
    _product(a, b, 'commuting') times 2.
    """
    raise NotImplementedError


def X(i: int) -> Operator:
    """Pauli X on qubit i (0 <= i < 62): x = 1 << i, z = 0, coeffs [[[1]]]."""
    raise NotImplementedError


def Y(i: int) -> Operator:
    """Pauli Y on qubit i (0 <= i < 62): x = z = 1 << i, coeffs [[[1]]]. Stored as Y, not iXZ."""
    raise NotImplementedError


def Z(i: int) -> Operator:
    """Pauli Z on qubit i (0 <= i < 62): x = 0, z = 1 << i, coeffs [[[1]]]."""
    raise NotImplementedError


def from_label(label: str) -> Operator:
    """Operator for a Pauli label; character i acts on qubit i (D1). from_label('XZ') = X(0)*Z(1),
    whose dense matrix is kron(X, Z). Uses pauli.from_label.
    """
    raise NotImplementedError


# The identity, created at import on the CPU. Binary ops move operands to mp.get_device() (DESIGN §1).
I = Operator(
    x=torch.zeros(1, dtype=torch.int64),
    z=torch.zeros(1, dtype=torch.int64),
    coeffs=torch.ones(1, 1, 1, dtype=torch.complex128),
)
