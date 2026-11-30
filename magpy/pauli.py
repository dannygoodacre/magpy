"""Vectorised Pauli-string primitives on int64 mask tensors (DESIGN §2). Filled in by stage 2.

A Pauli string is a pair of int64 masks (x, z). Bit i of each mask refers to qubit i:
(x_i, z_i) = (0,0) I, (1,0) X, (0,1) Z, (1,1) Y. Y is stored as itself, never as iXZ; the
relation Y = iXZ appears only in the phase formula of `mul` and in `basis_action`.

Masks satisfy 0 <= m < 2**62 (D10), so the sign bit is never set and arithmetic `>>` is safe.

Dense matrices and kets are MSB-first (D1: qubit 0 is the leftmost Kronecker factor).
`to_index_bits` is the ONLY place where the two bit orders are converted.

Every function broadcasts over leading dimensions. Masks never carry gradients, so reading them
into Python is allowed (structure, DESIGN §9). Coefficients pass through `collect` and `overlap`
out of place, so gradients flow.
"""

from torch import Tensor

MAX_QUBITS = 62


def popcount(v: Tensor) -> Tensor:
    """Number of set bits of each element.

    v: int64[...], every element >= 0 (masks, or ANDs that include a non-negative mask).
    Returns int64[...].

    Use a 256-entry lookup table over the 8 bytes: sum_k table[(v >> 8k) & 0xFF].
    Not the SWAR multiply trick: it overflows int64 (REWRITE_PLAN stage 2 gotcha).
    """
    raise NotImplementedError


def mul(x1: Tensor,  # int64[...]
        z1: Tensor,  # int64[...]
        x2: Tensor,  # int64[...]
        z2: Tensor,  # int64[...]
        ) -> tuple[Tensor, Tensor, Tensor]:  # (int64[...], int64[...], complex128[...])
    """Product of unit Pauli strings: P1 P2 = phase * P3.  HANDOFF §3.2 [verified].

    x3 = x1 ^ x2,  z3 = z1 ^ z2,  phase = i ** ((pos - neg) mod 4), where
        pos = popcount(x1&~z1 & x2&z2) + popcount(x1&z1 & ~x2&z2) + popcount(~x1&z1 & x2&~z2)
        neg = popcount(x1&z1 & x2&~z2) + popcount(~x1&z1 & x2&z2) + popcount(x1&~z1 & ~x2&z2)
    Per qubit: XY = iZ, YZ = iX, ZX = iY, YX = -iZ, ZY = -iX, XZ = -iY, PP = I.
    Inputs broadcast; e.g. x1[:, None] with x2[None, :] gives every pair [K1, K2].
    """
    raise NotImplementedError


def commutes(x1: Tensor, z1: Tensor, x2: Tensor, z2: Tensor) -> Tensor:  # int64[...] x4 -> bool[...]
    """True where P1 and P2 commute: popcount((z1 & x2) ^ (x1 & z2)) is even.  HANDOFF §3.3 [verified].

    Any two Pauli strings either commute or anticommute. [P, Q] = 2PQ when they anticommute;
    {P, Q} = 2PQ when they commute.
    """
    raise NotImplementedError


def collect(x: Tensor,  # int64[R]
            z: Tensor,  # int64[R]
            c: Tensor,  # complex128[R, ...]
            ) -> tuple[Tensor, Tensor, Tensor]:  # (int64[K], int64[K], complex128[K, ...])
    """Merge rows with equal (x, z) by adding their coefficients.

    rows, inv = torch.unique(torch.stack([x, z], 1), dim=0, return_inverse=True)
    c_out = c.new_zeros((K, *c.shape[1:])).index_add(0, inv, c)     # out of place (rule 1)

    Output rows are in canonical order: lexicographic in (x, z) (DESIGN §2). The two masks cannot
    be packed into one int64 key. Never drops rows, including exact zeros (pruning is separate,
    rule 4).
    """
    raise NotImplementedError


def to_index_bits(mask: Tensor, n_qubits: int) -> Tensor:  # int64[...] -> int64[...]
    """THE bit-order helper (D1, DESIGN §2): bit i of `mask` (qubit i) -> bit n_qubits-1-i.

    Converts a mask to the MSB-first convention of dense matrices and kets, and back
    (it is an involution). Raises ValueError if any mask has a bit at position >= n_qubits.
    Test this helper on its own first (REWRITE_PLAN stage 2 gotcha).
    """
    raise NotImplementedError


def basis_action(x: Tensor,      # int64[K]
                 z: Tensor,      # int64[K]
                 index: Tensor,  # int64[D'], basis indices in the MSB convention (D1)
                 n_qubits: int,
                 ) -> tuple[Tensor, Tensor]:  # (int64[K, D'], complex128[K, D'])
    """P|j> = phase * |j_out> for each Pauli row and basis index.  HANDOFF §6.1 under D1.

    With x' = to_index_bits(x, N) and z' = to_index_bits(z, N):
        j_out = j ^ x',   phase = i ** popcount(x & z) * (-1) ** popcount(j & z').
    Checks: Y|0> = i|1>, Y|1> = -i|0>; X(0) on N = 2 flips the MSB (kron(X, I)).
    """
    raise NotImplementedError


def dense(x: Tensor, z: Tensor, n_qubits: int) -> Tensor:  # int64[K] x2 -> complex128[K, D, D]
    """Dense matrices of unit Pauli strings, D = 2**n_qubits (old bug 8: not n_qubits**2).

    M[j_out, j] = phase from `basis_action`, which equals kron(M_0, ..., M_{N-1}) with qubit 0
    leftmost (D1). Raises ValueError if a mask touches a qubit >= n_qubits.
    """
    raise NotImplementedError


def from_label(label: str) -> tuple[Tensor, Tensor]:  # (int64[], int64[])
    """Masks of a Pauli label. Character i acts on qubit i (D1): 'XZ' is X on 0, Z on 1.

    Characters I, X, Y, Z; at most MAX_QUBITS of them. Anything else raises ValueError (old bug 9).
    """
    raise NotImplementedError


def to_label(x: Tensor, z: Tensor, n_qubits: int) -> str:  # int64[] x2 -> str
    """Inverse of `from_label` for one Pauli string, padded with 'I' to n_qubits characters."""
    raise NotImplementedError


def min_qubits(x: Tensor, z: Tensor) -> int:  # int64[K] x2 -> int
    """Highest qubit touched by any row, plus one, or 0 if every row is the identity (D5).

    Reads the masks into Python; allowed because masks are structure (DESIGN §9).
    """
    raise NotImplementedError


def overlap(x1: Tensor, z1: Tensor, c1: Tensor,  # int64[K1], int64[K1], complex128[K1, B']
            x2: Tensor, z2: Tensor, c2: Tensor,  # int64[K2], int64[K2], complex128[K2, B']
            ) -> Tensor:  # complex128[B']
    """Sum over masks present in both operators of c1 * c2 (no conjugation). Filled in by stage 5.

    The core of trace, expect, inner and purity: tr(A B) = 2**N * overlap(A, B) for unit Paulis,
    since tr(P Q) = 2**N delta_PQ (HANDOFF §4.5). Callers conjugate c1 when they need tr(A^dagger B).
    Out of place; gradients flow through c1 and c2.
    """
    raise NotImplementedError
