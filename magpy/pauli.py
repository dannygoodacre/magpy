"""Vectorised Pauli-string primitives on int64 mask tensors (DESIGN §2). `overlap` is stage 5.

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

import torch
from torch import Tensor

from ._config import get_device

MAX_QUBITS = 62

_BYTE_COUNTS = torch.tensor([bin(b).count("1") for b in range(256)], dtype=torch.int64)
_BYTE_SHIFTS = torch.arange(0, 64, 8, dtype=torch.int64)
_I_POWERS = torch.tensor([1, 1j, -1, -1j], dtype=torch.complex128)  # i**k, exact


def _i_pow(k: Tensor) -> Tensor:
    """i ** k for int64 k (any sign), as exact complex128 values."""
    return _I_POWERS.to(k.device)[k % 4]


def popcount(v: Tensor) -> Tensor:
    """Number of set bits of each element.

    v: int64[...], every element >= 0 (masks, or ANDs that include a non-negative mask).
    Returns int64[...].

    Use a 256-entry lookup table over the 8 bytes: sum_k table[(v >> 8k) & 0xFF].
    Not the SWAR multiply trick: it overflows int64 (REWRITE_PLAN stage 2 gotcha).
    """
    shifts = _BYTE_SHIFTS.to(v.device)
    return _BYTE_COUNTS.to(v.device)[(v[..., None] >> shifts) & 0xFF].sum(-1)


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
    X1, Y1, Z1 = x1 & ~z1, x1 & z1, ~x1 & z1  # per-qubit X / Y / Z sites of P1; all >= 0
    X2, Y2, Z2 = x2 & ~z2, x2 & z2, ~x2 & z2
    pos = popcount(X1 & Y2) + popcount(Y1 & Z2) + popcount(Z1 & X2)
    neg = popcount(Y1 & X2) + popcount(Z1 & Y2) + popcount(X1 & Z2)
    return x1 ^ x2, z1 ^ z2, _i_pow(pos - neg)


def commutes(x1: Tensor, z1: Tensor, x2: Tensor, z2: Tensor) -> Tensor:  # int64[...] x4 -> bool[...]
    """True where P1 and P2 commute: popcount((z1 & x2) ^ (x1 & z2)) is even.  HANDOFF §3.3 [verified].

    Any two Pauli strings either commute or anticommute. [P, Q] = 2PQ when they anticommute;
    {P, Q} = 2PQ when they commute.
    """
    return popcount((z1 & x2) ^ (x1 & z2)) % 2 == 0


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
    rows, inv = torch.unique(torch.stack([x, z], 1), dim=0, return_inverse=True)
    c_out = c.new_zeros((rows.shape[0], *c.shape[1:])).index_add(0, inv, c)
    return rows[:, 0], rows[:, 1], c_out


def to_index_bits(mask: Tensor, n_qubits: int) -> Tensor:  # int64[...] -> int64[...]
    """THE bit-order helper (D1, DESIGN §2): bit i of `mask` (qubit i) -> bit n_qubits-1-i.

    Converts a mask to the MSB-first convention of dense matrices and kets, and back
    (it is an involution). Raises ValueError if any mask has a bit at position >= n_qubits.
    Test this helper on its own first (REWRITE_PLAN stage 2 gotcha).
    """
    if not 0 <= n_qubits <= MAX_QUBITS:
        raise ValueError(f"n_qubits must be in [0, {MAX_QUBITS}], got {n_qubits}")
    if bool(((mask < 0) | (mask >> n_qubits != 0)).any()):  # masks are structure (DESIGN §9)
        raise ValueError(f"mask touches a qubit >= n_qubits = {n_qubits}")
    i = torch.arange(n_qubits, dtype=torch.int64, device=mask.device)
    return (((mask[..., None] >> i) & 1) << (n_qubits - 1 - i)).sum(-1)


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
    xi = to_index_bits(x, n_qubits)[:, None]
    zi = to_index_bits(z, n_qubits)[:, None]
    j = index[None, :]
    return j ^ xi, _i_pow(popcount(x & z)[:, None] + 2 * popcount(j & zi))


def dense(x: Tensor, z: Tensor, n_qubits: int) -> Tensor:  # int64[K] x2 -> complex128[K, D, D]
    """Dense matrices of unit Pauli strings, D = 2**n_qubits (old bug 8: not n_qubits**2).

    M[j_out, j] = phase from `basis_action`, which equals kron(M_0, ..., M_{N-1}) with qubit 0
    leftmost (D1). Raises ValueError if a mask touches a qubit >= n_qubits.
    """
    d = 2 ** n_qubits
    j_out, phase = basis_action(x, z, torch.arange(d, device=x.device), n_qubits)
    m = torch.zeros(x.shape[0], d, d, dtype=torch.complex128, device=x.device)
    return m.scatter(1, j_out[:, None, :], phase[:, None, :])  # m[k, j_out[k, j], j] = phase[k, j]


def from_label(label: str) -> tuple[Tensor, Tensor]:  # (int64[], int64[])
    """Masks of a Pauli label. Character i acts on qubit i (D1): 'XZ' is X on 0, Z on 1.

    Characters I, X, Y, Z; at most MAX_QUBITS of them. Anything else raises ValueError (old bug 9).
    The empty label is the identity.
    """
    if len(label) > MAX_QUBITS or set(label) - set("IXYZ"):
        raise ValueError(f"label must be at most {MAX_QUBITS} of the characters IXYZ, got {label!r}")
    x = sum(1 << i for i, ch in enumerate(label) if ch in "XY")
    z = sum(1 << i for i, ch in enumerate(label) if ch in "YZ")
    return (torch.tensor(x, dtype=torch.int64, device=get_device()),
            torch.tensor(z, dtype=torch.int64, device=get_device()))


def to_label(x: Tensor, z: Tensor, n_qubits: int) -> str:  # int64[] x2 -> str
    """Inverse of `from_label` for one Pauli string, padded with 'I' to n_qubits characters.

    Raises ValueError if the string touches a qubit >= n_qubits.
    """
    xi, zi = int(x), int(z)
    if (xi | zi) >> n_qubits:
        raise ValueError(f"Pauli string touches a qubit >= n_qubits = {n_qubits}")
    return "".join("IXZY"[(xi >> q & 1) | (zi >> q & 1) << 1] for q in range(n_qubits))


def min_qubits(x: Tensor, z: Tensor) -> int:  # int64[K] x2 -> int
    """Highest qubit touched by any row, plus one, or 0 if every row is the identity (D5).

    Reads the masks into Python; allowed because masks are structure (DESIGN §9).
    """
    # bit_length of the largest x|z equals the largest bit_length
    return int((x | z).max()).bit_length() if x.numel() else 0


def overlap(x1: Tensor, z1: Tensor, c1: Tensor,  # int64[K1], int64[K1], complex128[K1, B']
            x2: Tensor, z2: Tensor, c2: Tensor,  # int64[K2], int64[K2], complex128[K2, B']
            ) -> Tensor:  # complex128[B']
    """Sum over masks present in both operators of c1 * c2 (no conjugation).

    The core of trace, expect, inner and purity: tr(A B) = 2**N * overlap(A, B) for unit Paulis,
    since tr(P Q) = 2**N delta_PQ (HANDOFF §4.5). Callers conjugate c1 when they need tr(A^dagger B).
    Out of place; gradients flow through c1 and c2. Rows are matched with torch.unique, so repeated
    rows are summed first and memory stays O(K1 + K2).
    """
    rows = torch.stack([torch.cat([x1, x2]), torch.cat([z1, z2])], 1)
    _, inv = torch.unique(rows, dim=0, return_inverse=True)
    u = int(inv.max()) + 1 if inv.numel() else 0  # structural: computed from masks
    k1 = x1.shape[0]
    a = c1.new_zeros(u, c1.shape[1]).index_add(0, inv[:k1], c1)
    b = c2.new_zeros(u, c2.shape[1]).index_add(0, inv[k1:], c2)
    return (a * b).sum(0)
