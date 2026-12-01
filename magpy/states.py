"""States and the state protocol (D5, D11; DESIGN §6).

Magnus, splitting and the time loop interact with states only through `State`: rotate, expect,
n_qubits and batch_size. They are written once for both state types; the state type decides
everything that differs (density vs ket, D11).

DensityState: stage 8 (rotate), stage 5 (expect). Ket and its constructors: stage 10.
"""

import math
from dataclasses import dataclass
from typing import Protocol, Self

import torch
from torch import Tensor

from . import pauli
from ._config import get_device
from .coeff import _merge_batch
from .operators import Operator, _on_device


class State(Protocol):
    """What solvers may use. States are immutable; rotate returns a new state."""

    n_qubits: int
    batch_size: int | None  # None = unbatched

    def rotate(self, x: Tensor, z: Tensor, theta: Tensor) -> Self:
        """Apply exp(-i theta P) for one Pauli string P = (x, z): int64[] each; theta: complex128[]
        (unbatched) or [B] (batched)."""
        raise NotImplementedError

    def expect(self, O: Operator) -> Tensor:  # [] or [B]
        """Expectation value of a static observable; dtype per D6."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class DensityState:
    """rho = op on n_qubits qubits, as a Pauli sum (HANDOFF §1, §4.5)."""

    op: Operator            # static: coeffs complex128[K, 1, B']
    n_qubits: int           # fixed at creation (D5); op.min_qubits <= n_qubits
    prune_tol: float = 1e-14

    def __post_init__(self):
        if not isinstance(self.op, Operator) or not self.op.is_static:
            raise TypeError("a DensityState needs a static Operator")
        if not self.op.min_qubits <= self.n_qubits <= pauli.MAX_QUBITS:
            raise ValueError(f"n_qubits={self.n_qubits} must be in [{self.op.min_qubits}, "
                             f"{pauli.MAX_QUBITS}] for this operator")

    @property
    def batch_size(self) -> int | None:
        """op.batch_size."""
        return self.op.batch_size

    def rotate(self, x: Tensor, z: Tensor, theta: Tensor) -> "DensityState":
        """rho -> e^{-i theta P} rho e^{+i theta P}.  HANDOFF §6.4 closed form. Stage 8.

        Each row Q of rho: unchanged if [P, Q] = 0, else Q -> cos(2 theta) Q + i sin(2 theta) QP
        (QP and its phase from pauli.mul). Anticommuting rows are chosen by a structural mask, then
        pauli.collect, then prune rows with 2**N * max_b |rho_P| <= prune_tol unless the coefficients
        require grad (rule 4). Coefficients broadcast to theta's batch.

        The identity holds for any complex theta, but equals U rho U^dagger only for real theta
        (Hermitian H; a documented precondition of evolve). For P = I every row commutes, so rho is
        unchanged: identity terms of Theta drop out on the density path (D11).

        theta: complex128[] (unbatched) or [B] (batched, B = 1 included; as for Coeff tensors).
        """
        d = get_device()
        rho = _on_device(self.op)
        x, z = x.to(d), z.to(d)
        theta = torch.as_tensor(theta).to(device=d, dtype=torch.complex128)
        batch = _merge_batch(rho.batch_size, theta.shape[0] if theta.ndim else None)
        c = rho.static_coeffs                                        # [K, B']
        anti = ~pauli.commutes(rho.x, rho.z, x, z)                   # [K], structural
        cos2, sin2 = torch.cos(2 * theta), torch.sin(2 * theta)      # [] or [B]
        kept = c * torch.where(anti[:, None], cos2, torch.ones_like(cos2))
        qx, qz, ph = pauli.mul(rho.x[anti], rho.z[anti], x, z)       # QP = ph * (qx, qz)
        new = 1j * sin2 * ph[:, None] * c[anti]                     # same batch width as kept
        rx, rz, rc = pauli.collect(torch.cat([rho.x, qx]), torch.cat([rho.z, qz]), torch.cat([kept, new]))
        if not rc.requires_grad:  # rule 4
            keep = 2**self.n_qubits * rc.abs().amax(1) > self.prune_tol
            rx, rz, rc = rx[keep], rz[keep], rc[keep]
        return DensityState(Operator(rx, rz, rc[:, None, :], (), batch), self.n_qubits, self.prune_tol)

    def expect(self, O: Operator) -> Tensor:  # [] or [B]
        """tr(rho O) = 2**N * pauli.overlap(rho, O). float64 (via .real) when O.is_hermitian (every
        coefficient real up to REAL_RTOL, detached), else complex128 (D6). O must be static and fit
        in N qubits. Stage 5.
        """
        if not isinstance(O, Operator):
            raise TypeError(f"observable must be an Operator, got {type(O).__name__}")
        if O.min_qubits > self.n_qubits:
            raise ValueError(f"observable acts on {O.min_qubits} qubits; the state has {self.n_qubits}")
        rho, O = _on_device(self.op), _on_device(O)
        batch = _merge_batch(rho.batch_size, O.batch_size)
        v = 2**self.n_qubits * pauli.overlap(rho.x, rho.z, rho.static_coeffs, O.x, O.z, O.static_coeffs)
        if O.is_hermitian:
            v = v.real
        return v if batch is not None else v[0]


@dataclass(frozen=True, eq=False)
class Ket:
    """Pure state psi as a dense vector, index MSB-first (D1). Stage 10.

    Memory is 2**N per batch member; no sparse states (REWRITE_PLAN stage 10). Build it with
    ket, basis or Ket.from_dense rather than the constructor.
    """

    data: Tensor                   # complex128[B', D], D = 2**n_qubits
    n_qubits: int
    batch_size: int | None = None

    def __post_init__(self):
        if not isinstance(self.data, Tensor) or self.data.dtype != torch.complex128 or self.data.ndim != 2:
            raise TypeError("Ket data must be a complex128 tensor of shape [B', 2**n_qubits]")
        if not 1 <= self.n_qubits <= pauli.MAX_QUBITS or self.data.shape != (self.batch_size or 1, 2**self.n_qubits):
            raise ValueError(f"Ket data has shape {tuple(self.data.shape)}, expected "
                             f"({self.batch_size or 1}, 2**{self.n_qubits}) with n_qubits >= 1")

    def rotate(self, x: Tensor, z: Tensor, theta: Tensor) -> "Ket":
        """psi -> cos(theta) psi - i sin(theta) P psi  (HANDOFF §3.6, §6.1). P psi via
        pauli.basis_action as a gather (out of place). Identity rows are kept and give the global
        phase e^{-i theta} (D11). Valid for any complex theta.

        theta: complex128[] (unbatched) or [B] (batched), as for DensityState.rotate.
        """
        d = get_device()
        data = self.data.to(d)
        theta = torch.as_tensor(theta).to(device=d, dtype=torch.complex128)
        batch = _merge_batch(self.batch_size, theta.shape[0] if theta.ndim else None)
        p_psi = _paulis_on(x.to(d)[None], z.to(d)[None], data, self.n_qubits)[:, 0]  # [B', D]
        theta = theta[..., None]  # [] -> [1], [B] -> [B, 1]
        out = torch.cos(theta) * data - 1j * torch.sin(theta) * p_psi
        return Ket(out, self.n_qubits, batch)

    def expect(self, O: Operator) -> Tensor:  # [] or [B]
        """<psi|O|psi> = sum_P o_P <psi|P psi>, without dense matrices. float64 when every coefficient
        of O is real (D6, O.is_hermitian), else complex128.
        """
        O, batch = self._fit(O)
        data = self.data.to(get_device())
        amp = torch.einsum("bd,bkd->bk", data.conj(), _paulis_on(O.x, O.z, data, self.n_qubits))
        v = (amp * O.static_coeffs.T).sum(-1)  # [B'] broadcast with O's [B'_O]
        if O.is_hermitian:
            v = v.real
        return v if batch is not None else v[0]

    def norm(self) -> Tensor:  # float64[] or [B]
        """||psi||_2."""
        v = torch.linalg.vector_norm(self.data, dim=-1)
        return v if self.batch_size is not None else v[0]

    def to_density(self) -> DensityState:
        """rho_P = <psi|P|psi> / 2**N for all 4**N strings P (HANDOFF §6.1). Costs O(4**N * 2**N)
        time and O(B * 4**N * 2**N) memory. Every row is kept (no pruning). rho_P is real for
        Hermitian P, so the real part is taken: this removes rounding residue and keeps gradients.
        """
        d, n = get_device(), self.n_qubits
        m = torch.arange(2**n, dtype=torch.int64, device=d)
        x, z = (a.reshape(-1) for a in torch.meshgrid(m, m, indexing="ij"))
        data = self.data.to(d)
        amp = torch.einsum("bd,bkd->kb", data.conj(), _paulis_on(x, z, data, n)).real / 2**n
        x, z, c = pauli.collect(x, z, amp.to(torch.complex128))
        return DensityState(Operator(x, z, c[:, None, :], (), self.batch_size), n)

    @classmethod
    def from_dense(cls, vector: Tensor) -> "Ket":  # complex128[D] or [B, D], MSB-first (D1)
        """Wrap a dense state vector; D must be a power of two (D >= 2). Not normalised."""
        v = torch.as_tensor(vector).to(device=get_device(), dtype=torch.complex128)  # keeps the graph
        if v.ndim not in (1, 2):
            raise ValueError("a dense ket must have shape [D] or [B, D]")
        dim = v.shape[-1]
        if dim < 2 or dim & (dim - 1):
            raise ValueError(f"the last dimension must be a power of two >= 2, got {dim}")
        n = dim.bit_length() - 1
        return cls(v, n, v.shape[0]) if v.ndim == 2 else cls(v[None], n, None)

    def __rmul__(self, other: Operator) -> "Ket":
        """O * psi = sum_k o_k P_k psi, vectorised over rows with pauli.basis_action (no dense
        matrices). Static O only. Reached because Operator.__mul__ returns NotImplemented for Kets.
        """
        if not isinstance(other, Operator):
            return NotImplemented
        O, batch = self._fit(other)
        data = self.data.to(get_device())
        p_psi = _paulis_on(O.x, O.z, data, self.n_qubits)            # [B', K, D]
        return Ket((p_psi * O.static_coeffs.T[..., None]).sum(1), self.n_qubits, batch)

    def _fit(self, O: Operator) -> tuple[Operator, int | None]:
        """O on the device, checked to be a static Operator inside N qubits; the merged batch."""
        if not isinstance(O, Operator):
            raise TypeError(f"expected an Operator, got {type(O).__name__}")
        if not O.is_static:
            raise TypeError("time-dependent operator: evaluate it with H(t) first")
        if O.min_qubits > self.n_qubits:
            raise ValueError(f"operator acts on {O.min_qubits} qubits; the ket has {self.n_qubits}")
        return _on_device(O), _merge_batch(self.batch_size, O.batch_size)


def _paulis_on(x: Tensor, z: Tensor, data: Tensor, n_qubits: int) -> Tensor:
    """P_k psi for every row: int64[K] x2, complex128[B', D] -> complex128[B', K, D].

    pauli.basis_action gives P|j> = phase_j |j ^ x'>, so (P psi)[m] = phase[m ^ x'] psi[m ^ x'],
    a gather at j_out (since j_out[m] = m ^ x'). Out of place.
    """
    j_out, phase = pauli.basis_action(x, z, torch.arange(data.shape[-1], device=data.device), n_qubits)
    return (phase * data[:, None, :]).gather(-1, j_out.expand(data.shape[0], -1, -1))


_R2 = math.sqrt(0.5)  # correctly rounded 1/sqrt2
_SINGLE = {"0": (1, 0), "1": (0, 1), "+": (_R2, _R2), "-": (_R2, -_R2), "r": (_R2, 1j * _R2), "l": (_R2, -1j * _R2)}


def ket(label: str) -> Ket:
    """Product state from a label; character i is qubit i (D1). Characters: '0', '1',
    '+' = (|0> + |1>)/sqrt2, '-' = (|0> - |1>)/sqrt2, 'r' = (|0> + i|1>)/sqrt2, 'l' = (|0> - i|1>)/sqrt2.
    ket('01') == kron(|0>, |1>) == basis(2, 1). Stage 10.
    """
    if not label or any(ch not in _SINGLE for ch in label):
        raise ValueError(f"ket labels use the characters {''.join(_SINGLE)}, got {label!r}")
    v = torch.ones(1, dtype=torch.complex128)
    for ch in label:  # kron with qubit 0 leftmost (D1)
        v = torch.kron(v, torch.tensor(_SINGLE[ch], dtype=torch.complex128))
    return Ket(v[None].to(get_device()), len(label))


def basis(n_qubits: int, index: int) -> Ket:
    """Computational basis state |index> on n_qubits, index in the MSB convention (D1). Stage 10."""
    if not 1 <= n_qubits <= pauli.MAX_QUBITS or not 0 <= index < 2**n_qubits:
        raise ValueError(f"need 1 <= n_qubits <= {pauli.MAX_QUBITS} and 0 <= index < 2**n_qubits")
    e = torch.nn.functional.one_hot(torch.tensor([index], device=get_device()), 2**n_qubits)
    return Ket(e.to(torch.complex128), n_qubits)


def as_state(obj: Operator | DensityState | Ket, n_qubits: int) -> DensityState | Ket:
    """Static Operator -> DensityState(obj, n_qubits). A State -> itself, after checking that its
    n_qubits equals n_qubits. A time-dependent Operator or any other type -> TypeError.
    Used by evolve and qinfo (D5). Stage 5 (Operator, DensityState) and stage 10 (Ket).
    """
    if isinstance(obj, (DensityState, Ket)):
        if obj.n_qubits != n_qubits:
            raise ValueError(f"the state has n_qubits={obj.n_qubits}, not {n_qubits}")
        return obj
    if isinstance(obj, Operator):
        return DensityState(obj, n_qubits)  # TypeError there if time-dependent
    raise TypeError(f"expected an Operator or a State, got {type(obj).__name__}")
