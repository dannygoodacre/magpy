"""States and the state protocol (D5, D11; DESIGN §6).

Magnus, splitting and the time loop interact with states only through `State`: rotate, expect,
n_qubits and batch_size. They are written once for both state types; the state type decides
everything that differs (density vs ket, D11).

DensityState: stage 8 (rotate), stage 5 (expect). Ket and its constructors: stage 10.
"""

from dataclasses import dataclass
from typing import Protocol, Self

from torch import Tensor

from .operators import Operator


class State(Protocol):
    """What solvers may use. States are immutable; rotate returns a new state."""

    n_qubits: int
    batch_size: int | None  # None = unbatched

    def rotate(self, x: Tensor, z: Tensor, theta: Tensor) -> Self:
        """Apply exp(-i theta P) for one Pauli string P = (x, z): int64[] each; theta: complex128[B']."""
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

    @property
    def batch_size(self) -> int | None:
        """op.batch_size."""
        raise NotImplementedError

    def rotate(self, x: Tensor, z: Tensor, theta: Tensor) -> "DensityState":
        """rho -> e^{-i theta P} rho e^{+i theta P}.  HANDOFF §6.4 closed form. Stage 8.

        Each row Q of rho: unchanged if [P, Q] = 0, else Q -> cos(2 theta) Q + i sin(2 theta) QP
        (QP and its phase from pauli.mul). Anticommuting rows are chosen by a structural mask, then
        pauli.collect, then prune rows with 2**N * max_b |rho_P| <= prune_tol unless the coefficients
        require grad (rule 4). Coefficients broadcast to theta's batch.

        The identity holds for any complex theta, but equals U rho U^dagger only for real theta
        (Hermitian H; a documented precondition of evolve). For P = I every row commutes, so rho is
        unchanged: identity terms of Theta drop out on the density path (D11).
        """
        raise NotImplementedError

    def expect(self, O: Operator) -> Tensor:  # [] or [B]
        """tr(rho O) = 2**N * pauli.overlap(rho, O). float64 (via .real) when every coefficient of O
        is real (detached exact test), else complex128 (D6). O must be static and fit in N qubits.
        Stage 5.
        """
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class Ket:
    """Pure state psi as a dense vector, index MSB-first (D1). Stage 10.

    Memory is 2**N per batch member; no sparse states (REWRITE_PLAN stage 10).
    """

    data: Tensor                   # complex128[B', D], D = 2**n_qubits
    n_qubits: int
    batch_size: int | None = None

    def rotate(self, x: Tensor, z: Tensor, theta: Tensor) -> "Ket":
        """psi -> cos(theta) psi - i sin(theta) P psi  (HANDOFF §3.6, §6.1). P psi via
        pauli.basis_action as a gather (out of place). Identity rows are kept and give the global
        phase e^{-i theta} (D11). Valid for any complex theta.
        """
        raise NotImplementedError

    def expect(self, O: Operator) -> Tensor:  # [] or [B]
        """<psi|O|psi> = sum_P o_P <psi|P psi>, without dense matrices. float64 when every coefficient
        of O is real (D6), else complex128.
        """
        raise NotImplementedError

    def norm(self) -> Tensor:  # float64[] or [B]
        """||psi||_2."""
        raise NotImplementedError

    def to_density(self) -> DensityState:
        """rho_P = <psi|P|psi> / 2**N for all 4**N strings P (HANDOFF §6.1). Costs O(4**N * 2**N)."""
        raise NotImplementedError

    @classmethod
    def from_dense(cls, vector: Tensor) -> "Ket":  # complex128[D] or [B, D], MSB-first (D1)
        """Wrap a dense state vector; D must be a power of two."""
        raise NotImplementedError

    def __rmul__(self, other: Operator) -> "Ket":
        """O * psi = sum_k o_k P_k psi, vectorised over rows with pauli.basis_action (no dense
        matrices). Static O only. Reached because Operator.__mul__ returns NotImplemented for Kets.
        """
        raise NotImplementedError


def ket(label: str) -> Ket:
    """Product state from a label; character i is qubit i (D1). Characters: '0', '1',
    '+' = (|0> + |1>)/sqrt2, '-' = (|0> - |1>)/sqrt2, 'r' = (|0> + i|1>)/sqrt2, 'l' = (|0> - i|1>)/sqrt2.
    ket('01') == kron(|0>, |1>) == basis(2, 1). Stage 10.
    """
    raise NotImplementedError


def basis(n_qubits: int, index: int) -> Ket:
    """Computational basis state |index> on n_qubits, index in the MSB convention (D1). Stage 10."""
    raise NotImplementedError


def as_state(obj: Operator | DensityState | Ket, n_qubits: int) -> DensityState | Ket:
    """Static Operator -> DensityState(obj, n_qubits). A State -> itself, after checking that its
    n_qubits equals n_qubits. A time-dependent Operator or any other type -> TypeError.
    Used by evolve and qinfo (D5). Stage 5 (Operator, DensityState) and stage 10 (Ket).
    """
    raise NotImplementedError
