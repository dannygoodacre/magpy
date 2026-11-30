"""Quantum-information functions (D5, D6, D7; DESIGN §8). Filled in by stage 5; Ket branches by stage 10.

Every function accepts Operators and States. For Operators, N is inferred from all operator
arguments as max(1, min_qubits) or given by n_qubits (which must not be smaller). For States,
N is the state's own and n_qubits must be None or equal. Results are [] or [B]; the batch axis
is dropped when nothing is batched.

Pauli-basis formulas use tr(P Q) = 2**N delta_PQ (HANDOFF §4.5). fidelity, trace_distance and
entropy go through dense matrices and eigh (batched). Gradients through eigh are unstable for
degenerate spectra, which includes every pure state (rule 6); Ket inputs use closed forms.
"""

from collections.abc import Sequence

from torch import Tensor

from .operators import Operator
from .states import DensityState, Ket

StateLike = Operator | DensityState | Ket


def trace(A: Operator | DensityState, n_qubits: int | None = None) -> Tensor:
    """tr A = 2**N * (coefficient of I). float64 when every coefficient of A is real (detached exact
    test, cast with .real), else complex128.
    """
    raise NotImplementedError


def inner(A: StateLike, B: StateLike, n_qubits: int | None = None) -> Tensor:
    """Hilbert-Schmidt inner product tr(A^dagger B) = 2**N * sum_P conj(a_P) b_P (HANDOFF §4.5);
    always complex128. For two Kets: <phi|psi> (stage 10).
    """
    raise NotImplementedError


def expect(state: StateLike, O: Operator, n_qubits: int | None = None) -> Tensor:
    """tr(rho O) = 2**N * sum_P rho_P O_P, via as_state(state, N).expect(O).

    float64 when every coefficient of O is real, else complex128 (D6). Includes the state's own
    coefficients (old bug 7) and uses the system N, not the operators' (old bug 17).
    """
    raise NotImplementedError


def purity(rho: StateLike, n_qubits: int | None = None) -> Tensor:
    """tr(rho^dagger rho) = 2**N * sum_P |rho_P|**2; float64. Equals tr(rho**2) for Hermitian rho.
    For a Ket: <psi|psi>**2.
    """
    raise NotImplementedError


def ptrace(rho: Operator | DensityState, keep: Sequence[int], n_qubits: int | None = None
           ) -> Operator | DensityState:
    """Partial trace in the Pauli basis: keep the rows acting as I on every traced-out qubit and
    multiply by 2**(number traced out). Kept qubit keep[j] becomes qubit j (indices distinct).
    Returns the same type as rho; a DensityState result has n_qubits = len(keep).
    """
    raise NotImplementedError


def fidelity(rho: StateLike, sigma: StateLike, n_qubits: int | None = None) -> Tensor:
    """F = (tr sqrt(sqrt(rho) sigma sqrt(rho)))**2 in [0, 1] (D7); float64. Fixes old bug 14.

    Dense, via eigh, with eigenvalues clamped at 0 by `clamp(min=0)` (rule 1). Baldwin & Jones 2023,
    eqs. (4) and (8), give F = (sum_j sqrt(lambda_j(rho sigma)))**2; checked against the paper's text
    in stage 1 but untested, so use it only if it passes the stage 5 tests. Their eq. (16) gives the
    single-qubit check F = tr(rho sigma) + 2 sqrt(det rho * det sigma). QuTiP returns sqrt(F).
    Kets: |<phi|psi>|**2, and <psi|sigma|psi> for a ket and a density state (stage 10).
    """
    raise NotImplementedError


def trace_distance(rho: StateLike, sigma: StateLike, n_qubits: int | None = None) -> Tensor:
    """T = 1/2 * sum |eigvalsh(rho - sigma)|; float64. Assumes Hermitian inputs."""
    raise NotImplementedError


def entropy(rho: StateLike, n_qubits: int | None = None) -> Tensor:
    """Von Neumann entropy S = -sum lambda ln(lambda) in nats, eigenvalues clamped at 0 and combined
    with torch.xlogy so that 0 ln 0 = 0 without branching; float64. Zero for a Ket.
    """
    raise NotImplementedError
