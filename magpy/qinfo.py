"""Quantum-information functions (D5, D6, D7; DESIGN §8).

Every function accepts Operators and States. For Operators, N is inferred from all operator
arguments as max(1, min_qubits) or given by n_qubits (which must not be smaller). For States,
N is the state's own and n_qubits must be None or equal. Results are [] or [B]; the batch axis
is dropped when nothing is batched.

Pauli-basis formulas use tr(P Q) = 2**N delta_PQ (HANDOFF §4.5). fidelity, trace_distance and
entropy go through dense matrices and eigh (batched). Gradients through eigh are unstable for
degenerate spectra, which includes every pure state (rule 6); Ket inputs use closed forms.

Kets: inner of two kets, purity, entropy and fidelity use closed forms. Every other function, and
inner with one ket, converts the ket with Ket.to_density() (cost O(4**N * 2**N)).
"""

from collections.abc import Sequence

import torch
from torch import Tensor

from . import pauli
from .coeff import _merge_batch
from .operators import Operator, _on_device
from .states import DensityState, Ket, as_state

StateLike = Operator | DensityState | Ket


# ---- helpers -------------------------------------------------------------------------------------

def _system(objs: Sequence[object], n_qubits: int | None) -> int:
    """N for a call (D5): a state's own N, or max(1, min_qubits) over the operators, or n_qubits."""
    for o in objs:
        if not isinstance(o, (Operator, DensityState, Ket)):
            raise TypeError(f"expected an Operator or a state, got {type(o).__name__}")
    need = max([1] + [o.min_qubits for o in objs if isinstance(o, Operator)])
    fixed = {o.n_qubits for o in objs if isinstance(o, (DensityState, Ket))}
    if len(fixed) > 1:
        raise ValueError(f"states have different n_qubits: {sorted(fixed)}")
    if fixed:
        n = fixed.pop()
        if n_qubits is not None and n_qubits != n:
            raise ValueError(f"n_qubits={n_qubits} differs from the state's {n}")
    else:
        n = need if n_qubits is None else n_qubits
    if n < need:
        raise ValueError(f"n_qubits={n} is smaller than the {need} qubits the operators act on")
    return n


def _op(a: StateLike) -> Operator:
    """The static Operator of an argument, on the default device. A Ket becomes |psi><psi|."""
    a = a.to_density() if isinstance(a, Ket) else a
    op = a.op if isinstance(a, DensityState) else a
    if not op.is_static:
        raise TypeError("quantum-information functions need static operators; evaluate H(t) first")
    return _on_device(op)


def _unbatch(v: Tensor, *ops: Operator) -> Tensor:
    """Drop the batch axis of a [B'] result when no argument is batched."""
    batch = None
    for o in ops:
        batch = _merge_batch(batch, o.batch_size)
    return v if batch is not None else v[0]


def _ket_unbatch(v: Tensor, *kets: Ket) -> Tensor:
    """Drop the batch axis of a [B'] ket result when no ket is batched."""
    batch = None
    for k in kets:
        batch = _merge_batch(batch, k.batch_size)
    return v if batch is not None else v[0]


def _dense(a: Operator, n: int) -> Tensor:  # complex128[B', D, D]
    return torch.einsum("kb,kij->bij", a.static_coeffs, pauli.dense(a.x, a.z, n))


def _eigvalsh(a: Tensor) -> Tensor:
    """Eigenvalues of Hermitian matrices, clamped at 0 out of place (rule 1)."""
    return torch.linalg.eigvalsh(a).clamp(min=0)


# ---- Pauli-basis functions -----------------------------------------------------------------------

def trace(A: StateLike, n_qubits: int | None = None) -> Tensor:
    """tr A = 2**N * (coefficient of I). float64 when A.is_hermitian (every coefficient real up to
    REAL_RTOL, detached test, cast with .real), else complex128.
    """
    n = _system([A], n_qubits)
    a = _op(A)
    v = 2**n * a.static_coeffs[(a.x == 0) & (a.z == 0)].sum(0)  # rows are unique: at most one
    return _unbatch(v.real if a.is_hermitian else v, a)


def inner(A: StateLike, B: StateLike, n_qubits: int | None = None) -> Tensor:
    """Hilbert-Schmidt inner product tr(A^dagger B) = 2**N * sum_P conj(a_P) b_P (HANDOFF §4.5);
    always complex128. For two Kets: <phi|psi> = sum_j conj(phi_j) psi_j.
    """
    n = _system([A, B], n_qubits)
    if isinstance(A, Ket) and isinstance(B, Ket):
        return _ket_unbatch((A.data.conj() * B.data.to(A.data.device)).sum(-1), A, B)
    a, b = _op(A), _op(B)
    v = 2**n * pauli.overlap(a.x, a.z, a.static_coeffs.conj(), b.x, b.z, b.static_coeffs)
    return _unbatch(v, a, b)


def expect(state: StateLike, O: Operator, n_qubits: int | None = None) -> Tensor:
    """tr(rho O) = 2**N * sum_P rho_P O_P, via as_state(state, N).expect(O).

    float64 when O.is_hermitian (every coefficient real up to REAL_RTOL), else complex128 (D6).
    Includes the state's own coefficients (old bug 7) and uses the system N, not the operators'
    (old bug 17).
    """
    return as_state(state, _system([state, O], n_qubits)).expect(O)


def purity(rho: StateLike, n_qubits: int | None = None) -> Tensor:
    """tr(rho^dagger rho) = 2**N * sum_P |rho_P|**2; float64. Equals tr(rho**2) for Hermitian rho.
    For a Ket: <psi|psi>**2.
    """
    n = _system([rho], n_qubits)
    if isinstance(rho, Ket):
        return rho.norm() ** 4
    a = _op(rho)
    c = a.static_coeffs
    return _unbatch(2**n * (c.real**2 + c.imag**2).sum(0), a)  # smooth at c = 0, unlike abs


def ptrace(rho: StateLike, keep: Sequence[int], n_qubits: int | None = None
           ) -> Operator | DensityState:
    """Partial trace in the Pauli basis: keep the rows acting as I on every traced-out qubit and
    multiply by 2**(number traced out). Kept qubit keep[j] becomes qubit j (indices distinct).
    Returns the same type as rho; a DensityState result has n_qubits = len(keep). A Ket is converted
    with to_density() and gives a DensityState.
    Works for time-dependent Operators too: only masks and coefficient rows change.
    """
    n = _system([rho], n_qubits)
    rho = rho.to_density() if isinstance(rho, Ket) else rho
    keep = [int(q) for q in keep]
    if not keep or len(set(keep)) != len(keep) or not all(0 <= q < n for q in keep):
        raise ValueError(f"keep must be distinct qubits in [0, {n}), at least one; got {keep}")
    op = _on_device(rho.op if isinstance(rho, DensityState) else rho)
    traced = sum(1 << q for q in range(n) if q not in keep)
    rows = ((op.x | op.z) & traced) == 0  # structural selection
    k = torch.tensor(keep, device=op.x.device)
    j = torch.arange(len(keep), device=op.x.device)

    def remap(m: Tensor) -> Tensor:  # new bit j = old bit keep[j]
        return (((m[:, None] >> k) & 1) << j).sum(-1)

    x, z, c = pauli.collect(remap(op.x[rows]), remap(op.z[rows]), op.coeffs[rows] * 2**(n - len(keep)))
    out = Operator(x, z, c, op.funcs, op.batch_size)
    return DensityState(out, len(keep), rho.prune_tol) if isinstance(rho, DensityState) else out


# ---- dense functions (eigh) ----------------------------------------------------------------------

def fidelity(rho: StateLike, sigma: StateLike, n_qubits: int | None = None) -> Tensor:
    """F = (tr sqrt(sqrt(rho) sigma sqrt(rho)))**2 in [0, 1] (D7); float64. Fixes old bug 14.

    Dense, via eigh, with eigenvalues clamped at 0 by `clamp(min=0)` (rule 1). The Baldwin & Jones
    2023 formula (eqs. 4, 8) is not used: this form needs no unverified formula. Their eq. (16)
    gives the single-qubit check F = tr(rho sigma) + 2 sqrt(det rho * det sigma), used in the tests.
    QuTiP returns sqrt(F). Gradients are unstable when rho or sqrt(rho) sigma sqrt(rho) has zero or
    repeated eigenvalues, e.g. pure states (rule 6).
    Kets: |<phi|psi>|**2, and <psi|sigma|psi> for a ket and a density state or operator (real part
    taken; sigma is assumed Hermitian). These closed forms have smooth gradients.
    """
    n = _system([rho, sigma], n_qubits)
    if isinstance(rho, Ket) and isinstance(sigma, Ket):
        v = inner(rho, sigma)
        return v.real**2 + v.imag**2
    if isinstance(rho, Ket) or isinstance(sigma, Ket):
        psi, other = (rho, sigma) if isinstance(rho, Ket) else (sigma, rho)
        return psi.expect(_op(other)).real
    a, b = _op(rho), _op(sigma)
    ra, rb = _dense(a, n), _dense(b, n)
    w, v = torch.linalg.eigh(ra)
    sqrt_a = (v * w.clamp(min=0).sqrt().to(v.dtype)[..., None, :]) @ v.mH
    lam = _eigvalsh(sqrt_a @ rb @ sqrt_a)
    return _unbatch(lam.sqrt().sum(-1) ** 2, a, b)


def trace_distance(rho: StateLike, sigma: StateLike, n_qubits: int | None = None) -> Tensor:
    """T = 1/2 * sum |eigvalsh(rho - sigma)|; float64. Assumes Hermitian inputs."""
    n = _system([rho, sigma], n_qubits)
    a, b = _op(rho), _op(sigma)
    return _unbatch(0.5 * torch.linalg.eigvalsh(_dense(a, n) - _dense(b, n)).abs().sum(-1), a, b)


def entropy(rho: StateLike, n_qubits: int | None = None) -> Tensor:
    """Von Neumann entropy S = -sum lambda ln(lambda) in nats, eigenvalues clamped at 0 and combined
    with torch.xlogy so that 0 ln 0 = 0 without branching; float64. Zero for a Ket.
    """
    n = _system([rho], n_qubits)
    if isinstance(rho, Ket):
        return torch.zeros_like(rho.norm())
    a = _op(rho)
    lam = _eigvalsh(_dense(a, n))
    return _unbatch(-torch.xlogy(lam, lam).sum(-1), a)
