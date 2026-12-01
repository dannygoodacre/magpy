"""Dense reference solver, convergence harness and standard Hamiltonians (REWRITE_PLAN stage 6).

Test code, not part of the package. Stages 7-10 measure their methods against this.

Reference solver: the exponential midpoint rule U_step = exp(-i h H(t + h/2)) on dense matrices,
at fine steps, Richardson-extrapolated: U_ref = (4 U_{h/2} - U_h) / 3. The midpoint rule is
symmetric, so its error expands in even powers of h and the extrapolation is fourth order.

Each step is exponentiated through eigh, V exp(-i h Lambda) V^dagger, not torch.linalg.matrix_exp:
on torch 2.10, unbatched (or batch-of-one) complex128 matrix_exp is inaccurate for small norms,
e.g. 2e-11 absolute error at norm 3e-2, while the batched path is accurate (DESIGN Status,
stage 6). eigh needs Hermitian steps, so H must have real coefficients (checked).

The dense Hamiltonian comes from H.at (stage 4) and pauli.dense (stage 2), both tested against
kron-built matrices. Shapes: dense states are [D, D] / [D] when nothing is batched, else
[B, D, D] / [B, D]; trajectories add a leading time axis T.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from magpy import X, Y, Z, exp, pauli, sin, t
from magpy.operators import Operator

C = torch.complex128
F = torch.float64


# --- dense reference solver -------------------------------------------------------------------------

def _check_times(times: Tensor) -> None:
    if not isinstance(times, Tensor) or times.dtype != F or times.ndim != 1 or len(times) < 1:
        raise TypeError("times must be a 1-d float64 tensor (old bug 15: float32 grids)")


def midpoint_product(H: Operator, t0: Tensor, t1: Tensor, steps: int, n_qubits: int) -> Tensor:
    """Plain exponential-midpoint propagator U(t1, t0) with `steps` equal steps: [B', D, D].

    Step matrices are formed vectorised, then multiplied by pairwise reduction (later steps on the
    left), which needs log2(steps) batched matmuls and keeps rounding growth logarithmic.
    """
    h = (t1 - t0) / steps
    mid = t0 + h * (torch.arange(steps, dtype=F) + 0.5)
    hs = torch.einsum("kbs,kij->sbij", H.at(mid), pauli.dense(H.x, H.z, n_qubits))
    if not torch.allclose(hs, hs.mH, rtol=0, atol=1e-14):
        raise ValueError("the reference solver needs a Hermitian H (real coefficients)")
    w, v = torch.linalg.eigh(hs)
    u = (v * torch.exp(-1j * h * w)[..., None, :]) @ v.mH
    while u.shape[0] > 1:
        if u.shape[0] % 2:
            eye = torch.eye(u.shape[-1], dtype=C).expand(1, *u.shape[1:])
            u = torch.cat([u, eye])
        u = u[1::2] @ u[0::2]
    return u[0]


def propagator(H: Operator, times: Tensor, n_qubits: int | None = None, h_fine: float = 1e-3) -> Tensor:
    """U(times[k], times[0]) for every k: complex128[T, B', D, D].

    Each interval is split into ceil(length / h_fine) steps and Richardson-extrapolated.
    """
    _check_times(times)
    n = max(1, H.min_qubits) if n_qubits is None else n_qubits
    d = 2**n
    us = [torch.eye(d, dtype=C).expand(H.coeffs.shape[2], d, d)]
    for a, b in zip(times[:-1], times[1:]):
        steps = max(1, math.ceil(float(b - a) / h_fine))
        step = (4 * midpoint_product(H, a, b, 2 * steps, n) - midpoint_product(H, a, b, steps, n)) / 3
        us.append(step @ us[-1])
    return torch.stack(us)


def _unbatch(r: Tensor, batched: bool) -> Tensor:
    return r if batched else r[:, 0]


def evolve_density(H: Operator, rho0: Tensor, times: Tensor, n_qubits: int | None = None,
                   h_fine: float = 1e-3) -> Tensor:
    """rho(t) = U rho0 U^dagger at every time: [T, D, D], or [T, B, D, D] if H or rho0 is batched.
    rho0 is a dense [D, D] or [B, D, D] matrix.
    """
    if n_qubits is None:
        n_qubits = max(1, H.min_qubits, rho0.shape[-1].bit_length() - 1)
    u = propagator(H, times, n_qubits, h_fine)
    return _unbatch(u @ rho0 @ u.mH, H.batch_size is not None or rho0.ndim == 3)


def evolve_ket(H: Operator, psi0: Tensor, times: Tensor, n_qubits: int | None = None,
               h_fine: float = 1e-3) -> Tensor:
    """psi(t) = U psi0 at every time, global phase included (D11): [T, D], or [T, B, D] if batched.
    psi0 is a dense [D] or [B, D] vector.
    """
    if n_qubits is None:
        n_qubits = max(1, H.min_qubits, psi0.shape[-1].bit_length() - 1)
    u = propagator(H, times, n_qubits, h_fine)
    return _unbatch((u @ psi0[..., None])[..., 0], H.batch_size is not None or psi0.ndim == 2)


def density_error(a: Tensor, b: Tensor) -> Tensor:
    """Largest Frobenius norm of a - b over all leading axes (HANDOFF §5.7 error measure)."""
    return torch.linalg.matrix_norm(a - b).max()


def ket_error(a: Tensor, b: Tensor) -> Tensor:
    """Largest 2-norm of a - b over all leading axes."""
    return torch.linalg.vector_norm(a - b, dim=-1).max()


# --- convergence harness ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Convergence:
    steps: list[int]
    h: list[float]
    errors: list[float]
    ratios: list[float]   # errors[i] / errors[i + 1]; ~2**p per halving of h for order p
    slope: float          # least-squares slope of log(error) against log(h), over `fitted` points
    fitted: list[bool]    # error above the floor

    def __str__(self) -> str:
        rows = [f"{'h':>10} {'error':>10} {'ratio':>7}"]
        for i, (h, e) in enumerate(zip(self.h, self.errors)):
            r = f"{self.ratios[i - 1]:7.2f}" if i else " " * 7
            rows.append(f"{h:10.3e} {e:10.3e} {r}{'' if self.fitted[i] else '  (floor)'}")
        return "\n".join(rows + [f"fitted slope {self.slope:.3f}"])


def convergence_order(run: Callable[[int], float | Tensor], steps: Sequence[int], span: float,
                      floor: float = 1e-10) -> Convergence:
    """Run `run(n)` (the error with n steps over a time span `span`) for each n in steps.

    Returns errors, successive ratios and the fitted slope (the measured order). Only errors above
    `floor` enter the fit, so rounding does not flatten it (plan stage 6). The default 1e-10 is
    ~100x above the reference solver's own error (up to ~1.5e-12 measured, tests/test_reference.py),
    so the reference cannot distort fitted points. At least three such points are required.
    """
    errors = [float(run(n)) for n in steps]
    h = [span / n for n in steps]
    fitted = [e > floor for e in errors]
    pts = [(math.log(hh), math.log(e)) for hh, e, ok in zip(h, errors, fitted) if ok]
    if len(pts) < 3:
        raise ValueError(f"only {len(pts)} errors above the floor {floor}; use larger steps")
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)
    ratios = [a / b for a, b in zip(errors[:-1], errors[1:])]
    return Convergence(list(steps), h, errors, ratios, slope, fitted)


# --- standard problems ------------------------------------------------------------------------------

def standard_hamiltonians() -> dict[str, Operator]:
    """The plan's stage 6 test Hamiltonians, used again in stages 7-10. Built fresh on each call
    so that they land on the current default device."""
    return {
        "time_dependent": sin(t)*X(0) + Y(0),            # non-commuting; the old tests never had it
        "commuting_td": sin(t)*Z(0) + exp(-t)*Z(1),      # exact solution; old bug 2
        "static": X(0) + Y(0),
        "static_commuting": 2*Z(0) + 3*Z(0)*Z(1),
        "coupled": sin(t)*X(0) + Y(1) + Z(0)*Z(1),
        "batched": torch.tensor([1.0, 2.0])*X(0) + Y(0),
        "mixed": sin(t)*X(0) + 2*Z(0),                   # static and time-dependent; old bug 3
    }


def random_ket(n_qubits: int, seed: int = 0) -> Tensor:
    """A fixed normalised complex128[2**n] vector with no special structure."""
    v = torch.randn(2**n_qubits, dtype=C, generator=torch.Generator().manual_seed(seed))
    return v / torch.linalg.vector_norm(v)


def random_rho(n_qubits: int, seed: int = 0) -> Tensor:
    """A fixed full-rank density matrix complex128[D, D] with no special structure."""
    a = torch.randn(2**n_qubits, 2**n_qubits, dtype=C, generator=torch.Generator().manual_seed(seed))
    r = a @ a.mH
    return r / torch.trace(r)
