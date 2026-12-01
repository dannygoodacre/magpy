"""Gauss-Legendre quadrature and Magnus steps (D12; DESIGN §7.1-7.2).

Derivation. Everything below follows from it; the factors of i and 1/h appear only where Theta is
assembled (`_theta_magnus4`), and the quadrature helpers return plain integrals (old bug 5).

    dU/dt = A U,  A = -i H,  U_step = exp(Omega) = exp(-i Theta),  Theta = i Omega.
    Blanes, Casas, Oteo & Ros 2009, eq. (243):  Omega = a1 - (1/12)[a1, a2] + O(h^5), with
        a1 = A^(0) = int A,   a2 = 12 A^(1),   A^(1) = (1/h) int (tau - t_mid) A dtau   (eqs. 245, 249).
    Let F = int_{t0}^{t0+h} H dtau and G = int_{t0}^{t0+h} (tau - t0 - h/2) H dtau. Then
        a1 = -i F,  a2 = -12 i G / h,
        Omega = -i F - (1/12)(-i)(-12 i / h)[F, G] = -i F + (1/h)[F, G],
        Theta = F + (i/h) [F, G].

Checks. With GL2 this is Theta = (h/2)(H1 + H2) + i (sqrt3 h^2 / 12)[H1, H2], which is Blanes
eq. (254) with A = -iH, and HANDOFF §6.7. (Blanes eq. (253) prints a2 = (h sqrt3 / 12)(A2 - A1);
eqs. (249)-(250) give h sqrt3 (A2 - A1), which is what (254) and the Simpson case (255) need, so
(253) has a typo. Nothing here uses it.) For linear H = H0 + (tau - t_mid) H', F = h H0 and
G = (h^3/12) H', so Theta = h H0 + i (h^3/12)[H0, H'], the exact second Magnus term (HANDOFF §5.7).
The GL3 version is Blanes's recipe (eqs. 246, 250) with s = 2 and the 3-point rule, which the paper
does not print. Stage 7 measured it at order 4 (DESIGN Status), so HANDOFF §5.7's pairwise E_ij
fallback is not needed.

Vectorised over rows, batch and nodes: the input is H.at(nodes), complex128[K, B', n]. Every method
is tested on sin(t)*X(0) + Y(0) with measured error ratios (old bug 1; tests/test_magnus.py).
"""

import math

import torch
from torch import Tensor

from . import pauli
from ._config import get_device
from .operators import Operator

# Offsets c_j - 1/2 stored as exact +- pairs, so the first moment of a constant is exactly zero.
_OFFSETS = {1: (0.0,), 2: (-math.sqrt(3) / 6, math.sqrt(3) / 6),
            3: (-math.sqrt(15) / 10, 0.0, math.sqrt(15) / 10)}
_WEIGHTS = {1: (1.0,), 2: (0.5, 0.5), 3: (5 / 18, 8 / 18, 5 / 18)}


def _rule(n: int, device: torch.device) -> tuple[Tensor, Tensor]:  # offsets, weights: float64[n]
    if n not in _WEIGHTS:
        raise ValueError(f"Gauss-Legendre rules here have 1, 2 or 3 nodes, got {n}")
    return (torch.tensor(_OFFSETS[n], dtype=torch.float64, device=device),
            torch.tensor(_WEIGHTS[n], dtype=torch.float64, device=device))


def gauss_legendre(n: int) -> tuple[Tensor, Tensor]:  # (float64[n], float64[n])
    """Nodes c and weights b of the n-point Gauss-Legendre rule on [0, 1], sum(b) = 1, n in {1, 2, 3}.

    n = 1: c = 1/2;                             b = 1
    n = 2: c = 1/2 -+ sqrt(3)/6;                b = 1/2, 1/2
    n = 3: c = 1/2 - sqrt(15)/10, 1/2, 1/2 + sqrt(15)/10;   b = 5/18, 8/18, 5/18
    (Blanes et al. 2009, eq. 247.) On mp.get_device().
    """
    o, b = _rule(n, get_device())
    return 0.5 + o, b


def nodes(t0: Tensor, h: Tensor, n: int) -> Tensor:  # float64[], float64[] -> float64[n]
    """Quadrature times t0 + c_j h on the step [t0, t0 + h]."""
    return t0 + gauss_legendre(n)[0] * h


def integral(f_nodes: Tensor, h: Tensor) -> Tensor:  # complex128[..., n], float64[] -> complex128[...]
    """Approximates int_{t0}^{t0+h} f(tau) dtau as h * sum_j b_j f_j, where f_j = f(t0 + c_j h).
    Exact for polynomials of degree <= 2n - 1. Returns exactly this integral, nothing more.
    """
    _, b = _rule(f_nodes.shape[-1], f_nodes.device)
    return h * (f_nodes * b).sum(-1)


def first_moment(f_nodes: Tensor, h: Tensor) -> Tensor:  # complex128[..., n], float64[] -> complex128[...]
    """Approximates int_{t0}^{t0+h} (tau - t0 - h/2) f(tau) dtau as h**2 * sum_j b_j (c_j - 1/2) f_j.
    Exact for polynomials f of degree <= 2n - 2, and exactly zero for a constant f. Returns exactly
    this integral, nothing more.
    """
    o, b = _rule(f_nodes.shape[-1], f_nodes.device)
    return h**2 * (f_nodes * (b * o)).sum(-1)


def theta_midpoint(H: Operator, t0: Tensor, h: Tensor) -> Operator:
    """Exponential midpoint (order 2): Theta = F with the 1-point rule = h * H(t0 + h/2)
    (HANDOFF §6.7). Returns a static Operator with H's rows.
    """
    f = integral(H.at(nodes(t0, h, 1)), h)
    return Operator(H.x, H.z, f[:, None], (), H.batch_size)


def theta_magnus4_gl2(H: Operator, t0: Tensor, h: Tensor) -> Operator:
    """Magnus-4 with 2-point Gauss-Legendre: Theta = F + (i/h)[F, G] (module docstring).
    Equivalently (h/2)(H1 + H2) + i (sqrt3 h^2/12)[H1, H2]. Returns a static Operator.
    """
    return _theta_magnus4(H, t0, h, 2)


def theta_magnus4_gl3(H: Operator, t0: Tensor, h: Tensor) -> Operator:
    """Magnus-4 with 3-point Gauss-Legendre: Theta = F + (i/h)[F, G] (module docstring); the D12
    default. Measured order 4 in stage 7. Returns a static Operator.
    """
    return _theta_magnus4(H, t0, h, 3)


def _theta_magnus4(H: Operator, t0: Tensor, h: Tensor, n: int) -> Operator:
    """Shared assembly, the only place the physics factors appear:
    C = H.at(nodes(t0, h, n)) -> [K, B', n]; F = integral(C, h); G = first_moment(C, h);
    Theta = F + (1j / h) * [F, G], collected into canonical row order.

    For real coefficients F and G are real, [F, G] is anti-Hermitian and Theta is Hermitian.
    A pair of static rows gives a commutator row with coefficient exactly 0 (G = 0 for them); it is
    kept, because dropping it would be a value test (rule 2).
    """
    c = H.at(nodes(t0, h, n))
    f, g = integral(c, h), first_moment(c, h)
    cx, cz, cc = _comm_same_rows(H.x, H.z, f, g)
    x, z, coeffs = pauli.collect(torch.cat([H.x, cx]), torch.cat([H.z, cz]),
                                 torch.cat([f, (1j / h) * cc]))
    return Operator(x, z, coeffs[:, None], (), H.batch_size)


def _comm_same_rows(x: Tensor, z: Tensor,  # int64[K] each
                    f: Tensor, g: Tensor,  # complex128[K, B'] each
                    ) -> tuple[Tensor, Tensor, Tensor]:  # (int64[P], int64[P], complex128[P, B'])
    """[F, G] for two operators on the same rows, as uncollected rows:
        sum over i < j with P_i, P_j anticommuting of (f_i g_j - f_j g_i) * 2 P_i P_j.
    Pairs from torch.triu_indices(K, K, 1), filtered by pauli.commutes (structural mask), products
    from pauli.mul. No Python loop over rows (REWRITE_PLAN stage 7 gotcha).
    """
    i, j = torch.triu_indices(len(x), len(x), 1, device=x.device)
    anti = ~pauli.commutes(x[i], z[i], x[j], z[j])
    i, j = i[anti], j[anti]
    px, pz, phase = pauli.mul(x[i], z[i], x[j], z[j])
    return px, pz, 2 * phase[:, None] * (f[i] * g[j] - f[j] * g[i])
