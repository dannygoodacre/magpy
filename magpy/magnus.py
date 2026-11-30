"""Gauss-Legendre quadrature and Magnus steps (D12; DESIGN §7.1-7.2). Filled in by stage 7.

Derivation. Everything below follows from it; the factors of i and 1/h appear only where Theta is
assembled (`_theta_magnus4`), and the quadrature helpers return plain integrals (old bug 5).

    dU/dt = A U,  A = -i H,  U_step = exp(Omega) = exp(-i Theta),  Theta = i Omega.
    Blanes, Casas, Oteo & Ros 2009, eq. (243):  Omega = a1 - (1/12)[a1, a2] + O(h^5), with
        a1 = A^(0) = int A,   a2 = 12 A^(1),   A^(1) = (1/h) int (tau - t_mid) A dtau   (eqs. 245, 249).
    Let F = int_{t0}^{t0+h} H dtau and G = int_{t0}^{t0+h} (tau - t0 - h/2) H dtau. Then
        a1 = -i F,  a2 = -12 i G / h,
        Omega = -i F - (1/12)(-i)(-12 i / h)[F, G] = -i F + (1/h)[F, G],
        Theta = F + (i/h) [F, G].

Checks done by hand in stage 1: with GL2 this is Theta = (h/2)(H1 + H2) + i (sqrt3 h^2 / 12)[H1, H2],
matching Blanes eqs. (253)-(254) and HANDOFF §6.7. For linear H = H0 + (tau - t_mid) H', F = h H0 and
G = (h^3/12) H', so Theta = h H0 + i (h^3/12)[H0, H'], the exact second Magnus term (HANDOFF §5.7).
The GL3 version is Blanes's recipe (eqs. 246, 250) with s = 2 and the 3-point rule, which the paper
does not print: its order is NOT yet measured. The fallback is HANDOFF §5.7's pairwise E_ij form
(measured order 4 in the old session).

Vectorised over rows, batch and nodes: the input is H.at(nodes), complex128[K, B', n]. Test every
method on sin(t)*X(0) + Y(0) and report measured error ratios (old bug 1).
"""

from torch import Tensor

from .operators import Operator


def gauss_legendre(n: int) -> tuple[Tensor, Tensor]:  # (float64[n], float64[n])
    """Nodes c and weights b of the n-point Gauss-Legendre rule on [0, 1], sum(b) = 1, n in {1, 2, 3}.

    n = 1: c = 1/2;                             b = 1
    n = 2: c = 1/2 -+ sqrt(3)/6;                b = 1/2, 1/2
    n = 3: c = 1/2 - sqrt(15)/10, 1/2, 1/2 + sqrt(15)/10;   b = 5/18, 8/18, 5/18
    (Blanes et al. 2009, §5 above eq. 247.) Keep the offsets c - 1/2 as exact +- pairs so that
    the first moment of a constant is exactly zero.
    """
    raise NotImplementedError


def nodes(t0: Tensor, h: Tensor, n: int) -> Tensor:  # float64[], float64[] -> float64[n]
    """Quadrature times t0 + c_j h on the step [t0, t0 + h]."""
    raise NotImplementedError


def integral(f_nodes: Tensor, h: Tensor) -> Tensor:  # complex128[..., n], float64[] -> complex128[...]
    """Approximates int_{t0}^{t0+h} f(tau) dtau as h * sum_j b_j f_j, where f_j = f(t0 + c_j h).
    Exact for polynomials of degree <= 2n - 1. Returns exactly this integral, nothing more.
    """
    raise NotImplementedError


def first_moment(f_nodes: Tensor, h: Tensor) -> Tensor:  # complex128[..., n], float64[] -> complex128[...]
    """Approximates int_{t0}^{t0+h} (tau - t0 - h/2) f(tau) dtau as h**2 * sum_j b_j (c_j - 1/2) f_j.
    Exact for polynomials f of degree <= 2n - 2. Returns exactly this integral, nothing more.
    """
    raise NotImplementedError


def theta_midpoint(H: Operator, t0: Tensor, h: Tensor) -> Operator:
    """Exponential midpoint (order 2): Theta = F with the 1-point rule = h * H(t0 + h/2)
    (HANDOFF §6.7). Returns a static Operator in canonical row order.
    """
    raise NotImplementedError


def theta_magnus4_gl2(H: Operator, t0: Tensor, h: Tensor) -> Operator:
    """Magnus-4 with 2-point Gauss-Legendre: Theta = F + (i/h)[F, G] (module docstring).
    Equivalently (h/2)(H1 + H2) + i (sqrt3 h^2/12)[H1, H2]. Returns a static Operator.
    """
    raise NotImplementedError


def theta_magnus4_gl3(H: Operator, t0: Tensor, h: Tensor) -> Operator:
    """Magnus-4 with 3-point Gauss-Legendre: Theta = F + (i/h)[F, G] (module docstring); the D12
    default. Order to be measured in stage 7. Returns a static Operator.
    """
    raise NotImplementedError


def _theta_magnus4(H: Operator, t0: Tensor, h: Tensor, n: int) -> Operator:
    """Shared assembly, the only place the physics factors appear:
    C = H.at(nodes(t0, h, n)) -> [K, B', n]; F = integral(C, h); G = first_moment(C, h);
    Theta = F + (1j / h) * _comm_same_rows(H.x, H.z, F, G), then collect.

    For real coefficients F and G are real, [F, G] is anti-Hermitian and Theta is Hermitian.
    """
    raise NotImplementedError


def _comm_same_rows(x: Tensor, z: Tensor,  # int64[K] each
                    f: Tensor, g: Tensor,  # complex128[K, B'] each
                    ) -> Operator:
    """[F, G] for two operators on the same rows:
        sum over i < j with P_i, P_j anticommuting of (f_i g_j - f_j g_i) * 2 P_i P_j.
    Pairs from torch.triu_indices(K, K, 1), filtered by pauli.commutes (structural mask), products
    from pauli.mul, then pauli.collect. No Python loop over rows (REWRITE_PLAN stage 7 gotcha).
    """
    raise NotImplementedError
