"""Exponentiating Theta by splitting it into single Pauli rotations (D12; DESIGN §7.3). Stage 8.

Theta = sum_k theta_k P_k with rows in canonical order (DESIGN §2), so the S2 palindrome is
identical on every call. e_k(s) = exp(-i s theta_k P_k) is applied as
`state = state.rotate(x_k, z_k, s * theta_k)`. The code never asks which kind of state it has:
dropping identity terms on the density path and keeping them as a global phase on the ket path
(D11) both happen inside `rotate`.

Local error with Theta = O(h): S2 O(h^3), S4 O(h^5).
"""

from .operators import Operator
from .states import State

# Hatano & Suzuki 2005, eqs. (43), (45): s2 = 1/(4 - 4**(1/3)) = 0.414490771794375...
S4_P = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))


def s2(state: State, theta: Operator, scale: float = 1.0) -> State:
    """Strang splitting S2(s), s = scale (HANDOFF §5.5):
        e_0(s/2), ..., e_{K-2}(s/2), e_{K-1}(s), e_{K-2}(s/2), ..., e_0(s/2)
    applied to the state in this order (the two middle half-steps merged). Palindromic, so the order
    of application equals the order of the operator product; still test the symmetry directly.

    theta: static Operator, rows x, z: int64[K], theta.static_coeffs: complex128[K, B'].
    scale: a Python float, or a 0-d float64 tensor (evolve passes the step h for a static H).
    """
    c = theta.static_coeffs
    c = c if theta.batch_size is not None else c[:, 0]  # [K, B] or [K]: rotate reads the batch from it
    k = theta.n_terms
    half = [(i, 0.5 * scale) for i in range(k - 1)]
    for i, s in half + [(k - 1, scale)] * (k > 0) + half[::-1]:
        state = state.rotate(theta.x[i], theta.z[i], s * c[i])
    return state


def s4(state: State, theta: Operator, scale: float = 1.0) -> State:
    """Suzuki's fourth-order splitting:
        S4(s) = S2(p s) S2(p s) S2((1 - 4p) s) S2(p s) S2(p s),   p = S4_P.
    The middle scale 1 - 4p (about -0.658) is negative, which is correct (Hatano & Suzuki eq. 43).
    """
    for s in (S4_P, S4_P, 1 - 4 * S4_P, S4_P, S4_P):
        state = s2(state, theta, s * scale)
    return state
