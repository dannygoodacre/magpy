"""Time stepping for LvN (stage 9) and Schrödinger (stage 10) (D5, D9, D11, D12; DESIGN §7.4).

Replaces expsolve (HANDOFF §5.1). One loop serves both state types through the State protocol.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from torch import Tensor

from .magnus import theta_magnus4_gl2, theta_magnus4_gl3, theta_midpoint
from .operators import Operator
from .splitting import s2, s4
from .states import DensityState, Ket, State

# One lookup chooses the stepper, so no if-chain can fall through (old bug 4).
# Each method's splitting matches its order (D12).
STEPPERS = {
    'midpoint':    (theta_midpoint, s2),     # order 2
    'magnus4-gl2': (theta_magnus4_gl2, s4),  # order 4
    'magnus4-gl3': (theta_magnus4_gl3, s4),  # order 4, default
}

Observable = Operator | Callable[[State, Tensor], Tensor]


@dataclass(frozen=True)
class Result:
    times: Tensor                # float64[T]
    final: State                 # DensityState or Ket
    expect: dict[str, Tensor]    # each [T] or [B, T]; dtype per D6 for Operator observables
    states: list[State] | None   # T states when store_states=True


def timegrid(start: float, stop: float, steps: int) -> Tensor:  # float64[steps + 1]
    """torch.linspace(start, stop, steps + 1, dtype=float64) on mp.get_device(). Old bug 15: float64,
    and a step count rather than a step size, so the end point is exact.
    """
    raise NotImplementedError


def evolve(H: Operator,
           state: Operator | DensityState | Ket,
           times: Tensor,                                  # float64[T], increasing
           observables: Mapping[str, Observable] | None = None,
           method: str = 'magnus4-gl3',
           store_states: bool = False,
           n_qubits: int | None = None,
           ) -> Result:
    """Solve dU/dt = -i H(t) U and apply U to `state` (LvN for density states, Schrödinger for kets).

    - N per D5: max(1, H.min_qubits, the state's, every Operator observable's), or n_qubits.
    - state = as_state(state, N); H, state and observables are moved to mp.get_device().
    - theta_fn, split = STEPPERS[method] (unknown method -> ValueError).
    - Record observables at times[0]; then for n in range(T - 1): t0 = times[n],
      h = times[n+1] - times[n] (0-d tensors, never .item()); Theta = h * H when H.is_static
      (every commutator vanishes), else theta_fn(H, t0, h); state = split(state, Theta); record.
    - Observables: a static Operator (state.expect, D6) or a callable f(state, time) -> [] or [B].
      A time-dependent Operator observable raises TypeError.
    - Values go into Python lists and are stacked at the end (rule 1); expect entries are [T]
      unbatched or [B, T] batched (D9).
    - H must be Hermitian (DensityState.rotate assumes real theta); this is not checked.
    """
    raise NotImplementedError
