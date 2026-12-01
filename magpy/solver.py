"""Time stepping for LvN (stage 9) and Schrödinger (stage 10) (D5, D9, D11, D12; DESIGN §7.4).

Replaces expsolve (HANDOFF §5.1). One loop serves both state types through the State protocol.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from ._config import get_device
from .magnus import theta_magnus4_gl2, theta_magnus4_gl3, theta_midpoint
from .operators import Operator, _on_device
from .qinfo import _system
from .splitting import s2, s4
from .states import DensityState, Ket, State, as_state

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
    return torch.linspace(start, stop, steps + 1, dtype=torch.float64, device=get_device())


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

    A static H is never rebuilt: it is split directly with scale h, which is the same as
    Theta = h * H. Unbatched results are padded to the run's batch, so the initial value of an
    unbatched state under a batched H appears in every member.
    """
    observables = dict(observables or {})
    theta_fn, split = _stepper(method)
    if not isinstance(H, Operator):
        raise TypeError(f"H must be an Operator, got {type(H).__name__}")
    for name, o in observables.items():
        if isinstance(o, Operator) and not o.is_static:
            raise TypeError(f"observable {name!r} is time-dependent; evaluate it at a time first")
        if not isinstance(o, Operator) and not callable(o):
            raise TypeError(f"observable {name!r} must be an Operator or a callable f(state, time)")
    if not (isinstance(times, Tensor) and times.dtype == torch.float64 and times.ndim == 1):
        raise TypeError("times must be a 1-d float64 tensor (use mp.timegrid)")
    ops = [o for o in observables.values() if isinstance(o, Operator)]
    state = as_state(state, _system([H, state, *ops], n_qubits))
    H, times = _on_device(H), times.to(get_device())

    def record(st, time):
        for name, o in observables.items():
            values[name].append(st.expect(o) if isinstance(o, Operator) else o(st, time))
        if store_states:
            states.append(st)

    values = {name: [] for name in observables}
    states = []
    record(state, times[0])
    for n in range(len(times) - 1):
        t0, h = times[n], times[n + 1] - times[n]
        state = split(state, H, h) if H.is_static else split(state, theta_fn(H, t0, h))
        record(state, times[n + 1])
    batch = () if state.batch_size is None else (state.batch_size,)
    expect = {name: _stack(v, batch) for name, v in values.items()}
    return Result(times, state, expect, states if store_states else None)


def _stack(values: list[Tensor], batch: tuple[int, ...]) -> Tensor:  # T x ([] or [B]) -> [T] or [B, T]
    """Stack one observable's values over time, padded to the run's batch (D9): an unbatched
    initial value, or a callable returning [], is repeated for every member."""
    shape = torch.broadcast_shapes(batch, *(v.shape for v in values))
    return torch.stack([v.expand(shape) for v in values], -1)


def _stepper(method: str):
    """(theta_fn, split) for a method name; the only place the method is chosen (old bug 4)."""
    try:
        return STEPPERS[method]
    except KeyError:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(STEPPERS)}") from None
