"""MagPy: Pauli-operator algebra and Magnus-based solvers for the Liouville-von Neumann and
Schrödinger equations, in PyTorch. Design and conventions: DESIGN.md.
"""

from ._config import get_device, set_default_device
from .coeff import Coeff, cos, exp, sin, sqrt, t, tanh
from .operators import I, Operator, X, Y, Z, acomm, comm, from_label
from .qinfo import entropy, expect, fidelity, inner, ptrace, purity, trace, trace_distance
from .solver import Result, evolve, timegrid
from .states import DensityState, Ket, State, basis, ket

__all__ = [
    # operators (D3, D4)
    "Operator", "X", "Y", "Z", "I", "from_label", "comm", "acomm",
    # coefficients (D2)
    "Coeff", "t", "sin", "cos", "exp", "sqrt", "tanh",
    # quantum information (D5, D6, D7)
    "trace", "inner", "expect", "purity", "ptrace", "fidelity", "trace_distance", "entropy",
    # states (D11)
    "State", "DensityState", "Ket", "ket", "basis",
    # evolution (D12)
    "evolve", "timegrid", "Result",
    # device
    "set_default_device", "get_device",
]
