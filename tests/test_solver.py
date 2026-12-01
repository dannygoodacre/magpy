"""Stage 9: evolve for density states (magpy/solver.py).

Expected values come from the dense reference solver (tests/reference.py), from closed forms worked
out here (single-term H), from dense traces of kron-built matrices, and from measured convergence
orders. Run with -s to see the error tables.
"""

import itertools
import math

import pytest
import torch
from reference import (convergence_order, density_error, evolve_density, random_rho,
                       standard_hamiltonians)

import magpy as mp
from magpy import X, Y, Z, from_label, get_device, set_default_device, sin, t
from magpy.solver import STEPPERS
from magpy.states import DensityState

C = torch.complex128
F = torch.float64
EXACT_TOL = 5e-12  # as in test_reference.py: only rounding over many steps should remain
SPAN = 2.0
ORDER = {"midpoint": 2, "magnus4-gl2": 4, "magnus4-gl3": 4}
_MAT = {"I": torch.eye(2, dtype=C), "X": torch.tensor([[0, 1], [1, 0]], dtype=C),
        "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=C), "Z": torch.tensor([[1, 0], [0, -1]], dtype=C)}


def kron(label):
    m = torch.ones(1, 1, dtype=C)
    for ch in label:
        m = torch.kron(m, _MAT[ch])
    return m


def to_op(m, n):
    """Pauli decomposition c_P = tr(P m) / 2**n of a dense [D, D] or [B, D, D] matrix."""
    op = None
    for lab in ("".join(p) for p in itertools.product("IXYZ", repeat=n)):
        c = torch.einsum("ij,...ji->...", kron(lab), m) / 2**n
        op = c*from_label(lab) if op is None else op + c*from_label(lab)
    return op


RHO = random_rho(2, seed=0)


def final_error(H, method, steps, rho=RHO):
    ref = evolve_density(H, rho, torch.tensor([0.0, SPAN], dtype=F))[-1]
    res = mp.evolve(H, to_op(rho, 2), mp.timegrid(0, SPAN, steps), method=method)
    return density_error(res.final.op.dense(2), ref)


# ---- every method on every standard Hamiltonian ------------------------------------------------

@pytest.mark.parametrize("method", list(STEPPERS))
@pytest.mark.parametrize("name", list(standard_hamiltonians()))
def test_every_method_on_every_standard_hamiltonian(name, method):
    H = standard_hamiltonians()[name]
    if name == "static_commuting":
        # every Theta row commutes, so splitting is exact and Theta = h*H is exact: only rounding
        assert all(final_error(H, method, n) < EXACT_TOL for n in (2, 8, 32))
        return
    if name == "commuting_td" and method == "magnus4-gl3":
        # commutators vanish, so Theta = int H exactly and splitting is exact; only the GL3
        # quadrature error is left, local O(h^7): order 6. Large steps keep errors above the floor.
        steps, order = [2, 4, 8], 6
    else:
        steps, order = [8, 16, 32, 64], ORDER[method]
    conv = convergence_order(lambda n: final_error(H, method, n), steps, SPAN)
    print(f"\n{name} {method}:\n{conv}")
    assert abs(conv.slope - order) < 0.1
    assert abs(conv.ratios[-1] - 2**order) < 0.05 * 2**order


def test_trajectory_matches_reference_on_a_nonuniform_grid():
    """Every stored state and observable against the reference at the same times. The grid is
    non-uniform, so h changes every step (static H uses it as the split scale)."""
    times = 2 * torch.linspace(0, 1, 49, dtype=F) ** 2
    obs = 0.6*X(0) - 0.3*Y(0)*Z(1) + 0.8*Z(1)
    for name in ("time_dependent", "static", "coupled"):
        H = standard_hamiltonians()[name]
        ref = evolve_density(H, RHO, times)
        res = mp.evolve(H, to_op(RHO, 2), times, {"o": obs}, store_states=True)
        got = torch.stack([s.op.dense(2) for s in res.states])
        # measured max errors: states 1.4e-6, observables 4.7e-7 (coupled); the last steps are h = 0.08
        assert density_error(got, ref) < 3e-6, name
        want = torch.einsum("tij,ji->t", ref, obs.dense(2)).real
        assert (res.expect["o"] - want).abs().max() < 3e-6, name


# ---- single-term H (old bug 4) and the commuting time-dependent H (old bug 2) ------------------

@pytest.mark.parametrize("method", list(STEPPERS))
def test_single_term_hamiltonians(method):
    rho = 0.5*(1 + Z(0))
    # static: Theta = h X, one exact rotation per step; rho(T) = cos(2T) Z - sin(2T) Y, over 2
    res = mp.evolve(X(0), rho, mp.timegrid(0, SPAN, 5), {"y": Y(0), "z": Z(0)}, method=method)
    assert abs(res.expect["z"][-1] - math.cos(2 * SPAN)) < 1e-14
    assert abs(res.expect["y"][-1] + math.sin(2 * SPAN)) < 1e-14
    # time-dependent: phi = int_0^T sin = 1 - cos T exactly; only quadrature error remains
    res = mp.evolve(sin(t)*X(0), rho, mp.timegrid(0, SPAN, 64), {"z": Z(0)}, method=method)
    phi = 1 - math.cos(SPAN)
    # measured at h = 1/32: 3.5e-5, 1.9e-10 and 1.7e-15 (quadrature orders 2, 4 and 6)
    tol = {"midpoint": 5e-5, "magnus4-gl2": 1e-9, "magnus4-gl3": 1e-13}[method]
    assert abs(res.expect["z"][-1] - math.cos(2 * phi)) < tol


# ---- batching, shapes and dtypes ---------------------------------------------------------------

def test_batched_run_matches_each_member():
    a = torch.tensor([1.0, 2.0, -0.5], dtype=F)
    rhos = torch.stack([RHO, random_rho(2, seed=1), random_rho(2, seed=2)])
    grid = mp.timegrid(0, SPAN, 16)
    obs = {"x": X(0), "zz": Z(0)*Z(1)}
    batch = mp.evolve(a*sin(t)*X(0) + Y(1) + Z(0)*Z(1), to_op(rhos, 2), grid, obs)
    assert batch.final.batch_size == 3
    for i in range(3):
        one = mp.evolve(float(a[i])*sin(t)*X(0) + Y(1) + Z(0)*Z(1), to_op(rhos[i], 2), grid, obs)
        assert density_error(batch.final.op.dense(2)[i], one.final.op.dense(2)) < 1e-13
        for k in obs:
            assert torch.allclose(batch.expect[k][i], one.expect[k], atol=1e-13, rtol=0)


def test_observable_shapes_and_dtypes():  # D6, D9; old bug 18
    H = standard_hamiltonians()["batched"]
    grid = mp.timegrid(0, 1, 10)
    obs = {"herm": X(0) + 0.5*Z(0), "nonherm": X(0) + 1j*Y(0),
           "purity": lambda s, time: mp.purity(s), "time": lambda s, time: time}
    res = mp.evolve(H, 0.5*(1 + Z(0)), grid, obs)  # unbatched state, batched H
    assert res.expect["herm"].shape == (2, 11) and res.expect["herm"].dtype == F
    assert res.expect["nonherm"].shape == (2, 11) and res.expect["nonherm"].dtype == C
    assert res.expect["nonherm"].imag.abs().max() > 0.1  # the imaginary part is kept
    assert torch.allclose(res.expect["purity"], torch.ones(2, 11, dtype=F), atol=1e-13, rtol=0)
    assert torch.equal(res.expect["time"], grid.expand(2, -1))
    for i in range(2):  # every value against a dense trace of the stored final state
        d = res.final.op.dense(1)[i]
        assert abs(res.expect["nonherm"][i, -1] - torch.trace(d @ (X(0) + 1j*Y(0)).dense(1))) < 1e-13
    res = mp.evolve(X(0), 0.5*(1 + Z(0)), grid, {"z": Z(0)})  # unbatched throughout
    assert res.expect["z"].shape == (11,) and res.final.batch_size is None


def test_store_states_and_result():
    rho0 = 0.5*(1 + Z(0))
    grid = mp.timegrid(0, 1, 4)
    res = mp.evolve(sin(t)*X(0) + Y(0), rho0, grid, store_states=True)
    assert len(res.states) == 5 and res.states[-1] is res.final
    assert res.states[0].op.allclose(rho0) and isinstance(res.final, DensityState)
    assert res.times is grid and res.expect == {}
    assert mp.evolve(X(0), rho0, grid).states is None


def test_system_size():  # D5
    res = mp.evolve(X(0), 0.5*(1 + Z(0)), mp.timegrid(0, 1, 2), {"z1": Z(1)})
    assert res.final.n_qubits == 2  # the observable touches qubit 1
    assert mp.evolve(X(0), 0.5*(1 + Z(0)), mp.timegrid(0, 1, 2), n_qubits=3).final.n_qubits == 3
    with pytest.raises(ValueError):
        mp.evolve(X(1), 0.5*(1 + Z(0)), mp.timegrid(0, 1, 2), n_qubits=1)
    with pytest.raises(ValueError):
        mp.evolve(X(1), DensityState(0.5*(1 + Z(0)), 1), mp.timegrid(0, 1, 2))


def test_errors():
    rho, grid = 0.5*(1 + Z(0)), mp.timegrid(0, 1, 2)
    with pytest.raises(ValueError, match="unknown method"):
        mp.evolve(X(0), rho, grid, method="magnus4")
    with pytest.raises(TypeError, match="time-dependent"):
        mp.evolve(X(0), rho, grid, {"o": sin(t)*X(0)})
    with pytest.raises(TypeError):
        mp.evolve(X(0), rho, grid, {"o": 3})
    with pytest.raises(TypeError):
        mp.evolve(X(0), rho, grid.float())  # old bug 15
    with pytest.raises(TypeError):
        mp.evolve(X(0), sin(t)*Z(0), grid)  # a time-dependent initial state
    with pytest.raises(TypeError):
        mp.evolve(lambda time: X(0), rho, grid)


def test_timegrid():  # old bug 15
    g = mp.timegrid(0, 10, 1000)
    assert g.dtype == F and g.shape == (1001,) and g[0] == 0 and g[-1] == 10
    assert torch.allclose(g[1:] - g[:-1], torch.full((1000,), 0.01, dtype=F), atol=1e-14, rtol=0)


# ---- gradients and devices ---------------------------------------------------------------------

@pytest.mark.parametrize("method", list(STEPPERS))
def test_gradcheck_end_to_end(method):
    """<X> at T with respect to a pulse amplitude and frequency, 1 qubit, 4 steps (D8)."""
    rho, grid = 0.5*(1 + Z(0)), mp.timegrid(0, 1.2, 4)

    def f(p):
        H = p[0]*sin(p[1]*t)*X(0) + 0.7*Y(0) + 0.4*Z(0)
        return mp.evolve(H, rho, grid, {"x": X(0)}, method=method).expect["x"][-1]

    assert torch.autograd.gradcheck(f, torch.tensor([0.9, 1.7], dtype=F, requires_grad=True))


@pytest.fixture
def restore_device():
    d = get_device()
    yield
    set_default_device(d)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_matches_cpu(restore_device):
    H, obs = standard_hamiltonians()["coupled"], {"x": X(0)}
    cpu = mp.evolve(H, to_op(RHO, 2), mp.timegrid(0, 1, 8), obs)
    set_default_device("cuda")
    gpu = mp.evolve(standard_hamiltonians()["coupled"], to_op(RHO, 2), mp.timegrid(0, 1, 8), obs)
    assert gpu.expect["x"].device.type == "cuda"
    assert torch.allclose(gpu.expect["x"].cpu(), cpu.expect["x"], atol=1e-13, rtol=0)
