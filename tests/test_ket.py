"""Stage 10: Ket, its constructors, the Ket branches of qinfo, and evolve on kets.

Expected values come from dense vectors and kron-built matrices in this file, from the dense
reference solver (tests/reference.py, global phase included), from closed forms, and from
measured convergence orders. Run with -s to see the error tables.
"""

import itertools
import math

import pytest
import torch
from reference import (convergence_order, evolve_ket, ket_error, random_ket, random_rho,
                       standard_hamiltonians)

import magpy as mp
from magpy import I, Ket, X, Y, Z, basis, from_label, get_device, ket, set_default_device, sin, t
from magpy.solver import STEPPERS
from magpy.states import DensityState

C = torch.complex128
F = torch.float64
EXACT_TOL = 5e-12  # as in test_reference.py
SPAN = 2.0
ORDER = {"midpoint": 2, "magnus4-gl2": 4, "magnus4-gl3": 4}
R2 = math.sqrt(0.5)
_MAT = {"I": torch.eye(2, dtype=C), "X": torch.tensor([[0, 1], [1, 0]], dtype=C),
        "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=C), "Z": torch.tensor([[1, 0], [0, -1]], dtype=C)}
_VEC = {"0": [1, 0], "1": [0, 1], "+": [R2, R2], "-": [R2, -R2], "r": [R2, 1j * R2], "l": [R2, -1j * R2]}


def kron(label):
    m = torch.ones(1, 1, dtype=C)
    for ch in label:
        m = torch.kron(m, _MAT[ch])
    return m


def kvec(label):
    v = torch.ones(1, dtype=C)
    for ch in label:
        v = torch.kron(v, torch.tensor(_VEC[ch], dtype=C))
    return v


def labels(n):
    return ["".join(p) for p in itertools.product("IXYZ", repeat=n)]


def rand_op(n, g, k=6, batch=None):
    """Random complex operator and its kron-built dense matrix ([D, D] or [B, D, D])."""
    labs = [labels(n)[int(i)] for i in torch.randint(0, 4**n, (k,), generator=g)]
    shape = (k,) if batch is None else (k, batch)
    c = torch.randn(shape, dtype=C, generator=g)
    op = sum((c[i]*from_label(lab) for i, lab in enumerate(labs)), start=0*I)
    dense = sum(c[i][..., None, None] * kron(lab) for i, lab in enumerate(labs))
    return op, dense


@pytest.fixture
def g():
    return torch.Generator().manual_seed(1234)


# ---- constructors ------------------------------------------------------------------------------

def test_ket_labels():
    assert torch.equal(ket("01").data[0], torch.kron(kvec("0"), kvec("1")))  # D1: qubit 0 leftmost
    assert torch.equal(ket("01").data, basis(2, 1).data)
    for ch, v in _VEC.items():
        assert torch.allclose(ket(ch).data[0], torch.tensor(v, dtype=C), atol=1e-16, rtol=0), ch
    assert torch.allclose(ket("+-rl0").data[0], kvec("+-rl0"), atol=1e-16, rtol=0)
    k = ket("1+")
    assert k.n_qubits == 2 and k.batch_size is None and k.data.shape == (1, 4)
    for bad in ("", "2", "0x"):
        with pytest.raises(ValueError):
            ket(bad)


def test_basis_and_from_dense(g):
    assert torch.equal(basis(3, 5).data[0], kvec("101"))
    for bad in ((3, 8), (3, -1), (0, 0)):
        with pytest.raises(ValueError):
            basis(*bad)
    v = torch.randn(8, dtype=C, generator=g)
    k = Ket.from_dense(v)
    assert k.n_qubits == 3 and k.batch_size is None and torch.equal(k.data[0], v)
    k = Ket.from_dense(torch.randn(2, 4, dtype=C, generator=g))
    assert k.n_qubits == 2 and k.batch_size == 2
    for bad in (torch.ones(6, dtype=C), torch.ones(1, dtype=C), torch.ones(2, 2, 2, dtype=C)):
        with pytest.raises(ValueError):
            Ket.from_dense(bad)
    with pytest.raises(TypeError):
        Ket(torch.ones(1, 4), 2)        # float32 data
    with pytest.raises(ValueError):
        Ket(torch.ones(1, 4, dtype=C), 3)


# ---- Operator * Ket, rotate, expect ------------------------------------------------------------

def test_x_on_ket():
    assert torch.equal((X(0)*ket("00")).data, ket("10").data)
    assert torch.equal((X(1)*ket("00")).data, ket("01").data)
    assert torch.allclose((Y(0)*ket("0")).data, 1j * ket("1").data, atol=0, rtol=0)  # Y|0> = i|1>


def test_every_pauli_string_on_a_ket(g):
    psi = torch.randn(8, dtype=C, generator=g)
    for lab in labels(3):
        got = (from_label(lab)*Ket.from_dense(psi)).data[0]
        assert torch.allclose(got, kron(lab) @ psi, atol=1e-15, rtol=0), lab


@pytest.mark.parametrize("n", [1, 2, 3])
def test_operator_times_ket_and_expect_match_dense(n, g):
    psi = random_ket(n, seed=n)
    op, dense = rand_op(n, g)
    k = Ket.from_dense(psi)
    assert torch.allclose((op*k).data[0], dense @ psi, atol=1e-13, rtol=0)
    v = mp.expect(k, op)
    assert v.dtype == C and abs(v - psi.conj() @ dense @ psi) < 1e-13
    herm = op + op.H
    v = mp.expect(k, herm)
    assert v.dtype == F and v.shape == () and abs(v - (psi.conj() @ herm.dense(n) @ psi).real) < 1e-13


def test_batched_operator_and_ket(g):
    op, dense = rand_op(2, g, batch=3)
    psis = torch.stack([random_ket(2, seed=s) for s in range(3)])
    k = Ket.from_dense(psis)
    assert torch.allclose((op*k).data, torch.einsum("bij,bj->bi", dense, psis), atol=1e-13, rtol=0)
    v = mp.expect(Ket.from_dense(psis[0]), op)  # unbatched ket, batched observable
    assert v.shape == (3,)
    assert torch.allclose(v, torch.einsum("i,bij,j->b", psis[0].conj(), dense, psis[0]), atol=1e-13, rtol=0)
    with pytest.raises(ValueError):
        rand_op(2, g, batch=2)[0] * k
    with pytest.raises(TypeError):
        (sin(t)*X(0)) * k
    with pytest.raises(ValueError):
        X(2) * k


@pytest.mark.parametrize("n", [1, 2])
def test_rotate_matches_dense_including_identity(n, g):
    """exp(-i theta P) psi = cos(theta) psi - i sin(theta) P psi; for P = I a global phase (D11)."""
    psi = random_ket(n, seed=7)
    k = Ket.from_dense(psi)
    th = torch.tensor([0.4, -1.3], dtype=F)
    for lab in labels(n):
        op = from_label(lab)
        u = torch.cos(th)[:, None, None] * torch.eye(2**n, dtype=C) - 1j * torch.sin(th)[:, None, None] * kron(lab)
        got = k.rotate(op.x[0], op.z[0], th.to(C))
        assert got.batch_size == 2
        assert torch.allclose(got.data, u @ psi, atol=1e-15, rtol=0), lab
    out = k.rotate(I.x[0], I.z[0], torch.tensor(0.9, dtype=C))
    assert out.batch_size is None
    assert torch.allclose(out.data[0], torch.exp(torch.tensor(-0.9j, dtype=C)) * psi, atol=1e-16, rtol=0)


# ---- conversions and qinfo ---------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3])
def test_to_density(n):
    psi = random_ket(n, seed=n)
    rho = Ket.from_dense(psi).to_density()
    assert isinstance(rho, DensityState) and rho.n_qubits == n and rho.op.n_terms == 4**n
    assert torch.allclose(rho.op.dense(n), torch.outer(psi, psi.conj()), atol=1e-15, rtol=0)
    psis = torch.stack([random_ket(n, seed=1), random_ket(n, seed=2)])
    rho = Ket.from_dense(psis).to_density()
    assert torch.allclose(rho.op.dense(n), psis[:, :, None] * psis[:, None, :].conj(), atol=1e-15, rtol=0)


def test_qinfo_on_kets(g):
    u, v = random_ket(2, seed=1), random_ket(2, seed=2)
    ku, kv = Ket.from_dense(u), Ket.from_dense(v)
    ov = u.conj() @ v
    assert abs(mp.inner(ku, kv) - ov) < 1e-15
    assert abs(Ket.from_dense(2 * u).norm() - 2) < 1e-15 and ku.norm().dtype == F
    f = mp.fidelity(ku, kv)
    assert f.dtype == F and abs(f - abs(ov) ** 2) < 1e-15
    assert abs(mp.fidelity(ku, ku) - 1) < 1e-15
    sigma = random_rho(2, seed=3)
    s_op = sum((torch.trace(kron(lab) @ sigma) / 4 * from_label(lab) for lab in labels(2)), start=0*I)
    want = (u.conj() @ sigma @ u).real
    assert abs(mp.fidelity(ku, s_op) - want) < 1e-14 and abs(mp.fidelity(DensityState(s_op, 2), ku) - want) < 1e-14
    # the dense eigh route on |u><u| agrees, to its known ~1e-7 pure-state precision (stage 5)
    assert abs(mp.fidelity(ku.to_density(), s_op) - want) < 1e-7
    assert abs(mp.purity(ku) - 1) < 1e-15 and mp.entropy(ku) == 0
    assert abs(mp.purity(Ket.from_dense(2 * u)) - 16) < 1e-13  # tr(rho^2) = <psi|psi>^2 unnormalised
    assert abs(mp.trace(ku) - 1) < 1e-15
    assert abs(mp.trace_distance(ku, kv) - (1 - abs(ov) ** 2) ** 0.5) < 1e-12
    rho = torch.outer(u, u.conj()).reshape(2, 2, 2, 2)
    want = torch.einsum("ajbj->ab", rho)  # trace out qubit 1 (the right factor, D1)
    assert torch.allclose(mp.ptrace(ku, keep=[0]).op.dense(1), want, atol=1e-15, rtol=0)
    batched = Ket.from_dense(torch.stack([u, v]))
    assert torch.allclose(mp.fidelity(batched, ku), torch.tensor([1, abs(ov) ** 2], dtype=F), atol=1e-15, rtol=0)
    with pytest.raises(ValueError):
        mp.fidelity(ku, ket("0"))  # different N
    with pytest.raises(ValueError):
        mp.expect(ku, X(0), n_qubits=3)


def test_gradcheck_ket_fidelity_and_expect():
    phi = Ket.from_dense(random_ket(2, seed=5))

    def f(p):  # real [4] -> real []: closed forms, no eigh (rule 6)
        psi = Ket.from_dense(torch.complex(p[:2], p[2:]).repeat(2))
        return mp.fidelity(psi, phi) + mp.expect(psi, X(0)*Z(1) + 0.3*Y(1))

    assert torch.autograd.gradcheck(f, torch.tensor([0.3, -0.5, 0.8, 0.1], dtype=F, requires_grad=True))


# ---- evolve on kets ----------------------------------------------------------------------------

def hamiltonians():
    hs = standard_hamiltonians()
    hs["identity_td"] = 0.7*I + sin(t)*X(0) + Y(0)          # D11: the identity row is a global phase
    hs["identity_static"] = 0.7 + X(0)*Z(1) + Y(1)
    return hs


PSI = random_ket(2, seed=0)


def final_ket_error(H, method, steps, psi=PSI):
    ref = evolve_ket(H, psi, torch.tensor([0.0, SPAN], dtype=F))[-1]
    res = mp.evolve(H, Ket.from_dense(psi), mp.timegrid(0, SPAN, steps), method=method)
    data = res.final.data if res.final.batch_size is not None else res.final.data[0]
    return ket_error(data, ref)


@pytest.mark.parametrize("method", list(STEPPERS))
@pytest.mark.parametrize("name", list(hamiltonians()))
def test_every_method_on_every_hamiltonian_with_global_phase(name, method):
    H = hamiltonians()[name]
    if name == "static_commuting":
        assert all(final_ket_error(H, method, n) < EXACT_TOL for n in (2, 8, 32))  # only rounding
        return
    if name == "commuting_td" and method == "magnus4-gl3":
        steps, order = [2, 4, 8], 6  # only GL3's quadrature error remains (as in test_solver.py)
    else:
        steps, order = [8, 16, 32, 64], ORDER[method]
    conv = convergence_order(lambda n: final_ket_error(H, method, n), steps, SPAN)
    print(f"\n{name} {method}:\n{conv}")
    assert abs(conv.slope - order) < 0.1
    assert abs(conv.ratios[-1] - 2**order) < 0.05 * 2**order


@pytest.mark.parametrize("method", list(STEPPERS))
@pytest.mark.parametrize("name", ["time_dependent", "coupled", "mixed", "identity_td"])
def test_ket_and_density_paths_agree(name, method):
    """evolve(H, psi).to_density() == evolve(H, |psi><psi|): same Theta, same splitting."""
    H, grid = hamiltonians()[name], mp.timegrid(0, SPAN, 16)
    obs = {"x": X(0), "zz": Z(0)*Z(1)}
    k = mp.evolve(H, Ket.from_dense(PSI), grid, obs)
    d = mp.evolve(H, Ket.from_dense(PSI).to_density(), grid, obs)
    assert torch.allclose(k.final.to_density().op.dense(2), d.final.op.dense(2), atol=1e-12, rtol=0)
    for key in obs:
        assert torch.allclose(k.expect[key], d.expect[key], atol=1e-12, rtol=0)


def test_norm_conserved_and_batched_kets():
    psis = torch.stack([PSI, random_ket(2, seed=4)])
    a = torch.tensor([1.0, -2.0], dtype=F)
    H = a*sin(t)*X(0) + Y(1) + Z(0)*Z(1) + 0.3*I
    grid = mp.timegrid(0, SPAN, 32)
    res = mp.evolve(H, Ket.from_dense(psis), grid, {"norm": lambda s, time: s.norm()}, store_states=True)
    assert res.final.batch_size == 2 and res.expect["norm"].shape == (2, 33)
    assert (res.expect["norm"] - 1).abs().max() < 1e-13
    for i in range(2):
        one = mp.evolve(float(a[i])*sin(t)*X(0) + Y(1) + Z(0)*Z(1) + 0.3*I, Ket.from_dense(psis[i]), grid)
        assert torch.allclose(res.final.data[i], one.final.data[0], atol=1e-13, rtol=0)
    # unbatched ket under a batched H
    res = mp.evolve(H, Ket.from_dense(PSI), grid, {"x": X(0)})
    assert res.final.batch_size == 2 and res.expect["x"].shape == (2, 33) and res.expect["x"].dtype == F


@pytest.mark.parametrize("method", list(STEPPERS))
def test_gradcheck_schrodinger(method):
    """<X> at T and the overlap with a target, with respect to a pulse amplitude and frequency."""
    grid, target = mp.timegrid(0, 1.2, 4), ket("1")

    def f(p):
        H = p[0]*sin(p[1]*t)*X(0) + 0.7*Y(0) + 0.4*Z(0) + 0.2*I
        res = mp.evolve(H, ket("0"), grid, {"x": X(0)}, method=method)
        return res.expect["x"][-1] + mp.fidelity(res.final, target)

    assert torch.autograd.gradcheck(f, torch.tensor([0.9, 1.7], dtype=F, requires_grad=True))


@pytest.fixture
def restore_device():
    d = get_device()
    yield
    set_default_device(d)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_matches_cpu(restore_device):
    H = hamiltonians()["identity_td"]
    cpu = mp.evolve(H, Ket.from_dense(PSI), mp.timegrid(0, 1, 8), {"x": X(0)})
    set_default_device("cuda")
    gpu = mp.evolve(hamiltonians()["identity_td"], Ket.from_dense(PSI), mp.timegrid(0, 1, 8), {"x": X(0)})
    assert gpu.final.data.device.type == "cuda"
    assert torch.allclose(gpu.final.data.cpu(), cpu.final.data, atol=1e-13, rtol=0)
    assert torch.allclose(gpu.expect["x"].cpu(), cpu.expect["x"], atol=1e-13, rtol=0)
