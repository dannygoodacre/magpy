"""Stage 2: vectorised Pauli core (magpy.pauli, magpy._config).

Expected values come from dense Pauli matrices built here with torch.kron, from Python ints and
dicts, or from hand-worked cases. Masks for test labels are built by `_masks` below, not by the
code under test.
"""

import itertools
import random

import pytest
import torch

from magpy import _config, pauli

C = torch.complex128
_MAT = {
    "I": torch.eye(2, dtype=C),
    "X": torch.tensor([[0, 1], [1, 0]], dtype=C),
    "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=C),
    "Z": torch.tensor([[1, 0], [0, -1]], dtype=C),
}


def _kron(label):
    """Dense matrix of a label, character 0 (qubit 0) leftmost (D1)."""
    m = torch.ones(1, 1, dtype=C)
    for ch in label:
        m = torch.kron(m, _MAT[ch])
    return m


def _masks(label):
    """(x, z) as Python ints, bit i = qubit i = character i."""
    x = sum(1 << i for i, ch in enumerate(label) if ch in "XY")
    z = sum(1 << i for i, ch in enumerate(label) if ch in "YZ")
    return x, z


def _all_labels(n):
    return ["".join(p) for p in itertools.product("IXYZ", repeat=n)]


def _label_of(x, z, n):
    return "".join({(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(x >> q & 1, z >> q & 1)]
                   for q in range(n))


def _table(n):
    labels = _all_labels(n)
    xs, zs = zip(*map(_masks, labels))
    return labels, torch.tensor(xs), torch.tensor(zs), torch.stack([_kron(l) for l in labels])


# --- popcount -----------------------------------------------------------------------------------

def test_popcount_matches_bit_count():
    g = torch.Generator().manual_seed(0)
    v = torch.cat([
        torch.randint(0, 2**62, (5000,), generator=g),
        torch.tensor([0, 1, 2**62 - 1, 2**61, 0xFF, 0x100, 0x5555_5555_5555_5555 >> 1]),
        torch.tensor([1 << k for k in range(62)]),
    ])
    expected = torch.tensor([int(a).bit_count() for a in v])
    assert torch.equal(pauli.popcount(v), expected)


def test_popcount_shape_and_dtype():
    v = torch.tensor([[3, 7], [0, 255]])
    out = pauli.popcount(v)
    assert out.dtype == torch.int64 and torch.equal(out, torch.tensor([[2, 3], [0, 8]]))


# --- the bit-order helper, on its own -----------------------------------------------------------

@pytest.mark.parametrize("n, mask, expected", [
    (1, 1, 1),
    (2, 0b01, 0b10),      # qubit 0 -> MSB
    (2, 0b10, 0b01),
    (3, 0b001, 0b100),
    (3, 0b011, 0b110),
    (3, 0b101, 0b101),
    (3, 0b000, 0b000),
    (0, 0, 0),
])
def test_to_index_bits_cases(n, mask, expected):
    assert int(pauli.to_index_bits(torch.tensor(mask), n)) == expected


def test_to_index_bits_matches_string_reversal_and_is_involution():
    rng = random.Random(1)
    for n in (1, 5, 17, 40, 62):
        ms = [rng.randrange(2**n) for _ in range(200)]
        out = pauli.to_index_bits(torch.tensor(ms), n)
        assert out.tolist() == [int(format(m, f"0{n}b")[::-1], 2) for m in ms]
        assert torch.equal(pauli.to_index_bits(out, n), torch.tensor(ms))


def test_to_index_bits_rejects_out_of_range():
    with pytest.raises(ValueError):
        pauli.to_index_bits(torch.tensor([1, 4]), 2)
    with pytest.raises(ValueError):
        pauli.to_index_bits(torch.tensor(-1), 3)
    with pytest.raises(ValueError):
        pauli.to_index_bits(torch.tensor(0), 63)


# --- product and commutation against dense matrices, every pair on 2 and 3 qubits ---------------

@pytest.mark.parametrize("n", [1, 2, 3])
def test_mul_and_commutes_every_pair(n):
    labels, x, z, dense = _table(n)
    x3, z3, phase = pauli.mul(x[:, None], z[:, None], x[None, :], z[None, :])
    assert phase.dtype == C and x3.shape == (4**n, 4**n)

    prod = dense[:, None] @ dense[None, :]                       # P1 P2
    index = {(xi, zi): k for k, (xi, zi) in enumerate(zip(x.tolist(), z.tolist()))}
    k3 = torch.tensor([[index[(a, b)] for a, b in zip(ra, rb)]
                       for ra, rb in zip(x3.tolist(), z3.tolist())])
    assert torch.equal(prod, phase[..., None, None] * dense[k3])  # exact: entries are 0, ±1, ±i

    com = pauli.commutes(x[:, None], z[:, None], x[None, :], z[None, :])
    assert torch.equal(com, (prod == dense[None, :] @ dense[:, None]).flatten(2).all(-1))
    assert com.sum() < com.numel()                                # some pairs anticommute


def test_mul_single_qubit_table():
    # HANDOFF §3.2 per-qubit table, written out by hand
    cases = {("X", "Y"): ("Z", 1j), ("Y", "Z"): ("X", 1j), ("Z", "X"): ("Y", 1j),
             ("Y", "X"): ("Z", -1j), ("Z", "Y"): ("X", -1j), ("X", "Z"): ("Y", -1j),
             ("X", "X"): ("I", 1), ("Y", "Y"): ("I", 1), ("Z", "Z"): ("I", 1), ("I", "Y"): ("Y", 1)}
    for (a, b), (c, ph) in cases.items():
        x3, z3, phase = pauli.mul(*map(torch.tensor, _masks(a) + _masks(b)))
        assert (int(x3), int(z3)) == _masks(c) and complex(phase) == ph


def test_mul_high_qubits():
    # Y on qubit 61 times X on qubit 61, plus Z on 60 times itself: -iZ on 61, identity on 60
    hi, lo = 1 << 61, 1 << 60
    x3, z3, phase = pauli.mul(torch.tensor(hi), torch.tensor(hi | lo),
                              torch.tensor(hi), torch.tensor(lo))
    assert (int(x3), int(z3), complex(phase)) == (0, hi, -1j)
    assert not bool(pauli.commutes(torch.tensor(hi), torch.tensor(hi), torch.tensor(0), torch.tensor(hi)))


# --- dense and labels ---------------------------------------------------------------------------

def test_from_label_xz_dense_is_kron():
    x, z = pauli.from_label("XZ")
    assert (int(x), int(z)) == (1, 2)
    assert torch.equal(pauli.dense(x[None], z[None], 2)[0], torch.kron(_MAT["X"], _MAT["Z"]))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_dense_every_string(n):
    labels, x, z, expected = _table(n)
    out = pauli.dense(x, z, n)
    assert out.shape == (4**n, 2**n, 2**n) and out.dtype == C
    assert torch.equal(out, expected)


def test_dense_shape_is_two_to_the_n():
    # old bug 8: shape used N**2. X on qubit 2 with N = 3 is 8 x 8, and padding with N = 4 is kron(., I)
    x, z = torch.tensor([4]), torch.tensor([0])
    assert pauli.dense(x, z, 3).shape == (1, 8, 8)
    assert torch.equal(pauli.dense(x, z, 4)[0], _kron("IIXI"))
    with pytest.raises(ValueError):
        pauli.dense(x, z, 2)


def test_labels_round_trip():
    for label in _all_labels(3):
        x, z = pauli.from_label(label)
        assert (int(x), int(z)) == _masks(label)
        assert pauli.to_label(x, z, 3) == label
    assert pauli.to_label(*pauli.from_label("X"), 3) == "XII"   # padding
    assert pauli.to_label(*pauli.from_label("IIY"), 3) == "IIY"
    assert tuple(map(int, pauli.from_label(""))) == (0, 0)
    long = "XYZI" * 15 + "ZY"                                    # 62 qubits
    assert pauli.to_label(*pauli.from_label(long), 62) == long


@pytest.mark.parametrize("bad", ["XA", "x", "X Z", "I" * 63])
def test_from_label_rejects(bad):
    with pytest.raises(ValueError):
        pauli.from_label(bad)


def test_to_label_rejects_too_few_qubits():
    with pytest.raises(ValueError):
        pauli.to_label(*pauli.from_label("IIX"), 2)


def test_min_qubits():
    t = torch.tensor
    assert pauli.min_qubits(t([0, 0]), t([0, 0])) == 0
    assert pauli.min_qubits(t([], dtype=torch.int64), t([], dtype=torch.int64)) == 0
    assert pauli.min_qubits(t([1]), t([0])) == 1
    assert pauli.min_qubits(t([1, 0]), t([0, 0b100])) == 3
    assert pauli.min_qubits(t([1 << 61]), t([0])) == 62


# --- basis action on kets -----------------------------------------------------------------------

def test_basis_action_every_string_and_index():
    n = 3
    labels, x, z, dense = _table(n)
    j_out, phase = pauli.basis_action(x, z, torch.arange(2**n), n)
    assert j_out.shape == phase.shape == (4**n, 2**n)
    eye = torch.eye(2**n, dtype=C)
    got = phase[..., None] * eye[j_out]                 # [K, j, :] = P|j>
    assert torch.equal(got, dense.transpose(1, 2))      # column j of P.dense() is P e_j


def test_basis_action_by_hand():
    # Y|0> = i|1>, Y|1> = -i|0>; X(0) on N = 2 flips the MSB: |01> -> |11>
    j_out, phase = pauli.basis_action(torch.tensor([1]), torch.tensor([1]), torch.tensor([0, 1]), 1)
    assert j_out.tolist() == [[1, 0]] and phase.tolist() == [[1j, -1j]]
    j_out, phase = pauli.basis_action(torch.tensor([1]), torch.tensor([0]), torch.tensor([1]), 2)
    assert j_out.tolist() == [[3]] and phase.tolist() == [[1]]


# --- collect ------------------------------------------------------------------------------------

def test_collect_matches_dict():
    g = torch.Generator().manual_seed(2)
    for r, span in [(1, 2), (50, 4), (300, 16), (300, 2**62)]:
        x = torch.randint(0, span, (r,), generator=g)
        z = torch.randint(0, span, (r,), generator=g)
        if span < 2**62:
            assert len(set(zip(x.tolist(), z.tolist()))) < r or r == 1   # duplicates present
        c = torch.randn(r, 3, 2, dtype=C, generator=g)
        ref = {}
        for xi, zi, ci in zip(x.tolist(), z.tolist(), c):
            ref[(xi, zi)] = ref.get((xi, zi), 0) + ci
        xo, zo, co = pauli.collect(x, z, c)
        keys = sorted(ref)                                   # canonical: lexicographic in (x, z)
        assert list(zip(xo.tolist(), zo.tolist())) == keys
        assert co.shape == (len(keys), 3, 2)
        assert torch.allclose(co, torch.stack([ref[k] for k in keys]), rtol=0, atol=1e-13)


def test_collect_keeps_zero_rows():
    xo, zo, co = pauli.collect(torch.tensor([1, 1]), torch.tensor([0, 0]),
                               torch.tensor([1.0, -1.0], dtype=C))
    assert xo.tolist() == [1] and co.tolist() == [0j]


def test_collect_empty():
    e = torch.tensor([], dtype=torch.int64)
    xo, zo, co = pauli.collect(e, e, torch.zeros(0, 2, dtype=C))
    assert xo.shape == zo.shape == (0,) and co.shape == (0, 2)


def test_collect_gradcheck():
    x = torch.tensor([3, 1, 3, 0, 1])
    z = torch.tensor([0, 2, 0, 0, 2])
    c = torch.randn(5, 2, dtype=C, generator=torch.Generator().manual_seed(3), requires_grad=True)
    assert torch.autograd.gradcheck(lambda c: pauli.collect(x, z, c)[2], (c,))


# --- device -------------------------------------------------------------------------------------

@pytest.fixture
def restore_device():
    old = _config.get_device()
    yield
    _config.set_default_device(old)


def test_default_device(restore_device):
    assert _config.get_device() == torch.device("cpu")
    _config.set_default_device("meta")
    assert _config.get_device() == torch.device("meta")
    assert pauli.from_label("X")[0].device == torch.device("meta")


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="plan stage 2 asks to check bitwise int64 ops on the target device; no CUDA here")
def test_cuda_matches_cpu():
    n = 3
    labels, x, z, dense = _table(n)
    xc, zc = x.cuda(), z.cuda()
    x3, z3, phase = pauli.mul(xc[:, None], zc[:, None], xc[None, :], zc[None, :])
    ref = pauli.mul(x[:, None], z[:, None], x[None, :], z[None, :])
    assert all(torch.equal(a.cpu(), b) for a, b in zip((x3, z3, phase), ref))
    assert torch.equal(pauli.commutes(xc[:, None], zc[:, None], xc[None, :], zc[None, :]).cpu(),
                       pauli.commutes(x[:, None], z[:, None], x[None, :], z[None, :]))
    assert torch.equal(pauli.dense(xc, zc, n).cpu(), dense)
    v = torch.randint(0, 2**62, (1000,))
    assert torch.equal(pauli.popcount(v.cuda()).cpu(), pauli.popcount(v))
    c = torch.randn(4096, dtype=C)
    got = pauli.collect(x3.flatten(), z3.flatten(), c.cuda())
    exp = pauli.collect(ref[0].flatten(), ref[1].flatten(), c)
    assert torch.equal(got[0].cpu(), exp[0]) and torch.equal(got[1].cpu(), exp[1])
    # CUDA index_add sums in a different order, so only equal to rounding
    assert torch.allclose(got[2].cpu(), exp[2], rtol=0, atol=1e-13)
