# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the "qrack.bridge" device, as a PennyLane device and (if Catalyst is installed) under @qjit"""

import os

import numpy as np
import pytest

from pennylane_qrack._pennylane import PENNYLANE_VERSION
from pennylane_qrack.qrack_bridge_device import QrackBridgeDevice

if PENNYLANE_VERSION.startswith("2."):
    import pennylane2 as qml
else:
    import pennylane as qml

try:
    from catalyst import measure as qjit_measure, qjit

    HAS_QJIT = os.path.isfile(QrackBridgeDevice.get_c_interface()[1])
except ImportError:
    HAS_QJIT = False

needs_qjit = pytest.mark.skipif(not HAS_QJIT, reason="needs Catalyst and the compiled device library")
MODES = ["python", pytest.param("qjit", marks=needs_qjit)]

N = 6
ATOL = 2e-5

# Gate, and wires that straddle one or both cuts of 3 patches of 2 wires: (0, 1), (2, 3), (4, 5)
GATES = [
    (qml.PauliX, [], [1]),
    (qml.PauliY, [], [2]),
    (qml.PauliZ, [], [3]),
    (qml.Hadamard, [], [4]),
    (qml.S, [], [5]),
    (qml.T, [], [0]),
    (qml.SX, [], [2]),
    (qml.PhaseShift, [0.37], [1]),
    (qml.RX, [0.7], [2]),
    (qml.RY, [-1.1], [3]),
    (qml.RZ, [0.9], [4]),
    (qml.Rot, [0.3, 1.2, -0.7], [0]),
    (qml.U3, [0.4, -0.9, 1.3], [5]),
    (qml.CNOT, [], [1, 2]),
    (qml.CNOT, [], [4, 0]),
    (qml.CY, [], [3, 1]),
    (qml.CZ, [], [0, 5]),
    (qml.ControlledPhaseShift, [0.8], [1, 4]),
    (qml.CRX, [0.6], [2, 1]),
    (qml.CRY, [0.5], [0, 3]),
    (qml.CRZ, [1.4], [5, 2]),
    (qml.CRot, [0.2, 0.9, 1.7], [1, 2]),
    (qml.SWAP, [], [1, 2]),
    (qml.SWAP, [], [2, 3]),
    (qml.ISWAP, [], [1, 4]),
    (qml.PSWAP, [0.45], [3, 0]),
    (qml.PSWAP, [0.45], [2, 3]),
    (qml.IsingXX, [0.77], [1, 2]),
    (qml.IsingYY, [-0.6], [0, 4]),
    (qml.IsingZZ, [1.1], [3, 4]),
    (qml.IsingXY, [0.85], [1, 2]),
    (qml.SingleExcitation, [0.65], [2, 1]),
    (qml.Toffoli, [], [0, 2, 1]),
    (qml.Toffoli, [], [0, 2, 4]),
    (qml.CSWAP, [], [0, 1, 3]),
    (qml.MultiRZ, [0.55], [2]),
    (qml.MultiRZ, [0.55], [1, 3]),
    (qml.MultiRZ, [0.55], [5, 0, 2, 3]),
    (qml.GlobalPhase, [0.35], [0]),
]


def _ids(gate):
    return gate[0].__name__ + "-" + "".join(str(w) for w in gate[2])


def _prepare(n=N):
    """Entangled, generic initial state"""
    for i in range(n):
        qml.Rot(0.3 + 0.2 * i, 0.9 - 0.1 * i, 0.5 * i, wires=i)
    for i in range(n):
        qml.CNOT(wires=[i, (i + 1) % n])
    for i in range(n):
        qml.RY(0.4 + 0.15 * i, wires=i)


def _run(func, mode, *args, n=N, shots=None, **kwargs):
    kwargs = {"patches": min(3, n), "is_gpu": False, **kwargs}
    qnode = qml.QNode(func, qml.device("qrack.bridge", wires=n, **kwargs))
    if shots:
        qnode = qml.set_shots(qnode, shots)
    return (qjit(qnode) if mode == "qjit" else qnode)(*args)


def _exact(func, *args, n=N):
    return qml.QNode(func, qml.device("default.qubit", wires=n))(*args)


def _compare(func, mode, *args, **kwargs):
    result = _run(func, mode, *args, **kwargs)
    exact = _exact(func, *args)
    if not isinstance(exact, (tuple, list)):
        exact, result = [exact], [result]
    for e, r in zip(exact, result):
        e, r = np.asarray(e), np.asarray(r)
        if np.iscomplexobj(e):
            # Qrack's tensor network layer doesn't track global phase.
            overlap = np.vdot(r, e)
            r = r * overlap / abs(overlap)
        np.testing.assert_allclose(r, e, atol=ATOL)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("gate", GATES, ids=_ids)
def test_gate(gate, mode):
    """Each gate and its adjoint"""
    cls, params, wires = gate

    def circuit(inverse):
        _prepare()
        if inverse:
            qml.adjoint(cls(*params, wires=wires))
        else:
            cls(*params, wires=wires)
        return qml.state()

    for inverse in (False, True):
        _compare(lambda: circuit(inverse), mode)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("gate", GATES, ids=_ids)
def test_controlled_gate(gate, mode):
    """Each gate and its adjoint, with 1 and 2 additional controls of mixed value"""
    cls, params, wires = gate
    free = [w for w in range(N) if w not in wires]

    def circuit(k, inverse):
        _prepare()
        values = [False, True][:k]
        base = cls(*params, wires=wires)
        if inverse:
            base = qml.adjoint(base)
        qml.ctrl(base, control=free[:k], control_values=values)
        return qml.state()

    for k in (1, 2):
        for inverse in (False, True):
            _compare(lambda: circuit(k, inverse), mode)


@pytest.mark.parametrize("mode", MODES)
def test_many_controls(mode):
    """Multiply-controlled X, with controls on every patch"""

    def circuit():
        _prepare()
        qml.MultiControlledX(wires=[0, 1, 3, 4, 5, 2], control_values=[1, 0, 1, 1, 0])
        return qml.state()

    _compare(circuit, mode)


@pytest.mark.parametrize("mode", MODES)
def test_analytic_measurements(mode):
    """Non-commuting and overlapping observables, in one circuit"""
    a = np.array([[1.0, 0.5 - 0.2j], [0.5 + 0.2j, -0.3]])
    b = np.kron(a, a) + np.diag([0.1, 0.7, -0.4, 0.2])

    def circuit():
        _prepare()
        h = 0.5 * qml.X(0) @ qml.X(3) - 1.25 * qml.Y(1) @ qml.Z(2) + qml.Z(0) + 0.75 * qml.Identity(4)
        return (
            qml.expval(qml.X(0)),
            qml.expval(qml.Y(0)),
            qml.expval(qml.Z(0) @ qml.Y(3) @ qml.X(5)),
            qml.expval(h),
            qml.var(h),
            qml.var(qml.X(1) @ qml.Z(4)),
            qml.expval(qml.Hadamard(2)),
            qml.expval(qml.Hermitian(a, wires=1)),
            qml.expval(qml.Hermitian(b, wires=[4, 1])),
            qml.var(qml.Hermitian(a, wires=3)),
            qml.probs(wires=[4, 0, 2]),
            qml.probs(wires=range(N)),
        )

    _compare(circuit, mode)


def test_single_execution():
    """Analytic non-commuting terms need only one execution."""
    dev = qml.device("qrack.bridge", wires=N, is_gpu=False)

    @qml.qnode(dev)
    def circuit():
        _prepare()
        return qml.expval(qml.sum(*(p(i) for i in range(N) for p in (qml.X, qml.Y, qml.Z))))

    with qml.Tracker(dev) as tracker:
        circuit()
    assert tracker.totals["executions"] == 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("wrap", [False, True])
def test_marginals_without_dense_state(mode, wrap):
    """Probabilities on a register too wide for the dense path match those of its entangled half."""
    n = 18

    def circuit(m):
        _prepare(6)
        for i in range(6, m):
            qml.RX(0.1 * i, wires=i)
        qml.CNOT(wires=[5, 7])
        return qml.probs(wires=[7, 2, 5])

    r = _run(lambda: circuit(n), mode, n=n, wrap=wrap)
    np.testing.assert_allclose(r, _exact(lambda: circuit(8), n=8), atol=ATOL)


@pytest.mark.parametrize("mode", MODES)
def test_samples_and_counts(mode):
    """Bit order and statistics of samples and counts"""
    shots = 20000

    def probs():
        _prepare()
        return qml.probs(wires=[4, 0, 3])

    def circuit():
        _prepare()
        return qml.sample(wires=[4, 0, 3]), qml.counts(wires=[4, 0, 3], all_outcomes=True)

    p = _exact(probs)
    samples, counts = _run(circuit, mode, shots=shots, seed=7)
    samples = np.asarray(samples).astype(int)
    assert samples.shape == (shots, 3)
    f = np.bincount(samples @ [4, 2, 1], minlength=8) / shots
    np.testing.assert_allclose(f, p, atol=0.02)
    if isinstance(counts, dict):
        g = np.array([counts[format(k, "03b")] for k in range(8)]) / shots
    else:
        g = np.asarray(counts[1]) / shots
    np.testing.assert_allclose(g, p, atol=0.02)


@pytest.mark.parametrize("mode", MODES)
def test_wide_samples(mode):
    """GHZ state on more than 64 wires"""
    n = 70

    def circuit():
        qml.Hadamard(0)
        for i in range(n - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.X(n - 1)
        return qml.sample(wires=range(n))

    s = np.asarray(_run(circuit, mode, n=n, patches=7, shots=200, seed=3)).astype(int)
    assert s.shape == (200, n)
    assert np.all(s[:, : n - 1] == s[:, :1])
    assert np.all(s[:, n - 1] == 1 - s[:, 0])
    assert 50 < s[:, 0].sum() < 150


@pytest.mark.parametrize("mode", MODES)
def test_wide_expval(mode):
    """Expectation values never need the dense state."""
    n = 40

    def circuit():
        qml.Hadamard(0)
        for i in range(n - 1):
            qml.CNOT(wires=[i, i + 1])
        return qml.expval(qml.prod(*(qml.X(i) for i in range(n)))), qml.expval(qml.Z(0) @ qml.Z(n - 1) + qml.Z(3))

    np.testing.assert_allclose(_run(circuit, mode, n=n, patches=4), [1.0, 1.0], atol=ATOL)


def test_seed():
    """The seed makes samples reproducible, without repeating them in each execution."""

    def circuit():
        _prepare()
        return qml.sample(wires=range(N))

    runs = []
    for _ in range(2):
        dev = qml.device("qrack.bridge", wires=N, seed=11, is_gpu=False)
        qnode = qml.set_shots(qml.QNode(circuit, dev), 50)
        runs.append((qnode(), qnode()))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    np.testing.assert_array_equal(runs[0][1], runs[1][1])
    assert np.any(runs[0][0] != runs[0][1])


def test_mid_circuit_measurement():
    """One-shot teleportation across a cut, with classical feed-forward"""
    theta = 1.1

    def circuit():
        qml.RY(theta, wires=0)
        qml.Hadamard(1)
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[0, 1])
        qml.Hadamard(0)
        m0, m1 = qml.measure(0, reset=True), qml.measure(1)
        qml.cond(m1, qml.X)(2)
        qml.cond(m0, qml.Z)(2)
        return qml.expval(qml.Z(2)), qml.expval(qml.Z(0))

    dev = qml.device("qrack.bridge", wires=3, seed=5, is_gpu=False)
    r = qml.set_shots(qml.QNode(circuit, dev, mcm_method="one-shot"), 1500)()
    assert abs(r[0] - np.cos(theta)) < 0.1
    assert r[1] == 1


@needs_qjit
def test_mid_circuit_measurement_qjit():
    """Mid-circuit measurement collapses the state on both sides of a cut."""

    def circuit():
        qml.Hadamard(0)
        for i in range(N - 1):
            qml.CNOT(wires=[i, i + 1])
        m = qjit_measure(2)
        return m, qml.expval(qml.Z(0)), qml.expval(qml.Z(N - 1))

    seen = set()
    qnode = qjit(qml.QNode(circuit, qml.device("qrack.bridge", wires=N, patches=3, is_gpu=False)))
    for _ in range(20):
        m, a, b = qnode()
        z = 1 - 2 * int(m)
        np.testing.assert_allclose([a, b], [z, z], atol=ATOL)
        seen.add(int(m))
    assert seen == {0, 1}


def test_gradient():
    """Parameter-shift gradient of a Hamiltonian expectation value"""

    def circuit(x):
        _prepare()
        qml.IsingZZ(x[0], wires=[1, 2])
        qml.RX(x[1], wires=2)
        qml.CRY(x[2], wires=[2, 4])
        return qml.expval(qml.X(1) @ qml.Y(2) + 0.5 * qml.Z(4))

    x = qml.numpy.array([0.4, 0.8, -0.3], requires_grad=True)
    dev = qml.device("qrack.bridge", wires=N, is_gpu=False)
    g = qml.grad(qml.QNode(circuit, dev, diff_method="parameter-shift"))(x)
    e = qml.grad(qml.QNode(circuit, qml.device("default.qubit", wires=N)))(x)
    np.testing.assert_allclose(g, e, atol=1e-4)


@pytest.mark.parametrize("mode", MODES)
def test_basis_state(mode):
    """Computational basis state preparation"""

    def circuit():
        qml.BasisState(np.array([1, 0, 1, 1, 0, 1]), wires=range(N))
        qml.CNOT(wires=[3, 4])
        return qml.probs(wires=range(N))

    _compare(circuit, mode)


def test_truncation():
    """Truncation is bounded by max_bonds, and is reported."""

    def circuit(layers):
        for k in range(layers):
            for i in range(12):
                qml.Rot(0.3 + i + k, 0.9 * i - k, 0.5 * i, wires=i)
            for i in range(k % 2, 11, 2):
                qml.CNOT(wires=[i, i + 1])
        return qml.expval(qml.Z(5))

    for layers, is_exact in ((2, True), (12, False)):
        dev = qml.device("qrack.bridge", wires=12, max_bonds=1, is_gpu=False)
        qml.QNode(circuit, dev)(layers)
        assert max(dev.target_device.bridge.bond) <= 1
        assert (dev.target_device.fidelity_estimate > 0.9999) == is_exact


def test_wire_labels():
    """Arbitrary wire labels"""
    dev = qml.device("qrack.bridge", wires=["a", 7, "c"], patches=3, is_gpu=False)

    @qml.qnode(dev)
    def circuit():
        qml.X("a")
        qml.CNOT(wires=["a", "c"])
        return qml.expval(qml.Z("c") @ qml.Z(7)), qml.probs(wires=["c", 7])

    e, p = circuit()
    np.testing.assert_allclose(e, -1, atol=ATOL)
    np.testing.assert_allclose(p, [0, 0, 1, 0], atol=ATOL)


def test_bad_options():
    """Invalid options raise errors."""
    with pytest.raises(TypeError):
        QrackBridgeDevice(wires=4, bonds=3)
    with pytest.raises(ValueError):
        QrackBridgeDevice(wires=2, patches=3)
    with pytest.raises(ValueError):
        QrackBridgeDevice(wires=2, truncation="other")
