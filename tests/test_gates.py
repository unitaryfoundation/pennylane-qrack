# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Gates and measurements of "qrack.simulator" (with and without Catalyst), "qrack.ace", and "qrack.stabilizer",
compared to PennyLane's "default.qubit" """

import os

import numpy as np
import pytest

from pennylane_qrack._pennylane import PENNYLANE_VERSION
from pennylane_qrack.qrack_device import QrackDevice

if PENNYLANE_VERSION.startswith("2."):
    import pennylane2 as qml
else:
    import pennylane as qml

try:
    from catalyst import qjit

    HAS_QJIT = os.path.isfile(QrackDevice.get_c_interface()[1])
except ImportError:
    HAS_QJIT = False

needs_qjit = pytest.mark.skipif(not HAS_QJIT, reason="needs Catalyst and the compiled device library")
MODES = ["python", pytest.param("qjit", marks=needs_qjit)]

N = 5
SHOTS = 4000
GATES = [
    (qml.PauliX, [], [1]),
    (qml.PauliY, [], [2]),
    (qml.PauliZ, [], [0]),
    (qml.Hadamard, [], [1]),
    (qml.S, [], [2]),
    (qml.T, [], [0]),
    (qml.SX, [], [2]),
    (qml.PhaseShift, [0.37], [1]),
    (qml.RX, [0.7], [2]),
    (qml.RY, [-1.1], [0]),
    (qml.RZ, [0.9], [1]),
    (qml.Rot, [0.3, 1.2, -0.7], [0]),
    (qml.U3, [0.4, -0.9, 1.3], [2]),
    (qml.CNOT, [], [1, 2]),
    (qml.CY, [], [2, 1]),
    (qml.CZ, [], [0, 2]),
    (qml.ControlledPhaseShift, [0.8], [1, 0]),
    (qml.CRX, [0.6], [2, 1]),
    (qml.CRY, [0.5], [0, 2]),
    (qml.CRZ, [1.4], [1, 2]),
    (qml.CRot, [0.2, 0.9, 1.7], [1, 2]),
    (qml.SWAP, [], [1, 2]),
    (qml.ISWAP, [], [1, 0]),
    (qml.PSWAP, [0.45], [2, 0]),
    (qml.IsingXX, [0.77], [1, 2]),
    (qml.IsingYY, [-0.6], [0, 2]),
    (qml.IsingXY, [0.85], [1, 2]),
    (qml.Toffoli, [], [0, 2, 1]),
    (qml.CSWAP, [], [0, 1, 2]),
    (qml.MultiRZ, [0.55], [2]),
    (qml.MultiRZ, [0.55], [1, 0]),
    (qml.MultiRZ, [0.55], [2, 0, 1]),
]
# QrackStabilizer rounds anything else to Clifford gates.
CLIFFORDS = [g for g in GATES if g[0].__name__ in ("PauliX", "PauliY", "PauliZ", "Hadamard", "S", "SX")]
CLIFFORDS += [g for g in GATES if g[0].__name__ in ("CNOT", "CY", "CZ", "SWAP", "ISWAP")]
CLIFFORDS += [(qml.RZ, [np.pi / 2], [1]), (qml.RZ, [-np.pi], [0])]


def _ids(gate):
    return gate[0].__name__ + "-" + "".join(str(w) for w in gate[2])


def _prepare():
    for i in range(N):
        qml.Rot(0.3 + 0.2 * i, 0.9 - 0.1 * i, 0.5 * i, wires=i)
    for i in range(N):
        qml.CNOT(wires=[i, (i + 1) % N])
    for i in range(N):
        qml.RY(0.4 + 0.15 * i, wires=i)


def _prepare_clifford():
    qml.Hadamard(0)
    qml.S(0)
    qml.CNOT(wires=[0, 1])
    qml.Hadamard(2)
    qml.CZ(wires=[2, 1])
    qml.CNOT(wires=[2, 3])


def _paulis():
    return [qml.expval(p(i)) for i in range(3) for p in (qml.X, qml.Y, qml.Z)] + [
        qml.expval(qml.X(0) @ qml.Y(1)),
        qml.expval(qml.Y(1) @ qml.Z(2)),
        qml.expval(qml.X(0) @ qml.X(1) @ qml.X(2)),
    ]


def _device(name, **kwargs):
    if name != "qrack.stabilizer":
        kwargs["is_gpu"] = False
    if name == "qrack.ace":
        # Exact, without boundaries between patches
        kwargs.update(long_range_columns=N, long_range_rows=N)
    return qml.device(name, wires=N, **kwargs)


def _run(circuit, device, mode="python", shots=None):
    qnode = qml.QNode(circuit, device)
    if shots:
        qnode = qml.set_shots(qnode, shots)
    return (qjit(qnode) if mode == "qjit" else qnode)()


def _apply(gate, inverse=False, controls=(), values=()):
    cls, params, wires = gate
    op = cls(*params, wires=wires)
    if inverse:
        op = qml.adjoint(op)
    if controls:
        qml.ctrl(op, control=controls, control_values=values)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("gate", GATES, ids=_ids)
def test_simulator_gate(gate, inverse, k, mode):
    """Each gate and its adjoint, with 0 to 2 (additional) controls of mixed value, up to a global phase"""

    def circuit():
        _prepare()
        _apply(gate, inverse, [3, 4][:k], [False, True][:k])
        return qml.state()

    a = np.asarray(_run(circuit, _device("qrack.simulator"), mode))
    b = np.asarray(_run(circuit, qml.device("default.qubit", wires=N)))
    np.testing.assert_allclose(np.linalg.norm(a), 1, atol=1e-4)
    np.testing.assert_allclose(abs(np.vdot(a, b)), 1, atol=1e-4)


@pytest.mark.parametrize("mode", MODES)
def test_multi_controlled_x_values(mode):
    """MultiControlledX respects its control values."""

    def circuit():
        _prepare()
        qml.MultiControlledX(wires=[0, 1, 3, 2], control_values=[1, 0, 0])
        return qml.probs(wires=range(N))

    a = _run(circuit, _device("qrack.simulator"), mode)
    np.testing.assert_allclose(a, _run(circuit, qml.device("default.qubit", wires=N)), atol=1e-4)


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("gate", GATES, ids=_ids)
def test_ace_gate(gate, k):
    """Each gate, with 0 to 2 (additional) controls, in all Pauli bases"""

    def circuit():
        _prepare()
        _apply(gate, False, [3, 4][:k], [False, True][:k])
        return _paulis()

    a = _run(circuit, _device("qrack.ace"), shots=SHOTS)
    b = _run(circuit, qml.device("default.qubit", wires=N))
    np.testing.assert_allclose(a, b, atol=6 / np.sqrt(SHOTS))


@pytest.mark.parametrize("shots", [None, SHOTS])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("gate", CLIFFORDS, ids=_ids)
def test_stabilizer_gate(gate, inverse, shots):
    """Each Clifford gate and its adjoint, in all Pauli bases"""

    def circuit():
        _prepare_clifford()
        _apply(gate, inverse)
        return _paulis()

    a = _run(circuit, _device("qrack.stabilizer"), shots=shots)
    b = _run(circuit, qml.device("default.qubit", wires=N))
    np.testing.assert_allclose(a, b, atol=(6 / np.sqrt(shots)) if shots else 1e-6)


def test_stabilizer_probs():
    """Analytic probabilities"""

    def circuit():
        _prepare_clifford()
        return qml.probs(wires=[3, 0, 1])

    a = _run(circuit, _device("qrack.stabilizer"))
    np.testing.assert_allclose(a, _run(circuit, qml.device("default.qubit", wires=N)), atol=1e-6)


def test_stabilizer_non_clifford_needs_shots():
    """Random rounding to Clifford gates isn't an analytic result."""

    def circuit():
        qml.Hadamard(0)
        qml.T(0)
        qml.Hadamard(0)
        return qml.expval(qml.Z(0))

    dev = _device("qrack.stabilizer")
    with pytest.raises(Exception, match="finite number of shots"):
        _run(circuit, dev)
    # T is rounded to S or to the identity.
    assert abs(_run(circuit, dev, shots=SHOTS) - 0.5) < 0.1


@pytest.mark.parametrize("name", ["qrack.simulator", "qrack.ace", "qrack.stabilizer"])
def test_repeated_execution(name):
    """Executions don't affect later ones."""

    def circuit():
        qml.X(0)
        return qml.expval(qml.Z(0))

    dev = _device(name)
    assert [float(_run(circuit, dev, shots=20)) for _ in range(3)] == [-1, -1, -1]


@pytest.mark.parametrize("name", ["qrack.simulator", "qrack.ace", "qrack.stabilizer"])
def test_mid_circuit_measurement(name):
    """One-shot teleportation of |+i>, with classical feed-forward and reset"""

    def circuit():
        qml.Hadamard(0)
        qml.S(0)
        qml.Hadamard(1)
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[0, 1])
        qml.Hadamard(0)
        m0, m1 = qml.measure(0, reset=True), qml.measure(1)
        qml.cond(m1, qml.X)(2)
        qml.cond(m0, qml.Z)(2)
        return qml.expval(qml.Y(2)), qml.expval(qml.Z(0))

    np.testing.assert_allclose(_run(circuit, _device(name), shots=100), [1, 1])


@pytest.mark.parametrize("name", ["qrack.simulator", "qrack.ace"])
def test_noise(name):
    """Depolarizing noise degrades a Bell state, but keeps its correlation."""

    def circuit():
        qml.Hadamard(0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.X(0) @ qml.X(1))

    dev = qml.device(name, wires=2, shots=500, noise=0.05, is_gpu=False)
    assert 0.4 < float(qml.QNode(circuit, dev)()) < 1


@needs_qjit
@pytest.mark.parametrize("shots", [1, 50])
def test_qjit_wire_order(shots):
    """The first wire comes first in samples, and is the most significant bit in counts."""

    def sample(**kwargs):
        qml.X(0)
        return qml.sample(**kwargs)

    def counts(**kwargs):
        qml.X(0)
        return qml.counts(all_outcomes=True, **kwargs)

    dev = _device("qrack.simulator")
    for wires, bits in (({}, [1, 0, 0, 0, 0]), ({"wires": [2, 0, 1]}, [0, 1, 0])):
        s = np.asarray(_run(lambda: sample(**wires), dev, "qjit", shots))
        np.testing.assert_array_equal(s, [bits] * shots)
        c = np.asarray(_run(lambda: counts(**wires), dev, "qjit", shots)[1])
        assert c[int("".join(str(b) for b in bits), 2)] == shots


@needs_qjit
def test_qjit_samples_are_unsorted():
    """Samples come in random order, not sorted by outcome."""

    def circuit():
        qml.Hadamard(0)
        return qml.sample(wires=0)

    s = np.asarray(_run(circuit, _device("qrack.simulator"), "qjit", 1000)).ravel()
    assert 350 < np.sum(s[1:] != s[:-1]) < 650
