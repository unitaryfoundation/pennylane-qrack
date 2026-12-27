# Copyright 2020 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PennyLane (and Catalyst) device for PyQrack's ``QrackBridge``.

By (Anthropic) Claude and Dan Strano.
"""

import cmath
import math
import os
import pathlib
import sys
from sys import platform as _platform

import numpy as np

from pyqrack import QrackBridge, Pauli

from ._pennylane import (
    DeviceError,
    QuantumFunctionError,
    QubitDevice,
    BasisState,
    Adjoint,
    PENNYLANE_VERSION,
)
from ._version import __version__

if PENNYLANE_VERSION.startswith("2."):
    from pennylane2.measurements import ExpectationMP, VarianceMP, ProbabilityMP, StateMP
    from pennylane2.ops import Conditional, Controlled
    from pennylane2.pauli import pauli_decompose, pauli_sentence, PauliSentence
    from pennylane2.transforms import broadcast_expand
else:
    from pennylane.measurements import ExpectationMP, VarianceMP, ProbabilityMP, StateMP
    from pennylane.ops import Conditional, Controlled
    from pennylane.pauli import pauli_decompose, pauli_sentence, PauliSentence
    from pennylane.transforms import broadcast_expand

_PAULI = {"X": Pauli.PauliX, "Y": Pauli.PauliY, "Z": Pauli.PauliZ}

_X = [0, 1, 1, 0]
_SQ = 1 / math.sqrt(2)
_H = [_SQ, _SQ, _SQ, -_SQ]
# _V Z _V^dagger = Y, up to sign
_V = [_SQ, 1j * _SQ, 1j * _SQ, _SQ]

_ONE_QUBIT_GATES = {
    "PauliX",
    "PauliY",
    "PauliZ",
    "Hadamard",
    "S",
    "T",
    "SX",
    "PhaseShift",
    "RX",
    "RY",
    "RZ",
    "Rot",
    "U2",
    "U3",
}
_CONTROLLED_GATES = {
    "CNOT",
    "Toffoli",
    "MultiControlledX",
    "CY",
    "CZ",
    "CH",
    "CCZ",
    "ControlledPhaseShift",
    "CPhase",
    "CRX",
    "CRY",
    "CRZ",
    "CRot",
    "CSWAP",
}
_PAIR_GATES = {"SWAP", "ISWAP", "PSWAP", "IsingXX", "IsingYY", "IsingZZ"}
# No controlled version: PennyLane decomposes these when they are controlled.
_PAIR_GATES_NO_CONTROL = {"IsingXY", "SingleExcitation"}

_CONTROLLABLE = (
    _ONE_QUBIT_GATES
    | _CONTROLLED_GATES
    | _PAIR_GATES
    | {"MultiRZ", "Identity", "GlobalPhase"}
)


def _dagger(m):
    return [complex(m[0]).conjugate(), complex(m[2]).conjugate(), complex(m[1]).conjugate(), complex(m[3]).conjugate()]


def _phase(phi):
    return [1, 0, 0, cmath.exp(1j * phi)]


def _sqrt(m):
    """Square root of a 2x2 unitary (the sign of sqrt(det) is chosen to avoid cancellation)."""
    tr = m[0] + m[3]
    s = cmath.sqrt(m[0] * m[3] - m[1] * m[2])
    if abs(tr + 2 * s) < abs(tr - 2 * s):
        s = -s
    d = 1 / cmath.sqrt(tr + 2 * s)
    return [(m[0] + s) * d, m[1] * d, m[2] * d, (m[3] + s) * d]


class QrackBridgeDevice(QubitDevice):
    """Qrack bridge device

    The register is split into contiguous state-vector patches, joined by "bond" qubits: a matrix-product
    state whose sites are entire Qrack simulators. Simulation is exact until a cut needs more than
    ``max_bonds`` bond qubits, and the truncation after that is reported by ``fidelity_estimate``.

    Args:
        wires (int, Iterable): number of wires, or their labels
        shots (int): number of shots (``None`` for exact expectation values)
        patches (int): number of patches (default: 2, or 1 for a single wire)
        max_bonds (int): bond qubits per cut (bond dimension ``2**max_bonds``)
        truncation (str): "greedy" (keep the largest Schmidt values) or "born" (Born-rule group selection)
        wrap (bool): close the patch chain into a ring (3 or more patches)
        lazy_bonds (int): extra bond qubits a cut may buffer before a truncating sweep
        max_patch_qubits (int): optional cap on any patch's total width, which also forces a sweep
        seed (int): sampler seed (``None`` for random)
        is_*: engine layers for every patch, as for ``QrackBridge``
    """

    name = "Qrack bridge device"
    short_name = "qrack.bridge"
    pennylane_requires = ">=0.39.0"
    version = __version__
    author = "Daniel Strano and (Anthropic) Claude"

    _capabilities = {
        "model": "qubit",
        "tensor_observables": True,
        "inverse_operations": True,
        "returns_state": True,
        "supports_mid_measure": True,
    }

    observables = {
        "PauliX",
        "PauliY",
        "PauliZ",
        "Identity",
        "Hadamard",
        "Hermitian",
        "Projector",
        "Prod",
        "SProd",
        "Sum",
        "LinearCombination",
        "Hamiltonian",
    }

    operations = (
        _CONTROLLABLE
        | {f"C({g})" for g in _CONTROLLABLE}
        | _PAIR_GATES_NO_CONTROL
        | {"BasisState", "MidMeasure", "MidMeasureMP"}
    )
    operations = operations | {
        f"Adjoint({g})"
        for g in operations
        if g not in ("BasisState", "MidMeasure", "MidMeasureMP")
    }

    config_filepath = pathlib.Path(
        os.path.dirname(sys.modules[__name__].__file__) + "/QrackBridgeDeviceConfig.toml"
    )

    # A marginal probability vector on up to this many wires is read from Pauli-Z products, without the dense state...
    _max_marginal_wires = 10
    # ...unless the whole register is no wider than this.
    _max_small_wires = 16

    _bridge_options = {
        "patches": None,
        "max_bonds": 6,
        "truncation": "greedy",
        "wrap": False,
        "lazy_bonds": 0,
        "max_patch_qubits": None,
        "is_tensor_network": True,
        "is_schmidt_decompose": True,
        "is_schmidt_decompose_multi": False,
        "is_stabilizer_hybrid": False,
        "is_binary_decision_tree": False,
        "is_paged": True,
        "is_cpu_gpu_hybrid": True,
        "is_gpu": True,
    }

    @staticmethod
    def get_c_interface():
        path = os.path.dirname(sys.modules[__name__].__file__)
        if _platform == "win32":
            path += "/qrack_device.dll"
        elif _platform == "darwin":
            path += "/libqrack_device.dylib"
        else:
            path += "/libqrack_device.so"

        return ("QrackBridgeDevice", path)

    def __init__(self, wires=1, shots=None, seed=None, **kwargs):
        unknown = set(kwargs) - set(self._bridge_options)
        if unknown:
            raise TypeError(f"Unknown {self.short_name} device options: {sorted(unknown)}")
        super().__init__(wires=wires, shots=shots)
        options = {**self._bridge_options, **kwargs}
        if options["patches"] is None:
            options["patches"] = min(2, self.num_wires)
        if options["truncation"] not in ("greedy", "born"):
            raise ValueError("truncation must be 'greedy' or 'born'")
        if not 1 <= options["patches"] <= self.num_wires:
            raise ValueError("patches must be at least 1, and no more than the number of wires")
        self._options = options
        # Passed to the C++ device by Catalyst
        self.device_kwargs = {**options, "seed": seed}
        # Each execution starts from a new bridge, with its own sampler seed, reproducible from "seed".
        self._seeds = np.random.default_rng(seed)
        self.reset()

    # --- state -------------------------------------------------------------------

    def reset(self):
        self._state = QrackBridge(
            self.num_wires, seed=int(self._seeds.integers(1 << 63)), **self._options
        )

    @property
    def bridge(self):
        """The ``pyqrack.QrackBridge`` that holds the state after the last execution"""
        return self._state

    @property
    def fidelity_estimate(self):
        """Estimated fidelity left after all truncations in the last execution"""
        return self._state.fidelity_estimate

    @property
    def state(self):
        """Dense state vector, in PennyLane's wire order, up to a global phase (2**wires memory)"""
        n = self.num_wires
        ket = np.asarray(self._state.out_ket(), dtype=complex).reshape([2] * n)
        ket = ket.transpose(range(n - 1, -1, -1)).reshape(-1)
        return ket / np.linalg.norm(ket)

    # --- preprocessing -------------------------------------------------------------

    def _is_native(self, circuit):
        """Can every measurement be read from the stored state, without rotating it?"""
        if self.shots is not None:
            return False
        for m in circuit.measurements:
            if m.mv is not None:
                return False
            if isinstance(m, (ExpectationMP, VarianceMP)):
                if m.obs is None:
                    return False
            elif not (isinstance(m, (ProbabilityMP, StateMP)) and m.obs is None):
                return False
        return True

    def supports_operation(self, operation):
        if isinstance(operation, str) and operation.startswith("Conditional(") and operation.endswith(")"):
            operation = operation[len("Conditional(") : -1]
        return super().supports_operation(operation)

    def batch_transform(self, circuit):
        # Pauli products are read from the stored state without collapsing or rotating it, so in analytic mode
        # one execution is enough for any number of non-commuting terms and observables.
        if not self._is_native(circuit):
            return super().batch_transform(circuit)
        if circuit.batch_size is None:
            return [circuit], lambda results: results[0]
        return broadcast_expand(circuit)

    def _get_diagonalizing_gates(self, circuit):
        return [] if self._is_native(circuit) else super()._get_diagonalizing_gates(circuit)

    # --- gates -------------------------------------------------------------------

    def apply(self, operations, rotations=None, mid_measurements=None, postselect_mode=None, **kwargs):
        """Apply the circuit operations to the state.

        Args:
            operations (List[pennylane.Operation]): operations to be applied
            rotations (List[pennylane.Operation]): operations that rotate the circuit into the eigenbasis of the
                observables, applied after ``operations``
            mid_measurements (dict): outcomes of mid-circuit measurements, filled in by this method
            postselect_mode (str): "fill-shots" to force post-selected outcomes, else they invalidate the shot
        """
        for op in list(operations) + list(rotations or []):
            if isinstance(op, Conditional):
                if not op.meas_val.concretize(mid_measurements):
                    continue
                op = op.base
            if op.name in ("MidMeasure", "MidMeasureMP"):
                self._apply_mid_measure(op, mid_measurements, postselect_mode)
            elif isinstance(op, BasisState):
                self._apply_basis_state(op)
            else:
                self._apply_gate(op)

    def _apply_mid_measure(self, op, mid_measurements, postselect_mode):
        q = self.map_wires(op.wires).labels[0]
        if (op.postselect is not None) and (postselect_mode == "fill-shots"):
            result = self._state.force_m(q, op.postselect)
        else:
            result = self._state.m(q)
        if mid_measurements is not None:
            is_valid = op.postselect is None or op.postselect == result
            # PennyLane discards shots with an outcome of -1.
            mid_measurements[op] = int(result) if is_valid else -1
        if op.reset and result:
            self._state.x(q)

    def _apply_basis_state(self, op):
        """Initialize a basis state"""
        wires = self.map_wires(op.wires).labels
        par = [int(b) for b in op.parameters[0]]
        if not set(par).issubset({0, 1}):
            raise ValueError("BasisState parameter must consist of 0 or 1 integers.")
        if len(par) != len(wires):
            raise ValueError("BasisState parameter and wires must be of equal length.")
        # PennyLane decomposes this unless it comes first, so the state is still |0...0>.
        for q, b in zip(wires, par):
            if b:
                self._state.x(q)

    def _apply_gate(self, op):
        inverse = False
        controls = []
        # Peel off adjoint and control modifiers, including those of gates like CNOT and CRX.
        while True:
            if isinstance(op, Adjoint):
                inverse = not inverse
            elif isinstance(op, Controlled):
                values = op.control_values
                controls += list(zip(self.map_wires(op.control_wires).labels, values))
            else:
                break
            op = op.base

        c = [q for q, _ in controls]
        zeros = [q for q, v in controls if not v]
        for q in zeros:
            self._state.x(q)
        self._apply_base(op, self.map_wires(op.wires).labels, inverse, c)
        for q in zeros:
            self._state.x(q)

    def _apply_base(self, op, w, inverse, c):
        name = op.name
        if name == "Identity":
            return
        if name in _ONE_QUBIT_GATES:
            m = [complex(x) for x in np.asarray(op.matrix()).reshape(-1)]
            self._mc(c, _dagger(m) if inverse else m, w[0])
            return

        par = [float(p) for p in op.parameters]
        if inverse:
            par = [-p for p in par]
        sign = -1 if inverse else 1

        if name == "GlobalPhase":
            self._global_phase(c, par[0])
        elif name == "MultiRZ":
            self._multi_rz(c, par[0], w)
        elif name == "SWAP":
            self._swap(c, *w)
        elif name == "ISWAP":
            if c:
                self._odd_phase(c, sign * math.pi / 2, *w)
                self._swap(c, *w)
            elif inverse:
                self._state.adjiswap(*w)
            else:
                self._state.iswap(*w)
        elif name == "PSWAP":
            if c:
                self._odd_phase(c, par[0], *w)
                self._swap(c, *w)
            else:
                # One bridged gate: fsim(-pi/2, 2x) is ISWAP with exp(-2ix) on |11>, and P(x) on both wires supplies
                # exp(ix) on |01> and |10>, and exp(2ix) on |11>.
                x = par[0] - math.pi / 2
                for q in w:
                    self._state.mtrx(_phase(x), q)
                self._state.fsim(-math.pi / 2, 2 * x, *w)
        elif name == "IsingZZ":
            self._zz(c, par[0], *w)
        elif name in ("IsingXX", "IsingYY"):
            v = _H if name == "IsingXX" else _V
            for q in w:
                self._state.mtrx(_dagger(v), q)
            self._zz(c, par[0], *w)
            for q in w:
                self._state.mtrx(v, q)
        elif name in _PAIR_GATES_NO_CONTROL and not c:
            # IsingXY(phi) = fsim(-phi / 2, 0); SingleExcitation is the same rotation, conjugated by S on one wire.
            if name == "SingleExcitation":
                self._state.s(w[0])
            self._state.fsim(-par[0] / 2, 0, *w)
            if name == "SingleExcitation":
                self._state.adjs(w[0])
        else:
            raise DeviceError(
                f"Operation {'controlled ' if c else ''}{name} is not supported on a {self.short_name} device."
            )

    def _mc(self, c, m, t):
        """Controlled 2x2 gate, with all controls |1>. QrackBridge takes one control across patches, or any number
        inside a patch. Everything else is lowered to those, exactly (Barenco et al., Lemma 7.5), without ancillae.
        """
        if not c:
            self._state.mtrx(m, t)
            return
        p = self._state.patch_of(t)
        if len(c) == 1 or all(self._state.patch_of(q) == p for q in c):
            self._state.mcmtrx(c, m, t)
            return
        # Pivot on a control in the target's patch, if there is one: its two controlled roots are then local.
        pivot = next((q for q in c if self._state.patch_of(q) == p), c[-1])
        c = [q for q in c if q != pivot]
        v = _sqrt(m)
        self._mc([pivot], v, t)
        self._mc(c, _X, pivot)
        self._mc([pivot], _dagger(v), t)
        self._mc(c, _X, pivot)
        self._mc(c, v, t)

    def _global_phase(self, c, phi):
        f = cmath.exp(-1j * phi)
        if c:
            self._mc(c[:-1], [1, 0, 0, f], c[-1])
        else:
            self._state.mtrx([f, 0, 0, f], 0)

    def _odd_phase(self, c, phi, a, b):
        """[1, d, d, 1] with d = exp(i phi), controlled by c"""
        self._mc(c, _phase(phi), a)
        self._mc(c, _phase(phi), b)
        self._mc(c + [a], _phase(-2 * phi), b)

    def _zz(self, c, theta, a, b):
        self._odd_phase(c, theta, a, b)
        self._global_phase(c, theta / 2)

    def _swap(self, c, a, b):
        if not c:
            self._state.swap(a, b)
            return
        self._mc([b], _X, a)
        self._mc(c + [a], _X, b)
        self._mc([b], _X, a)

    def _multi_rz(self, c, theta, w):
        if len(w) == 2:
            self._zz(c, theta, *w)
            return
        # Parity ladder in register order, so that each cut is crossed only once in each direction
        w = sorted(w)
        for a, b in zip(w[:-1], w[1:]):
            self._mc([a], _X, b)
        self._mc(c, [cmath.exp(-0.5j * theta), 0, 0, cmath.exp(0.5j * theta)], w[-1])
        for a, b in reversed(list(zip(w[:-1], w[1:]))):
            self._mc([a], _X, b)

    # --- readout -------------------------------------------------------------------

    def _sentence(self, observable):
        """Pauli decomposition of an observable"""
        if observable.pauli_rep is not None:
            return observable.pauli_rep
        name = observable.name
        if name == "SProd":
            return self._sentence(observable.base) * complex(observable.scalar)
        if name in ("Sum", "LinearCombination", "Hamiltonian"):
            out = PauliSentence()
            for o in observable.operands:
                out = out + self._sentence(o)
            return out
        if name == "Prod":
            out = None
            for o in observable.operands:
                out = self._sentence(o) if out is None else out @ self._sentence(o)
            return out
        return pauli_sentence(
            pauli_decompose(observable.matrix(), wire_order=observable.wires, pauli=True)
        )

    def _word_expval(self, word):
        if not word:
            return 1.0
        q = self.map_wires(type(self.wires)(list(word.keys()))).labels
        return float(self._state.pauli_expectation(list(q), [_PAULI[p] for p in word.values()]))

    def _sentence_expval(self, sentence):
        # Expectation values of Hermitian operators are real, and so are those of Pauli words.
        return sum(
            float(np.real(c)) * self._word_expval(word)
            for word, c in sentence.items()
            if abs(np.real(c)) > 1e-14
        )

    def expval(self, observable, shot_range=None, bin_size=None):
        if self.shots is not None:
            return super().expval(observable, shot_range=shot_range, bin_size=bin_size)
        return np.float64(self._sentence_expval(self._sentence(observable)))

    def var(self, observable, shot_range=None, bin_size=None):
        if self.shots is not None:
            return super().var(observable, shot_range=shot_range, bin_size=bin_size)
        sentence = self._sentence(observable)
        mean = self._sentence_expval(sentence)
        return np.float64(max(0.0, self._sentence_expval(sentence @ sentence) - mean**2))

    def analytic_probability(self, wires=None):
        """Return the (marginal) analytic probability of each computational basis state."""
        n = self.num_wires
        q = list(range(n)) if wires is None else list(self.map_wires(type(self.wires)(wires)).labels)
        k = len(q)
        if n > self._max_small_wires and k <= self._max_marginal_wires:
            # Walsh-Hadamard transform of the 2^k expectation values of Pauli-Z products
            prob = np.empty([2] * k)
            for index in np.ndindex(*prob.shape):
                z = [a for a, bit in zip(q, index) if bit]
                prob[index] = self._state.pauli_expectation(z, [Pauli.PauliZ] * len(z)) if z else 1.0
            for axis in range(k):
                a, b = np.take(prob, 0, axis), np.take(prob, 1, axis)
                prob = np.stack([a + b, a - b], axis=axis)
        else:
            if n > 30:
                raise DeviceError(
                    f"Analytic probabilities of more than {self._max_marginal_wires} wires need the dense state, "
                    "which is limited to 30 wires. (Specify a finite number of shots, instead.)"
                )
            prob = np.abs(self.state.reshape([2] * n)) ** 2
            rest = tuple(i for i in range(n) if i not in q)
            prob = prob.sum(axis=rest)
            kept = sorted(q)
            prob = prob.transpose([kept.index(i) for i in q])
        prob = np.clip(prob.reshape(-1), 0, None)
        return prob / prob.sum()

    def generate_samples(self):
        if self.shots is None:
            raise QuantumFunctionError(
                "The number of shots has to be explicitly set on the device "
                "when using sample-based measurements."
            )
        n = self.num_wires
        size = (n + 7) >> 3
        samples = self._state.measure_shots(list(range(n)), self.shots)
        raw = b"".join(int(s).to_bytes(size, "little") for s in samples)
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(len(samples), size)
        self._samples = np.unpackbits(packed, axis=1, count=n, bitorder="little").astype(np.int64)

        return self._samples
