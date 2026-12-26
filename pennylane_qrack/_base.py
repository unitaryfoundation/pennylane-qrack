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
What the PennyLane-Qrack devices have in common, whatever PyQrack simulator they use.
"""

import cmath

import numpy as np

from ._pennylane import QubitDevice, Conditional, split_non_commuting


class QrackQubitDevice(QubitDevice):
    """Base class of the PennyLane-Qrack devices, which hold a PyQrack simulator in ``_state``"""

    # Most control wires on a natively supported gate (None: any number). PennyLane decomposes the others.
    _max_controls = None

    # --- preprocessing -------------------------------------------------------------

    def supports_operation(self, operation):
        if isinstance(operation, str) and operation.startswith("Conditional("):
            operation = operation[len("Conditional(") : -1]
        return super().supports_operation(operation)

    def _limit_controls(self, circuit):
        """Decompose gates with more than ``_max_controls`` control wires"""

        def expand(op):
            n_controls = len(getattr(op, "control_wires", None) or ())
            if (n_controls <= self._max_controls) or not op.has_decomposition:
                return [op]
            return [o for d in op.decomposition() for o in expand(d)]

        operations = [o for op in circuit.operations for o in expand(op)]
        return circuit.copy(operations=operations)

    def expand_fn(self, circuit, max_expansion=10):
        if self._max_controls is None:
            return super().expand_fn(circuit, max_expansion=max_expansion)
        circuit = super().expand_fn(self._limit_controls(circuit), max_expansion=max_expansion)
        # Decomposition of unsupported gates might have introduced more.
        return super().expand_fn(self._limit_controls(circuit), max_expansion=max_expansion)

    def batch_transform(self, circuit):
        # `apply` rotates the state into the eigenbasis of the observables. A measurement in the
        # computational basis on a wire that an observable also uses, e.g. `probs(wires=0)` next
        # to `expval(PauliX(0))`, would see the rotated state, so it gets a separate circuit.
        has_obs = any(m.obs is not None for m in circuit.measurements)
        if not (has_obs and circuit.samples_computational_basis):
            return super().batch_transform(circuit)
        circuits, split_fn = split_non_commuting(circuit)
        if len(circuits) == 1:
            return super().batch_transform(circuit)

        batches = []
        for split_circuit in circuits:
            batches.append(super().batch_transform(split_circuit))

        def processing_fn(results):
            split_results = []
            for batch, batch_fn in batches:
                split_results.append(batch_fn(results[: len(batch)]))
                results = results[len(batch) :]
            return split_fn(split_results)

        return [t for batch, _ in batches for t in batch], processing_fn

    # --- gates -------------------------------------------------------------------

    def _apply_operation(self, op):
        """Apply one operation that isn't a measurement"""
        raise NotImplementedError

    def _apply_operations(self, operations, mid_measurements=None, postselect_mode=None):
        """Apply operations, including mid-circuit measurements and gates conditioned on them"""
        for op in operations:
            if isinstance(op, Conditional):
                if not op.meas_val.concretize(mid_measurements):
                    continue
                op = op.base
            if op.name in ("MidMeasure", "MidMeasureMP"):
                self._apply_mid_measure(op, mid_measurements, postselect_mode)
                continue
            # Flip the controls that activate on |0>, so that every gate is controlled by |1>.
            zeros = self._zero_controls(op)
            for q in zeros:
                self._state.x(q)
            self._apply_operation(op)
            for q in zeros:
                self._state.x(q)

    def _zero_controls(self, op):
        while hasattr(op, "base") and op.name.startswith("Adjoint("):
            op = op.base
        values = getattr(op, "control_values", None)
        if values is None:
            return []
        # Older versions of PennyLane give the values of MultiControlledX as a string.
        zeros = [w for w, v in zip(op.control_wires, values) if not int(v)]
        return list(self.map_wires(type(op.wires)(zeros)).labels)

    def _apply_mid_measure(self, op, mid_measurements, postselect_mode):
        q = self.map_wires(op.wires).labels[0]
        if (op.postselect is not None) and (postselect_mode == "fill-shots"):
            result = int(self._state.force_m(q, bool(op.postselect)))
        else:
            result = int(self._state.m(q))
        if mid_measurements is not None:
            is_valid = (op.postselect is None) or (op.postselect == result)
            # PennyLane discards shots with an outcome of -1.
            mid_measurements[op] = result if is_valid else -1
        if op.reset and result:
            self._state.x(q)

    def _apply_odd_phase(self, controls, phi, q1, q2):
        """Phase factor of exp(i * phi) on the odd-parity subspace of two wires, i.e. diag(1, d, d, 1)"""
        self._state.mcx([q1], q2)
        if controls:
            self._state.mcmtrx(controls, [1, 0, 0, cmath.exp(1j * phi)], q2)
        else:
            self._state.u(q2, 0, phi / 2, phi / 2)
        self._state.mcx([q1], q2)

    def _apply_multi_rz(self, controls, theta, wires):
        """exp(-i * theta / 2 * Z (x) Z (x) ... (x) Z)"""
        pairs = list(zip(wires[:-1], wires[1:]))
        for q1, q2 in pairs:
            self._state.mcx([q1], q2)
        if controls:
            self._state.mcr(self._pauli_z, theta, controls, wires[-1])
        else:
            self._state.r(self._pauli_z, theta, wires[-1])
        for q1, q2 in reversed(pairs):
            self._state.mcx([q1], q2)

    # --- readout -------------------------------------------------------------------

    def _to_binary(self, samples):
        """Array of bits from integer samples, with the first wire as the most significant bit

        (``QubitDevice.states_to_binary()`` doesn't work for more than 64 wires. Fix by Elara, the custom OpenAI GPT.)
        """
        return np.array([list(format(b, f"0{self.num_wires}b")) for b in samples], dtype=np.int8)

    def _generate_sample(self):
        rev_sample = self._state.m_all()
        sample = 0
        for i in range(self.num_wires):
            if (rev_sample & (1 << i)) > 0:
                sample |= 1 << (self.num_wires - (i + 1))
        return sample
