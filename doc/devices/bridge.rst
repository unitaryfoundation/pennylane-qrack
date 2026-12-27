The Bridge device
=================

You can instantiate the Qrack "bridge" device in PennyLane as follows:

.. code-block:: python

    import pennylane as qml

    dev = qml.device('qrack.bridge', wires=40, patches=4, max_bonds=6)

This device splits the wires into contiguous patches, each simulated by its own Qrack state vector. The patches are joined
in a chain by "bond" qubits, so the whole state is a matrix-product state whose sites are entire Qrack simulators. Gates
inside a patch run natively. Gates between patches use up bond qubits, and simulation is exact until a cut between
patches needs more than ``max_bonds`` of them. After that, each cut keeps at most ``2**max_bonds`` Schmidt components.

Neighboring wires should interact the most, so that few gates cross between patches.

.. code-block:: python

    H = qml.sum(*(qml.Z(i) @ qml.Z(i + 1) for i in range(39)), *(0.8 * qml.X(i) for i in range(40)))

    @qml.qjit # optional, for JIT compilation with Catalyst
    @qml.qnode(dev)
    def circuit(t):
        for i in range(39):
            qml.IsingZZ(t, wires=[i, i + 1])
        for i in range(40):
            qml.RX(t, wires=i)
        return qml.expval(H)

    circuit(0.1)

Without shots, expectation values and variances are read exactly from the stored state, for any number of non-commuting
terms, in a single execution. They don't need the dense state vector, so they aren't limited by the number of wires. The
same goes for ``qml.probs()`` on up to 10 wires. ``qml.state()``, and ``qml.probs()`` on more wires, do need the dense
state, and are limited to 30 wires. The state is defined up to a global phase.

After an execution without ``qjit``, the PyQrack device estimates the fidelity left after truncation, and gives access to
the ``pyqrack.QrackBridge`` instance:

.. code-block:: python

    dev.target_device.fidelity_estimate
    dev.target_device.bridge.bond

Device options
~~~~~~~~~~~~~~

.. rst-class:: docstable

    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | **Parameter**                     | **Default** | **Description**                                                                     |
    +===================================+=============+=====================================================================================+
    | `patches`                         | 2           | Number of patches                                                                   |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `max_bonds`                       | 6           | Bond qubits per cut (bond dimension ``2**max_bonds``)                               |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `truncation`                      | "greedy"    | "greedy" (keep the largest Schmidt values) or "born" (Born-rule group selection)    |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `wrap`                            | False       | Close the patch chain into a ring? (3 or more patches)                              |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `lazy_bonds`                      | 0           | Extra bond qubits a cut may buffer before a truncating sweep                        |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `max_patch_qubits`                | None        | Optional cap on any patch's total width, which also forces a sweep                  |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `seed`                            | None        | Sampler seed (With ``qjit``, ``qjit(seed=...)`` takes precedence.)                  |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `is_tensor_network`               | True        | Use the tensor network (circuit optimization) layer in each patch?                  |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `is_schmidt_decompose`            | True        | Use Schmidt decomposition in each patch?                                            |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `is_schmidt_decompose_multi`      | False       | Distribute Schmidt-decomposed subsystems to multiple GPUs or accelerators?          |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `is_stabilizer_hybrid`            | False       | Use "hybrid" stabilizer optimization in each patch?                                 |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `is_binary_decision_tree`         | False       | Use "quantum binary decision diagram" ("QBDD") methods in each patch?               |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `is_paged`                        | True        | Use multi-GPU (or multi-memory-segment) paging? (Only without the CPU/GPU hybrid)   |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `is_cpu_gpu_hybrid`               | True        | Switch between CPU and GPU by patch width?                                          |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+
    | `is_gpu`                          | True        | Use GPU acceleration?                                                               |
    +-----------------------------------+-------------+-------------------------------------------------------------------------------------+

Supported operations
~~~~~~~~~~~~~~~~~~~~

Single-qubit gates, ``SWAP``, ``ISWAP``, ``PSWAP``, the Ising gates, ``MultiRZ``, and their controlled versions run on the
device. (``IsingXY`` and ``SingleExcitation`` do too, without controls.) PennyLane decomposes everything else. ``PSWAP``,
``IsingXX``, ``IsingYY``, ``IsingZZ``, ``IsingXY``, and ``SingleExcitation`` each cost one bridged gate between
patches, which is less than their usual decompositions into ``CNOT``.

A gate with more than one control is native if all of its wires are in one patch. Otherwise, the device lowers it to
singly-controlled gates, exactly and without extra wires, at a cost that grows quickly with the number of controls.
