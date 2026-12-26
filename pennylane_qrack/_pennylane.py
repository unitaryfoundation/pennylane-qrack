"""
Selects the PennyLane package that the devices are built on.

There are two PennyLane packages: ``pennylane``, up to version 0.45, and ``pennylane2``, from
version 2.0.0b1. A Python process can import only one of them.
"""

import sys
from importlib.metadata import version
from importlib.util import find_spec

# Use `pennylane2` if it is installed, unless `pennylane` is already imported.
# `pennylane` has no 2.x release, so a version that starts with "2." is `pennylane2`.
if "pennylane" not in sys.modules and find_spec("pennylane2") is not None:
    PENNYLANE_VERSION = version("pennylane2")  # e.g. "2.0.0b1"
else:
    PENNYLANE_VERSION = version("pennylane")  # e.g. "0.45.1"

if PENNYLANE_VERSION.startswith("2."):
    from pennylane2.exceptions import DeviceError, QuantumFunctionError
    from pennylane2.devices import QubitDevice
    from pennylane2.ops import (
        StatePrep,
        BasisState,
        QubitUnitary,
        Adjoint,
        Conditional,
    )
    from pennylane2.transforms import split_non_commuting
    from pennylane2.wires import Wires
else:
    # PennyLane v0.42 introduced the `exceptions` module and will raise
    # deprecation warnings if they are imported from the top-level module.

    # This ensures backwards compatibility with older versions of PennyLane.
    try:
        from pennylane.exceptions import DeviceError, QuantumFunctionError
    except (ModuleNotFoundError, ImportError) as import_error:
        from pennylane import DeviceError, QuantumFunctionError

    from pennylane.devices import QubitDevice
    from pennylane.ops import (
        StatePrep,
        BasisState,
        QubitUnitary,
        Adjoint,
        Conditional,
    )
    from pennylane.transforms import split_non_commuting
    from pennylane.wires import Wires
