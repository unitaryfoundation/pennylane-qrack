PennyLane-Qrack Plugin
#######################

:Release: |release|

.. include:: ../README.rst
  :start-after:	header-start-inclusion-marker-do-not-remove
  :end-before: header-end-inclusion-marker-do-not-remove

Once PennyLane-Qrack is installed, the provided Qrack devices can be accessed straight
away in PennyLane, without the need to import any additional packages.

Devices
~~~~~~~

Currently, PennyLane-Qrack provides these Qrack devices for PennyLane, among others:

.. title-card::
    :name: 'qrack.simulator'
    :description: Qrack's simulator backend.
    :link: devices/simulator.html

.. title-card::
    :name: 'qrack.bridge'
    :description: Qrack state-vector patches, joined as a matrix-product state.
    :link: devices/bridge.html

.. raw:: html

        <div style='clear:both'></div>
        </br>

.. include:: ../README.rst
  :start-after:	benchmarks-start-inclusion-marker-do-not-remove
  :end-before: benchmarks-end-inclusion-marker-do-not-remove

Tutorials
~~~~~~~~~


Check out these demos to see the PennyLane-Qrack plugin in action:

.. raw:: html

    <div class="row">

.. title-card::
    :name: QJIT compilation with Qrack and Catalyst
    :description: <img src="https://pennylane.ai/_static/demo_thumbnails/regular_demo_thumbnails/thumbnail_qrack_catalyst_integration.png" width="100%" />
    :link:  https://pennylane.ai/qml/demos/qrack/


.. raw:: html

    </div></div><div style='clear:both'> <br/>


You can use any of the qubit based `demos
from the PennyLane documentation <https://pennylane.ai/qml/demonstrations.html>`_, for example
the tutorial on `qubit rotation <https://pennylane.ai/qml/demos/tutorial_qubit_rotation.html>`_,
and simply replace ``'default.qubit'`` with the ``'qrack.simulator'`` device:

.. code-block:: python

    dev = qml.device('qrack.simulator', wires=XXX)


.. raw:: html

    <br/>

.. toctree::
   :maxdepth: 2
   :titlesonly:
   :hidden:

   installation
   support

.. toctree::
   :maxdepth: 2
   :caption: Usage
   :hidden:

   devices/simulator
   devices/bridge

.. toctree::
   :maxdepth: 1
   :caption: API
   :hidden:

   code
