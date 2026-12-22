API Reference
=============

This section complements the narrative component pages with a compact reference
to the public package surface and the runtime/helper modules that users most
often inspect while extending pyrtc.

Public Package Surface
----------------------

.. automodule:: pyrtc
   :members:
   :undoc-members:

Module Index
------------

.. currentmodule:: pyrtc

.. autosummary::
   :toctree: generated
   :nosignatures:

   calibration
   streams
   rpc
   manager
   component_loading
   modal_basis
   corrector_splitter
   image_reconstructor
   modal_gains
   predictive
   latency
   isio_bridge
   telemetry
   utils

.. currentmodule:: pyrtc.hardware

.. autosummary::
   :toctree: generated
   :nosignatures:

   synthetic_systems
   hcipy_interface
   specula_interface
   genicam_camera
   micromanager_camera
   bmc_dm
   ximea_wfs
   spinnaker_science_cam
   alpao_dm
   pi_modulator

Notes
-----

The hardware adapters listed above import their vendor SDK only when they are
constructed, so they are documented here without it. ``oopao_interface`` needs
OOPAO at import; see its docstrings and the examples.
