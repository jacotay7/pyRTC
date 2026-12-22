.. wfs:

.. currentmodule:: pyrtc.optimizer


Optimizer
=========

The `Optimizer` component provides a general framework for closed-loop or supervisory optimization tasks in `pyrtc`.
It is intended for workflows where a control parameter or system configuration needs to be tuned over repeated trials.

Internally, the base class uses Optuna with a CMA-ES sampler and is designed to be subclassed for concrete optimization tasks such as NCPA tuning or loop hyperparameter search.

Soft-RTC Example
----------------

The following example shows the general `soft-RTC` pattern for an optimizer object.
In practice, users usually subclass `Optimizer` and implement task-specific objective and application methods.

.. code-block:: python

  from pyrtc.optimizer import Optimizer

  class MyOptimizer(Optimizer):
      def objective(self, trial):
          # Evaluate the current system state and return a scalar score.
          return 0.0

      def apply_trial(self, trial):
          # Push the candidate parameters into the system.
          return

      def apply_optimum(self):
          # Apply the best known parameters once optimization is done.
          return

  optimizer = MyOptimizer({"num_steps": 20, "functions": []})
  optimizer.optimize()

Hard-RTC Example
----------------

The components an optimizer tunes can run in their own processes. The optimizer
itself stays in your session, because it needs a handle on each of them:

.. code-block:: python

  from pyrtc import RTCManager
  from pyrtc.hardware import PIDOptimizer

  with RTCManager.from_config_file("path/to/config.yaml", mode="hard-rtc") as manager:
      manager.start()
      optimizer = PIDOptimizer({"num_steps": 50, "functions": []}, manager.get_component("loop"))
      optimizer.optimize()

The optimizers in ``pyrtc.hardware`` work the same way with ``soft-rtc`` components, or
with a ``Loop`` and ``SlopesProcess`` you built yourself. They control a component through
the ``run``, ``get_property`` and ``set_property`` calls of its process handle;
``component_control`` gives an in-process component the same three calls. Use it in your
own optimizers so that they work in both modes.

.. autofunction:: component_control

Implementation Notes
--------------------

The base class is intentionally generic. A real optimizer subclass usually defines:

- how a trial is applied to the running system
- how the objective value is measured
- how the best result is committed once optimization ends
- what the trials change (``save_state``) and how to put it back (``restore_state``),
  so a failed or interrupted run does not leave the system on an arbitrary trial

The examples under `pyrtc.hardware` are the right starting point for system-specific tuning logic.


Parameters
----------

.. autoclass:: Optimizer
  :members:
  :inherited-members:
  :no-index:
