.. getting started

Getting Started
===============

This guide is the shortest path from installation to a working `pyrtc` session.

Package Name
------------

Install the project from PyPI as `pyrtcao`:

.. code-block:: bash

	pip install pyrtcao

.. warning::

   An unrelated WebRTC library is published on PyPI as ``pyrtc`` and also
   installs a top-level ``pyrtc`` module. Install this project as
   ``pyrtcao`` (``pip install pyrtc`` gets the WebRTC library) and don't
   install both in the same environment.

Import it in Python as `pyrtc`:

.. code-block:: python

	import pyrtc

If you are working from a source checkout instead of PyPI:

.. code-block:: bash

	git clone https://github.com/jacotay7/pyRTC.git
	cd pyRTC
	pip install .

The base install is the soft-RTC core. Optional extras:

.. code-block:: bash

	pip install pyrtcao[plot]       # matplotlib: plotting helpers, pyrtc-shm-monitor
	pip install pyrtcao[fits]       # astropy: .fits files
	pip install pyrtcao[optimize]   # optuna + cmaes: pyrtc.Optimizer, hardware optimizers
	pip install pyrtcao[aotpy]
	pip install pyrtcao[docs]
	pip install pyrtcao[gpu]
	pip install pyrtcao[viewer]   # pyrtc-view
	pip install pyrtcao[gui]      # pyrtc-manager-gui
	pip install pyrtcao[hcipy]         # HCIPy simulator (examples/hcipy)
	pip install pyrtcao[specula]       # SPECULA simulator (examples/shwfs, examples/pywfs)
	pip install pyrtcao[genicam]       # GenICam (GigE/USB3 Vision) camera adapters
	pip install pyrtcao[micromanager]  # Micro-Manager camera adapters
	pip install pyrtcao[ximea]         # XIMEA camera adapter (ximea-py)
	pip install pyrtcao[spinnaker]     # Spinnaker camera adapter (rotpy; wheels for Python 3.10-3.11 only)
	pip install pyrtcao[pi]            # PI modulator (pipython)

A feature whose extra is missing raises an ``ImportError`` naming the extra.
The ``viewer`` and ``gui`` extras install Qt6 through `qtpy` with PySide6.
PyQt6 works too: install ``qtpy`` and ``PyQt6`` yourself instead of the
extra. If both bindings are installed, PySide6 is used unless ``QT_API=pyqt6``
is set. Qt5 (PyQt5, PySide2) is not supported.

Core Concepts
-------------

`pyrtc` is organized around adaptive optics components that exchange data through shared memory streams.
The core objects you will usually work with are:

- `WavefrontSensor`: produces images
- `SlopesProcess`: converts images into wavefront signal products
- `Loop`: reconstructs and applies control updates
- `WavefrontCorrector`: receives and outputs correction commands
- `ScienceCamera`: captures science images and derived metrics
- `Telemetry`: persists selected data products to disk

The package supports two common operating styles:

- `soft-RTC`: instantiate the objects directly in one Python process
- `hard-RTC`: run hardware-facing components in separate processes and interact through launchers/shared memory

For first use, start with `soft-RTC` or the simulation examples.

Minimal Import Check
--------------------

After installation, verify that the public package imports cleanly:

.. code-block:: bash

	python -c "import pyrtc; print(pyrtc.__all__)"

Validate a Config Before Launch
-------------------------------

Before starting a system, validate the full YAML file:

.. code-block:: bash

	pyrtc-validate-config examples/synthetic_shwfs/config.yaml

Keys that a component does not read (often a typo, such as ``method`` for the
loop's ``im_method``) are reported as warnings after the summary; the config is
still valid.

For automation or GUI-oriented tooling, JSON output is also available:

.. code-block:: bash

	pyrtc-validate-config examples/synthetic_shwfs/config.yaml --format json

Export Telemetry Sessions to AOTPy
----------------------------------

If you want to move a saved telemetry session into the broader AO ecosystem,
install the optional AOTPy dependency and export the session after capture:

.. code-block:: bash

	pip install pyrtcao[aotpy]
	pyrtc-export-aotpy data/session_20260309_120000_abcd1234 exported_session.fits

The exporter only maps the streams actually present in the session. The current
mapping is conservative: `wfs` becomes detector pixels, `signal` becomes WFS
measurements when the shape is interpretable, `wfc` becomes command history,
and `psf_short` or `psf_long` become scoring-camera outputs.

Minimal Component Example
-------------------------

The base component class runs configured functions in worker threads, which start on the first ``start()``. A minimal configuration looks like:

.. code-block:: python

	from pyrtc.component import Component

	component = Component(
		 {
			  "affinity": 0,
			  "functions": [],
		 }
	)

This is useful for understanding the execution model, but practical systems usually instantiate concrete AO components such as `WavefrontSensor`, `Loop`, and `WavefrontCorrector`.

Configuration Basics
--------------------

Configuration is supplied as nested dictionaries or YAML files. A typical AO setup contains sections such as:

.. code-block:: yaml

	loop:
	  gain: 0.1
	  num_dropped_modes: 0
	  functions:
		 - standard_integrator

	wfs:
	  name: OOPAOWFS
	  width: 28
	  height: 28
	  dark_count: 1000
	  functions:
		 - expose

	slopes:
	  type: PYWFS
	  signal_type: slopes
	  functions:
		 - compute_signal

	wfc:
	  name: OOPAOWFC
	  num_actuators: 100
	  num_modes: 80
	  functions:
		 - send_to_hardware

Required keys depend on the component. For example, wavefront-corrector configs require `name`, `num_actuators`, and `num_modes`.

Suggested First Run
-------------------

``pyrtc-demo`` works right after ``pip install pyrtcao``. It starts a simulated
Shack-Hartmann system, measures an interaction matrix, closes the loop and
prints the residual. Its streams start with ``demo_``, so it does not disturb a
running system. ``pyrtc-init my_system.yaml`` writes the config of that system
for you to edit:

.. code-block:: bash

	pyrtc-demo --duration 20
	pyrtc-init my_system.yaml
	pyrtc-manager-gui my_system.yaml      # needs the gui extra

To see how such a system is scripted, use the synthetic Shack-Hartmann example described in :doc:`../examples/synthetic_shwfs`.
That path needs no hardware and no external simulator, but it still exercises the standard `WavefrontSensor -> SlopesProcess -> Loop -> WavefrontCorrector` chain and publishes the same viewer-friendly streams you will use later with real devices.

After that, move to the OOPAO-based path in :doc:`../examples/pywfs` if you want a richer simulated optical model. OOPAO is not installed with pyrtc by default; install it with ``pip install pyrtcao[oopao]`` (see that page).
The script-driven entry point is:

.. code-block:: bash

	python examples/pywfs/pywfs_oopao_soft_rtc_example.py --duration 10

Use the companion notebook only once you want to step through the same workflow interactively.

Viewer and Utility Commands
---------------------------

If you installed the `viewer` extra, the package exposes command-line tools for inspecting shared-memory streams:

.. code-block:: bash

	pyrtc-view wfs
	pyrtc-shm-monitor strehl    # plot a one-value stream over time
	pyshmem list        # clean up with: pyshmem unlink NAME ...

See :doc:`gui_and_viewer` for the viewer's displays and the manager GUI.

The performance benchmark entry point is also available after installation:

.. code-block:: bash

	pyrtc-core-bench --quick --cpu-only --output core_compute_bench_report.json

Logging
-------

The main CLI tools and example entry points use the shared `pyrtc` logger.
By default they log at `INFO` level to the console with timestamps.

Useful one-off overrides:

.. code-block:: bash

	pyrtc-view wfs --log-level DEBUG
	pyrtc-shm-monitor strehl --log-dir logs
	pyrtc-measure-latency signal wfc --log-file latency.log

You can also set logging once in the shell for multi-process runs:

.. code-block:: bash

	export PYRTC_LOG_LEVEL=INFO
	export PYRTC_LOG_DIR=./logs
	export PYRTC_LOG_COLOR=1
	python examples/synthetic_shwfs/synthetic_shwfs_soft_rtc_example.py --duration 15

Supported environment variables are:

- `PYRTC_LOG_LEVEL`
- `PYRTC_LOG_DIR`
- `PYRTC_LOG_FILE`
- `PYRTC_LOG_COLOR`
- `PYRTC_LOG_CONSOLE`

When you use `hard-RTC`, child processes inherit the logging environment automatically.

Troubleshooting
---------------

- If GPU mode is configured but PyTorch is unavailable, `pyrtc` falls back to CPU mode for supported paths.
- If viewer commands fail, install the viewer extra: `pip install pyrtcao[viewer]` (or `pyrtcao[gui]` for `pyrtc-manager-gui`). Both need a Qt6 binding (PySide6 or PyQt6); PyQt5 is no longer used.
- If a component fails at startup, check the YAML keys first; several components validate required config fields eagerly.
- If a multi-process run is hard to diagnose, set `PYRTC_LOG_DIR=./logs` before launching so each process writes a separate file.
- For first-time development, stay on Linux unless you have validated your target platform locally.

Next Steps
----------

- Read the component pages for the classes you plan to extend.
- Run the simulated example workflow.
- Decide early whether your deployment needs `soft-RTC` or `hard-RTC` mode.
