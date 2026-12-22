Viewer And Manager GUI
======================

pyrtc has two Qt windows. The viewer shows streams and never writes to them, so
it can be opened and closed next to a running system. The manager GUI loads a
config, and builds, starts and tunes the system.

.. code-block:: bash

	pip install pyrtcao[viewer]   # pyrtc-view
	pip install pyrtcao[gui]      # pyrtc-manager-gui

Both need a Qt6 binding, which the extras install (PySide6; PyQt6 also works).

Viewer
------

Give the names of the streams to show:

.. code-block:: bash

	pyrtc-view wfs signal strehl psf_long
	pyrtc-view wfs signal_2d --geometry row
	pyrtc-view signal_2d -1 1

``--geometry`` is ``square``, ``row``, ``column`` or a grid such as ``2x3``. Two
numbers at the end fix the lower and upper limit of the values in every panel.
``pyrtc-view --help`` lists the other options.

A panel has one of three displays. The stream's shape decides the first one, and
*Settings > Display* in the panel changes it:

- **Image**: the default for 2-D streams.
- **Line Plot**: the values of a 1-D stream, such as ``signal`` or ``wfc``,
  against the element number.
- **History**: the last 30 seconds, with the present value above the plot. It is
  the default for streams with one element, such as ``strehl``. For larger
  streams it shows the RMS of each frame, so the history of ``signal`` shows
  whether the loop converges.

The viewer reads the newest frame at every refresh (``--fps``, 30 by default). A
history therefore has one point per refresh, not one per frame, and starts when
the panel opens. Use the telemetry ring buffer
(:doc:`telemetry_aotpy_export`) to record every frame.

The panel settings also have a log scale, a colorbar for images, the frame rate
and the value range. The arrows at the window's edges add panels.

Manager GUI
-----------

.. code-block:: bash

	pyrtc-manager-gui examples/synthetic_shwfs/config.yaml

The graph shows the components of the config and the streams between them. The
toolbar has the steps of a session: *Load* a config, *Validate* it, *Build* the
components, then *Start* and *Stop* them. *Reset* stops the system and starts it again, and
*Launch Viewer* opens the viewer.

Select a component in the graph to inspect it. Its *Properties* tab shows the
parameters, and *Apply* sends your edits to the component. Its *Functions* tab
runs functions such as the loop's ``compute_im`` or the corrector's
``flatten``. The node shows the component's state and its safety alerts.

*Edit > Soft RTC Mode* runs all components as threads of the GUI, and
*Edit > Hard RTC Mode* runs each one as its own process
(:doc:`architecture`). *Edit > Build Mode* unlocks the actions that add and
remove components and connections. *File > Save* writes the config.
