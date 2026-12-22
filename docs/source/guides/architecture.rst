.. architecture

Architecture Overview
=====================

This guide describes the current `pyrtc` execution model at a level useful for developers and system integrators preparing a real deployment.

System Model
------------

`pyrtc` is built around a small set of AO component abstractions that exchange data through shared-memory streams.
The main intent is to keep algorithm logic, device-facing logic, and runtime orchestration separable.

The primary components are:

- `WavefrontSensor`: captures or produces wavefront-sensor images
- `SlopesProcess`: transforms wavefront-sensor images into intermediate signal products
- `Loop`: reconstructs control outputs from signal streams
- `WavefrontCorrector`: applies correction vectors to the control hardware or simulator
- `ScienceCamera`: captures science frames and derived metrics
- `Telemetry`: persists selected outputs to disk

Each component can run one or more configured functions in worker threads, driven by the `functions` list in its configuration.

Data Flow
---------

The usual control path is:

1. `WavefrontSensor` produces image streams.
2. `SlopesProcess` reads those images and computes a wavefront signal.
3. `Loop` reads the signal and computes a new correction vector.
4. `WavefrontCorrector` consumes the correction and forwards it to hardware or simulation.
5. `ScienceCamera` and `Telemetry` optionally observe the loop state and persist outputs.

This is not the only legal layout, but it is the default conceptual model to keep in mind while reading the codebase.

Soft-RTC vs Hard-RTC
--------------------

`pyrtc` currently supports two broad operating styles.

Soft-RTC
~~~~~~~~

In `soft-RTC`, components are instantiated directly in the same Python process.
This is the simplest path for:

- simulation workflows
- algorithm development
- rapid prototyping
- low-complexity lab setups

This mode keeps debugging simple and reduces process orchestration overhead.

Hard-RTC
~~~~~~~~

In `hard-RTC`, hardware-facing components can run in separate Python processes and communicate through launcher and listener utilities.
This is useful when you need:

- process isolation from device SDKs
- clearer boundaries between subsystems
- reduced coupling between control logic and hardware code
- operational patterns that avoid keeping everything in one interpreter

The two modes can be mixed with ``manager.component_modes`` (for example ``{wfc: hard-rtc}``). ``manager.build()`` then constructs only the soft-RTC components that come before the first hard-RTC one in the start order; ``manager.start()`` launches or constructs the rest in order, because they may need streams that a child process creates.

The tradeoff is additional orchestration complexity and a higher burden on deployment discipline.

In this mode ``manager.get_component(name)`` returns a ``HardwareLauncher`` that forwards requests to the child process:

.. code-block:: python

   loop = manager.get_component("loop")
   loop.set_property("gain", 0.3)
   loop.run("compute_im", timeout=120.0)

Any component class can run this way: the child process constructs the section's class from the config, so an adapter needs no code of its own for it. ``manager.component_files`` may name a script of yours to run instead; it needs a ``__main__`` block, usually one line, ``launch_component(MyWFS, "wfs")``. To run one component by hand, for example under a debugger, use ``pyrtc-component -s wfs -c config.yaml -p 5601``.

Each request is bounded by ``manager.rpc_timeout`` (0.25 s by default), so give calls that take longer their own ``timeout``. The child handles one request at a time: a call that timed out keeps running there, and further requests time out until it ends. Arguments and results travel as JSON; NumPy arrays become lists, and setting an array property restores its dtype.

Starting a component waits for its child process, up to ``manager.launch_timeout`` (120 s), and raises if the child exits first. Stopping it waits until the child has closed its component and exited; a child that does not answer is terminated, then killed. A port set under ``manager.ports`` must be free: the child does not move to another one.

A failed request returns ``-1``, logs a warning and sets ``last_error``. In scripts, ``loop.raise_errors = True`` makes it raise ``pyrtc.rpc.RpcError`` instead.

Component Lifecycle
-------------------

A component moves through three states:

- **Constructed**: ``__init__`` opens its streams. It starts no threads, so a constructor that raises (a missing stream, a bad calibration file) leaves nothing running. The built-in ``SlopesProcess``, ``Loop`` and ``WavefrontCorrector`` end ``__init__`` with ``warmup()``, which runs their per-frame numba kernels (and the GPU slopes path) once on scratch arrays, without writing any stream. Without it, the first frame after ``start()`` waited 0.15 s (warm numba cache) to 0.7 s (cold) while the kernels compiled, hundreds of frames at kHz rates. Construction takes that time instead.
- **Running / stopped**: the first ``start()`` starts one worker thread per entry in ``functions``; after that ``start()`` and ``stop()`` only flip ``running``. ``stop()`` returns when the workers have finished their current frame (within about 0.1 s for a worker waiting for input, and at most 1 s), and frames published later are not processed: after ``loop.stop(); loop.flatten()`` the corrector stays flat. ``stop()`` is a pause: the worker threads and stream handles stay alive, so ``start()`` resumes immediately.
- **Closed**: ``close()`` stops the component, clears ``alive`` so every worker leaves its loop, joins the workers (with a timeout), and closes every registered stream handle. It is idempotent and final: a closed component cannot be started again. A worker blocked in ``read_stream`` notices within ``pyrtc.component.STREAM_WAIT_SLICE`` (0.1 s); the streams themselves are not unlinked, so viewers keep the last frames.

``RTCManager`` follows the same split. ``manager.stop()`` pauses soft-RTC components (and, as before, shuts down hard-RTC child processes). ``manager.close()`` stops everything, closes every soft-RTC component and shared resource, and shuts down the hard-RTC children; afterwards ``build()`` or ``start()`` constructs fresh components from the config. The manager is a context manager:

.. code-block:: python

   with RTCManager.from_config_file("config.yaml") as manager:
       manager.start()
       ...

Long-lived processes (the manager GUI, notebooks, benchmarks, test suites) must close a manager they are done with. Worker threads keep a reference to their started component, so garbage collection alone never ends them, and on Windows an open handle keeps a shared-memory name alive, which blocks rebuilding that stream with a new shape.

Component Health
----------------

``manager.status()`` gives each component a state:

- ``running``: the last call of every worker function succeeded.
- ``degraded``: a worker function raises (it is retried), a hard-RTC child does not answer, or the component was stopped behind the manager's back.
- ``failed``: a child process has exited, or a worker function has failed, or a child has not answered, for ``manager.heartbeat_timeout`` seconds (5 by default).

``error`` names the failing function and its exception. The log gets the traceback once, then a line every 10 s.

``counters`` shows where a pipeline loses time or frames:

.. code-block:: python

   loop = manager.status()["components"]["loop"]["counters"]
   loop["inputs"]["signal"]   # {'frames': 51234, 'skipped': 12, 'last_frame_age': 0.0008}
   loop["workers"]            # calls, failures and last_call_age per worker function

``skipped`` counts frames that were replaced by a newer one before the component read them, so it is not zero in a component that is slower than its input. Counters start at zero when the component is constructed.

With ``manager.restart_policy: on-failure`` (or ``component_restart_policies`` per component) the manager restarts a failed component. It closes the component and constructs it again from the config, so changes made at run time are lost. Components that use it as their ``resource`` are rebuilt with it.

Shared Memory
-------------

Shared-memory streams are the main contract between components.
In practice, this means the shape, dtype, and semantic meaning of streams must be treated as part of the system design, not as incidental implementation details.

When extending the system:

- keep stream naming predictable
- keep dtypes explicit
- document expected shapes for custom components
- validate config and stream assumptions early

Configuration Model
-------------------

Configuration is typically expressed as nested dictionaries or YAML sections such as `wfs`, `slopes`, `loop`, and `wfc`.
Each component reads only the keys relevant to its role.

This design is simple and practical, but it means that release stability depends heavily on clear config documentation and conservative schema changes.

Extension Model
---------------

Most real deployments will subclass or adapt the core AO components for site-specific hardware.
The `pyrtc.hardware` package exists to show that pattern.

Treat those hardware files as reference integrations:

- they demonstrate expected extension points
- they are useful exemplars for new integrations
- they are not a guarantee of universal compatibility across SDK versions or operating systems

Operational Guidance
--------------------

For first deployments:

- start with simulation or `soft-RTC`
- validate stream shapes and config files before integrating real devices
- add hardware one component at a time
- keep GPU assumptions optional until validated on the target machine

Thread settings for numeric libraries:

- Importing `pyrtc` does not change `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS` and friends. In a soft-RTC, several component threads call
  BLAS concurrently; set these to `1` in the environment **before** starting
  Python if multithreaded BLAS oversubscribes your cores.
- Hard-RTC child processes default to `1` for each of them unless the variable
  is already set in the launching environment.
- Pin worker threads with each component's `affinity` (Linux), and use
  `realtime_priority` for `SCHED_FIFO` scheduling.

Observability
-------------

`pyrtc` now uses a shared logging configuration across the main scripts, launchers, and selected control-plane library paths.
The design goal is to make startup, orchestration, and operator-visible failures easy to diagnose without adding avoidable overhead to the real-time loop.

The practical consequence is:

- startup and launcher events should appear in console or file logs
- `hard-RTC` child processes inherit logging settings from the parent environment
- hot-path worker functions avoid per-iteration logging unless you add it deliberately for local debugging

For deployment debugging, prefer `PYRTC_LOG_DIR` over a single shared `PYRTC_LOG_FILE` so each process writes its own log.

Stability Guidance for 1.x
--------------------------

For the `1.x` release line, the most stable contract is the core component model and the public imports exposed at package level.
Hardware adapters, GPU-specific paths, and platform-specific deployment details should still be treated cautiously unless they are validated in the target environment.