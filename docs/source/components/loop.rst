.. loop:

.. currentmodule:: pyrtc.loop


Loop
====

The `Loop` component is the control stage of the AO pipeline.
It reads the processed wavefront signal, applies the configured control law, and writes the resulting correction vector to the wavefront-corrector stream.

In practical terms, `Loop` is where you:

- load or compute interaction and control matrices
- select an integration strategy
- tune gain or leak parameters
- apply dropped-mode and delay behavior
- manage correction updates sent to the wavefront corrector

Soft-RTC Example
----------------

The following example shows the general pattern for starting a loop in `soft-RTC` mode.
In this mode the control object lives in the same Python process as the rest of the AO chain.

.. code-block:: python

  import numpy as np
  from pyrtc.loop import Loop
  from pyrtc.utils import read_yaml_file

  conf = read_yaml_file("path/to/config.yaml")
  loop = Loop(conf["loop"])

  # A calibrated system usually loads or computes IM first, then derives CM.
  loop.im = np.eye(loop.signal_size, loop.num_modes, dtype=np.float32)
  loop.compute_cm()
  loop.set_gain(0.1)
  loop.start()

Hard-RTC Example
----------------

The hard-RTC path is appropriate when the loop needs to interact with hardware-facing processes through shared memory while keeping process boundaries explicit.

.. code-block:: python
  
  from pyrtc import HardwareLauncher

  config = 'path/to/config.yaml'
  port = 3004

  loop = HardwareLauncher('path/to/pyrtc/loop.py', config, port)
  loop.launch()

  # Once launched, controller methods and properties can be accessed remotely.
  loop.run("compute_cm")
  loop.set_property("gain", 0.1)
  print(loop.get_property("gain"))

Control Notes
-------------

The loop class supports several control-related concepts that matter operationally:

- `gain` and `leaky_gain` for integrator behavior
- `num_dropped_modes` for excluding poorly behaved modes
- interaction-matrix and control-matrix workflows
- GPU matrix products for custom integrators when PyTorch is available (the
  built-in integrators run on the CPU and ignore ``gpu_device``)
- delay and limit settings for controller tuning

In production use, the loop is usually one of the last components you tune after stream shapes, calibration files, and hardware-facing behavior are already stable.


Parameters
----------

.. autoclass:: Loop
  :members:
  :inherited-members:
  :undoc-members:
  :show-inheritance:
  :no-index:

Interaction-Matrix Calibration
------------------------------

``compute_im()`` calibrates with ``im_method``:

- ``push-pull`` (default): each mode is poked to ``+poke_amp`` and
  ``-poke_amp`` in turn.
- ``cacofoni``: every mode is modulated at once at its own frequency, for
  calibration on sky (see `CACOFONI`_ below).
- ``hadamard``: all modes are poked at once with ``+/-poke_amp`` Hadamard
  patterns and the IM is demultiplexed. For the same number of frames, white
  sensor noise in the IM drops by about ``sqrt(num_modes)``.
- ``docrime``: random-perturbation calibration. Each signal frame is correlated
  with the command sent ``delay`` frames earlier. By default (``delay: 0``) that
  lag is the round trip ``check_round_trip()`` measured. If you set it, it must
  match the pipeline: at a wrong lag the IM is noise.

After each poke, ``im_settle_frames`` frames (default 1) are discarded before
``num_iters_im`` frames are averaged, so frames exposed while the corrector was
still moving are not used. ``hardware_delay`` adds a fixed wait on top.

On a busy machine a command can now and then reach the signal later than that.
``push-pull`` and ``hadamard`` recognise such a poke, because the mean of its
push and pull signals is no longer the flat signal, and measure it again. The
log says which pokes were late; raise ``im_settle_frames`` if it happens often.

Before calibrating, ``compute_im()`` runs ``check_round_trip()`` (disable with
``im_round_trip_check: false``). It flattens the corrector, waits for stable
signal frames, pokes every mode, waits for the signal to move and settle, then
flattens and waits for it to return. Right after start-up a command can take
a while to reach the signal (a simulator or camera still starting, a pipeline
deeper than one frame); calibrating in that window produced zero or smeared IM
columns. If the
round trip never completes within ``im_timeout`` seconds (default 30), a
``TimeoutError`` explains why, e.g. a ``poke_amp`` too small to measure. Call
``check_round_trip()`` yourself before other steps that need the live
pipeline, such as taking reference slopes.

Closed-Loop DOCRIME
~~~~~~~~~~~~~~~~~~~

The IM can also be measured while the loop runs, from small random
perturbations (up to ``poke_amp`` per mode) added to its corrections:

.. code-block:: python

  loop.start_closed_loop_docrime()   # the loop must be running
  ...                                # let it run for a few thousand frames
  loop.stop_closed_loop_docrime()
  im = loop.solve_docrime()

The perturbed corrections stay within ``absolute_limits``. ``solve_docrime``
does not change the IM the loop uses. With an ``im_file`` configured it saves
the result as ``<im_file>_CL_docrime``, which ``load_im`` reads.

Safety Watchdog
---------------

While the loop is closed, each integrator waits at most ``watchdog_timeout``
seconds (default 1.0) for a new ``signal`` frame. After that it declares the
input stale, skips the iteration, logs a warning saying whether the signal's
producer is still alive (stalled) or has exited, and applies
``watchdog_action``:

- ``hold`` (default): keep the last correction on the corrector and keep
  waiting. The loop resumes by itself with the next frame.
- ``open``: stop the loop. Start it again once the input is back.
- ``flatten``: stop the loop and flatten the corrector.

.. code-block:: yaml

  loop:
    watchdog_timeout: 0.5   # seconds; null or 0 disables the watchdog
    watchdog_action: open

A ``signal`` frame holding a NaN or infinity is skipped: the correction is
held until the next finite frame. Without this, one such frame would leave
every later correction NaN, because the integrators start from the last one.
Skipped frames are counted as ``nonfinite_frames`` in ``safety_status()`` and
raise an alert while they last.

``loop.safety_status()`` reports ``input_stale``, ``producer_alive``, the
number of stale episodes, and human-readable ``alerts``. The manager includes
it as ``safety`` in each component's status (soft and hard RTC), and the
manager GUI shows alerts on the component's graph node.

CACOFONI
--------

Adaptive secondary mirrors often have no focus for a calibration source, so
their interaction matrix must be measured through the turbulence. CACOFONI
(`Zhang et al., AJ 172, 304 <https://doi.org/10.3847/1538-3881/aeb01c>`_)
drives every mode with a sinusoid at its own frequency and demodulates the
signal at each one. Turbulence only counts in the narrow band around each
frequency, and the mirror may be slow compared to a frame.

.. code-block:: yaml

  loop:
    im_method: cacofoni
    poke_amp: 0.05            # modulation amplitude of each mode
    num_iters_im: 27000       # frames to record: 27 s at 1 kHz
    im_min_frequency: 5.0     # Hz; keep it above most of the turbulence

The modes sit ``im_frequency_spacing`` (default 2) cycles per record apart,
starting at ``im_min_frequency``. If they do not fit below
``im_max_frequency`` (default 0.7 of Nyquist), calibration stops with an error
that says how many frames are needed. More frames give a tighter comb and less
noise; the paper finds little gain beyond 30 to 60 s.

A typical on-sky sequence starts with a small modulation in open loop, then
repeats at low gain in closed loop, where less turbulence is left and the
modulation can be larger:

.. code-block:: python

  loop.stop()
  loop.measure_transfer_function(mode=48)  # only for a slow corrector
  loop.compute_im()                        # open loop

  loop.im_closed_loop_gain = 0.05          # stay closed on the matrix just measured
  loop.poke_amp *= 2
  loop.compute_im()

  loop.start()

*Latency* is fitted to the data, so it needs no setting. The fit assumes a
total lag below about 160 degrees at the middle of the comb; beyond that every
sign of the matrix would flip, so lower the frequencies for a system that lags
more. *Amplitude* loss cannot be fitted. When the mirror no longer follows the
modulation fully, the matrix comes out too small unless
``im_transfer_function`` corrects it. ``measure_transfer_function()`` measures
and sets it by driving one mode at many frequencies; pass ``filename`` to save
the table for the config.

``loop.last_cacofoni.quality`` compares the real and imaginary response of each
mode. The imaginary part should be zero, so values near 1 mean noise or
uncorrected phase; the loop warns below 3. With a modal basis, use modes that
the mirror can really make: the paper found that a single one it could not
form (spherical aberration on three rings of actuators) spoiled the
demodulation.

``examples/synthetic_shwfs/cacofoni_asm_example.py`` runs the whole sequence on
a simulated slow mirror.

Modal Gains
-----------

Each controlled mode ``i`` runs with the gain
``gain * modal_gains[i] / optical_gains[i]`` (``loop.effective_gains``). The
per-mode factors are folded into the control matrix, so they cost nothing per
frame. The standard and leaky integrators use them, with and without pseudo
open-loop slopes. ``pid_integrator``, ``pid_integrator_pol`` and
``predictive_integrator`` do not: their gains are the same for every mode.
``modal_gains`` and ``optical_gains``
default to 1. Set them in the config (a list with ``num_modes`` values or a
``.npy`` file) or at run time with ``set_modal_gains`` and
``set_optical_gains``. ``optical_gains`` compensates a WFS's reduced
sensitivity on a residual wavefront, such as a pyramid's optical gains taken
from simulation or calibration.

``loop.optimize_modal_gains`` picks the gains from closed-loop telemetry
(Gendron & Léna 1994). It reconstructs each mode's pseudo open-loop PSD from
the residuals measured at the current gains, and estimates the white noise
from the PSD's high-frequency end. It then chooses the stable gain that
minimizes the predicted residual variance for the loop delay:

.. code-block:: python

  signal_frames = ...  # (num_frames, signal_size) closed-loop `signal` frames
  residuals = loop.modal_residuals(signal_frames)
  result = loop.optimize_modal_gains(residuals, frame_rate=1000.0, delay_frames=2)
  print(result.gains, result.max_gain)

``delay_frames`` is the loop delay in frames. The largest stable integrator
gain is 1.0 for a delay of 1 and 0.618 for 2. The functions in
:mod:`pyrtc.modal_gains` work on any residual array.

Correction Limits
-----------------

``absolute_limits: [lower, upper]`` bounds the correction the loop sends.
Each bound is one value for all modes or a list with one value per mode, and
every integrator applies them (``standard_integrator``, ``leaky_integrator``,
``standard_integrator_pol``, ``predictive_integrator`` and the PID ones).

The integrators take their state from the last correction they sent, so the
limits also prevent windup. Without them, an integrator facing an error it
cannot remove keeps growing while the corrector clips, and after the error
reverses it needs as many frames again to come back into range. With them, a
mode held at a limit leaves it on the first frame the error changes sign.

.. code-block:: yaml

  loop:
    functions: [leaky_integrator]
    absolute_limits: [0.0, [5.0, 5.0, 9.0, 9.0]]   # one-sided, per-mode upper

The limits are in the loop's basis. With a zonal basis they are the actuator
limits and the protection is exact. With another basis, choose the range each
mode can use and keep the corrector's ``command_min`` / ``command_max`` as the
hard actuator limit.

Predictive Control
------------------

The ``predictive_integrator`` worker function controls each mode from a
forecast instead of the current residual. Every frame it:

1. estimates the pseudo open-loop (POL) disturbance, ``cm @ signal`` minus the
   command that was on the corrector during the exposure (the one sent
   ``delay_frames`` iterations earlier);
2. asks a predictor for that disturbance ``horizon`` frames ahead
   (``horizon`` defaults to ``delay_frames``);
3. moves the command towards cancelling the forecast,
   ``c = (1 - g) c - g * prediction``.

.. code-block:: yaml

  loop:
    functions: [predictive_integrator]
    gain: 0.3                # used until the predictor is fitted
    predictor:
      type: ar_kalman        # or least_squares, persistence, or a registered name
      delay_frames: 2
      gain: 1.0              # blend towards the prediction once fitted
      fit_frames: 4096       # POL frames kept for fitting

Before a fit, the predictor is ``persistence`` and the loop blends with the
loop ``gain``, which makes it a delay-aware POL integrator. It records POL
data meanwhile. Once it has run long enough, fit the predictor:

.. code-block:: python

  loop.fit_predictor()   # fits on the recorded POL and switches to it

Built-in predictors (:mod:`pyrtc.predictive`):

- ``ar_kalman``: modal LQG. It fits an AR(2) model per mode (least squares,
  corrected for the measurement noise estimated from the spectrum's floor)
  and predicts with a steady-state Kalman filter. It suits vibrations and
  other resonant disturbances. The static part of each mode is tracked as a
  running mean over ``mean_frames`` (default 1000) and corrected in full.
- ``least_squares``: a per-mode linear prediction filter over the last
  ``order`` POL samples (default 8), fitted by ridge regression.

In closed-loop simulations with a 2-frame delay, both cut the residual of a
lightly damped vibration mode more than 15-fold compared with the best
integrator gain, and match it on slow turbulence. To add a method, subclass
``ModalPredictor`` and register it with ``@register_predictor("name")``; the
loop then accepts ``predictor.type: name``.

Reduced-Precision Control Matrix (GPU)
--------------------------------------

On a GPU, the control-matrix multiply is memory-bound. ``ReducedPrecisionMatrix``
stores the matrix in ``float16`` or ``bfloat16`` with an fp32 scale per row, and
multiplies with fp32 accumulation. ``leak_integrator_gpu`` accepts it in place
of a tensor:

.. code-block:: python

  from pyrtc.loop import ReducedPrecisionMatrix, leak_integrator_gpu

  cm16 = ReducedPrecisionMatrix(loop.g_cm, "float16", device="cuda")
  correction = leak_integrator_gpu(slopes, cm16, correction, leak, loop.num_active_modes)

The row scale keeps large control-matrix entries from overflowing fp16, and
the input is scaled to unit peak before the cast. Measured on a regularized
control matrix with slopes from DM modes plus 10% noise, the error in the
modal update is:

- ``float16``: median 8e-4, p99 1.2e-3 relative;
- ``bfloat16``: median 6e-3, p99 1e-2.

Both are well below typical WFS noise. The gain comes from moving fewer bytes,
so it only pays off for large systems. Time of one ``leak_integrator_gpu``
step (numpy slopes in, numpy correction out, so transfers included), fp32 ->
fp16:

.. list-table::
   :header-rows: 1

   * - GPU
     - 32x32 (2048 x 1024)
     - 60x60 (7200 x 3600)
     - 64x64 (8192 x 4096)
   * - Quadro P620 (Pascal), mean
     - 226 -> 286 us
     -
     - 2.09 -> 1.29 ms
   * - RTX A400 (Ampere), median
     - 349 -> 356 us
     - 1.38 -> 0.87 ms
     - 1.71 -> 1.02 ms
   * - GeForce RTX 4060 (Ada), median
     - 330 -> 368 us
     - 681 -> 514 us
     - 798 -> 560 us

On Ampere and Ada, fp16 and bf16 are the same speed. The GPU work alone (the
``matvec``) is 1.9-2.0x faster at 64x64, the most that halving the bytes
allows; the rest of the step is fixed transfer and dispatch cost. At 32x32 the
reduced formats are slower on every GPU tried, and that is launch overhead,
not GPU work: ``matvec`` issues about ten small torch operations (input peak,
scaling, cast, multiply, rescale) where a plain fp32 matrix issues one.
Captured in a CUDA graph, the 32x32 fp16 ``matvec`` takes 60 us on the A400
against 103 us for fp32. On small systems the CPU-side dispatch cost sets the
time, so keep them in fp32.
``pyrtc-core-bench`` reports
``loop.leak_integrator_gpu_float16`` and ``_bfloat16`` next to fp32.

