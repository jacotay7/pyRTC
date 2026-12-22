"""Adaptive optics loop control kernels and the main loop component.

This module contains the numerical update kernels and the high-level
``Loop`` component that turn measured residuals into new correction commands.
It is the control-plane heart of pyrtc: interaction matrices, control matrices,
integrators, and command dispatch all come together here.
"""

import math
import os
import numpy as np
import time
from collections import deque
from typing import Any
from numba import jit
from scipy.linalg import hadamard

from pyrtc.calibration import (
    CalibrationError,
    cacofoni_band_frequencies,
    cacofoni_demodulate,
    cacofoni_frequencies,
    cacofoni_modulation,
    cacofoni_phases,
    cacofoni_transfer,
    interaction_matrix_from_legacy,
    interpolate_transfer_function,
    load_component_calibration,
    normalize_legacy_calibration,
    save_calibration,
)
from pyrtc.logging_utils import get_logger
from pyrtc.manager import launch_component
from pyrtc.streams import gpu_torch_available, open_stream
from pyrtc.component import Component
from pyrtc.utils import add_to_buffer, get_tmp_filepath, pyplot, set_from_config

logger = get_logger(__name__)

COMMON_CONDITIONING_LINES = (10.0, 100.0, 1e3, 1e4, 1e5, 1e6)


@jit(nopython=True, nogil=True, cache=True, fastmath=True)
def leaky_integrator_numba(
    slopes: np.ndarray,
    reconstruction_matrix: np.ndarray,
    old_correction: np.ndarray,
    correction: np.ndarray,
    leak: np.float32,
    num_active_modes: int,
) -> np.ndarray:
    """Leaky-integrator update written into ``correction``.

    ``correction[:n] = (1 - leak) * old_correction[:n] - R[:n] @ slopes`` for
    the ``n = num_active_modes`` controlled modes; the remaining (dropped)
    modes are set to zero. ``correction`` is filled in place and returned.
    """
    update = np.dot(reconstruction_matrix[:num_active_modes], slopes)
    for i in range(num_active_modes):
        correction[i] = (1 - leak) * old_correction[i] - update[i]
    for i in range(num_active_modes, correction.size):
        correction[i] = 0.0
    return correction


class ReducedPrecisionMatrix:
    """A control matrix stored on a torch device in fp32, fp16 or bf16.

    The multiply is memory-bound, so halving the bytes per element roughly
    halves its time on a GPU. Each row is divided by its largest absolute
    value, stored as a separate fp32 scale, so large control-matrix entries
    cannot overflow fp16 and every row uses the format's full precision.
    Products accumulate in fp32 (``torch.mv`` on half inputs), and the result
    is fp32.

    Parameters
    ----------
    matrix : array_like, shape (num_modes, signal_size)
        Control matrix.
    dtype : {"float32", "float16", "bfloat16"}
        Storage precision. Default "float16".
    device : str or torch.device
        Torch device. Default "cuda".
    """

    SUPPORTED_DTYPES = ("float32", "float16", "bfloat16")

    def __init__(self, matrix, dtype: str = "float16", device="cuda") -> None:
        if not gpu_torch_available():
            raise ImportError(
                "ReducedPrecisionMatrix requires PyTorch. Install with 'pip install pyrtcao[gpu]'."
            )
        import torch

        dtype = str(dtype).lower()
        if dtype not in self.SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {self.SUPPORTED_DTYPES}, got {dtype!r}")
        full = torch.as_tensor(np.asarray(matrix, dtype=np.float32), device=device)
        if full.ndim != 2:
            raise ValueError("matrix must be 2-D")
        if dtype == "float32":
            scale = torch.ones(full.shape[0], dtype=torch.float32, device=full.device)
        else:
            scale = full.abs().amax(dim=1)
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            full = full / scale[:, None]
        self.dtype = dtype
        self.device = full.device
        self.shape = tuple(full.shape)
        self.matrix = full.to(getattr(torch, dtype))
        self.scale = scale.to(torch.float32)

    def matvec(self, vector, rows: int | None = None):
        """Return ``(matrix @ vector)[:rows]`` as an fp32 tensor on the device."""

        import torch

        rows = self.shape[0] if rows is None else int(rows)
        # Scale the input to unit peak so a half-precision cast cannot overflow.
        vec = torch.as_tensor(vector, device=self.device, dtype=torch.float32)
        peak = vec.abs().max()
        peak = torch.where(peak > 0, peak, torch.ones_like(peak))
        product = torch.mv(self.matrix[:rows], (vec / peak).to(self.matrix.dtype))
        return product.to(torch.float32) * (self.scale[:rows] * peak)


def leak_integrator_gpu(
    slopes: np.ndarray,
    reconstruction_matrix: Any,
    old_correction: np.ndarray,
    leak: float,
    num_active_modes: int,
):
    """GPU counterpart of :func:`leaky_integrator_numba` (same semantics).

    ``reconstruction_matrix`` is a torch tensor or a
    :class:`ReducedPrecisionMatrix` (fp16/bf16 storage, fp32 accumulation).
    """

    if not gpu_torch_available():
        raise ImportError(
            "leak_integrator_gpu requires PyTorch. Install with 'pip install pyrtc[gpu]' or 'pip install torch'."
        )

    import torch

    if isinstance(reconstruction_matrix, ReducedPrecisionMatrix):
        update = reconstruction_matrix.matvec(slopes, rows=num_active_modes).cpu().numpy()
    else:
        slopes_gpu = torch.as_tensor(slopes, device=reconstruction_matrix.device)
        update = torch.matmul(reconstruction_matrix[:num_active_modes], slopes_gpu).cpu().numpy()
    correction = (1 - leak) * np.asarray(old_correction, dtype=update.dtype)
    correction[:num_active_modes] -= update
    correction[num_active_modes:] = 0
    return correction


@jit(nopython=True, nogil=True, cache=True, fastmath=True)
def comp_correction(cm=np.array([[]], dtype=np.float32), slopes=np.array([], dtype=np.float32)):
    """Apply a control matrix to a slope vector and return the correction."""

    return np.dot(cm, slopes)


@jit(nopython=True, nogil=True, cache=True, fastmath=True)
def pseudo_open_loop_slopes(slopes, f_im, correction):
    """Return the pseudo open-loop slopes ``slopes - f_im @ correction``.

    ``pid_integrator_pol`` computes this here rather than in NumPy so that
    both of its products run on the BLAS numba calls (SciPy's OpenBLAS).
    Alternating between NumPy's and SciPy's OpenBLAS every frame made their
    two spinning thread pools fight over the cores, which cost about 30x on
    a many-core host (#158). ``f_im`` and ``correction`` must share a dtype.
    """

    return slopes - np.dot(f_im, correction)


class Loop(Component):
    """
    Real-time controller that closes the adaptive optics loop.

    ``Loop`` reads the current residual signal from the slopes pipeline,
    combines that signal with the calibrated control model, and writes the next
    correction vector to the wavefront-corrector stream. It also owns the
    operator-facing calibration state used to load or build interaction and
    control matrices and to tune classical integrator settings.

    In day-to-day use, this is the component that embodies the chosen control
    law for the system.

    Config
    ------
    num_dropped_modes : int, optional
        Number of modes to drop. Default is 0.
    gain : float, optional
        Gain for the integrator. Default is 0.1.
    modal_gains : list, str or None, optional
        Per-mode gain factors (length ``num_modes``, or a ``.npy`` file). The
        integrator gain of mode ``i`` is ``gain * modal_gains[i] /
        optical_gains[i]``. Default: all 1.
    optical_gains : list, str or None, optional
        Per-mode WFS optical gains (e.g. a pyramid's reduced sensitivity on a
        residual wavefront, from simulation or calibration). Gains are divided
        by them to compensate. Default: all 1.
    leaky_gain : float, optional
        Leak of ``leaky_integrator`` and ``pid_integrator``. Default is 0.0.
    predictor : dict, optional
        Predictive control for :meth:`predictive_integrator` (see
        :mod:`pyrtc.predictive`): ``type`` (``persistence``, ``ar_kalman``,
        ``least_squares`` or a registered name), ``delay_frames`` (frames
        from an exposure until the command computed from it takes effect,
        default 2; also the default prediction ``horizon``), ``gain`` (blend
        towards the prediction once fitted, default 1.0), ``fit_frames``
        (POL frames kept for :meth:`fit_predictor`, default 4096), and the
        predictor's own options.
    hardware_delay : float, optional
        Delay for the hardware. Default is 0.0.
    poke_amp : float, optional
        Amplitude for poking. Default is 0.01.
    num_iters_im : int, optional
        Number of iterations for interaction matrix computation. Default is 100.
    delay : int, optional
        Frames from a command until the first signal frame that shows it, used
        by the ``docrime`` calibration. 0 uses the round trip measured by
        :meth:`check_round_trip`. Default is 0.
    im_method : str, optional
        Interaction-matrix calibration method: ``push-pull`` (one mode at a
        time), ``hadamard`` (multiplexed push-pull over Hadamard patterns),
        ``docrime`` (random commands) or ``cacofoni`` (one modulation
        frequency per mode, see :meth:`cacofoni_im`). Default is "push-pull".
    im_settle_frames : int, optional
        Signal frames discarded after each calibration poke before averaging,
        so frames exposed while the corrector was still moving are not used.
        Default is 1.
    im_round_trip_check : bool, optional
        Run :meth:`check_round_trip` before :meth:`compute_im` calibrates, so
        calibration only starts once a DM command visibly reaches the signal.
        Default is True.
    im_timeout : float, optional
        Seconds :meth:`check_round_trip` may take, and the longest wait for
        any single signal frame during push-pull, Hadamard or CACOFONI
        calibration. Default is 30.0.
    im_min_frequency, im_max_frequency : float or None, optional
        CACOFONI modulation band in Hz. Defaults: 10 cycles per record, and
        0.7 of the Nyquist frequency.
    im_frequency_spacing : int, optional
        CACOFONI frequency spacing, in units of one cycle per record.
        Default is 2.
    im_closed_loop_gain : float, optional
        Integrator gain that keeps the loop closed on the current control
        matrix during CACOFONI. Default is 0 (open loop).
    im_transfer_function : str or array, optional
        CACOFONI transfer function, rows of (Hz, amplitude, phase in rad) or
        a ``.npy`` file, as measured by :meth:`measure_transfer_function`.
        Default: a pure delay fitted to the data.
    watchdog_timeout : float or None, optional
        Seconds the closed loop waits for a new ``signal`` frame before it
        declares its input stale (see :meth:`safety_status`). ``None`` or 0
        disables the watchdog. Default is 1.0.
    watchdog_action : str, optional
        What a stale input does: ``hold`` (keep the last correction and keep
        waiting), ``open`` (stop the loop) or ``flatten`` (stop the loop and
        flatten the corrector). The loop does not close again by itself after
        ``open`` or ``flatten``. Default is "hold".
    im_file : str, optional
        File to save the interaction matrix. Default is "".
    legacy_calibration : str, optional
        How to read a pyrtc 1.x ``im_file``: ``"yx"`` or ``"as_is"`` load it
        unchanged; an ``"xy"`` matrix needs its rows reordered and is
        refused, with directions to ``pyrtc-migrate-calibration`` (see
        :mod:`pyrtc.calibration`). Unset, 1.x files are refused.
    p_gain : float, optional
        Proportional gain for PID integrator. Default is 0.1.
    i_gain : float, optional
        Integral gain for PID integrator. Default is 0.0.
    d_gain : float, optional
        Derivative gain for PID integrator. Default is 0.0.
    control_limits : list, optional
        ``[lower, upper]`` limits on each mode's PID output. While a mode's
        output is at a limit, its integral does not grow further. Default is
        [-inf, inf].
    integral_limits : list, optional
        Integral limits for PID integrator. Default is [-inf, inf].
    absolute_limits : list, optional
        ``[lower, upper]`` limits on the correction the loop sends. Each is
        one value for all modes or a list with one value per mode. Every
        integrator clips its new correction to them. Because the integrators
        take their state from the last correction sent, this also stops them
        winding up against a limit: a mode held at a limit leaves it on the
        first frame the error changes sign. Set them to the range the
        corrector can deliver in the loop's basis (exact for a zonal basis;
        for other bases the corrector's own actuator limits still apply).
        Default is [-inf, inf].
    derivative_filter : float, optional
        Filter for the derivative term. Default is 0.1.

    Attributes
    ----------
    conf : dict
        Loop configuration.
    name : str
        Name of the loop.
    signal_dtype : type
        Data type of the wavefront sensor signal.
    signal_size : int
        Size of the wavefront sensor signal.
    signal_shm : pyshmem.SharedMemory
        Shared memory object for the wavefront sensor signal.
    null_signal : numpy.ndarray
        Null signal.
    signal_2d_dtype : type
        Data type of the 2D wavefront sensor signal.
    signal_2d_size : int
        Size of the 2D wavefront sensor signal.
    signal_2d_width : int
        Width of the 2D wavefront sensor signal.
    signal_2d_height : int
        Height of the 2D wavefront sensor signal.
    wfc_dtype : type
        Data type of the wavefront corrector.
    num_modes : int
        Number of modes in the wavefront corrector.
    wfc_shm : pyshmem.SharedMemory
        Shared memory object for the wavefront corrector.
    num_dropped_modes : int
        Number of dropped modes.
    num_active_modes : int
        Number of active modes.
    flat : numpy.ndarray
        Flat correction vector.
    im : numpy.ndarray
        Interaction matrix.
    cm : numpy.ndarray
        Control matrix.
    gain : float
        Gain for the integrator.
    leaky_gain : float
        Leaky integrator gain.
    hardware_delay : float
        Delay for the hardware.
    poke_amp : float
        Amplitude for poking.
    num_iters_im : int
        Number of iterations for interaction matrix computation.
    delay : int
        Command-to-signal lag for ``docrime``, in frames (0: measured).
    im_method : str
        Method for interaction matrix computation (lower case).
    im_settle_frames : int
        Frames discarded after each calibration poke.
    im_round_trip_check : bool
        Whether :meth:`compute_im` runs :meth:`check_round_trip` first.
    im_timeout : float
        Round-trip check budget and per-frame calibration timeout, in seconds.
    last_round_trip_frames : int or None
        Frame lag measured by the last :meth:`check_round_trip`.
    im_file : str
        File to save the interaction matrix.
    p_gain : float
        Proportional gain for PID integrator.
    i_gain : float
        Integral gain for PID integrator.
    d_gain : float
        Derivative gain for PID integrator.
    control_limits : list
        Control limits for PID integrator.
    integral_limits : list
        Integral limits for PID integrator.
    absolute_limits : list
        Absolute limits for corrections.
    derivative_filter : float
        Filter for the derivative term.
    cm_method : str
        Control-matrix inversion method. Supported values are ``svd`` and
        ``tikhonov``.
    conditioning : float or None
        Optional target conditioning number used to truncate small singular
        values when computing the control matrix. ``None`` drops only modes
        the sensor does not see at all; set it for a noisy IM.
    tikhonov_reg : float
        Tikhonov regularization strength used when ``cm_method`` is
        ``tikhonov``.
    integral : numpy.ndarray
        Integral term for PID integrator.
    previous_wf_error : numpy.ndarray
        Previous wavefront error.
    previous_derivative : numpy.ndarray
        Previous derivative term.
    control_output : numpy.ndarray
        Control output.
    """

    SUPPORTED_IM_METHODS = ("push-pull", "hadamard", "docrime", "cacofoni")

    _absolute_limits = (-np.inf, np.inf)
    _correction_limits = None

    @property
    def absolute_limits(self):
        """``(lower, upper)`` correction limits; each a scalar or per-mode array."""

        return self._absolute_limits

    @absolute_limits.setter
    def absolute_limits(self, limits):
        if isinstance(limits, np.ndarray) and limits.ndim == 2:
            limits = (limits[0], limits[1])
        if len(limits) != 2:
            raise ValueError("absolute_limits must be [lower, upper]")
        dtype = np.dtype(getattr(self, "wfc_dtype", np.float32))
        bounds = []
        for name, value in zip(("lower", "upper"), limits):
            bound = np.asarray(value, dtype=np.float64)
            if np.any(np.isnan(bound)):
                raise ValueError("absolute_limits must not contain NaN")
            if bound.ndim == 0:
                bounds.append(float(bound))
                continue
            bound = bound.reshape(-1)
            num_modes = getattr(self, "num_modes", bound.size)
            if bound.size != num_modes:
                raise ValueError(
                    f"absolute_limits {name} has {bound.size} values; expected 1 or "
                    f"num_modes={num_modes}"
                )
            bounds.append(bound.astype(dtype))
        if np.any(np.asarray(bounds[0]) > np.asarray(bounds[1])):
            raise ValueError("absolute_limits lower must not exceed upper")
        self._absolute_limits = (bounds[0], bounds[1])
        unlimited = np.all(np.isneginf(bounds[0])) and np.all(np.isposinf(bounds[1]))
        self._correction_limits = None if unlimited else self._absolute_limits

    def _limit_correction(self, correction):
        """Clip ``correction`` to ``absolute_limits`` in place and return it."""

        limits = self._correction_limits
        if limits is None:
            return correction
        flat = correction.reshape(-1)
        np.clip(flat, limits[0], limits[1], out=flat)
        return correction

    WATCHDOG_ACTIONS = ("hold", "open", "flatten")
    # Watchdog defaults (disabled, healthy); __init__ sets the configured values.
    watchdog_timeout = None
    watchdog_action = "hold"
    _stale_since = None
    _stale_events = 0
    _last_watchdog_action = None
    _producer_alive = None
    _nonfinite_frames = 0
    _signal_nonfinite = False
    _last_nonfinite_warning = float("-inf")
    # Frames that must agree before check_round_trip treats the signal as settled.
    _ROUND_TRIP_WINDOW = 5
    # Times a calibration poke that looks late is measured again.
    _LATE_POKE_RETRIES = 3

    def __init__(self, conf) -> None:
        """
        Constructs all the necessary attributes for the Loop object.

        Parameters
        ----------
        conf : dict
            Configuration dictionary with the following keys
            wfs : dict
                Wavefront sensor configuration.
            wfc : dict
                Wavefront corrector configuration.
            loop : dict
                Loop configuration containing
                num_dropped_modes : int, optional
                    Number of modes to drop. Default is 0.
                gain : float, optional
                    Gain for the integrator. Default is 0.1.
                leaky_gain : float, optional
                    Leaky integrator gain. Default is 0.0.
                hardware_delay : float, optional
                    Delay for the hardware. Default is 0.0.
                poke_amp : float, optional
                    Amplitude for poking. Default is 0.01.
                num_iters_im : int, optional
                    Number of iterations for interaction matrix computation. Default is 100.
                delay : int, optional
                    Delay for corrections. Default is 0.
                im_method : str, optional
                    Method for interaction matrix computation. Default is "push-pull".
                im_file : str, optional
                    File to save the interaction matrix. Default is "".
                p_gain : float, optional
                    Proportional gain for PID integrator. Default is 0.1.
                i_gain : float, optional
                    Integral gain for PID integrator. Default is 0.0.
                d_gain : float, optional
                    Derivative gain for PID integrator. Default is 0.0.
                control_limits : list, optional
                    Control limits for PID integrator. Default is [-inf, inf].
                integral_limits : list, optional
                    Integral limits for PID integrator. Default is [-inf, inf].
                absolute_limits : list, optional
                    Absolute limits for corrections. Default is [-inf, inf].
                derivative_filter : float, optional
                    Filter for the derivative term. Default is 0.1.
        """
        try:
            super().__init__(conf)
            self.name = "Loop"
            self.conf = conf

            if self.gpu_device is not None:
                # The integrators are numba kernels, which cannot take the torch
                # tensors that a GPU-attached stream returns.
                self.logger.warning(
                    "Loop integrators run on the CPU; ignoring gpu_device=%s", self.gpu_device
                )
                self.gpu_device = None

            # Read wfs signal's metadata and open a stream to the shared memory.
            # A GPU-backed signal is read through its CPU mirror.
            self.signal_shm = open_stream(self.input_stream_name("signal"))
            self.signal_shape = tuple(self.signal_shm.shape)
            self.signal_dtype = np.dtype(self.signal_shm.dtype)
            self.register_input_stream("signal", self.signal_shm)
            self.signal_size = int(np.prod(self.signal_shape))
            self.null_signal = np.zeros(self.signal_shape, dtype=self.signal_dtype)

            # Read wfc metadata and open a stream to the shared memory
            self.wfc_shm = open_stream(self.output_stream_name("wfc"))
            if self.wfc_shm.gpu_enabled:
                # A CPU write reaches only the mirror, so the corrector would
                # keep reading its old command from the GPU.
                self.wfc_shm.close()
                raise ValueError(
                    f"Stream {self.output_stream_name('wfc')!r} is GPU-backed, and the loop can "
                    "only write CPU streams; create it without gpu_device"
                )
            self.wfc_shape = tuple(self.wfc_shm.shape)
            self.wfc_dtype = np.dtype(self.wfc_shm.dtype)
            self.register_output_stream("wfc", self.wfc_shm)
            self.num_modes = int(np.prod(self.wfc_shape))

            self.num_dropped_modes = set_from_config(self.conf, "num_dropped_modes", 0)
            self.num_active_modes = self.num_modes - self.num_dropped_modes
            self.flat = np.zeros(self.num_modes, dtype=self.wfc_dtype)
            self._correction_buffer = np.zeros_like(self.flat)

            self.im = np.zeros((self.signal_size, self.num_modes), dtype=self.signal_dtype)
            self.cm = np.zeros((self.num_modes, self.signal_size), dtype=self.signal_dtype)
            self._modal_gains = self._mode_vector(
                set_from_config(self.conf, "modal_gains", None), "modal_gains"
            )
            self._optical_gains = self._mode_vector(
                set_from_config(self.conf, "optical_gains", None), "optical_gains"
            )
            self.gain = set_from_config(self.conf, "gain", 0.1)
            self.leaky_gain = set_from_config(self.conf, "leaky_gain", 0.0)
            self.configure_predictor(set_from_config(self.conf, "predictor", None))
            self.hardware_delay = set_from_config(self.conf, "hardware_delay", 0.0)
            self.poke_amp = set_from_config(self.conf, "poke_amp", 1e-2)
            self.num_iters_im = set_from_config(self.conf, "num_iters_im", 100)
            self.delay = set_from_config(self.conf, "delay", 0)
            self.im_method = self._validate_im_method(
                set_from_config(self.conf, "im_method", "push-pull")
            )
            self.im_settle_frames = int(set_from_config(self.conf, "im_settle_frames", 1))
            if self.im_settle_frames < 0:
                raise ValueError("im_settle_frames must be >= 0")
            self.im_round_trip_check = bool(set_from_config(self.conf, "im_round_trip_check", True))
            self.im_timeout = float(set_from_config(self.conf, "im_timeout", 30.0))
            self.watchdog_timeout, self.watchdog_action = self._validate_watchdog(
                set_from_config(self.conf, "watchdog_timeout", 1.0),
                set_from_config(self.conf, "watchdog_action", "hold"),
            )
            self._stale_since = None
            self._stale_events = 0
            self._last_watchdog_action = None
            self._producer_alive = None
            self.last_round_trip_frames = None
            self.im_min_frequency = set_from_config(self.conf, "im_min_frequency", None)
            self.im_max_frequency = set_from_config(self.conf, "im_max_frequency", None)
            self.im_frequency_spacing = int(set_from_config(self.conf, "im_frequency_spacing", 2))
            self.im_closed_loop_gain = float(set_from_config(self.conf, "im_closed_loop_gain", 0.0))
            self.im_transfer_function = set_from_config(self.conf, "im_transfer_function", None)
            self.last_cacofoni = None
            self.im_file = set_from_config(self.conf, "im_file", "")
            self.legacy_calibration = normalize_legacy_calibration(
                set_from_config(self.conf, "legacy_calibration", None)
            )
            self.cm_method = str(set_from_config(self.conf, "cm_method", "svd")).lower()
            conditioning = set_from_config(self.conf, "conditioning", None)
            self.conditioning = None if conditioning is None else float(conditioning)
            self.tikhonov_reg = float(set_from_config(self.conf, "tikhonov_reg", 0.0))
            self.last_singular_values = np.array([], dtype=np.float64)
            self.last_retained_singular_mask = np.array([], dtype=bool)
            self.last_suggested_conditioning = None
            self.last_singular_value_fit = None

            self.cl_docrime = False
            self.num_iters_dc = 0
            tmp2 = self.flat.copy().reshape(self.flat.size, 1)
            tmp = self.null_signal.copy().reshape(self.null_signal.size, 1)
            self.docrime_cross = np.zeros_like(tmp @ tmp2.T)
            self.docrime_auto = np.zeros_like(tmp2 @ tmp2.T)
            self.docrime_buffer = np.zeros((1 + self.delay, *tmp2.shape), dtype=self.wfc_dtype)

            self.p_gain = set_from_config(self.conf, "p_gain", 0.1)
            self.i_gain = set_from_config(self.conf, "i_gain", 0.0)
            self.d_gain = set_from_config(self.conf, "d_gain", 0.0)
            self.control_limits = set_from_config(self.conf, "control_limits", [-np.inf, np.inf])
            self.integral_limits = set_from_config(self.conf, "integral_limits", [-np.inf, np.inf])
            self.absolute_limits = set_from_config(self.conf, "absolute_limits", [-np.inf, np.inf])
            self.derivative_filter = set_from_config(self.conf, "derivative_filter", 0.1)
            self.reset_controller()

            # Pre-allocated hot-path read buffers (ignored for GPU streams).
            self._signal_buffer = np.empty(self.signal_shape, dtype=self.signal_dtype)
            self._wfc_buffer = np.empty(self.wfc_shape, dtype=self.wfc_dtype)

            self.load_im()
            self.warmup()
            self.logger.info(
                "Initialized loop signal_shape=%s wfc_shape=%s num_modes=%s",
                self.signal_shape,
                self.wfc_shape,
                self.num_modes,
            )
        except Exception:
            logger.exception("Failed to initialize loop")
            raise

        return

    @property
    def gain(self):
        return getattr(self, "_gain", 0.0)

    @gain.setter
    def gain(self, gain):
        self._gain = float(gain)
        self._update_gain_matrix()

    @property
    def effective_gains(self) -> np.ndarray:
        """Per-mode integrator gains: ``gain * modal_gains / optical_gains``."""

        num_modes = int(getattr(self, "num_modes", 0) or 0)
        gains = np.full(num_modes, self.gain, dtype=np.float64)
        modal = getattr(self, "_modal_gains", None)
        optical = getattr(self, "_optical_gains", None)
        if modal is not None:
            gains *= modal
        if optical is not None:
            gains /= optical
        return gains

    def _update_gain_matrix(self):
        """Rebuild ``g_cm``, the control matrix with each mode's gain folded in."""

        if not hasattr(self, "cm"):
            return
        gains = self.effective_gains
        if gains.size != self.cm.shape[0]:
            self.g_cm = self.gain * self.cm
            return
        self.g_cm = (gains[:, None] * self.cm).astype(self.cm.dtype, copy=False)

    def _mode_vector(self, value, name):
        """Parse a per-mode vector (list, array or ``.npy`` path); ``None`` means all 1."""

        if value is None or (isinstance(value, str) and not value):
            return None
        if isinstance(value, str):
            value = np.load(value)
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        num_modes = int(self.num_modes)
        if vector.size != num_modes:
            raise ValueError(f"{name} must have {num_modes} entries, got {vector.size}")
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must be finite")
        if name == "optical_gains" and np.any(vector <= 0):
            raise ValueError("optical_gains must be positive")
        if name == "modal_gains" and np.any(vector < 0):
            raise ValueError("modal_gains must be >= 0")
        return vector

    def set_modal_gains(self, modal_gains):
        """Set per-mode gain factors (``None`` resets them to 1)."""

        self._modal_gains = self._mode_vector(modal_gains, "modal_gains")
        self._update_gain_matrix()
        getattr(self, "logger", logger).info("Set modal gains")

    def set_optical_gains(self, optical_gains):
        """Set per-mode optical gains to compensate (``None`` resets them to 1)."""

        self._optical_gains = self._mode_vector(optical_gains, "optical_gains")
        self._update_gain_matrix()
        getattr(self, "logger", logger).info("Set optical gains")

    def modal_residuals(self, signal_frames) -> np.ndarray:
        """Project closed-loop ``signal`` frames onto the controlled modes.

        ``signal_frames`` has shape ``(num_frames, signal_size)``; returns
        ``(num_frames, num_active_modes)`` modal residuals for
        :meth:`optimize_modal_gains`.
        """

        frames = np.asarray(signal_frames, dtype=np.float64).reshape(-1, self.signal_size)
        return frames @ np.asarray(self.cm[: self.num_active_modes], dtype=np.float64).T

    def optimize_modal_gains(self, residuals, frame_rate, *, delay_frames=2, apply=True, **kwargs):
        """Choose per-mode gains from closed-loop modal residuals.

        ``residuals`` comes from :meth:`modal_residuals` for frames recorded
        with the current gains. See :func:`pyrtc.modal_gains.optimize_modal_gains`
        for the method and keyword arguments. With ``apply`` (default), the
        result replaces ``modal_gains`` so the effective gains equal the
        optimum. Returns the :class:`~pyrtc.modal_gains.ModalGainResult`.
        """

        from pyrtc.modal_gains import optimize_modal_gains

        active = int(self.num_active_modes)
        current = self.effective_gains[:active]
        result = optimize_modal_gains(
            residuals, frame_rate, current, delay_frames=delay_frames, **kwargs
        )
        if apply:
            if self.gain <= 0:
                raise ValueError("loop gain must be positive to apply modal gains")
            modal = (
                np.ones(int(self.num_modes))
                if self._modal_gains is None
                else self._modal_gains.copy()
            )
            optical = (
                np.ones(int(self.num_modes)) if self._optical_gains is None else self._optical_gains
            )
            modal[:active] = result.gains * optical[:active] / self.gain
            self.set_modal_gains(modal)
        return result

    def set_gain(self, gain):
        """
        Set the integrator gain. Only needed for certain integrators.

        Parameters
        ----------
        gain : float
            Gain to set.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            self.gain = gain
            component_logger.info("Set loop gain to %s", gain)
        except Exception:
            component_logger.exception("Failed to set loop gain to %s", gain)
            raise
        return

    @classmethod
    def _validate_im_method(cls, method) -> str:
        normalized = str(method).lower()
        if normalized not in cls.SUPPORTED_IM_METHODS:
            raise ValueError(
                f"Unsupported interaction-matrix method {method!r}; "
                f"expected one of {cls.SUPPORTED_IM_METHODS}"
            )
        return normalized

    def _next_signal(self, deadline=None, what="a new signal frame"):
        """Consume the next signal frame as a flat float64 vector.

        Waits at most until ``deadline`` (a ``time.monotonic()`` value), or
        :attr:`im_timeout` seconds when no deadline is given, and raises
        ``TimeoutError`` naming ``what`` was awaited.
        """

        if deadline is None:
            timeout = self.im_timeout
        else:
            timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError(f"timed out waiting for {what}")
        try:
            frame = self.read_stream("signal", timeout=timeout)
        except TimeoutError as exc:
            raise TimeoutError(f"timed out after {timeout:.1f}s waiting for {what}") from exc
        if hasattr(frame, "detach"):  # GPU-attached signal stream (torch tensor)
            frame = frame.detach().cpu().numpy()
        return np.asarray(frame, dtype=np.float64).ravel()

    @staticmethod
    def _rms(vector) -> float:
        return float(np.sqrt(np.mean(np.square(vector)))) if vector.size else 0.0

    def _wait_for_stable_signal(self, deadline, what):
        """Read until the last few signal frames agree; return their mean and noise.

        A window of frames is *stable* when no frame strays from the window
        mean by more than three times the median frame-to-frame change. The
        test is relative to the sensor's own noise, so it works for noisy
        sensors and for noise-free simulations alike, and rejects a window
        that contains a step (for example a DM command landing).
        """

        frames = deque(maxlen=self._ROUND_TRIP_WINDOW)
        while True:
            frames.append(self._next_signal(deadline, what))
            if len(frames) < frames.maxlen:
                continue
            stack = np.stack(frames)
            mean = stack.mean(axis=0)
            noise = float(np.median([self._rms(b - a) for a, b in zip(stack[:-1], stack[1:])]))
            spread = max(self._rms(frame - mean) for frame in stack)
            if spread <= 3.0 * noise + 1e-9 * self._rms(mean):
                return mean, noise

    def _round_trip_pattern(self) -> np.ndarray:
        """Fixed +/-``poke_amp`` pattern over every mode used by :meth:`check_round_trip`."""

        signs = np.random.default_rng(87).choice((-1.0, 1.0), size=self.num_modes)
        return (self.flat + self.poke_amp * signs).astype(self.wfc_dtype)

    def check_round_trip(self, timeout=None):
        """Verify that a corrector command reaches the measured signal.

        Worker kernels JIT-compile on first use, so right after start-up the
        first DM command can take about a second to reach the signal stream.
        Calibrating in that window records zero or smeared IM columns. This
        check flattens the corrector, waits for stable frames, pokes every mode
        by +/-``poke_amp`` (a fixed sign pattern, the same per-mode amplitude
        a Hadamard calibration uses), waits for the signal to move and settle,
        flattens again, and waits for the signal to return. Transient frames
        (such as a stale frame from before the pipeline started) make it retry
        the cycle until ``timeout``.

        :meth:`compute_im` runs this first when ``im_round_trip_check`` is
        true (the default). Call it directly before steps that need the live
        pipeline but do not poke, such as taking reference slopes.

        Parameters
        ----------
        timeout : float, optional
            Seconds to allow in total. Defaults to ``im_timeout``.

        Returns
        -------
        int
            Frames read after the flattening command up to and including the
            first one that shows it (1 means the next frame already did). Also
            stored on :attr:`last_round_trip_frames`.

        Raises
        ------
        TimeoutError
            If the signal never responds to the poke (``poke_amp`` too small to
            measure, corrector or sensor not running), never settles, or never
            returns to the flat-DM signal within ``timeout``.
        """

        component_logger = getattr(self, "logger", logger)
        timeout = self.im_timeout if timeout is None else float(timeout)
        if self.poke_amp <= 0:
            raise ValueError("poke_amp must be positive to check the DM round trip")
        deadline = time.monotonic() + timeout
        poke = self._round_trip_pattern()

        try:
            self.flatten()
            # The first blocking read can return a payload published before the
            # flat command (or before the producer ever ran); drop it.
            self._next_signal(deadline, "a signal frame (is the WFS/slopes pipeline running?)")
            attempt = 0
            while True:
                attempt += 1
                baseline, noise = self._wait_for_stable_signal(
                    deadline, "the signal to settle on the flat DM"
                )
                threshold = max(3.0 * noise, 1e-6 * self._rms(baseline), 1e-12)

                self.send_to_wfc(poke)
                response_frames = 0
                while True:
                    signal = self._next_signal(
                        deadline,
                        f"the signal to respond to a DM poke of +/-{self.poke_amp} on every mode "
                        "(is poke_amp large enough to measure, and are the corrector and "
                        "sensor running?)",
                    )
                    response_frames += 1
                    if self._rms(signal - baseline) <= threshold:
                        continue
                    poked, _ = self._wait_for_stable_signal(
                        deadline, "the signal to settle on the poked DM"
                    )
                    # A single noisy frame is not a response; the settled level must move.
                    if self._rms(poked - baseline) > threshold:
                        break
                direction = poked - baseline
                amplitude_sq = float(np.dot(direction, direction))

                self.flatten()
                limit = max(50, 2 * response_frames)
                for frames in range(1, limit + 1):
                    signal = self._next_signal(
                        deadline, "the signal to return to its flat-DM value"
                    )
                    # Closer to the flat level than to the poked level.
                    if np.dot(signal - baseline, direction) < 0.5 * amplitude_sq:
                        # Leave the pipeline settled for whatever reads next
                        # (reference slopes, calibration).
                        self._wait_for_stable_signal(
                            deadline, "the signal to settle back on the flat DM"
                        )
                        self.last_round_trip_frames = frames
                        component_logger.info(
                            "DM round trip confirmed: poke seen after %s frame(s), flat after %s "
                            "frame(s) (attempt %s)",
                            response_frames,
                            frames,
                            attempt,
                        )
                        return frames
                component_logger.warning(
                    "Signal did not return to its flat-DM value within %s frames after a DM "
                    "round-trip poke; retrying",
                    limit,
                )
        except TimeoutError as exc:
            raise TimeoutError(
                f"DM round-trip check did not complete within {timeout:.1f}s: {exc}"
            ) from exc

    def _average_signal(self, correction):
        """Send ``correction``, drop ``im_settle_frames`` frames, and average ``num_iters_im``."""

        self.send_to_wfc(np.asarray(correction, dtype=self.wfc_dtype))
        if self.hardware_delay > 0:
            time.sleep(self.hardware_delay)
        settle_frames = getattr(self, "_active_settle_frames", None)
        if settle_frames is None:
            settle_frames = self.im_settle_frames
        for _ in range(settle_frames):
            self._next_signal(what="a calibration frame")
        total = np.zeros(self.signal_size, dtype=np.float64)
        for _ in range(self.num_iters_im):
            total += self._next_signal(what="a calibration frame")
        return total / self.num_iters_im

    def _push_pull_responses(self, patterns):
        """Signal response per unit command to each row of ``patterns``.

        A corrector or sensor that is late for once makes a poke show the
        previous command, which would silently corrupt its response. For a
        linear sensor the push and pull signals of every pattern have the same
        mean, the flat signal; a late frame moves that mean by twice the error
        it causes in the response. Pokes whose mean stands out from the others
        are therefore measured again, with more frames dropped, until two
        measurements agree (the sensor is not linear there) or the mean fits.
        With fewer than four patterns there is nothing to compare with.
        """

        patterns = np.asarray(patterns, dtype=np.float64)
        num_patterns = patterns.shape[0]
        responses = np.zeros((self.signal_size, num_patterns), dtype=np.float64)
        means = np.zeros_like(responses)

        def measure(k):
            delta = self.poke_amp * patterns[k]
            plus = self._average_signal(self.flat + delta)
            minus = self._average_signal(self.flat - delta)
            return (plus - minus) / (2.0 * self.poke_amp), 0.5 * (plus + minus)

        for k in range(num_patterns):
            responses[:, k], means[:, k] = measure(k)
        if num_patterns < 4:
            return responses

        flat_signal = np.median(means, axis=1)
        offsets = np.linalg.norm(means - flat_signal[:, None], axis=0)
        swing = self.poke_amp * float(np.median(np.linalg.norm(responses, axis=0)))
        limit = max(5.0 * float(np.median(offsets)), 0.01 * swing)
        suspects = np.flatnonzero(offsets > limit)
        if not suspects.size:
            return responses

        component_logger = getattr(self, "logger", logger)
        settle_frames = getattr(self, "_active_settle_frames", None)
        base = self.im_settle_frames if settle_frames is None else settle_frames
        late, unsettled = [], []
        try:
            for k in suspects:
                for attempt in range(1, self._LATE_POKE_RETRIES + 1):
                    self._active_settle_frames = (attempt + 1) * max(1, base)
                    response, mean = measure(k)
                    agrees = np.linalg.norm(mean - means[:, k]) <= limit
                    responses[:, k], means[:, k] = response, mean
                    if agrees:
                        break
                    if np.linalg.norm(mean - flat_signal) <= limit:
                        late.append(int(k))
                        break
                else:
                    unsettled.append(int(k))
        finally:
            self._active_settle_frames = settle_frames
        if late:
            component_logger.warning(
                "%s of %s calibration pokes were averaged before the signal showed them and were "
                "measured again (%s); raise im_settle_frames if this happens often",
                len(late),
                num_patterns,
                late,
            )
        if unsettled:
            component_logger.warning(
                "Calibration pokes %s gave a different signal each time they were measured; "
                "their part of the interaction matrix is unreliable",
                unsettled,
            )
        return responses

    def push_pull_im(self):
        """
        Compute the interaction matrix using the push-pull method.

        Each mode is poked to ``+poke_amp`` and ``-poke_amp`` in turn. After
        each poke ``im_settle_frames`` frames are discarded and ``num_iters_im``
        frames are averaged; the IM column is the difference over
        ``2 * poke_amp``. Pokes that a late corrector or sensor spoiled are
        measured again.
        """
        if self.poke_amp <= 0:
            raise ValueError("poke_amp must be positive for push-pull calibration")
        im = self._push_pull_responses(np.eye(self.num_modes))
        self.im = im.astype(self.signal_dtype)
        return

    @staticmethod
    def hadamard_patterns(num_modes: int) -> np.ndarray:
        """Return the +/-1 poke patterns used by :meth:`hadamard_im`.

        The patterns are the rows of the Sylvester Hadamard matrix of order
        ``N``, the next power of two at or above ``num_modes``, truncated to
        the first ``num_modes`` columns. The result has shape
        ``(N, num_modes)`` and orthogonal columns (``P.T @ P == N * I``), so
        responses to the patterns demultiplex exactly into per-mode columns.

        These are sign patterns over modes, not a basis over actuators, so they
        come from :func:`scipy.linalg.hadamard` rather than
        ``aobasis.HadamardBasisGenerator`` (which needs actuator positions).
        """

        num_modes = int(num_modes)
        if num_modes < 1:
            raise ValueError("num_modes must be positive")
        order = 1 << (num_modes - 1).bit_length()
        return hadamard(order).astype(np.float64)[:, :num_modes]

    def hadamard_im(self):
        """
        Compute the interaction matrix with multiplexed (Hadamard) push-pull.

        Every mode is poked at once with the +/-``poke_amp`` sign patterns
        from :meth:`hadamard_patterns` (``N`` patterns, ``N`` the next power of
        two at or above the number of modes), each measured with push-pull
        like :meth:`push_pull_im`. The pattern responses ``S`` are
        demultiplexed as ``IM = S @ P / N``. For the same number of frames
        this averages each IM column over every measurement, cutting white
        measurement noise by about ``sqrt(num_modes)`` compared with
        push-pull. Every pattern moves all modes, so choose ``poke_amp`` small
        enough that the sensor stays linear for the combined shape.
        """
        if self.poke_amp <= 0:
            raise ValueError("poke_amp must be positive for Hadamard calibration")
        patterns = self.hadamard_patterns(self.num_modes)
        responses = self._push_pull_responses(patterns)
        im = responses @ patterns / patterns.shape[0]
        self.im = im.astype(self.signal_dtype)
        return

    def _docrime_lag(self) -> int:
        """Return the command-to-signal lag, in frames, that DOCRIME correlates at.

        A signal frame cannot show a command sent after it was read, so the
        lag is at least 1. At a wrong lag the IM is only noise.
        """

        component_logger = getattr(self, "logger", logger)
        measured = getattr(self, "last_round_trip_frames", None)
        if self.delay < 1:
            if measured is None:
                component_logger.warning(
                    "DOCRIME: no 'delay' configured and no measured round trip; assuming a "
                    "lag of 1 frame. Run check_round_trip() or set 'delay'"
                )
                return 1
            return int(measured)
        if measured is not None and int(measured) != int(self.delay):
            component_logger.warning(
                "DOCRIME correlates at the configured delay=%s frame(s), but the measured round "
                "trip is %s; the interaction matrix is noise if the configured value is wrong "
                "(delay=0 uses the measured one)",
                self.delay,
                measured,
            )
        return int(self.delay)

    def docrime_im(self):
        """
        Compute the interaction matrix using the DOCRIME method.

        Sends a new random command every frame and correlates each signal
        frame with the command sent ``delay`` frames earlier.
        """
        lag = self._docrime_lag()
        self.docrime_buffer = np.zeros((1 + lag, self.num_modes, 1), dtype=self.wfc_dtype)

        # Send the flat command to the WFC
        self.flatten()

        # Get a correction to set the shape
        correction = self.flat.copy()
        correction = correction.reshape(correction.size, 1)

        # Get an initial slope reading to set shapes
        slopes = self.null_signal.copy()
        slopes = slopes.reshape(slopes.size, 1)
        self.docrime_cross = np.zeros_like(self.docrime_cross)
        self.docrime_auto = np.zeros_like(self.docrime_auto)

        for i in range(self.num_iters_im):
            # Compute new random shape
            correction = (
                np.random.uniform(-self.poke_amp, self.poke_amp, correction.size)
                .astype(correction.dtype)
                .reshape(correction.shape)
            )

            # Get current WFS response
            # I put this first to match CL case
            slopes = self.read_stream("signal", timeout=self.im_timeout).reshape(slopes.shape)

            # Send random shape to mirror
            self.send_to_wfc(correction)

            add_to_buffer(self.docrime_buffer, correction)

            # Correlate Current response with old correction by delay time
            self.docrime_cross += slopes @ self.docrime_buffer[0].T
            self.docrime_auto += self.docrime_buffer[0] @ self.docrime_buffer[0].T

        self.docrime_cross /= self.num_iters_im
        self.docrime_auto /= self.num_iters_im
        self.im = self.docrime_cross @ np.linalg.inv(self.docrime_auto)

        self.docrime_cross = np.zeros_like(self.docrime_cross)
        self.docrime_auto = np.zeros_like(self.docrime_auto)

        return

    def _measure_frame_rate(self, num_frames=50) -> float:
        """Return the signal's frame rate in Hz, timed over ``num_frames`` frames."""

        for _ in range(2):  # the first read may return a frame from long ago
            self._next_signal(what="a calibration frame")
        start = time.perf_counter()
        for _ in range(num_frames):
            self._next_signal(what="a calibration frame")
        return num_frames / (time.perf_counter() - start)

    def _modulation_comb(self, layout, num_tones, **options):
        """Frequencies (cycles per frame) and phases for ``num_iters_im`` frames.

        ``layout`` is the :mod:`pyrtc.calibration` function that places the tones.
        """

        rate = self._measure_frame_rate()
        band = {
            name: None if hertz is None else float(hertz) / rate
            for name, hertz in (
                ("min_frequency", self.im_min_frequency),
                ("max_frequency", self.im_max_frequency),
            )
        }
        try:
            frequencies = layout(num_tones, self.num_iters_im, **band, **options)
        except ValueError as exc:
            raise ValueError(
                f"{exc} (num_iters_im={self.num_iters_im}, signal at {rate:.1f} Hz)"
            ) from exc
        return frequencies, cacofoni_phases(frequencies)

    def _record_modulated(self, modulation, closed_loop_gain=0.0):
        """Send ``modulation(frame)`` on every frame and record ``num_iters_im`` of them.

        Returns the signals, the total commands (row ``i`` is the command sent
        last before signal ``i`` was read) and the frame rate in Hz. With a
        ``closed_loop_gain``, an integrator on the current control matrix runs
        underneath. It keeps its own state, so it does not integrate the
        modulation.
        """

        settle = max(10, getattr(self, "_active_settle_frames", None) or self.im_settle_frames)
        if closed_loop_gain > 0:
            settle += int(np.ceil(5.0 / closed_loop_gain))
        signals = np.empty((self.num_iters_im, self.signal_size), dtype=np.float32)
        commands = np.empty((self.num_iters_im, self.num_modes), dtype=np.float32)
        cm = np.array(self.cm, dtype=np.float64) if closed_loop_gain > 0 else None
        correction = np.zeros(self.num_modes, dtype=np.float64)
        start = None
        command = None
        for frame in range(-settle, self.num_iters_im + 1):
            if command is not None:
                signal = self._next_signal(what="a calibration frame")
                if frame > 0:
                    signals[frame - 1] = signal
                    commands[frame - 1] = command
                elif frame == 0:
                    start = time.perf_counter()
                if cm is not None:
                    correction -= closed_loop_gain * (cm @ signal)
                    correction[self.num_active_modes :] = 0
                    correction = np.asarray(self._limit_correction(correction))
            command = (self.flat + correction + modulation(frame)).astype(self.wfc_dtype)
            self.send_to_wfc(command)
        return signals, commands, self.num_iters_im / (time.perf_counter() - start)

    def cacofoni_im(self):
        """
        Compute the interaction matrix with the CACOFONI method.

        Every mode is modulated at once with amplitude ``poke_amp``, each at
        its own frequency, for ``num_iters_im`` frames, and the IM is
        demodulated from the recorded signal (see :mod:`pyrtc.calibration` for
        the method and its reference). It suits systems that must be
        calibrated on sky, such as adaptive secondary mirrors: turbulence is
        rejected outside each mode's narrow band, and the corrector may be
        slow compared to a frame.

        With ``im_closed_loop_gain`` above 0 the loop stays closed on the
        current control matrix, which leaves less turbulence and allows a
        larger ``poke_amp``. The usual sequence is an open-loop run, then one
        or two closed-loop runs at low gain.

        The latency is fitted to the data. A comb that reaches frequencies
        where the corrector no longer follows also needs
        ``im_transfer_function``, or the affected columns come out too small.

        Diagnostics are kept on ``last_cacofoni``
        (:class:`pyrtc.calibration.CacofoniResult`).
        """
        component_logger = getattr(self, "logger", logger)
        if self.poke_amp <= 0:
            raise ValueError("poke_amp must be positive for CACOFONI calibration")
        gain = self.im_closed_loop_gain
        if gain < 0:
            raise ValueError("im_closed_loop_gain must be >= 0")
        if gain > 0 and not np.any(self.cm):
            raise ValueError(
                "im_closed_loop_gain needs a control matrix; calibrate in open loop "
                "(im_closed_loop_gain = 0) or load an interaction matrix first"
            )
        table = self.im_transfer_function
        if isinstance(table, (str, os.PathLike)):
            table = np.load(table)

        frequencies, phases = self._modulation_comb(
            cacofoni_frequencies,
            self.num_modes,
            spacing_bins=self.im_frequency_spacing,
        )
        signals, commands, rate = self._record_modulated(
            lambda frame: cacofoni_modulation(frame, frequencies, phases, self.poke_amp), gain
        )
        transfer = None
        if table is not None:
            transfer = interpolate_transfer_function(table, frequencies * rate)
        result = cacofoni_demodulate(signals, commands, frequencies, transfer=transfer)
        self.last_cacofoni = result
        self.im = result.im.astype(self.signal_dtype)

        component_logger.info(
            "CACOFONI: %s modes at %.2f-%.2f Hz, %s frames at %.1f Hz, lag %s, "
            "real/imaginary response min %.1f median %.1f",
            self.num_modes,
            frequencies.min() * rate,
            frequencies.max() * rate,
            self.num_iters_im,
            rate,
            "from transfer function"
            if result.delay_frames is None
            else f"{result.delay_frames:.2f} frames",
            result.quality.min(),
            np.median(result.quality),
        )
        weak = np.flatnonzero(result.quality < 3.0)
        if weak.size:
            component_logger.warning(
                "CACOFONI response of %s mode(s) is close to the noise or has uncorrected "
                "phase (first: %s); raise poke_amp or num_iters_im, or check the "
                "transfer function",
                weak.size,
                weak[:10].tolist(),
            )

    def measure_transfer_function(self, mode=0, num_frequencies=30, filename=""):
        """
        Measure the system's open-loop transfer function for CACOFONI.

        Drives one mode at ``num_frequencies`` frequencies at once, spread
        over the band set by ``im_min_frequency`` and ``im_max_frequency``,
        for ``num_iters_im`` frames. The peak command is at most ``poke_amp``.
        The amplitude is scaled to be 1 at zero frequency, by extrapolation, so
        start the band where the corrector still follows well. All actuators
        are assumed to have the same dynamics.

        Stop the loop first. The corrector is flattened afterwards.

        Returns
        -------
        numpy.ndarray
            Rows of (frequency in Hz, amplitude, phase in rad). Also stored on
            ``im_transfer_function``, and saved to ``filename`` when given.
        """
        if self.poke_amp <= 0:
            raise ValueError("poke_amp must be positive to measure a transfer function")
        frequencies, phases = self._modulation_comb(cacofoni_band_frequencies, num_frequencies)
        frames = np.arange(self.num_iters_im)
        drive = np.cos(2 * np.pi * np.outer(frames, frequencies) + phases).sum(axis=1)
        drive *= self.poke_amp / np.abs(drive).max()

        def modulation(frame):
            command = np.zeros(self.num_modes)
            command[mode] = drive[frame % self.num_iters_im]
            return command

        try:
            signals, commands, rate = self._record_modulated(modulation)
        finally:
            self.flatten()
        transfer = cacofoni_transfer(signals, commands[:, mode], frequencies)
        table = np.column_stack(
            [frequencies * rate, np.abs(transfer), np.unwrap(np.angle(transfer))]
        )
        self.im_transfer_function = table
        if filename:
            np.save(filename, table)
        return table

    def compute_im(self, round_trip_check=None):
        """
        Compute the interaction matrix using the configured ``im_method``.

        ``push-pull`` (default) pokes one mode at a time, ``hadamard`` pokes
        Hadamard patterns over all modes and demultiplexes, ``docrime``
        correlates random commands with the signal, and ``cacofoni`` modulates
        every mode at its own frequency (:meth:`cacofoni_im`). Unless disabled,
        :meth:`check_round_trip` runs first so calibration only starts once
        the pipeline is live. The corrector is flattened afterwards and the
        control matrix is recomputed.

        Parameters
        ----------
        round_trip_check : bool, optional
            Override ``im_round_trip_check`` for this call.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            method = self._validate_im_method(self.im_method)
            check = self.im_round_trip_check if round_trip_check is None else round_trip_check
            settle_frames = self.im_settle_frames
            if method == "cacofoni" and self.im_closed_loop_gain > 0:
                # The check pokes in open loop, and a control matrix that
                # closes the loop already shows that commands reach the signal.
                check = False
            if check:
                frames = self.check_round_trip()
                # Discard at least as many frames as the measured round trip
                # took: on a slow or loaded pipeline a poke can take several
                # frames to land, and averaging earlier frames corrupts the IM.
                if method != "docrime" and frames > settle_frames:
                    component_logger.info(
                        "DM round trip took %s frames; discarding %s frames after each "
                        "calibration poke (im_settle_frames=%s)",
                        frames,
                        frames,
                        self.im_settle_frames,
                    )
                    settle_frames = frames
            self._active_settle_frames = settle_frames
            component_logger.info("Computing interaction matrix using method=%s", method)
            try:
                if method == "docrime":
                    self.docrime_im()
                elif method == "cacofoni":
                    self.cacofoni_im()
                elif method == "hadamard":
                    self.hadamard_im()
                else:
                    self.push_pull_im()
            finally:
                self._active_settle_frames = None
                try:
                    self.flatten()
                except Exception:
                    component_logger.exception("Failed to flatten after calibration")

            self.compute_cm()
        except Exception:
            component_logger.exception(
                "Failed to compute interaction matrix using method=%s",
                getattr(self, "im_method", None),
            )
            raise
        return

    def save_im(self, filename=""):
        """
        Save the interaction matrix to a file.

        Parameters
        ----------
        filename : str, optional
            File to save the interaction matrix to. If not specified, uses the configured im_file.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            if filename == "":
                filename = self.im_file
            if filename == "":
                raise ValueError("No interaction matrix filename provided")
            save_calibration(filename, self.im, "interaction_matrix")
            component_logger.info("Saved interaction matrix to %s", filename)
        except Exception:
            component_logger.exception(
                "Failed to save interaction matrix to %s", filename or getattr(self, "im_file", "")
            )
            raise

    def load_im(self, filename=""):
        """
        Load the interaction matrix from a file.

        Parameters
        ----------
        filename : str, optional
            File to load the interaction matrix from. If not specified, uses the configured im_file.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            if filename == "":
                filename = self.im_file
            if filename == "":
                self.im = np.zeros_like(self.im)
                component_logger.info("No interaction matrix file configured; using zeros")
            else:
                im = load_component_calibration(
                    filename,
                    "interaction_matrix",
                    getattr(self, "legacy_calibration", None),
                    lambda data, frame: interaction_matrix_from_legacy(
                        data, frame, path=str(filename)
                    ),
                    component_logger,
                )
                expected = tuple(np.shape(self.im))
                if tuple(im.shape) != expected:
                    raise CalibrationError(
                        f"Interaction matrix {filename} has shape {im.shape}; this loop "
                        f"needs (signal_size, num_modes) = {expected}"
                    )
                self.im = im
                component_logger.info("Loaded interaction matrix from %s", filename)
            self.compute_cm()
        except Exception:
            component_logger.exception(
                "Failed to load interaction matrix from %s",
                filename or getattr(self, "im_file", ""),
            )
            raise

    def reset_controller(self):
        """
        Clear the state the integrators keep between frames.

        That is the PID integral, errors and output, and the commands
        :meth:`predictive_integrator` remembers. The correction itself, the
        gains and a fitted predictor are kept. :meth:`flatten` and
        :meth:`start` call this.
        """

        self.integral = 0
        self.previous_wf_error = np.zeros_like(self.flat)
        self.previous_derivative = np.zeros_like(self.flat)
        self.control_output = np.zeros_like(self.flat)
        sent = getattr(self, "_sent_commands", None)
        if sent is not None:
            sent.clear()

    def start(self):
        """
        Close the loop: start or resume the registered integrators.

        A stopped loop starts with a clean controller state (see
        :meth:`reset_controller`) from the correction now on the corrector.
        """
        if not self.running:
            self.reset_controller()
        super().start()

    def flatten(self):
        """
        Send the flat correction to the wavefront corrector.

        Also clears the controller state (see :meth:`reset_controller`), so the
        loop does not push back towards the old correction.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            self.send_to_wfc(self.flat)
            self.reset_controller()
            component_logger.info("Flattened loop correction")
        except Exception:
            component_logger.exception("Failed to flatten loop correction")
            raise
        return

    @classmethod
    def _validate_watchdog(cls, timeout, action):
        """Return ``(timeout, action)`` normalized; ``None`` or 0 disables the watchdog."""

        timeout = None if timeout in (None, 0) else float(timeout)
        if timeout is not None and not timeout > 0:
            raise ValueError(f"watchdog_timeout must be >= 0, got {timeout}")
        action = str(action).lower()
        if action not in cls.WATCHDOG_ACTIONS:
            raise ValueError(
                f"watchdog_action must be one of {cls.WATCHDOG_ACTIONS}, got {action!r}"
            )
        return timeout, action

    @staticmethod
    def _validate_cm_method(method: str) -> str:
        normalized = str(method).lower()
        if normalized not in {"svd", "tikhonov"}:
            raise ValueError(f"Unsupported CM inversion method: {method}")
        return normalized

    @staticmethod
    def _suggest_conditioning_from_singular_values(singular_values: np.ndarray):
        singular_values = np.asarray(singular_values, dtype=np.float64)
        singular_values = singular_values[np.isfinite(singular_values) & (singular_values > 0)]
        if singular_values.size < 4:
            return None, None

        normalized = singular_values / singular_values[0]
        indices = np.arange(normalized.size, dtype=np.float64)
        log_values = np.log10(np.clip(normalized, np.finfo(np.float64).tiny, None))

        min_leading_points = max(3, normalized.size // 8)
        best_score = -np.inf
        best_fit = None

        for knee_index in range(min_leading_points - 1, normalized.size - 1):
            leading_x = indices[: knee_index + 1]
            leading_y = log_values[: knee_index + 1]

            sample_count = float(leading_x.size)
            x_mean = math.fsum(float(value) for value in leading_x) / sample_count
            y_mean = math.fsum(float(value) for value in leading_y) / sample_count
            centered_x = leading_x - x_mean
            centered_y = leading_y - y_mean
            variance_x = float(np.dot(centered_x, centered_x))
            if variance_x <= 0:
                continue

            slope = float(np.dot(centered_x, centered_y) / variance_x)
            intercept = float(y_mean - slope * x_mean)
            fit_y = slope * leading_x + intercept
            fit_residual = leading_y - fit_y
            rmse = math.sqrt(
                math.fsum(float(value) * float(value) for value in fit_residual) / sample_count
            )

            predicted_next = slope * indices[knee_index + 1] + intercept
            downward_departure = predicted_next - log_values[knee_index + 1]
            if downward_departure <= 0:
                continue

            score = downward_departure / (rmse + 1e-6)
            if score > best_score:
                threshold = normalized[knee_index + 1]
                if threshold <= 0:
                    continue
                best_score = score
                best_fit = {
                    "knee_index": int(knee_index),
                    "suggested_index": int(knee_index + 1),
                    "slope": float(slope),
                    "intercept": float(intercept),
                    "rmse": rmse,
                    "normalized_threshold": float(threshold),
                    "conditioning": float(1.0 / threshold),
                    "score": float(score),
                    "indices": indices.copy(),
                    "normalized_singular_values": normalized.copy(),
                    "fit_curve": np.power(10.0, slope * indices + intercept),
                }

        if best_fit is None:
            return None, None
        return best_fit["conditioning"], best_fit

    def get_singular_values(self) -> np.ndarray:
        """Return the singular values that ``compute_cm`` inverts (dropped modes left out)."""

        active_im = self.im[:, : self.num_active_modes]
        if active_im.size == 0:
            return np.array([], dtype=np.float64)
        return np.linalg.svd(active_im, compute_uv=False)

    def suggest_conditioning_number(self):
        singular_values = self.get_singular_values()
        suggestion, fit = self._suggest_conditioning_from_singular_values(singular_values)
        self.last_suggested_conditioning = suggestion
        self.last_singular_value_fit = fit
        return suggestion

    def plot_singular_values(self, conditioning_lines=COMMON_CONDITIONING_LINES, ax=None):
        singular_values = self.get_singular_values()
        self.last_singular_values = singular_values
        suggestion, fit = self._suggest_conditioning_from_singular_values(singular_values)
        self.last_suggested_conditioning = suggestion
        self.last_singular_value_fit = fit

        if ax is None:
            fig = pyplot().figure(figsize=(8, 4.5))
            ax = fig.add_axes((0.12, 0.15, 0.83, 0.78))

        if singular_values.size == 0 or np.max(singular_values) <= 0:
            ax.set_title("Singular values unavailable")
            ax.set_xlabel("Singular value index")
            ax.set_ylabel("Singular value")
            return suggestion

        normalized = singular_values / singular_values[0]
        indices = np.arange(1, singular_values.size + 1)
        ax.semilogy(
            indices, normalized, marker="o", linewidth=1.5, label="Normalized singular values"
        )

        for cond in conditioning_lines:
            if cond is None or cond <= 0:
                continue
            ax.axhline(
                1.0 / cond, linestyle="--", linewidth=0.8, alpha=0.5, label=f"cond={cond:.0e}"
            )

        if fit is not None:
            ax.semilogy(
                indices,
                fit["fit_curve"],
                color="tab:green",
                linestyle="-.",
                linewidth=1.2,
                label="Leading log-fit",
            )
            ax.axvline(
                fit["suggested_index"] + 1,
                color="tab:red",
                linestyle=":",
                linewidth=1.2,
                label=f"turnoff idx={fit['suggested_index'] + 1}",
            )

        if suggestion is not None and suggestion > 0:
            ax.axhline(
                1.0 / suggestion,
                color="black",
                linestyle=":",
                linewidth=1.5,
                label=f"suggested={suggestion:.2e}",
            )

        ax.set_title("Normalized IM singular values")
        ax.set_xlabel("Singular value index")
        ax.set_ylabel("Singular value / max singular value")
        ax.legend(loc="best", fontsize="small")
        return suggestion

    def _compute_inverse_from_svd(self, matrix, method: str, conditioning, tikhonov_reg: float):
        matrix = np.asarray(matrix, dtype=np.float64)
        num_modes = matrix.shape[1]

        if matrix.size == 0:
            return (
                np.zeros((num_modes, matrix.shape[0]), dtype=self.cm.dtype),
                np.array([], dtype=np.float64),
                np.array([], dtype=bool),
            )

        U, singular_values, Vh = np.linalg.svd(matrix, full_matrices=False)
        if singular_values.size == 0 or singular_values[0] <= 0:
            return (
                np.zeros((num_modes, matrix.shape[0]), dtype=self.cm.dtype),
                singular_values,
                np.zeros_like(singular_values, dtype=bool),
            )

        # Rounding the IM to float32 perturbs its singular values by up to about
        # eps * ||IM||_F. Smaller ones are modes the sensor does not see, and
        # inverting them would multiply noise by a huge factor.
        floor = np.finfo(np.float32).eps * np.linalg.norm(singular_values)
        retained = singular_values > floor
        unseen = int(np.count_nonzero(~retained))
        if unseen:
            getattr(self, "logger", logger).warning(
                "The interaction matrix is rank deficient: left %s of %s singular values out of "
                "the control matrix (below float32 rounding); the sensor does not see those "
                "combinations of modes",
                unseen,
                singular_values.size,
            )
        if conditioning is not None:
            retained &= singular_values >= (singular_values[0] / conditioning)

        inverse_singular_values = np.zeros_like(singular_values)
        if method == "svd":
            inverse_singular_values[retained] = 1.0 / singular_values[retained]
        else:
            inverse_singular_values[retained] = singular_values[retained] / (
                singular_values[retained] ** 2 + tikhonov_reg**2
            )

        inverse = (Vh.T * inverse_singular_values) @ U.T
        return inverse.astype(self.cm.dtype, copy=False), singular_values, retained

    def compute_cm(self, method=None, num_dropped_modes=None, conditioning=None, tikhonov_reg=None):
        """
        Compute the control matrix from the interaction matrix.

        Parameters
        ----------
        method : str, optional
            Inversion method to use. Supported values are ``svd`` and
            ``tikhonov``. Defaults to the configured ``cm_method``.
        num_dropped_modes : int, optional
            Number of modal commands to suppress before inversion. Defaults to
            the configured ``num_dropped_modes``.
        conditioning : float, optional
            Optional target conditioning number. Singular values below
            ``max(s) / conditioning`` are discarded. Values below the rounding
            error of a float32 IM are always discarded, with a warning.
        tikhonov_reg : float, optional
            Tikhonov regularization strength used when ``method`` is
            ``tikhonov``. Defaults to the configured ``tikhonov_reg``.
        """
        component_logger = getattr(self, "logger", logger)
        try:
            method = self._validate_cm_method(self.cm_method if method is None else method)
            requested_dropped_modes = (
                self.num_dropped_modes if num_dropped_modes is None else int(num_dropped_modes)
            )
            requested_conditioning = self.conditioning if conditioning is None else conditioning
            requested_tikhonov = self.tikhonov_reg if tikhonov_reg is None else float(tikhonov_reg)

            if requested_conditioning is not None:
                requested_conditioning = float(requested_conditioning)
                if requested_conditioning <= 1:
                    raise ValueError("conditioning must be greater than 1 when provided")
            if not 0 <= requested_dropped_modes < self.num_modes:
                raise ValueError(
                    f"num_dropped_modes must be in [0, num_modes={self.num_modes}), "
                    f"got {requested_dropped_modes}"
                )
            if requested_tikhonov < 0:
                raise ValueError("tikhonov_reg must be non-negative")

            self.num_dropped_modes = requested_dropped_modes
            self.cm_method = method
            self.conditioning = requested_conditioning
            self.tikhonov_reg = requested_tikhonov
            self.num_active_modes = self.num_modes - self.num_dropped_modes
            record = getattr(self, "_pol_record", None)
            if record is not None and record.shape[1] != self.num_active_modes:
                # The controlled modes changed: the predictor must be refitted.
                self.configure_predictor(self._predictor_conf)
            active_im = self.im[:, : self.num_active_modes]
            inverse, singular_values, retained = self._compute_inverse_from_svd(
                active_im,
                method=self.cm_method,
                conditioning=self.conditioning,
                tikhonov_reg=self.tikhonov_reg,
            )

            self.cm[:, :] = 0
            self.cm[: self.num_active_modes, :] = inverse
            self.cm[self.num_active_modes :, :] = 0
            self._update_gain_matrix()
            # In the CM's dtype (an IM loaded from file or estimated by
            # DOCRIME may be float64), so the numba POL product types match.
            self.f_im = np.array(self.im, dtype=self.cm.dtype)
            self.f_im[:, self.num_active_modes :] = 0
            self.last_singular_values = singular_values
            self.last_retained_singular_mask = retained
            suggestion, fit = self._suggest_conditioning_from_singular_values(singular_values)
            self.last_suggested_conditioning = suggestion
            self.last_singular_value_fit = fit
            component_logger.info(
                "Computed control matrix method=%s active_modes=%s dropped_modes=%s conditioning=%s retained_singular_values=%s tikhonov_reg=%s",
                self.cm_method,
                self.num_active_modes,
                self.num_dropped_modes,
                self.conditioning,
                int(np.count_nonzero(retained)),
                self.tikhonov_reg,
            )
        except Exception:
            component_logger.exception("Failed to compute control matrix")
            raise
        return

    def update_correction_pol(
        self, correction=np.array([], dtype=np.float32), slopes=np.array([], dtype=np.float32)
    ):
        """
        Update the correction using pseudo open loop slopes.

        Parameters
        ----------
        correction : numpy.ndarray
            Current correction vector.
        slopes : numpy.ndarray
            Current slopes vector.

        Returns
        -------
        numpy.ndarray
            Updated correction vector.
        """
        # Compute POL Slopes s_{POL} = s_{RES} + im*c_{n-1}
        s_pol = slopes - self.f_im @ correction

        # Update Command Vector c_n = g*CM*s_{POL} + (1 − g) c_{n-1}  https://arxiv.org/pdf/1903.12124.pdf Eq 3
        gains = self.effective_gains.astype(np.asarray(correction).dtype, copy=False)
        if gains.size != np.size(correction):
            gains = self.gain
        return (1 - gains) * correction - np.dot(self.g_cm, s_pol)

    def warmup(self) -> None:
        """Compile (or load from the numba cache) the integrators' kernels.

        Runs at the end of ``__init__``, so the first iteration after
        :meth:`start` runs at steady-state speed instead of stalling while
        numba compiles (0.1 to 1 s, i.e. hundreds of frames at kHz rates).
        Each kernel runs once on zero scratch arrays with the shapes and
        dtypes of the hot path's buffers (the ``signal`` and ``wfc`` read
        buffers and the control matrices), so numba builds the same
        specialisation the integrators then call. Nothing is written to a
        stream and no loop state changes, so it is safe to call again.
        """

        component_logger = getattr(self, "logger", logger)
        start = time.perf_counter()
        signal = np.zeros_like(self._signal_buffer)
        wfc = np.zeros_like(self._wfc_buffer)
        scratch = np.zeros_like(self._correction_buffer)
        calls = (
            # standard_integrator and leaky_integrator
            (
                "leaky_integrator_numba",
                lambda: leaky_integrator_numba(
                    signal,
                    self.g_cm,
                    wfc.reshape(-1),
                    scratch,
                    np.float32(self.leaky_gain),
                    self.num_active_modes,
                ),
            ),
            # pid_integrator
            ("comp_correction", lambda: comp_correction(cm=self.cm, slopes=signal)),
            # pid_integrator_pol
            (
                "pseudo_open_loop_slopes",
                lambda: comp_correction(
                    cm=self.cm,
                    slopes=pseudo_open_loop_slopes(
                        signal, self.f_im, wfc.astype(self.f_im.dtype, copy=False)
                    ),
                ),
            ),
        )
        for name, call in calls:
            try:
                call()
            except Exception:
                component_logger.warning(
                    "Could not warm up %s; its first real call will compile it",
                    name,
                    exc_info=True,
                )
        component_logger.info("Warmed up loop kernels in %.3f s", time.perf_counter() - start)

    def _read_signal(self, out=None):
        """Read the next ``signal`` frame, or return ``None`` if there is no usable one.

        A frame holding a NaN or infinity is dropped and counted (see
        :meth:`safety_status`). The integrators take their state from the last
        correction, so using it once would leave every later correction
        non-finite.

        With the watchdog enabled, waiting longer than ``watchdog_timeout``
        for a new frame marks the input stale and applies
        ``watchdog_action`` (see :meth:`safety_status`); the integrator then
        skips this iteration. The next frame clears the stale state.
        """

        if self.watchdog_timeout is None:
            frame = self.read_stream("signal", out=out)
        else:
            try:
                frame = self.read_stream("signal", out=out, timeout=self.watchdog_timeout)
            except TimeoutError:
                self._on_input_stale()
                return None
            if self._stale_since is not None:
                self._on_input_recovered()
        if isinstance(frame, np.ndarray) and not np.isfinite(frame).all():
            self._on_nonfinite_signal(frame)
            return None
        self._signal_nonfinite = False
        return frame

    def _on_nonfinite_signal(self, frame):
        self._signal_nonfinite = True
        self._nonfinite_frames += 1
        now = time.monotonic()
        if now - self._last_nonfinite_warning > 10.0:
            self._last_nonfinite_warning = now
            getattr(self, "logger", logger).warning(
                "Skipped a signal frame with %s non-finite value(s) of %s (%s frames skipped so "
                "far); holding the last correction",
                int(np.count_nonzero(~np.isfinite(frame))),
                frame.size,
                self._nonfinite_frames,
            )

    def _on_input_stale(self):
        if self._stale_since is not None:
            return
        self._stale_since = time.time()
        self._stale_events += 1
        try:
            self._producer_alive = bool(self._stream_object("signal").producer_alive())
        except Exception:
            self._producer_alive = None
        cause = {True: "its producer is alive but stalled", False: "its producer has exited"}.get(
            self._producer_alive, "producer state unknown"
        )
        component_logger = getattr(self, "logger", logger)
        component_logger.warning(
            "Loop input 'signal' is stale: no frame for %.3g s (%s); watchdog action=%s",
            self.watchdog_timeout,
            cause,
            self.watchdog_action,
        )
        self._last_watchdog_action = self.watchdog_action
        if self.watchdog_action in ("open", "flatten"):
            self.stop()
        if self.watchdog_action == "flatten":
            try:
                self.flatten()
            except Exception:
                component_logger.exception("Watchdog failed to flatten the corrector")

    def _on_input_recovered(self):
        stale_for = time.time() - self._stale_since
        self._stale_since = None
        self._producer_alive = None
        getattr(self, "logger", logger).info(
            "Loop input 'signal' recovered after %.3g s", stale_for
        )

    def safety_status(self) -> dict:
        """Return the watchdog and input state for manager status and the GUI.

        ``nonfinite_frames`` counts the ``signal`` frames skipped because they
        held a NaN or infinity. ``alerts`` lists human-readable problems (empty when healthy).
        """

        stale = self._stale_since is not None
        alerts = []
        if stale:
            detail = {True: "producer stalled", False: "producer exited"}.get(
                self._producer_alive, "no new frames"
            )
            alerts.append(
                f"signal stale for {time.time() - self._stale_since:.1f} s ({detail}); "
                f"action={self.watchdog_action}"
            )
        if self._signal_nonfinite:
            alerts.append(
                f"signal has non-finite values; correction held "
                f"({self._nonfinite_frames} frames skipped)"
            )
        return {
            "watchdog_timeout": self.watchdog_timeout,
            "watchdog_action": self.watchdog_action,
            "input_stale": stale,
            "stale_since": self._stale_since,
            "stale_events": self._stale_events,
            "producer_alive": self._producer_alive,
            "last_action": self._last_watchdog_action,
            "nonfinite_frames": self._nonfinite_frames,
            "alerts": alerts,
        }

    def configure_predictor(self, predictor_conf=None):
        """Set up predictive control from a ``predictor`` config mapping.

        Builds an unfitted predictor. Until :meth:`fit_predictor` runs,
        :meth:`predictive_integrator` blends with the loop ``gain``, which makes
        it a delay-aware pseudo open-loop integrator, while it records POL data
        for the fit.
        """

        from pyrtc.predictive import make_predictor

        conf = dict(predictor_conf or {})
        self.predictor_delay = int(conf.get("delay_frames", 2))
        if self.predictor_delay < 1:
            raise ValueError("predictor.delay_frames must be >= 1")
        conf.setdefault("horizon", self.predictor_delay)
        self.predictor_gain = float(conf.get("gain", 1.0))
        if not 0 < self.predictor_gain <= 1:
            raise ValueError("predictor.gain must be in (0, 1]")
        fit_frames = int(conf.get("fit_frames", 4096))
        if fit_frames < 64:
            raise ValueError("predictor.fit_frames must be >= 64")
        num_active = int(self.num_active_modes)
        self._predictor_conf = conf
        self.predictor = make_predictor(conf, num_active)
        self.predictor_fitted = False
        self._pol_record = np.zeros((fit_frames, num_active))
        self._pol_count = 0
        self._sent_commands = deque(maxlen=self.predictor_delay)

    def recorded_pol(self) -> np.ndarray:
        """Return the recorded pseudo open-loop modes, oldest first."""

        size = self._pol_record.shape[0]
        count = min(self._pol_count, size)
        if self._pol_count <= size:
            return self._pol_record[:count].copy()
        start = self._pol_count % size
        return np.concatenate((self._pol_record[start:], self._pol_record[:start]))

    def fit_predictor(self, pol_history=None):
        """Fit the predictor and switch :meth:`predictive_integrator` to it.

        ``pol_history`` defaults to the POL modes recorded while the loop ran
        :meth:`predictive_integrator`. A new predictor is built, fitted, and
        warmed up on the latest data, then swapped in as one object, so a
        running loop never sees a half-fitted model. Returns the predictor.
        """

        from pyrtc.predictive import make_predictor

        history = self.recorded_pol() if pol_history is None else np.asarray(pol_history)
        predictor = make_predictor(self._predictor_conf, int(self.num_active_modes))
        predictor.fit(history)
        for pol in history[-64:]:
            predictor.update(pol)
        self.predictor = predictor
        self.predictor_fitted = True
        getattr(self, "logger", logger).info(
            "Fitted %s predictor on %s POL frames", predictor.name, len(history)
        )
        return predictor

    def predictive_integrator(self):
        """Predictive control step (see :mod:`pyrtc.predictive`).

        Estimates each mode's pseudo open-loop disturbance, ``cm @ signal``
        minus the command that was on the corrector during the exposure (the
        one sent ``delay_frames`` iterations ago). The predictor forecasts it
        ``horizon`` frames ahead, and the command moves towards cancelling
        that forecast: ``c = (1 - g) c + g (-prediction)``.
        """

        slopes = self._read_signal(out=self._signal_buffer)
        if slopes is None:
            return
        num_active = int(self.num_active_modes)
        current = self.read_stream("wfc", block=False, out=self._wfc_buffer).reshape(-1)
        residual = self.cm[:num_active] @ slopes
        sent = self._sent_commands
        applied = sent[0] if len(sent) == sent.maxlen else current[:num_active]
        pol = residual - applied
        self._pol_record[self._pol_count % self._pol_record.shape[0]] = pol
        self._pol_count += 1

        predictor = self.predictor
        predictor.update(pol)
        prediction = predictor.predict()
        gain = self.predictor_gain if self.predictor_fitted else self.gain
        new_correction = np.zeros_like(current)
        new_correction[:num_active] = (1 - gain) * current[:num_active] - gain * prediction
        new_correction = self._limit_correction(new_correction)
        self.send_to_wfc(new_correction, slopes=slopes)
        sent.append(new_correction[:num_active].copy())

    def standard_integrator_pol(self):
        """
        Standard integrator using the pseudo open loop slopes.
        """
        residual_slopes = self._read_signal(out=self._signal_buffer)
        if residual_slopes is None:
            return
        current_correction = self.read_stream("wfc", block=False, out=self._wfc_buffer)

        new_correction = self.update_correction_pol(
            correction=current_correction, slopes=residual_slopes
        )
        new_correction[self.num_active_modes :] = 0
        self.send_to_wfc(self._limit_correction(new_correction), slopes=residual_slopes)

        return

    def standard_integrator(self):
        """
        Standard integrator.
        """
        slopes = self._read_signal(out=self._signal_buffer)
        if slopes is None:
            return
        new_correction = leaky_integrator_numba(
            slopes,
            self.g_cm,
            self.read_stream("wfc", block=False, out=self._wfc_buffer).reshape(-1),
            self._correction_buffer,
            np.float32(0),  # No leak
            self.num_active_modes,
        )
        self.send_to_wfc(self._limit_correction(new_correction), slopes=slopes)
        return

    def leaky_integrator(self):
        """
        Leaky integrator.
        """
        slopes = self._read_signal(out=self._signal_buffer)
        if slopes is None:
            return
        new_correction = leaky_integrator_numba(
            slopes,
            self.g_cm,
            self.read_stream("wfc", block=False, out=self._wfc_buffer).reshape(-1),
            self._correction_buffer,
            np.float32(self.leaky_gain),
            self.num_active_modes,
        )
        self.send_to_wfc(self._limit_correction(new_correction), slopes=slopes)
        return

    def pid_integrator_pol(self):
        """
        PID integrator using the pseudo-open loop slopes.

        The error of each controlled mode is its command minus the one that
        would cancel the pseudo open-loop disturbance, so P, I and D all act on
        an error that goes to zero. With ``i_gain`` and ``d_gain`` at 0 this is
        :meth:`standard_integrator_pol` with gain ``p_gain``. As there,
        ``leaky_gain`` does not apply.
        """
        slopes = self._read_signal(out=self._signal_buffer)
        if slopes is None:
            return
        correction = self.read_stream("wfc", block=False, out=self._wfc_buffer)
        # numba, like comp_correction: one BLAS per frame (#158).
        pol_slopes = pseudo_open_loop_slopes(
            slopes, self.f_im, correction.astype(self.f_im.dtype, copy=False)
        )
        return self.pid_integrator(slopes=pol_slopes, correction=correction, pol=True)

    def pid_integrator(self, slopes=None, correction=None, pol=False):
        """
        PID integrator.

        Parameters
        ----------
        slopes : numpy.ndarray, optional
            Current slopes vector. If not provided, reads from shared memory.
        correction : numpy.ndarray, optional
            Current correction vector. If not provided, reads from shared memory.
        pol : bool, optional
            Whether ``slopes`` are pseudo open-loop slopes (see
            :meth:`pid_integrator_pol`). Default is False.
        """
        if slopes is None:
            slopes = self._read_signal()
            if slopes is None:
                return
        if correction is None:
            correction = self.read_stream("wfc", block=False)

        # Compute raw error term (numba accelerated)
        wf_error = comp_correction(cm=self.cm, slopes=slopes)
        leak = self.leaky_gain
        if pol:
            # ``wf_error`` is the whole disturbance here, not what is left of it
            # after the correction. Integrating it would ramp without bound.
            wf_error = wf_error + correction
            leak = 0.0
        derivative = wf_error - self.previous_wf_error

        # Apply low-pass filter to the derivative to reduce noise
        derivative = (
            self.derivative_filter * derivative
            + (1 - self.derivative_filter) * self.previous_derivative
        )

        # Update integral (anti-windup: conditional integration). A mode stops
        # integrating only while its last output was at a limit and its error
        # would push it further, so it recovers when the error reverses.
        push = self.i_gain * wf_error
        saturated = ((self.control_output >= self.control_limits[1]) & (push > 0)) | (
            (self.control_output <= self.control_limits[0]) & (push < 0)
        )
        self.integral = np.clip(
            np.where(saturated, self.integral, self.integral + wf_error), *self.integral_limits
        )

        # Calculate PID output
        control_output = (
            self.p_gain * wf_error + self.i_gain * self.integral + self.d_gain * derivative
        )

        control_output = np.clip(control_output, *self.control_limits)

        # Get new correction vector from the control output
        new_correction = (
            1 - leak
        ) * correction - control_output  # Negative control direction is convention for pyrtc

        # Remove anything in non-corrected modes (might be redundant)
        new_correction[self.num_active_modes :] = 0

        # Clip correction (force the loop to not over correct a mode)
        new_correction = self._limit_correction(new_correction)

        # Apply new correction to mirror
        self.send_to_wfc(new_correction, slopes=slopes)

        # Save state for next iteration
        self.previous_wf_error = wf_error
        self.previous_derivative = derivative
        self.control_output = control_output

        return

    def send_to_wfc(self, correction, slopes=None):
        # Get an initial slope reading to set shapes
        correction = correction.reshape(self.flat.shape)
        if self.cl_docrime and isinstance(slopes, np.ndarray):
            slopes = slopes.reshape(slopes.size, 1)
            # Compute new random shape
            rand_shape = (
                np.random.uniform(-self.poke_amp, self.poke_amp, correction.size)
                .astype(self.docrime_buffer[0].dtype)
                .reshape(self.docrime_buffer[0].shape)
            )

            unperturbed = correction.copy()
            unperturbed[self.num_active_modes :] = 0

            rand_shape = rand_shape.astype(correction.dtype).reshape(correction.shape)

            # Only add randomness to active modes, otherwise it will build up
            if self.num_active_modes > 0:
                correction[: self.num_active_modes] += rand_shape[: self.num_active_modes]
                correction[self.num_active_modes :] = rand_shape[self.num_active_modes :]
            else:
                correction = rand_shape

            if self._correction_limits is not None:
                correction = self._limit_correction(correction)
                # Correlate with the perturbation that is left after clipping.
                rand_shape = correction - unperturbed

            # Adds to end of buffer (i.e. pos -1)
            add_to_buffer(self.docrime_buffer, rand_shape.reshape(self.docrime_buffer[0].shape))

            # Send our new pertubation to the WFC
            self.write_stream("wfc", correction)

            # Correlate Current response with old correction by delay time
            self.docrime_cross += slopes @ self.docrime_buffer[0].T
            self.docrime_auto += self.docrime_buffer[0] @ self.docrime_buffer[0].T

            self.num_iters_dc += 1

        else:
            self.write_stream("wfc", correction)
        return

    def start_closed_loop_docrime(self):
        """
        Start measuring the interaction matrix while the loop runs.

        Clears any earlier measurement. From then on every correction carries a
        random perturbation of up to +/-``poke_amp`` per mode, within
        ``absolute_limits``, and each signal frame is correlated with the
        perturbation sent ``delay`` frames earlier (0: the round trip measured
        by :meth:`check_round_trip`). Call :meth:`solve_docrime` once enough
        frames have passed, and :meth:`stop_closed_loop_docrime` to end it.
        """

        if self.poke_amp <= 0:
            raise ValueError("poke_amp must be positive for closed-loop DOCRIME")
        self.cl_docrime = False
        self.docrime_buffer = np.zeros(
            (1 + self._docrime_lag(), self.num_modes, 1), dtype=self.wfc_dtype
        )
        self.docrime_cross = np.zeros((self.signal_size, self.num_modes), dtype=np.float64)
        self.docrime_auto = np.zeros((self.num_modes, self.num_modes), dtype=np.float64)
        self.num_iters_dc = 0
        self.cl_docrime = True

    def stop_closed_loop_docrime(self):
        """Stop perturbing the corrections. The measurement is kept for :meth:`solve_docrime`."""

        self.cl_docrime = False

    def solve_docrime(self):
        """
        Solve the closed-loop DOCRIME measurement for the interaction matrix.

        The result is kept on ``cl_dcim`` and returned; the loop keeps using
        its current matrices. With an ``im_file`` configured it is also saved
        next to it, as ``<im_file>_CL_docrime``, for :meth:`load_im`.
        """

        component_logger = getattr(self, "logger", logger)
        try:
            if self.num_iters_dc < 1:
                raise RuntimeError(
                    "No closed-loop DOCRIME frames recorded; call start_closed_loop_docrime() "
                    "and run the loop first"
                )
            self.cl_dcim = (self.docrime_cross / self.num_iters_dc) @ np.linalg.inv(
                self.docrime_auto / self.num_iters_dc
            )
            if self.im_file:
                tmp_file_path = get_tmp_filepath(self.im_file, unique_str="CL_docrime")
                component_logger.info("Saving DOCRIME matrix to %s", tmp_file_path)
                save_calibration(tmp_file_path, self.cl_dcim, "interaction_matrix")
        except Exception:
            component_logger.exception("Failed to solve DOCRIME interaction matrix")
            raise

        return self.cl_dcim

    def plot_im(self):
        """Plot the interaction matrix. Returns the figure (not shown)."""
        fig, ax = pyplot().subplots()
        im = ax.imshow(self.im, cmap="inferno", aspect="auto")
        fig.colorbar(im, ax=ax)
        return fig


if __name__ == "__main__":
    launch_component(Loop, "loop", start=False)
