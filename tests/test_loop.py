import importlib
import time

import numpy as np
import pyshmem
import pytest

from testsupport import bare_component, private_stream

loop_mod = importlib.import_module("pyrtc.loop")


def test_loop_helper_functions(monkeypatch):
    slopes = np.array([1.0, 2.0], dtype=np.float32)
    cm = np.eye(2, dtype=np.float32)
    old = np.array([0.5, 0.5], dtype=np.float32)
    correction = np.zeros(2, dtype=np.float32)

    out = loop_mod.leaky_integrator_numba(slopes, cm, old, correction, np.float32(0.1), 1)
    assert out.shape == (2,)
    assert out is correction

    assert np.array_equal(loop_mod.comp_correction(cm, slopes), slopes)
    f_im = np.array([[1.0, 0.0], [2.0, 1.0]], dtype=np.float32)
    pol = loop_mod.pseudo_open_loop_slopes(slopes, f_im, old)
    np.testing.assert_allclose(pol, slopes - f_im @ old)

    monkeypatch.setattr(loop_mod, "gpu_torch_available", lambda: False)
    try:
        loop_mod.leak_integrator_gpu(slopes, cm, old, 0.1, 1)
        assert False
    except ImportError:
        assert True


def _integrator_case(num_modes=4, num_slopes=6, seed=0):
    rng = np.random.default_rng(seed)
    slopes = rng.standard_normal(num_slopes).astype(np.float32)
    recon = rng.standard_normal((num_modes, num_slopes)).astype(np.float32)
    old = rng.standard_normal(num_modes).astype(np.float32)
    return slopes, recon, old


@pytest.mark.parametrize("dropped", [0, 1, 3])
def test_leaky_integrator_controls_only_active_modes(dropped):
    slopes, recon, old = _integrator_case()
    num_active = recon.shape[0] - dropped
    leak = np.float32(0.1)
    expected = (1 - leak) * old - recon @ slopes
    expected[num_active:] = 0

    out = loop_mod.leaky_integrator_numba(slopes, recon, old, np.empty_like(old), leak, num_active)

    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_leaky_integrator_never_writes_past_the_correction_buffer():
    slopes, recon, old = _integrator_case()
    backing = np.full(recon.shape[0] + 1, 123.0, dtype=np.float32)
    correction = backing[: recon.shape[0]]

    loop_mod.leaky_integrator_numba(slopes, recon, old, correction, np.float32(0), recon.shape[0])

    assert backing[-1] == 123.0


@pytest.mark.gpu
@pytest.mark.skipif(not pyshmem.gpu_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dropped", [0, 2])
def test_gpu_integrator_matches_cpu(dropped):
    import torch

    slopes, recon, old = _integrator_case()
    num_active = recon.shape[0] - dropped
    cpu = loop_mod.leaky_integrator_numba(
        slopes, recon, old, np.empty_like(old), np.float32(0.05), num_active
    )
    gpu = loop_mod.leak_integrator_gpu(
        slopes, torch.as_tensor(recon, device="cuda"), old, 0.05, num_active
    )

    np.testing.assert_allclose(gpu, cpu, rtol=1e-4, atol=1e-5)


def test_loop_methods_without_full_init(tmp_path):
    loop = bare_component(loop_mod.Loop)
    loop.num_modes = 4
    loop.num_dropped_modes = 1
    loop.num_active_modes = 3
    loop.cm_method = "svd"
    loop.conditioning = None
    loop.tikhonov_reg = 0.0
    loop.last_singular_values = np.array([], dtype=np.float64)
    loop.last_retained_singular_mask = np.array([], dtype=bool)
    loop.last_suggested_conditioning = None
    loop.last_singular_value_fit = None
    loop.im = np.random.RandomState(0).randn(6, 4).astype(np.float32)
    loop.cm = np.zeros((4, 6), dtype=np.float32)
    loop.gain = 0.2
    loop.compute_cm()
    assert loop.cm.shape == (4, 6)

    loop.compute_cm(conditioning=10.0)
    assert loop.conditioning == 10.0
    assert loop.last_singular_values.size == min(loop.im[:, : loop.num_active_modes].shape)

    loop.compute_cm(method="tikhonov", conditioning=10.0, tikhonov_reg=0.05)
    assert loop.cm_method == "tikhonov"
    assert np.isclose(loop.tikhonov_reg, 0.05)

    suggestion = loop.suggest_conditioning_number()
    assert suggestion is None or suggestion >= 1.0
    if suggestion is not None:
        assert loop.last_singular_value_fit is not None
        assert "fit_curve" in loop.last_singular_value_fit

    plotted = loop.plot_singular_values()
    assert plotted is None or plotted >= 1.0

    loop.set_gain(0.5)
    assert np.allclose(loop.g_cm, 0.5 * loop.cm)

    loop.gain = 0.3
    assert np.allclose(loop.g_cm, 0.3 * loop.cm)

    loop.im_file = str(tmp_path / "im.npy")
    loop.save_im()
    loop.im = np.zeros_like(loop.im)
    loop.load_im()
    assert np.any(loop.im != 0)

    loop.f_im = np.copy(loop.im)
    correction = np.ones(4, dtype=np.float32)
    slopes = np.ones(6, dtype=np.float32)
    upd = loop.update_correction_pol(correction, slopes)
    assert upd.shape == (4,)

    # pid integrator path
    loop.cm = np.eye(4, 6, dtype=np.float32)
    loop.leaky_gain = 0.0
    loop.control_limits = [-1.0, 1.0]
    loop.integral_limits = [-5.0, 5.0]
    loop.absolute_limits = [-2.0, 2.0]
    loop.p_gain = 0.1
    loop.i_gain = 0.01
    loop.d_gain = 0.01
    loop.derivative_filter = 0.5
    loop.previous_wf_error = np.zeros(4, dtype=np.float32)
    loop.previous_derivative = np.zeros(4, dtype=np.float32)
    loop.control_output = np.zeros(4, dtype=np.float32)
    loop.integral = np.zeros(4, dtype=np.float32)
    loop.send_to_wfc = lambda correction, slopes=None: setattr(loop, "_sent", correction)
    loop.num_active_modes = 3
    loop.pid_integrator(
        slopes=np.ones(6, dtype=np.float32), correction=np.zeros(4, dtype=np.float32)
    )
    assert hasattr(loop, "_sent")

    # send_to_wfc branch with CL DOCRIME
    loop.wfc_shm = private_stream("wfc", (4,), np.float32)
    loop.register_output_stream("wfc", loop.wfc_shm)
    loop.flat = np.zeros(4, dtype=np.float32)
    loop.cl_docrime = True
    loop.poke_amp = 0.1
    loop.docrime_buffer = np.zeros((2, 4, 1), dtype=np.float32)
    loop.docrime_cross = np.zeros((6, 4), dtype=np.float32)
    loop.docrime_auto = np.zeros((4, 4), dtype=np.float32)
    loop.num_iters_dc = 0
    loop.num_active_modes = 3
    loop.send_to_wfc = loop_mod.Loop.send_to_wfc.__get__(loop, loop_mod.Loop)
    loop.send_to_wfc(np.zeros(4, dtype=np.float32), slopes=np.ones(6, dtype=np.float32))
    assert loop.num_iters_dc == 1

    loop.im_file = str(tmp_path / "im.npy")
    loop.docrime_auto = np.eye(4, dtype=np.float32)
    loop.docrime_cross = np.ones((6, 4), dtype=np.float32)
    loop.solve_docrime()


def test_standard_integrator_uses_nonblocking_wfc_read():
    loop = bare_component(loop_mod.Loop)
    loop.g_cm = np.eye(4, dtype=np.float32) * 0.25
    loop._correction_buffer = np.zeros(4, dtype=np.float32)
    loop.num_active_modes = 3

    sent = {}
    loop.signal_shm = private_stream("signal", (4,), np.float32)
    loop.wfc_shm = private_stream("wfc", (4,), np.float32)
    loop.register_input_stream("signal", loop.signal_shm)
    loop.register_output_stream("wfc", loop.wfc_shm)
    loop.signal_shm.write(np.ones(4, dtype=np.float32))
    loop._signal_buffer = np.empty(4, dtype=np.float32)
    loop._wfc_buffer = np.empty(4, dtype=np.float32)
    loop.send_to_wfc = lambda correction, slopes=None: sent.setdefault(
        "correction", correction.copy()
    )

    loop.standard_integrator()

    assert "correction" in sent
    assert np.max(np.abs(sent["correction"])) > 0

    # A second iteration must only wait on the signal: wfc is never rewritten
    # here, so a blocking wfc read would hang.
    loop.signal_shm.write(np.ones(4, dtype=np.float32))
    sent.clear()
    loop.standard_integrator()
    assert "correction" in sent


@pytest.mark.parametrize("clear", [("flatten",), ("start",), ("flatten", "start")])
def test_flatten_and_start_clear_the_pid_state(clear):
    """An old integral must not push the corrector after a flatten or a restart."""
    signal, wfc = private_stream("signal", (2,), "f4"), private_stream("wfc", (2,), "f4")
    signal.write(np.zeros(2, dtype=np.float32))
    wfc.write(np.zeros(2, dtype=np.float32))
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "functions": [],
            "p_gain": 0.2,
            "i_gain": 0.1,
            "d_gain": 0.3,
        }
    )
    try:
        loop.im = np.eye(2, dtype=np.float32)
        loop.compute_cm()
        loop.start()
        held = _iterate(loop, "pid_integrator", [1.0, -1.0], frames=20)
        assert np.any(loop.integral != 0)
        loop.start()  # already running: must not disturb the loop
        assert np.any(loop.integral != 0)
        loop.stop()
        for method in clear:
            getattr(loop, method)()
        start = np.zeros(2) if "flatten" in clear else held
        after = _iterate(loop, "pid_integrator", [0.0, 0.0], frames=5)
        assert np.allclose(after, start)
    finally:
        loop.close()


def test_flatten_and_start_forget_the_sent_commands():
    """``predictive_integrator`` must not subtract a command from before the flatten."""
    signal, wfc = private_stream("signal", (2,), "f4"), private_stream("wfc", (2,), "f4")
    signal.write(np.zeros(2, dtype=np.float32))
    wfc.write(np.zeros(2, dtype=np.float32))
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "functions": [],
            "gain": 0.5,
        }
    )
    try:
        loop.im = np.eye(2, dtype=np.float32)
        loop.compute_cm()
        _iterate(loop, "predictive_integrator", [1.0, 1.0], frames=5)
        loop.flatten()
        _iterate(loop, "predictive_integrator", [1.0, 1.0])
        assert np.allclose(loop.recorded_pol()[-1], 1.0)  # signal minus a flat corrector
    finally:
        loop.close()


def test_loop_compute_cm_zero_matrix_without_failure():
    loop = bare_component(loop_mod.Loop)
    loop.num_modes = 3
    loop.num_dropped_modes = 0
    loop.num_active_modes = 3
    loop.cm_method = "svd"
    loop.conditioning = None
    loop.tikhonov_reg = 0.0
    loop.last_singular_value_fit = None
    loop.im = np.zeros((5, 3), dtype=np.float32)
    loop.cm = np.zeros((3, 5), dtype=np.float32)
    loop.gain = 0.1

    loop.compute_cm()

    assert np.allclose(loop.cm, 0.0)
    assert loop.last_singular_values.size == 3


def _blind_im(kind, num_signals=20, num_modes=6):
    im = np.random.default_rng(0).normal(size=(num_signals, num_modes))
    if kind == "duplicate":
        im[:, 5] = im[:, 4]
    else:  # piston on a zonal basis: pushing every actuator gives no signal
        im -= im.mean(axis=1, keepdims=True)
    return im.astype(np.float32)


@pytest.mark.parametrize("method", ["svd", "tikhonov"])
@pytest.mark.parametrize("kind", ["duplicate", "piston"])
def test_control_matrix_ignores_modes_the_sensor_does_not_see(kind, method, caplog):
    loop = _streamed_loop(num_modes=6)
    loop.num_dropped_modes = 0
    loop.conditioning = None
    loop.im = _blind_im(kind)
    loop.cm = np.zeros((6, 20), dtype=np.float32)
    try:
        loop.compute_cm(method=method, conditioning=None, tikhonov_reg=0.0)
        expected = np.linalg.pinv(loop.im.astype(np.float64), rcond=1e-5)
        assert np.allclose(loop.cm, expected, atol=1e-5)
        assert int(np.count_nonzero(~loop.last_retained_singular_mask)) == 1
        assert "left 1 of 6 singular values out" in caplog.text
    finally:
        loop.close()


def test_loop_stays_bounded_with_an_unseen_mode():
    """Closed loop on a piston-blind sensor with noise: piston must not run away."""
    true_im = _blind_im("piston")
    signal, wfc = private_stream("signal", (20,), "f4"), private_stream("wfc", (6,), "f4")
    signal.write(np.zeros(20, dtype=np.float32))
    wfc.write(np.zeros(6, dtype=np.float32))
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "gain": 0.3,
            "functions": [],
        }
    )
    rng = np.random.default_rng(1)
    aberration = np.array([0.5, -0.3, 0.1, 0.2, -0.4, 0.3])
    try:
        loop.im = true_im
        loop.compute_cm()
        for _ in range(200):
            residual = true_im @ (aberration + wfc.read()) + rng.normal(0, 1e-3, 20)
            signal.write(residual.astype(np.float32))
            loop.standard_integrator()
        seen = aberration - aberration.mean()
        assert np.allclose(wfc.read(), -seen, atol=0.01)
    finally:
        loop.close()


def test_a_poorly_conditioned_but_seen_mode_is_kept(caplog):
    u, _, vt = np.linalg.svd(np.random.default_rng(0).normal(size=(2000, 50)), full_matrices=False)
    loop = bare_component(loop_mod.Loop)
    loop.cm = np.zeros((50, 2000), dtype=np.float32)
    im = ((u * np.geomspace(1.0, 1e-4, 50)) @ vt).astype(np.float32)
    _, _, retained = loop._compute_inverse_from_svd(im, "svd", None, 0.0)
    assert retained.all() and "rank deficient" not in caplog.text


def test_conditioning_suggestion_tracks_knee():
    singular_values = np.array([1.0, 0.5, 0.25, 0.125, 1e-3, 5e-4], dtype=np.float64)

    suggestion, fit = loop_mod.Loop._suggest_conditioning_from_singular_values(singular_values)

    assert suggestion is not None
    assert fit is not None
    assert fit["suggested_index"] == 4
    assert np.isclose(suggestion, 1.0 / singular_values[4])


# --- Interaction-matrix calibration (#87 round-trip check, #102 Hadamard) ---


class _FakeAOSystem:
    """Corrector + sensor stand-in on real pyshmem streams.

    A background thread publishes ``signal = true_im @ applied + noise`` at a
    fixed frame period, stamped with frame ids. ``applied`` is the latest
    ``wfc`` command, except that commands are ignored until ``startup_delay``
    seconds after :meth:`start` (like a corrector whose worker is still
    JIT-compiling) and reach the signal ``lag_frames`` frames late (a deeper
    pipeline). With ``respond=False`` commands never land.
    """

    def __init__(
        self,
        true_im,
        *,
        frame_period=2e-3,
        startup_delay=0.0,
        lag_frames=0,
        noise=0.0,
        respond=True,
        seed=0,
    ):
        import collections
        import threading

        self.true_im = np.asarray(true_im, dtype=np.float32)
        num_signals, num_modes = self.true_im.shape
        self.wfc = private_stream("wfc", (num_modes,), np.float32)
        self.signal = private_stream("signal", (num_signals,), np.float32)
        self.frame_period = frame_period
        self.startup_delay = startup_delay
        self.noise = noise
        self.respond = respond
        self.rng = np.random.default_rng(seed)
        self.pending = collections.deque(
            [np.zeros(num_modes, dtype=np.float32)] * (lag_frames + 1), maxlen=lag_frames + 1
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def loop_config(self, **overrides):
        conf = {
            "input_streams": {"signal": self.signal.name},
            "output_streams": {"wfc": self.wfc.name},
            "poke_amp": 0.1,
            "num_iters_im": 2,
            "im_timeout": 10.0,
        }
        conf.update(overrides)
        return conf

    def start(self):
        self._start_time = time.monotonic()
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _run(self):
        frame_id = 0
        while not self._stop.is_set():
            time.sleep(self.frame_period)
            live = time.monotonic() - self._start_time >= self.startup_delay
            if self.respond and live:
                self.pending.append(np.array(self.wfc.read(), dtype=np.float32))
            applied = self.pending[0]
            frame = self.true_im @ applied
            if self.noise > 0:
                frame = frame + self.rng.normal(0.0, self.noise, frame.shape)
            frame_id += 1
            self.signal.write(frame.astype(np.float32), frame_id=frame_id)


def _true_im(num_signals=12, num_modes=6, seed=87):
    return np.random.default_rng(seed).normal(size=(num_signals, num_modes)).astype(np.float32)


@pytest.fixture
def fake_ao_system():
    systems = []

    def _make(*args, **kwargs):
        system = _FakeAOSystem(*args, **kwargs)
        systems.append(system)
        return system

    yield _make
    for system in systems:
        system.stop()


def test_cold_start_im_matches_warm_im(fake_ao_system):
    true_im = _true_im()
    system = fake_ao_system(true_im, startup_delay=0.5).start()
    loop = loop_mod.Loop(system.loop_config())

    loop.compute_im()  # cold: the corrector ignores commands for 0.5 s
    cold = loop.im.copy()
    loop.compute_im()  # warm
    warm = loop.im.copy()

    np.testing.assert_allclose(cold, true_im, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(cold, warm, rtol=1e-4, atol=1e-5)
    assert loop.last_round_trip_frames >= 1
    # compute_im leaves the corrector flat.
    assert np.array_equal(system.wfc.read(), np.zeros(true_im.shape[1], dtype=np.float32))


def test_cold_start_without_round_trip_check_loses_leading_columns(fake_ao_system):
    """The failure #87 fixes: calibrating before commands land zeroes columns."""
    true_im = _true_im()
    system = fake_ao_system(true_im, startup_delay=0.5, frame_period=5e-3).start()
    loop = loop_mod.Loop(system.loop_config(im_round_trip_check=False))

    loop.compute_im()

    assert np.allclose(loop.im[:, 0], 0.0)
    assert not np.allclose(loop.im, true_im, atol=1e-3)


def test_round_trip_check_times_out_with_a_clear_error(fake_ao_system):
    system = fake_ao_system(_true_im(), respond=False).start()
    loop = loop_mod.Loop(system.loop_config())

    with pytest.raises(TimeoutError, match="poke_amp"):
        loop.check_round_trip(timeout=0.5)
    loop.im_timeout = 0.5
    with pytest.raises(TimeoutError, match="DM round-trip check"):
        loop.compute_im()  # im_round_trip_check defaults to on


def test_round_trip_check_tolerates_sensor_noise(fake_ao_system):
    true_im = _true_im()
    system = fake_ao_system(true_im, noise=0.02).start()
    loop = loop_mod.Loop(system.loop_config())

    assert loop.check_round_trip(timeout=10.0) >= 1


def test_settle_frames_cover_pipeline_lag(fake_ao_system, caplog):
    true_im = _true_im()
    system = fake_ao_system(true_im, lag_frames=3).start()
    loop = loop_mod.Loop(system.loop_config())

    # The measured round trip sets how many frames to discard after each poke,
    # so a slow pipeline still calibrates correctly with the default settings.
    with caplog.at_level("INFO", logger="pyrtc"):
        loop.compute_im()
    assert "discarding" in caplog.text
    np.testing.assert_allclose(loop.im, true_im, rtol=1e-4, atol=1e-5)
    assert loop._active_settle_frames is None

    # Without the round-trip check, one settle frame is not enough for the lag.
    loop.compute_im(round_trip_check=False)
    assert not np.allclose(loop.im, true_im, atol=1e-3)

    loop.im_settle_frames = 5
    loop.compute_im(round_trip_check=False)
    np.testing.assert_allclose(loop.im, true_im, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("method", ["push-pull", "hadamard"])
@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_late_pokes_are_measured_again(method, noise, monkeypatch, caplog):
    """A poke the corrector applies too late must not corrupt the IM (#248)."""
    true_im = _true_im(num_signals=30, num_modes=8)
    loop, _ = _synchronous_loop(true_im, noise=noise, num_iters_im=3, method=method)
    send = loop.send_to_wfc
    late, sent = {3, 8, 13}, []  # a pull, a push and another pull
    applied_late = []

    def send_to_wfc(correction, **kwargs):
        sent.append(1)
        if len(sent) - 1 in late:
            applied_late.append(np.array(correction))
            return  # the frames of this poke still show the previous one
        send(correction, **kwargs)

    monkeypatch.setattr(loop, "send_to_wfc", send_to_wfc)
    with caplog.at_level("WARNING", logger="pyrtc"):
        (loop.hadamard_im if method == "hadamard" else loop.push_pull_im)()

    assert len(applied_late) == 3
    tolerance = 1e-4 if noise == 0 else 6 * noise / loop.poke_amp / np.sqrt(3)
    np.testing.assert_allclose(loop.im, true_im, atol=tolerance)
    assert "3 of 8 calibration pokes" in caplog.text


def test_a_nonlinear_mode_is_not_mistaken_for_a_late_poke(monkeypatch, caplog):
    """A push-pull asymmetry that repeats is the sensor's, not a late frame."""
    true_im = _true_im(num_signals=30, num_modes=8)
    loop, _ = _synchronous_loop(true_im)
    curvature = np.zeros(30)
    curvature[:5] = 50.0
    linear, last = loop._next_signal, {}
    send = loop.send_to_wfc
    monkeypatch.setattr(
        loop, "send_to_wfc", lambda c, **kw: (last.update(c=np.array(c)), send(c, **kw))
    )
    monkeypatch.setattr(
        loop,
        "_next_signal",
        lambda *a, **kw: linear(*a, **kw) + curvature * last["c"].ravel()[2] ** 2,
    )
    with caplog.at_level("WARNING", logger="pyrtc"):
        loop.push_pull_im()
    np.testing.assert_allclose(loop.im, true_im, atol=1e-4)
    assert "calibration pokes" not in caplog.text.lower()


def _synchronous_loop(true_im, *, noise=0.0, num_iters_im=1, seed=0, method="push-pull"):
    """A Loop whose signal is computed on read from the last command (no threads)."""
    rng = np.random.default_rng(seed)
    num_signals, num_modes = true_im.shape
    loop = loop_mod.Loop.__new__(loop_mod.Loop)
    loop.num_modes = num_modes
    loop.signal_size = num_signals
    loop.signal_dtype = np.dtype(np.float32)
    loop.wfc_dtype = np.dtype(np.float32)
    loop.flat = np.zeros(num_modes, dtype=np.float32)
    loop.poke_amp = 0.1
    loop.num_iters_im = num_iters_im
    loop.im_settle_frames = 1
    loop.hardware_delay = 0.0
    loop.im_timeout = 1.0
    loop.im_method = method
    state = {"command": loop.flat.copy(), "frames": 0}

    def _send(correction, slopes=None):
        state["command"] = np.asarray(correction, dtype=np.float64).copy()

    def _read(name, **_kwargs):
        state["frames"] += 1
        return true_im @ state["command"] + rng.normal(0.0, noise, num_signals)

    loop.send_to_wfc = _send
    loop.read_stream = _read
    return loop, state


@pytest.mark.parametrize("num_modes", [1, 2, 5, 8, 13])
def test_hadamard_patterns_are_orthogonal(num_modes):
    patterns = loop_mod.Loop.hadamard_patterns(num_modes)
    order = patterns.shape[0]
    assert order >= num_modes and order & (order - 1) == 0
    assert order < 2 * num_modes or num_modes == 1
    assert set(np.unique(patterns)) <= {-1.0, 1.0}
    np.testing.assert_array_equal(patterns.T @ patterns, order * np.eye(num_modes))


@pytest.mark.parametrize("num_modes", [6, 8])
def test_hadamard_im_recovers_noise_free_im(num_modes):
    true_im = _true_im(num_modes=num_modes)
    loop, state = _synchronous_loop(true_im)

    loop.hadamard_im()

    np.testing.assert_allclose(loop.im, true_im, rtol=1e-5, atol=1e-5)
    order = loop.hadamard_patterns(num_modes).shape[0]
    assert state["frames"] == 2 * order * (loop.im_settle_frames + loop.num_iters_im)


def test_hadamard_im_is_less_noisy_than_push_pull_at_equal_frames():
    true_im = _true_im(num_signals=40, num_modes=16)
    push_pull, pp_state = _synchronous_loop(true_im, noise=0.1, num_iters_im=4, seed=1)
    push_pull.push_pull_im()
    multiplexed, h_state = _synchronous_loop(true_im, noise=0.1, num_iters_im=4, seed=2)
    multiplexed.hadamard_im()

    assert pp_state["frames"] == h_state["frames"]  # 16 modes -> 16 patterns
    pp_error = np.sqrt(np.mean((push_pull.im - true_im) ** 2))
    h_error = np.sqrt(np.mean((multiplexed.im - true_im) ** 2))
    # White noise drops by sqrt(num_modes) = 4; allow for sampling scatter.
    assert h_error < 0.5 * pp_error


def _cacofoni_loop(true_im, **options):
    loop, state = _synchronous_loop(true_im, method="cacofoni", num_iters_im=600, **options)
    loop.im_min_frequency = loop.im_max_frequency = loop.im_transfer_function = None
    loop.im_frequency_spacing = 2
    loop.im_closed_loop_gain = 0.0
    loop.num_active_modes = loop.num_modes
    loop.cm = np.zeros(true_im.shape[::-1])
    loop._correction_limits = None
    loop.im_round_trip_check = False
    return loop, state


def test_cacofoni_im_open_then_closed_loop():
    true_im = _true_im(num_signals=20, num_modes=6)
    loop, _ = _cacofoni_loop(true_im)

    loop.cacofoni_im()
    np.testing.assert_allclose(loop.im, true_im, atol=0.01 * np.abs(true_im).max())
    assert loop.last_cacofoni.delay_frames == pytest.approx(0, abs=0.02)

    # Closed loop needs a control matrix, and must not integrate the modulation.
    loop.im_closed_loop_gain = 0.2
    with pytest.raises(ValueError, match="needs a control matrix"):
        loop.cacofoni_im()
    loop.cm = np.linalg.pinv(loop.im)
    loop.im = np.zeros_like(loop.im)
    loop.cacofoni_im()
    np.testing.assert_allclose(loop.im, true_im, atol=0.01 * np.abs(true_im).max())


def test_cacofoni_im_names_the_settings_when_the_comb_does_not_fit():
    loop, _ = _cacofoni_loop(_true_im(num_signals=20, num_modes=6))
    loop.num_iters_im = 40
    with pytest.raises(ValueError, match="use at least .* frames .*num_iters_im=40"):
        loop.cacofoni_im()


def test_measure_transfer_function_of_a_fast_corrector_is_flat(tmp_path):
    loop, state = _cacofoni_loop(_true_im(num_signals=20, num_modes=6))
    table = loop.measure_transfer_function(mode=2, filename=str(tmp_path / "h.npy"))

    np.testing.assert_allclose(table[:, 1], 1.0, atol=0.01)
    np.testing.assert_allclose(table[:, 2], 0.0, atol=0.02)
    np.testing.assert_array_equal(state["command"], 0.0)  # flattened
    np.testing.assert_array_equal(np.load(tmp_path / "h.npy"), table)
    assert loop.im_transfer_function is table


def test_compute_im_dispatches_hadamard_and_rejects_unknown_methods(monkeypatch):
    true_im = _true_im()
    loop, _ = _synchronous_loop(true_im, method="Hadamard")
    loop.im_round_trip_check = True
    calls = []
    monkeypatch.setattr(loop, "hadamard_im", lambda: calls.append("hadamard"))
    monkeypatch.setattr(loop, "check_round_trip", lambda: calls.append("check") or 1)
    monkeypatch.setattr(loop, "compute_cm", lambda: calls.append("cm"))
    monkeypatch.setattr(loop, "flatten", lambda: calls.append("flat"))

    loop.compute_im()
    assert calls == ["check", "hadamard", "flat", "cm"]

    calls.clear()
    loop.compute_im(round_trip_check=False)
    assert calls == ["hadamard", "flat", "cm"]

    loop.im_method = "push_pull"
    with pytest.raises(ValueError, match="Unsupported interaction-matrix method"):
        loop.compute_im()


def _lagged_docrime(lag, **conf):
    """Calibrate with DOCRIME on a lock-step sensor that shows a command ``lag`` frames later."""
    true_im = _true_im()
    signal, wfc = private_stream("signal", (12,), "f4"), private_stream("wfc", (6,), "f4")
    signal.write(np.zeros(12, dtype=np.float32))
    wfc.write(np.zeros(6, dtype=np.float32))
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "functions": [],
            "im_method": "docrime",
            "num_iters_im": 1500,
            "poke_amp": 0.1,
            **conf,
        }
    )
    commands = [np.zeros(6, dtype=np.float32)] * lag
    read_stream = loop.read_stream

    def read_next_frame(name, **kwargs):
        if name == "signal":
            commands.append(wfc.read().copy())
            signal.write(true_im @ commands[-lag])
        return read_stream(name, **kwargs)

    loop.read_stream = read_next_frame
    try:
        loop.compute_im()
        return np.linalg.norm(loop.im - true_im) / np.linalg.norm(true_im)
    finally:
        loop.close()


@pytest.mark.parametrize("lag", [1, 3])
def test_docrime_uses_the_measured_round_trip_by_default(lag, caplog):
    assert _lagged_docrime(lag) < 1e-3
    assert "DOCRIME" not in caplog.text


def test_docrime_warns_when_the_configured_delay_is_not_the_round_trip(caplog):
    assert _lagged_docrime(2, delay=2) < 1e-3
    assert "DOCRIME" not in caplog.text
    assert _lagged_docrime(2, delay=1) > 0.5
    assert "configured delay=1 frame(s), but the measured round trip is 2" in caplog.text


def test_docrime_without_a_round_trip_check_assumes_one_frame(caplog):
    assert _lagged_docrime(1, im_round_trip_check=False) < 1e-3
    assert "assuming a lag of 1 frame" in caplog.text


def _watchdog_loop(action="hold", timeout=0.05):
    signal = private_stream("wd_signal", (4,), "float32")
    signal.write(np.ones(4, dtype=np.float32))
    loop = bare_component(loop_mod.Loop, inputs={"signal": signal})
    loop.watchdog_timeout = timeout
    loop.watchdog_action = action
    loop._stale_since = None
    loop._stale_events = 0
    loop._last_watchdog_action = None
    loop._producer_alive = None
    loop.running = True
    loop.flattened = False
    loop.flatten = lambda: setattr(loop, "flattened", True)
    return loop, signal


@pytest.mark.parametrize(
    ("action", "running", "flattened"),
    [("hold", True, False), ("open", False, False), ("flatten", False, True)],
)
def test_watchdog_flags_a_stale_signal_and_applies_its_action(action, running, flattened):
    loop, signal = _watchdog_loop(action)
    try:
        assert loop._read_signal() is not None  # first read: the current frame
        assert loop.safety_status()["input_stale"] is False
        assert loop._read_signal() is None  # nothing new within watchdog_timeout
        status = loop.safety_status()
        assert status["input_stale"] is True
        assert status["producer_alive"] is True  # this process created the stream
        assert status["stale_events"] == 1
        assert "signal stale" in status["alerts"][0] and "producer stalled" in status["alerts"][0]
        assert loop.running is running
        assert loop.flattened is flattened

        # A second timeout in the same episode does not count again.
        loop._read_signal()
        assert loop.safety_status()["stale_events"] == 1

        signal.write(np.full(4, 2.0, dtype=np.float32))
        frame = loop._read_signal()
        assert frame is not None and np.all(frame == 2.0)
        status = loop.safety_status()
        assert status["input_stale"] is False and status["alerts"] == []
    finally:
        loop.close()
        signal.close()


@pytest.mark.parametrize("worker", ["leaky_integrator", "standard_integrator_pol"])
def test_closed_loop_docrime_measures_the_im_within_the_limits(worker, tmp_path):
    true_im = _true_im()
    signal, wfc = private_stream("signal", (12,), "f4"), private_stream("wfc", (6,), "f4")
    signal.write(np.zeros(12, dtype=np.float32))
    wfc.write(np.zeros(6, dtype=np.float32))
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "functions": [],
            "gain": 0.3,
            "poke_amp": 0.1,
            "delay": 1,
            "absolute_limits": [-0.55, 0.55],
            "im_file": "",
        }
    )
    aberration = np.array([0.5, -0.5, 0.2, 0.0, 0.1, 0.0], dtype=np.float32)
    largest = 0.0
    try:
        loop.im = 1.2 * true_im  # a slightly wrong calibration still closes the loop
        loop.compute_cm()
        with pytest.raises(RuntimeError, match="start_closed_loop_docrime"):
            loop.solve_docrime()
        loop.start_closed_loop_docrime()
        for _ in range(3000):
            signal.write(true_im @ (aberration + wfc.read()))
            getattr(loop, worker)()
            largest = max(largest, float(np.abs(wfc.read()).max()))
        assert loop.num_iters_dc == 3000
        assert largest <= 0.55 + 1e-6

        assert loop.solve_docrime() is loop.cl_dcim  # no im_file: nothing is written
        error = np.linalg.norm(loop.cl_dcim - true_im) / np.linalg.norm(true_im)
        assert error < 0.1

        loop.im_file = str(tmp_path / "im.npy")
        loop.solve_docrime()
        loop.load_im(str(tmp_path / "im_CL_docrime.npy"))
        np.testing.assert_allclose(loop.im, loop.cl_dcim, rtol=1e-6)

        loop.stop_closed_loop_docrime()
        signal.write(true_im @ (aberration + wfc.read()))
        getattr(loop, worker)()
        assert loop.num_iters_dc == 3000
        loop.start_closed_loop_docrime()  # starts over
        assert loop.num_iters_dc == 0 and not loop.docrime_cross.any()
    finally:
        loop.close()


def test_watchdog_disabled_blocks_as_before():
    loop, signal = _watchdog_loop(timeout=None)
    try:
        loop._read_signal()
        with pytest.raises(TimeoutError):
            # Without the watchdog the read is unbounded; bound it here to prove
            # _read_signal did not add a timeout of its own.
            loop.read_stream("signal", timeout=0.05)
        assert loop.safety_status()["watchdog_timeout"] is None
    finally:
        loop.close()
        signal.close()


def test_standard_integrator_skips_the_iteration_when_the_signal_is_stale(monkeypatch):
    loop, signal = _watchdog_loop()
    sent = []
    loop.send_to_wfc = lambda correction, slopes=None: sent.append(correction)
    loop._signal_buffer = np.empty(4, dtype=np.float32)
    try:
        loop._read_signal()  # consume the current frame
        loop.standard_integrator()
        assert sent == []
        assert loop.safety_status()["input_stale"] is True
    finally:
        loop.close()
        signal.close()


@pytest.mark.parametrize(
    ("conf", "match"),
    [({"watchdog_action": "explode"}, "watchdog_action"), ({"watchdog_timeout": -1}, ">= 0")],
)
def test_watchdog_config_is_validated(conf, match):
    with pytest.raises(ValueError, match=match):
        loop_mod.Loop._validate_watchdog(
            conf.get("watchdog_timeout", 1.0), conf.get("watchdog_action", "hold")
        )
    assert loop_mod.Loop._validate_watchdog(0, "OPEN") == (None, "open")
    assert loop_mod.Loop._validate_watchdog(None, "hold") == (None, "hold")


@pytest.mark.parametrize("backed_by_gpu", [False, True])
def test_loop_ignores_gpu_device_and_refuses_a_gpu_wfc(monkeypatch, caplog, backed_by_gpu):
    """The integrators are numba kernels; torch tensors made them fail on every frame."""
    signal, wfc = private_stream("signal", (4,), "f4"), private_stream("wfc", (2,), "f4")
    signal.write(np.zeros(4, dtype=np.float32))
    wfc.write(np.zeros(2, dtype=np.float32))
    # As on a host with CUDA, where the requested device is kept.
    monkeypatch.setattr("pyrtc.component.normalize_gpu_device", lambda device, *_: device)
    requested = []
    real_open = loop_mod.open_stream

    def open_stream(name, gpu_device=None, **kwargs):
        requested.append(gpu_device)
        handle = real_open(name, **kwargs)
        if name == wfc.name:
            handle.gpu_enabled = backed_by_gpu
        return handle

    monkeypatch.setattr(loop_mod, "open_stream", open_stream)
    conf = {
        "input_streams": {"signal": signal.name},
        "output_streams": {"wfc": wfc.name},
        "functions": [],
        "gpu_device": "cuda:0",
    }
    if backed_by_gpu:
        with pytest.raises(ValueError, match="GPU-backed"):
            loop_mod.Loop(conf)
        return
    loop = loop_mod.Loop(conf)
    try:
        assert loop.gpu_device is None
        assert requested == [None, None]
        assert "ignoring gpu_device=cuda:0" in caplog.text
    finally:
        loop.close()


def _regularized_cm(seed=0):
    rng = np.random.default_rng(seed)
    im = rng.standard_normal((120, 60))
    u, s, vt = np.linalg.svd(im, full_matrices=False)
    keep = s > s[0] / 30
    return im, (vt[keep].T / s[keep]) @ u[:, keep].T


@pytest.mark.parametrize(
    ("dtype", "median_limit"), [("float32", 1e-6), ("float16", 2e-3), ("bfloat16", 2e-2)]
)
def test_reduced_precision_matrix_accuracy(dtype, median_limit):
    """fp16/bf16 CM storage with fp32 accumulation (#67), on CPU torch."""
    pytest.importorskip("torch")
    im, cm = _regularized_cm()
    cm = cm * 1e5  # entries far beyond fp16's range: the per-row scale must absorb them
    matrix = loop_mod.ReducedPrecisionMatrix(cm, dtype, device="cpu")
    rng = np.random.default_rng(1)
    errors = []
    for _ in range(50):
        slopes = im @ rng.standard_normal(im.shape[1]) + 0.1 * rng.standard_normal(im.shape[0])
        slopes *= 1e3  # and slopes large enough to overflow an unscaled cast
        reference = cm @ slopes
        result = matrix.matvec(slopes).numpy()
        assert np.all(np.isfinite(result))
        errors.append(np.linalg.norm(result - reference) / np.linalg.norm(reference))
    assert np.median(errors) < median_limit
    assert matrix.matvec(slopes, rows=5).shape == (5,)


def test_reduced_precision_matrix_validates_dtype():
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="dtype"):
        loop_mod.ReducedPrecisionMatrix(np.eye(2), "int8", device="cpu")
    with pytest.raises(ValueError, match="2-D"):
        loop_mod.ReducedPrecisionMatrix(np.ones(3), "float16", device="cpu")


@pytest.mark.gpu
@pytest.mark.skipif(not pyshmem.gpu_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_gpu_integrator_with_reduced_precision_matrix(dtype):
    slopes, recon, old = _integrator_case()
    num_active = recon.shape[0] - 1
    cpu = loop_mod.leaky_integrator_numba(
        slopes, recon, old, np.empty_like(old), np.float32(0.05), num_active
    )
    matrix = loop_mod.ReducedPrecisionMatrix(recon, dtype, device="cuda")
    gpu = loop_mod.leak_integrator_gpu(slopes, matrix, old, 0.05, num_active)
    tolerance = 5e-3 if dtype == "float16" else 3e-2
    np.testing.assert_allclose(gpu, cpu, rtol=tolerance, atol=tolerance * np.abs(cpu).max())


@pytest.mark.parametrize("im_dtype", [np.float32, np.float64])
def test_pid_integrator_pol_matches_numpy_reference(im_dtype):
    num_signals, num_modes = 12, 6
    signal = private_stream("signal", (num_signals,), np.float32)
    wfc = private_stream("wfc", (num_modes,), np.float32)
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "num_dropped_modes": 1,
        }
    )
    try:
        rng = np.random.default_rng(3)
        # np.load of a float64 IM file used to make the POL product float64,
        # which numba's np.dot rejected against the float32 CM.
        loop.im = rng.normal(size=(num_signals, num_modes)).astype(im_dtype)
        loop.compute_cm()
        assert loop.f_im.dtype == loop.cm.dtype
        command = rng.normal(size=num_modes).astype(np.float32)
        wfc.write(command)
        slopes = rng.normal(size=num_signals).astype(np.float32)
        signal.write(slopes)
        sent = {}
        loop.pid_integrator = lambda slopes, correction, pol: sent.update(
            slopes=slopes, correction=correction, pol=pol
        )

        loop.pid_integrator_pol()

        f_im = loop.im.astype(np.float64)
        f_im[:, loop.num_active_modes :] = 0
        expected = slopes - f_im @ command
        assert sent["slopes"].dtype == np.float32
        np.testing.assert_allclose(sent["slopes"], expected, rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(sent["correction"], command)
        assert sent["pol"] is True
    finally:
        loop.close()


def _run_static_disturbance(worker, frames=400, **conf):
    """Close the loop on a fixed aberration; return ``(corrections, aberration)``."""
    im = np.random.default_rng(5).normal(size=(12, 6)).astype(np.float32)
    signal, wfc = private_stream("signal", (12,), "f4"), private_stream("wfc", (6,), "f4")
    signal.write(np.zeros(12, dtype=np.float32))
    wfc.write(np.zeros(6, dtype=np.float32))
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "functions": [],
            "gain": 0.3,
            "p_gain": 0.3,
            "num_dropped_modes": 1,
            **conf,
        }
    )
    aberration = np.array([1.0, -0.5, 0.2, 0.0, 0.8, 0.0], dtype=np.float32)
    corrections = []
    try:
        loop.im = im
        loop.compute_cm()
        for _ in range(frames):
            signal.write(im @ (aberration + wfc.read()))
            getattr(loop, worker)()
            corrections.append(wfc.read().copy())
    finally:
        loop.close()
    return np.array(corrections), aberration


@pytest.mark.parametrize(
    ("worker", "conf"),
    [
        ("standard_integrator", {}),
        ("leaky_integrator", {}),
        ("standard_integrator_pol", {}),
        ("predictive_integrator", {}),
        ("pid_integrator", {}),
        ("pid_integrator", {"i_gain": 0.02, "d_gain": 0.05}),
        ("pid_integrator_pol", {}),
        ("pid_integrator_pol", {"leaky_gain": 0.01}),
        ("pid_integrator_pol", {"i_gain": 0.02, "d_gain": 0.05}),
    ],
)
def test_every_integrator_removes_a_static_aberration(worker, conf):
    corrections, aberration = _run_static_disturbance(worker, **conf)
    assert np.allclose(corrections[-1], -aberration, atol=1e-3)
    assert np.abs(corrections).max() < 2.0  # and never ran away on the way there


def test_pid_integrator_pol_with_equal_leak_and_gain_is_unchanged():
    """``leaky_gain == p_gain`` was the one stable setting; its commands must not move."""
    corrections, aberration = _run_static_disturbance("pid_integrator_pol", 30, leaky_gain=0.3)
    expected = -aberration * (1 - 0.7 ** np.arange(1, 31))[:, None]
    assert np.allclose(corrections, expected, atol=1e-5)


def _streamed_loop(num_modes=3):
    """A bare loop on real streams whose corrections land on the ``wfc`` stream."""
    loop = bare_component(loop_mod.Loop)
    loop.num_modes = num_modes
    loop.num_active_modes = num_modes
    loop.wfc_dtype = np.float32
    loop.gain = 0.5
    loop.leaky_gain = 0.0
    loop.cm = np.eye(num_modes, dtype=np.float32)
    loop.g_cm = 0.5 * loop.cm
    loop.cl_docrime = False
    loop.flat = np.zeros(num_modes, dtype=np.float32)
    loop.signal_shm = private_stream("signal", (num_modes,), np.float32)
    loop.wfc_shm = private_stream("wfc", (num_modes,), np.float32)
    loop.register_input_stream("signal", loop.signal_shm)
    loop.register_output_stream("wfc", loop.wfc_shm)
    loop.wfc_shm.write(np.zeros(num_modes, dtype=np.float32))
    loop._signal_buffer = np.empty(num_modes, dtype=np.float32)
    loop._wfc_buffer = np.empty(num_modes, dtype=np.float32)
    loop._correction_buffer = np.zeros(num_modes, dtype=np.float32)
    return loop


def _iterate(loop, worker, signal, frames=1):
    for _ in range(frames):
        loop.signal_shm.write(np.asarray(signal, dtype=np.float32))
        getattr(loop, worker)()
    return loop.wfc_shm.read().copy()


def test_flattened_corrector_stays_flat_after_stop():
    loop = _streamed_loop()
    loop.worker_functions = ["standard_integrator"]
    loop.affinity = None
    ones = np.ones(3, dtype=np.float32)
    loop.signal_shm.write(ones)
    written = loop.wfc_shm.count
    loop.start()
    try:
        assert np.any(loop.wfc_shm.read_after(written, timeout=10.0))

        loop.stop()
        loop.flatten()
        loop.signal_shm.write(ones)
        time.sleep(0.3)
        assert not np.any(loop.wfc_shm.read())
    finally:
        loop.close()


@pytest.mark.parametrize("worker", ["standard_integrator", "leaky_integrator"])
def test_integrators_clip_to_absolute_limits(worker):
    loop = _streamed_loop()
    loop.absolute_limits = [[0.0, -1.0, -np.inf], [2.0, 1.0, np.inf]]  # per mode

    # A constant positive signal drives every mode negative.
    sent = _iterate(loop, worker, [1.0, 1.0, 1.0], frames=10)

    assert np.allclose(sent, [0.0, -1.0, -5.0])
    assert sent.dtype == np.float32


def test_absolute_limits_stop_integrator_windup():
    """A mode held at its limit leaves it on the first frame the error reverses."""

    def frames_to_leave_limit(limits):
        loop = _streamed_loop(num_modes=2)
        loop.absolute_limits = limits
        _iterate(loop, "standard_integrator", [-1.0, -1.0], frames=200)  # pushes up
        for frame in range(1, 400):
            if _iterate(loop, "standard_integrator", [1.0, 1.0])[0] < 2.0:
                return frame
        return None

    assert frames_to_leave_limit([-np.inf, 2.0]) == 1
    # Without the loop-side limit the state winds up to 100 and takes 197
    # frames to come back under a corrector limit of 2.
    assert frames_to_leave_limit([-np.inf, np.inf]) == 197


def _pid_loop(num_modes, **gains):
    loop = _streamed_loop(num_modes)
    loop.p_gain, loop.i_gain, loop.d_gain = 0.0, 0.0, 0.0
    loop.control_limits = [-1.0, 1.0]
    loop.integral_limits = [-np.inf, np.inf]
    loop.derivative_filter = 1.0
    loop.integral = 0
    loop.previous_wf_error = np.zeros(num_modes, dtype=np.float32)
    loop.previous_derivative = np.zeros(num_modes, dtype=np.float32)
    loop.control_output = np.zeros(num_modes, dtype=np.float32)
    for name, value in gains.items():
        setattr(loop, name, value)
    return loop


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_pid_integral_unwinds_when_the_error_reverses(sign):
    loop = _pid_loop(1, i_gain=1.0)
    try:
        _iterate(loop, "pid_integrator", [0.6 * sign], frames=10)
        assert np.allclose(loop.integral, 1.2 * sign)  # stopped once the output saturated
        assert np.allclose(loop.control_output, sign)
        _iterate(loop, "pid_integrator", [-0.6 * sign])
        assert np.allclose(loop.integral, 0.6 * sign, atol=1e-6)
        _iterate(loop, "pid_integrator", [-0.6 * sign], frames=2)
        assert np.allclose(loop.control_output, -0.6 * sign, atol=1e-6)
    finally:
        loop.close()


def test_pid_saturation_does_not_stop_other_modes():
    loop = _pid_loop(2, p_gain=1.0, i_gain=0.1)
    try:
        _iterate(loop, "pid_integrator", [5.0, 0.1], frames=6)
        assert np.allclose(loop.integral, [5.0, 0.6])
    finally:
        loop.close()


def test_absolute_limits_default_is_unlimited_and_free():
    loop = _streamed_loop()
    assert loop.absolute_limits == (-np.inf, np.inf)
    assert loop._correction_limits is None
    correction = np.array([1e9, -1e9, 0.0], dtype=np.float32)
    assert loop._limit_correction(correction) is correction
    loop.absolute_limits = [-np.inf, np.inf]
    assert loop._correction_limits is None


@pytest.mark.parametrize(
    "worker",
    [
        "standard_integrator",
        "leaky_integrator",
        "standard_integrator_pol",
        "pid_integrator",
        "predictive_integrator",
    ],
)
def test_integrators_run_with_a_single_mode(worker):
    signal, wfc = private_stream("signal", (4,), "f4"), private_stream("wfc", (1,), "f4")
    signal.write(np.zeros(4, dtype=np.float32))
    wfc.write(np.zeros(1, dtype=np.float32))
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "functions": [],
            "gain": 0.3,
            "p_gain": 0.3,
        }
    )
    im = np.array([[1.0], [2.0], [0.0], [-1.0]], dtype=np.float32)
    try:
        loop.im = im
        loop.compute_cm()
        for _ in range(60):
            signal.write(im @ (0.5 + wfc.read()))
            getattr(loop, worker)()
        assert np.allclose(wfc.read(), [-0.5], atol=1e-3)
    finally:
        loop.close()


def test_compute_cm_rejects_bad_settings_without_changing_the_loop():
    signal, wfc = private_stream("signal", (8,), "f4"), private_stream("wfc", (4,), "f4")
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "functions": [],
        }
    )
    try:
        loop.im = _true_im(8, 4)
        loop.compute_cm(num_dropped_modes=1)
        cm = loop.cm.copy()
        for bad, match in (
            ({"num_dropped_modes": -2}, "num_dropped_modes"),
            ({"num_dropped_modes": 4}, "num_dropped_modes"),
            ({"method": "tikhonov", "tikhonov_reg": -1.0}, "tikhonov_reg"),
        ):
            with pytest.raises(ValueError, match=match):
                loop.compute_cm(**bad)
            assert (loop.num_dropped_modes, loop.num_active_modes) == (1, 3)
            assert loop.cm_method == "svd" and loop.tikhonov_reg == 0.0
            assert np.array_equal(loop.cm, cm)
    finally:
        loop.close()


def test_conditioning_suggestion_leaves_out_dropped_modes():
    loop = bare_component(loop_mod.Loop)
    im = np.random.default_rng(0).normal(size=(20, 8)) * np.array([1, 1, 1, 1, 1, 1, 1e-4, 1e-5])
    loop.im = im
    loop.num_active_modes = 6
    expected = np.linalg.svd(im[:, :6], compute_uv=False)
    assert np.allclose(loop.get_singular_values(), expected)
    suggestion = loop.suggest_conditioning_number()
    assert suggestion is None or suggestion < 100


def test_absolute_limits_accept_scalars_arrays_and_reject_bad_input():
    loop = _streamed_loop()
    loop.absolute_limits = [-1, 1]
    assert loop.absolute_limits == (-1.0, 1.0)
    loop.absolute_limits = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    assert np.allclose(loop.absolute_limits[1], [1.0, 2.0, 3.0])
    assert loop.absolute_limits[1].dtype == np.float32
    with pytest.raises(ValueError, match="num_modes=3"):
        loop.absolute_limits = [[0.0, 0.0], 1.0]
    with pytest.raises(ValueError, match="must not exceed"):
        loop.absolute_limits = [1.0, 0.0]
    with pytest.raises(ValueError, match="lower, upper"):
        loop.absolute_limits = [0.0]
    with pytest.raises(ValueError, match="NaN"):
        loop.absolute_limits = [float("nan"), 1.0]


def test_pol_and_predictive_integrators_clip_to_absolute_limits():
    loop = _streamed_loop()
    loop.absolute_limits = [-0.25, 0.25]
    loop.f_im = np.eye(3, dtype=np.float32)
    loop.modal_gains = np.ones(3, dtype=np.float32)
    loop.optical_gains = np.ones(3, dtype=np.float32)
    assert np.allclose(
        _iterate(loop, "standard_integrator_pol", [1.0, -1.0, 0.1]), [-0.25, 0.25, -0.05]
    )

    loop.wfc_shm.write(np.zeros(3, dtype=np.float32))
    loop.configure_predictor({"type": "persistence", "delay_frames": 1})
    sent = _iterate(loop, "predictive_integrator", [1.0, -1.0, 0.1], frames=5)
    assert np.all(np.abs(sent) <= 0.25 + 1e-7)
    assert np.allclose(sent[:2], [-0.25, 0.25])


@pytest.mark.parametrize(
    "worker",
    [
        "standard_integrator",
        "leaky_integrator",
        "standard_integrator_pol",
        "pid_integrator",
        "pid_integrator_pol",
        "predictive_integrator",
    ],
)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_signal_frame_is_skipped(worker, bad):
    """One bad slope must not poison the integrator state for good."""
    signal, wfc = private_stream("signal", (3,), "f4"), private_stream("wfc", (3,), "f4")
    signal.write(np.zeros(3, dtype=np.float32))
    wfc.write(np.zeros(3, dtype=np.float32))
    loop = loop_mod.Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "gain": 0.5,
            "functions": [],
        }
    )
    try:
        loop.im = np.eye(3, dtype=np.float32)
        loop.compute_cm()
        before = _iterate(loop, worker, [0.1, 0.1, 0.1])
        assert np.any(before != 0)

        held = _iterate(loop, worker, [0.1, bad, 0.1])
        assert np.array_equal(held, before)
        status = loop.safety_status()
        assert status["nonfinite_frames"] == 1 and "non-finite" in status["alerts"][0]

        after = _iterate(loop, worker, [0.1, 0.1, 0.1])
        assert np.all(np.isfinite(after)) and not np.array_equal(after, before)
        status = loop.safety_status()
        assert status["nonfinite_frames"] == 1 and status["alerts"] == []
    finally:
        loop.close()
