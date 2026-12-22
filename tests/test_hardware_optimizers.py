import importlib

import numpy as np
import pytest


class _Trial:
    def suggest_float(self, name, low, high):
        return (low + high) / 2

    def suggest_int(self, name, low, high):
        return low


class _Study:
    def __init__(self, best_params):
        self.best_params = best_params


class _Stream:
    def __init__(self, value=1.0, shape=(1,), dtype=np.float32):
        self.value = value
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.writes = []
        self.count = 1
        self.write_time = 1.0

    def read(self):
        return self.value

    def read_new(self, timeout=None):
        return self.value

    def write(self, arr, frame_id=None):
        self.writes.append(np.asarray(arr))


class _Loop:
    def __init__(self):
        self.properties = {"running": False, "p_gain": 0.1}
        self.calls = []

    def set_property(self, name, value):
        self.properties[name] = value
        self.calls.append(("set", name, value))

    def get_property(self, name):
        return self.properties[name]

    def run(self, name, timeout=None):
        self.calls.append(("run", name))


class _Slopes:
    def __init__(self):
        self.properties = {"ref_slopes_file": "ref.npy", "valid_sub_aps_file": "valid.npy"}
        self.calls = []

    def set_property(self, name, value):
        self.properties[name] = value
        self.calls.append(("set", name, value))

    def get_property(self, name):
        return self.properties[name]

    def run(self, name, timeout=None):
        self.calls.append(("run", name))


def test_pid_optimizer_apply_trial_and_optimum(monkeypatch):
    module = importlib.import_module("pyrtc.hardware.pid_optimizer")
    monkeypatch.setattr(module, "open_stream", lambda name, **kw: _Stream())

    loop = _Loop()
    optimizer = module.PIDOptimizer({"num_steps": 2, "functions": []}, loop)
    optimizer.study = _Study({"p_gain": 0.2, "i_gain": 0.01, "d_gain": 0.02})

    optimizer.apply_trial(_Trial())
    assert loop.properties["p_gain"] > 0
    assert loop.properties["i_gain"] >= 0
    assert loop.properties["d_gain"] >= 0

    optimizer.apply_optimum()
    assert loop.properties["p_gain"] == 0.2
    assert loop.properties["i_gain"] == 0.01
    assert loop.properties["d_gain"] == 0.02


def test_loop_optimizer_apply_trial_and_optimum(monkeypatch):
    module = importlib.import_module("pyrtc.hardware.loop_hyperparams_optimizer")
    monkeypatch.setattr(module, "open_stream", lambda name, **kw: _Stream())

    loop = _Loop()
    optimizer = module.LoopOptimizer({"num_steps": 2, "functions": []}, loop)
    optimizer.study = _Study({"num_dropped_modes": 1, "gain": 0.4, "leaky_gain": 0.02})

    optimizer.apply_trial(_Trial())
    assert ("run", "load_im") in loop.calls

    optimizer.apply_optimum()
    assert loop.properties["num_dropped_modes"] == 1
    assert loop.properties["gain"] == 0.4
    assert loop.properties["leaky_gain"] == 0.02


def test_ncpa_optimizer_apply_trial_open_loop(monkeypatch):
    module = importlib.import_module("pyrtc.hardware.ncpa_optimizer")
    wfc_stream = _Stream(shape=(6,), dtype=np.float32)

    def _open(name, **kw):
        if name == "wfc":
            return wfc_stream
        return _Stream(0.8)

    monkeypatch.setattr(module, "open_stream", _open)

    loop = _Loop()
    slopes = _Slopes()
    optimizer = module.NCPAOptimizer({"num_steps": 2, "functions": [], "end_mode": 3}, loop, slopes)
    optimizer.apply_trial(_Trial())

    assert len(wfc_stream.writes) == 1
    assert wfc_stream.writes[0].shape == (6,)


class _FailingStrehl(_Stream):
    """Gives ``good`` values, then raises ``error`` as an interrupted wait would."""

    def __init__(self, good, error):
        super().__init__(0.5)
        self.good, self.error, self.timeouts = good, error, []

    def read_new(self, timeout=None):
        self.timeouts.append(timeout)
        if len(self.timeouts) > self.good:
            raise self.error
        return np.array([self.value])


@pytest.mark.parametrize("was_running", [True, False])
@pytest.mark.parametrize(
    ("module_name", "class_name", "properties"),
    [
        (
            "pid_optimizer",
            "PIDOptimizer",
            {"p_gain": 0.1, "i_gain": 0.0, "d_gain": 0.0, "leaky_gain": 0.02},
        ),
        (
            "loop_hyperparams_optimizer",
            "LoopOptimizer",
            {"num_dropped_modes": 3, "gain": 0.2, "leaky_gain": 0.02},
        ),
    ],
)
def test_interrupted_loop_optimizer_restores_the_loop(
    monkeypatch, module_name, class_name, properties, was_running
):
    module = importlib.import_module(f"pyrtc.hardware.{module_name}")
    strehl = _FailingStrehl(good=3, error=KeyboardInterrupt())
    monkeypatch.setattr(module, "open_stream", lambda name, **kw: strehl)
    loop = _Loop()
    loop.properties = {**properties, "running": was_running}
    optimizer = getattr(module, class_name)({"num_reads": 1, "functions": []}, loop)

    with pytest.raises(KeyboardInterrupt):
        optimizer.optimize()

    # The first value after each trial is discarded, so 3 values are 1.5 trials.
    trials = [call for call in loop.calls if call[:2] == ("set", list(properties)[0])]
    assert len(trials) == 3  # two trials and the restore
    assert {name: loop.properties[name] for name in properties} == properties
    assert loop.calls[-1] == ("run", "start" if was_running else "flatten")
    assert (("run", "load_im") in loop.calls[-6:]) == (class_name == "LoopOptimizer")


def test_optimizer_names_the_silent_stream(monkeypatch):
    module = importlib.import_module("pyrtc.hardware.pid_optimizer")
    strehl = _FailingStrehl(good=0, error=TimeoutError())
    monkeypatch.setattr(module, "open_stream", lambda name, **kw: strehl)
    loop = _Loop()
    loop.properties.update(i_gain=0.0, d_gain=0.0, leaky_gain=0.0)
    optimizer = module.PIDOptimizer({"read_timeout": 1.5, "functions": []}, loop)
    with pytest.raises(TimeoutError, match="'strehl' stream in 1.5 s"):
        optimizer.optimize()
    assert strehl.timeouts == [1.5]


@pytest.mark.parametrize("closed_loop", [False, True])
def test_interrupted_ncpa_optimizer_restores_the_correction(monkeypatch, tmp_path, closed_loop):
    from pyrtc.calibration import save_calibration

    module = importlib.import_module("pyrtc.hardware.ncpa_optimizer")
    before = np.arange(4, dtype=np.float32)
    wfc_stream = _Stream(before, shape=(4,))
    strehl = _FailingStrehl(good=1, error=KeyboardInterrupt())
    monkeypatch.setattr(
        module, "open_stream", lambda name, **kw: wfc_stream if name == "wfc" else strehl
    )
    loop, slopes = _Loop(), _Slopes()
    ref_file = str(tmp_path / "ref.npy")
    slopes.properties = {
        "ref_slopes_file": ref_file,
        "valid_sub_aps_file": str(tmp_path / "valid.npy"),
    }
    loop.properties = {"running": closed_loop, "im_file": str(tmp_path / "im.npy")}
    save_calibration(ref_file, np.zeros((2, 1)), "ref_slopes")
    save_calibration(
        slopes.properties["valid_sub_aps_file"], np.ones((2, 1), bool), "valid_sub_aps"
    )
    save_calibration(loop.properties["im_file"], np.ones((2, 4)), "interaction_matrix")

    optimizer = module.NCPAOptimizer({"num_reads": 1, "functions": [], "end_mode": 4}, loop, slopes)
    with pytest.raises(KeyboardInterrupt):
        optimizer.optimize()

    if closed_loop:
        assert wfc_stream.writes == []
        assert slopes.calls[-2:] == [
            ("set", "ref_slopes_file", ref_file),
            ("run", "load_ref_slopes"),
        ]
    else:
        assert len(wfc_stream.writes) == 2  # the trial and the restore
        np.testing.assert_array_equal(wfc_stream.writes[-1], before)


def test_pid_optimizer_tunes_an_in_process_loop(monkeypatch):
    """The optimizers also take components of the same process (#244)."""
    from pyrtc.loop import Loop
    from testsupport import private_stream

    module = importlib.import_module("pyrtc.hardware.pid_optimizer")
    monkeypatch.setattr(module, "open_stream", lambda name, **kw: _Stream(0.5))
    signal = private_stream("signal", (6,), np.float32)
    wfc = private_stream("wfc", (4,), np.float32)
    loop = Loop(
        {
            "input_streams": {"signal": signal.name},
            "output_streams": {"wfc": wfc.name},
            "functions": [],
        }
    )
    try:
        optimizer = module.PIDOptimizer(
            {"num_steps": 3, "num_reads": 1, "max_p_gain": 0.4, "functions": []}, loop
        )
        optimizer.optimize()
        best = optimizer.study.best_params
        assert (loop.p_gain, loop.i_gain) == (best["p_gain"], best["i_gain"])
        assert loop.running
        with pytest.raises(AttributeError):
            optimizer.loop.set_property("p_gian", 0.1)
    finally:
        loop.close()


def test_component_control_keeps_a_process_handle():
    from pyrtc.optimizer import component_control

    loop = _Loop()
    assert component_control(loop) is loop


def test_optimizer_does_not_start_when_the_loop_does_not_answer(monkeypatch):
    module = importlib.import_module("pyrtc.hardware.pid_optimizer")
    monkeypatch.setattr(module, "open_stream", lambda name, **kw: _Stream(0.5))
    loop = _Loop()
    loop.get_property = lambda name: -1  # HardwareLauncher's value for a failed call
    optimizer = module.PIDOptimizer({"functions": []}, loop)
    with pytest.raises(RuntimeError, match="is its process running"):
        optimizer.optimize()
    assert loop.calls == []
